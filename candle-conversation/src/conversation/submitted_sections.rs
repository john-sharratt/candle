//! Sections submitted to one conversation after it opened.
//!
//! A schema's sections are sealed when a conversation is created and belong to
//! every conversation built from it. [`Sequence::submit_section`] adds one to a
//! collection for this conversation only: the section is tokenized and sealed
//! off the caller's thread, goes into the substrate's persisted streams under
//! an address salted with this conversation's timeline, and joins the
//! collection's projection candidates once it is sealed. It is released when
//! [`Sequence::remove_section`] is called or the timeline is tombstoned.
//!
//! A [`Sharing::Shared`] section — text that is no conversation's own — is
//! addressed by content alone instead, so every conversation that would seal
//! exactly it restores the stream the first one sealed, and its release ends
//! only this conversation's hold (`docs/shared_journal_sections.md`).
//!
//! The substrate's section map is shared by every conversation, so ids come from
//! the substrate's owned partition and ownership is recorded there — see
//! [`crate::projection::OwnedSections`]. This module holds the per-conversation
//! side: the handle a caller waits on, the list of submitted sections, and the
//! merge of the sealed ones into the schema the conversation projects with.

use std::sync::{Arc, Condvar, Mutex};
use std::time::Instant;

use flume::Sender;
#[cfg(feature = "memory-census")]
use heap_census::{set_thread, Scope};

use super::prefix_state::{chain_of, continue_state, state_after};
use super::sharing::{shared_stream_name, Sharing};
use super::{alloc_scratch_slot_on, Sequence};
use crate::error::ConversationError;
use crate::persistence::content_hash::{
    hash_tokens, owned_section_prefix, section_stream_id, shared_section_prefix, ContentHash,
};
use crate::persistence::streams::{ContentAddress, StreamId};
use crate::projection::{
    prefix_before_collection, prefix_with_standing, Builder, CollectionId, Conversation,
    DecodePriority, PrefixItem, SectionId, TimelineId,
};
use crate::scheduler::exported_state::SharedState;
use crate::scheduler::{RestoreItem, SchedulerRequest};
use crate::substrate::Substrate;
use crate::token_buffer::TokenBuffer;
use crate::SectionSeal;

/// Where a submitted section is in its life.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum SectionState {
    /// Being tokenized and sealed.
    Pending,
    /// Sealed; `blocks` is how many KV blocks it occupies.
    Ready { blocks: usize },
    /// Sealing failed; the message says why.
    Failed(String),
    /// Released by the conversation.
    Removed,
}

/// The state of one submitted section, shared between the conversation and the
/// thread sealing it.
struct Settled {
    state: Mutex<SectionState>,
    changed: Condvar,
    /// The recurrent state the section's seal ended on, when its prefill ran
    /// here: where a section continuing it starts. Absent for one restored from
    /// the log, whose successor works its start out instead — and let go once
    /// a section sealed after this one and its successor has sealed
    /// ([`forget_passed_end_states`]): a host copy of every delta-rule layer's
    /// state, it is the largest thing a section holds.
    end: Mutex<Option<SharedState>>,
}

impl Settled {
    fn new() -> Arc<Self> {
        Arc::new(Self {
            state: Mutex::new(SectionState::Pending),
            changed: Condvar::new(),
            end: Mutex::new(None),
        })
    }

    fn get(&self) -> SectionState {
        self.state.lock().unwrap().clone()
    }

    /// Move a pending section to `outcome`. A section already settled or
    /// removed keeps its state; returns whether the move happened.
    fn settle(&self, outcome: SectionState) -> bool {
        let mut state = self.state.lock().unwrap();
        if *state != SectionState::Pending {
            return false;
        }
        *state = outcome;
        self.changed.notify_all();
        true
    }

    fn remove(&self) {
        *self.state.lock().unwrap() = SectionState::Removed;
        self.changed.notify_all();
    }

    fn wait_settled(&self) -> SectionState {
        let mut state = self.state.lock().unwrap();
        while *state == SectionState::Pending {
            state = self.changed.wait(state).unwrap();
        }
        state.clone()
    }
}

/// A reference to a section submitted to a conversation.
///
/// Cheap to clone. [`Sequence::submit_section`] returns one immediately; the
/// section is sealing in the background until [`Self::wait`] returns or
/// [`Self::state`] reports it ready.
#[derive(Clone)]
pub struct SectionRef {
    section: SectionId,
    name: String,
    settled: Arc<Settled>,
}

impl SectionRef {
    /// The section's id in the substrate.
    pub fn section_id(&self) -> SectionId {
        self.section
    }

    /// The name it was submitted under, which is also what a collection's named
    /// selection pins it by.
    pub fn name(&self) -> &str {
        &self.name
    }

    /// Where the section is now.
    pub fn state(&self) -> SectionState {
        self.settled.get()
    }

    /// The recurrent state the section's prefill ended on, when it was sealed
    /// in this process — see [`Settled::end`].
    pub fn end_state(&self) -> Option<SharedState> {
        self.settled.end.lock().unwrap().clone()
    }

    /// Let go of the end state: no section will start from it again.
    fn forget_end_state(&self) {
        *self.settled.end.lock().unwrap() = None;
    }

    /// Block until the section is sealed, returning its block count. Fails when
    /// sealing failed or the section was removed first.
    pub fn wait(&self) -> crate::Result<usize> {
        match self.settled.wait_settled() {
            SectionState::Ready { blocks } => Ok(blocks),
            SectionState::Failed(why) => Err(ConversationError::Other(format!(
                "section {:?} failed to seal: {why}",
                self.name
            ))),
            SectionState::Removed => Err(ConversationError::Other(format!(
                "section {:?} was removed before it sealed",
                self.name
            ))),
            SectionState::Pending => unreachable!("wait_settled returns once settled"),
        }
    }
}

/// One submitted section as the conversation tracks it.
struct Submitted {
    collection: CollectionId,
    name: String,
    content: String,
    priority: f32,
    section: SectionId,
    settled: Arc<Settled>,
}

impl Submitted {
    fn handle(&self) -> SectionRef {
        SectionRef {
            section: self.section,
            name: self.name.clone(),
            settled: Arc::clone(&self.settled),
        }
    }
}

/// The sections submitted to a conversation, and the substrate releases it has
/// held back while a turn runs.
#[derive(Default)]
pub(super) struct SubmittedSections {
    entries: Vec<Submitted>,
    deferred: Vec<SectionId>,
}

impl SubmittedSections {
    fn position_of_name(&self, name: &str) -> Option<usize> {
        self.entries.iter().position(|e| e.name == name)
    }

    fn position_of_section(&self, section: SectionId) -> Option<usize> {
        self.entries.iter().position(|e| e.section == section)
    }

    /// Drop the entries that will never project — failed or removed — and return
    /// their ids so the caller can release the claim each still holds.
    fn prune(&mut self) -> Vec<SectionId> {
        let mut gone = Vec::new();
        self.entries.retain(|e| match e.settled.get() {
            SectionState::Failed(_) | SectionState::Removed => {
                gone.push(e.section);
                false
            }
            SectionState::Pending | SectionState::Ready { .. } => true,
        });
        gone
    }

    /// The schema to project with: `base`, plus every sealed submitted section in
    /// its collection. `base` itself when none are sealed yet.
    fn merged_into(&self, base: &Arc<Builder>) -> Arc<Builder> {
        let ready: Vec<&Submitted> = self
            .entries
            .iter()
            .filter(|e| matches!(e.settled.get(), SectionState::Ready { .. }))
            .collect();
        if ready.is_empty() {
            return Arc::clone(base);
        }
        let mut merged = (**base).clone();
        for e in ready {
            if let Err(err) = merged.add_section_to_collection_with_id(
                e.collection,
                e.section,
                &e.name,
                &e.content,
                e.priority,
            ) {
                tracing::warn!(
                    section = %e.name,
                    "submitted section left out of the projection: {err}"
                );
            }
        }
        Arc::new(merged)
    }
}

/// A section sealed, and where its time went.
struct Sealed {
    blocks: usize,
    stream: StreamId,
    /// `restored` from the log, or `prefilled` afresh.
    how: &'static str,
    /// Waiting for the sections it continues to seal.
    waited_ms: u64,
    /// Working out the state it starts from.
    start_ms: u64,
    /// Tokenizing it and asking whether its stream is on disk.
    encode_ms: u64,
    /// The scheduler's answer to the scratch slot it is prefilled in.
    slot_ms: u64,
    /// From asking the scheduler to ingest it to its answer.
    ingest_ms: u64,
}

/// Let go of the end states of the sections a just-sealed section continues,
/// all but the last.
///
/// A section starts from the end state of the one it continues directly
/// ([`SealJob::start_state`]), so of a chain only the end of its last link
/// before the section can be asked for again: by the common reseal, a new
/// entry appended after it. Every earlier link's end was read by its own
/// successor, which has sealed — the section just sealed waited for all of
/// them — and a later reseal mid-chain works its start out from the log
/// ([`continue_state`]). Kept, those ends held a copy of every delta-rule
/// layer's state per link for as long as the conversation lived.
fn forget_passed_end_states(after: &[SectionRef]) {
    if let Some((_, passed)) = after.split_last() {
        for section in passed {
            section.forget_end_state();
        }
    }
}

fn millis(since: Instant) -> u64 {
    u64::try_from(since.elapsed().as_millis()).unwrap_or(u64::MAX)
}

/// Everything the thread sealing one section needs, so it does not borrow the
/// conversation.
struct SealJob {
    scheduler_tx: Sender<SchedulerRequest>,
    substrate: Conversation,
    tokenizer: Arc<tokenizers::Tokenizer>,
    schema: Arc<Builder>,
    owner: TimelineId,
    section: SectionId,
    name: String,
    content: String,
    /// The schema's prompt before the collection, earlier ranges as holes: what
    /// the recurrence runs through.
    prefix: Vec<PrefixItem>,
    /// [`Self::prefix`] with the members that stand in its ranges: what the
    /// section attends as it is sealed.
    peopled: Vec<PrefixItem>,
    /// Those members, in the order given.
    standing: Vec<SectionId>,
    /// The collection's lead, read just before the section and left out of its
    /// address (`docs/placed_section_layout.md` §3.5f).
    lead: Vec<SectionId>,
    /// This conversation's sections the section continues, in order — see
    /// [`Sequence::submit_section`].
    after: Vec<SectionRef>,
    /// The band the conversation decodes at, which its next turn reads the
    /// section at — see [`SchedulerRequest::IngestSection`]'s `band`.
    band: DecodePriority,
    /// Whose the section is — see [`Sharing`].
    sharing: Sharing,
    /// Its collection's compression level.
    level: u8,
    settled: Arc<Settled>,
}

/// **A job that goes without having settled its section has failed it**: its
/// thread panicked, and whoever waits for the section would wait for good.
impl Drop for SealJob {
    fn drop(&mut self) {
        let stopped = "its seal stopped before it was done";
        if self.settled.settle(SectionState::Failed(stopped.into())) {
            tracing::warn!(section = %self.name, "submitted section failed to seal: {stopped}");
        }
    }
}

impl SealJob {
    fn run(self) {
        let started = Instant::now();
        match self.seal() {
            Ok(sealed) => {
                tracing::info!(
                    section = %self.name,
                    how = sealed.how,
                    continues = self.after.len(),
                    blocks = sealed.blocks,
                    waited_ms = sealed.waited_ms,
                    start_ms = sealed.start_ms,
                    encode_ms = sealed.encode_ms,
                    slot_ms = sealed.slot_ms,
                    ingest_ms = sealed.ingest_ms,
                    total_ms = millis(started),
                    "submitted section sealed",
                );
                forget_passed_end_states(&self.after);
                if self.substrate.owned_section_named(self.owner, &self.name) != Some(self.section)
                {
                    self.discard();
                    self.settled.remove();
                } else {
                    self.settled.settle(SectionState::Ready {
                        blocks: sealed.blocks,
                    });
                    // Kept after the settle, so the section continuing this one
                    // starts from the handed state without waiting on the copy.
                    if self.sharing.keeps_end_state() {
                        if let Some(end) = self.settled.end.lock().unwrap().as_ref() {
                            self.substrate.enqueue_section_end_state(sealed.stream, end);
                        }
                    }
                    // A shared stream is no one's to supersede: what it
                    // replaced is another chain's, and the sweep's to retire.
                    if !self.sharing.is_shared() {
                        self.release_superseded(sealed.stream);
                    }
                }
            }
            Err(e) => {
                tracing::warn!(
                    section = %self.name,
                    total_ms = millis(started),
                    "submitted section failed to seal: {e}"
                );
                self.settled.settle(SectionState::Failed(e.to_string()));
            }
        }
    }

    /// End the streams this owner persisted under this name for other content:
    /// the wording this section replaced before a restart, which nothing in
    /// memory claims.
    fn release_superseded(&self, stream: StreamId) {
        if let Err(e) = self.substrate.release_persisted_owned_sections(
            self.owner,
            Some(&self.name),
            Some(stream),
        ) {
            tracing::warn!(section = %self.name, "release of a superseded stream failed: {e}");
        }
    }

    /// The sections the section is sealed against, in order: the schema's
    /// prefix with what stands in it, the collection's lead, then the sections
    /// it continues — once each of those has sealed.
    fn sealed_prefix(&self) -> crate::Result<Vec<PrefixItem>> {
        let mut ids = self.peopled.clone();
        ids.extend(self.lead.iter().copied().map(PrefixItem::Section));
        for before in &self.after {
            before.wait().map_err(|e| {
                ConversationError::Other(format!(
                    "section {:?} continues {:?}, which did not seal: {e}",
                    self.name,
                    before.name()
                ))
            })?;
            ids.push(PrefixItem::Section(before.section_id()));
        }
        Ok(ids)
    }

    /// The recurrent state at the section's first token. The section it
    /// continues directly ended on exactly that state when it was sealed here,
    /// and hands it over. One restored from the log hands over the end state
    /// its stream keeps, when it ended a shared run — the state its producer's
    /// seal handed over (`docs/shared_journal_sections.md` §4.1). Otherwise — it
    /// was restored with none, or there is nothing before — it is the state
    /// after the schema's prefix, kept for every conversation on this prompt,
    /// run on through the sections it continues.
    fn start_state(&self) -> crate::Result<Option<SharedState>> {
        if let Some(handed) = self.after.last().and_then(SectionRef::end_state) {
            return Ok(Some(handed));
        }
        let kept_stream = self
            .after
            .last()
            .and_then(|last| self.substrate.read().section_stream(last.section_id()));
        if let Some(stream) = kept_stream {
            if let Some(kept) = self.substrate.read_section_end_state(stream)? {
                return Ok(Some(kept));
            }
        }
        let run = {
            let view = self.substrate.read();
            self.schema
                .schema()
                .system_prompt
                .recurrent(self.prefix.iter().copied(), |s| {
                    view.section_tokens_of(s).len()
                })
        };
        let at_collection = state_after(&self.scheduler_tx, &self.substrate, &run)?;
        let after: Vec<PrefixItem> = self
            .lead
            .iter()
            .copied()
            .chain(self.after.iter().map(SectionRef::section_id))
            .map(PrefixItem::Section)
            .collect();
        continue_state(&self.scheduler_tx, &self.substrate, at_collection, &after)
    }

    /// The schema's prefix the section is addressed behind: collection members
    /// left out, because a projection picks among them at runtime; earlier
    /// ranges kept as holes, and a view's blanks named.
    fn prompt_prefix(&self) -> Vec<PrefixItem> {
        let system = &self.schema.schema().system_prompt;
        self.prefix
            .iter()
            .copied()
            .filter(|item| {
                item.section()
                    .is_none_or(|id| !system.is_collection_member(id))
            })
            .collect()
    }

    /// Seal the section into the substrate, restoring it from the persisted
    /// stream when the same content was sealed under this address before.
    fn seal(&self) -> crate::Result<Sealed> {
        let waiting = Instant::now();
        let sealed_prefix = self.sealed_prefix()?;
        let waited_ms = millis(waiting);
        let encoding_at = Instant::now();
        let encoding = self
            .tokenizer
            .encode(self.content.as_str(), false)
            .map_err(|e| ConversationError::Tokenizer(e.to_string()))?;
        let tokens = TokenBuffer::from(encoding.get_ids());
        if tokens.is_empty() {
            return Err(ConversationError::Other(format!(
                "section {:?} has no tokens",
                self.name
            )));
        }
        let address = ContentAddress {
            prefix_hash: if self.sharing.is_shared() {
                shared_section_prefix(self.prefix_hash())
            } else {
                owned_section_prefix(self.owner.raw(), &self.name, self.prefix_hash())
            },
            section_hash: hash_tokens(&tokens),
        };
        let stream = section_stream_id(address);
        let persisted = self.substrate.section_stream_is_persisted(stream);
        let encode_ms = millis(encoding_at);

        if persisted {
            let (tx, rx) = flume::bounded(1);
            self.scheduler_tx
                .send(SchedulerRequest::RestoreSection {
                    conversation: self.substrate.clone(),
                    item: RestoreItem::read(&self.substrate, self.section, stream, tokens.clone()),
                    response_tx: tx,
                })
                .map_err(|_| ConversationError::SchedulerGone)?;
            match rx.recv().map_err(|_| ConversationError::SchedulerGone)? {
                Ok(chunks) => {
                    self.substrate.record_section_loads(1, 0);
                    return Ok(Sealed {
                        blocks: chunks,
                        stream,
                        how: "restored",
                        waited_ms,
                        start_ms: 0,
                        encode_ms,
                        slot_ms: 0,
                        ingest_ms: 0,
                    });
                }
                Err(e) => tracing::warn!(
                    section = %self.name,
                    "section restore failed ({e}) — sealing it afresh"
                ),
            }
        }

        self.substrate.record_section_loads(0, 1);
        let starting = Instant::now();
        let start = self.start_state()?;
        let start_ms = millis(starting);
        self.still_wanted()?;
        let slotting = Instant::now();
        let slot = alloc_scratch_slot_on(&self.scheduler_tx, &self.substrate)?;
        let slot_ms = millis(slotting);
        if let Err(removed) = self.still_wanted() {
            let _ = self
                .scheduler_tx
                .send(SchedulerRequest::FreeSequence { sequence_id: slot });
            return Err(removed);
        }
        let ingesting = Instant::now();
        let (tx, rx) = flume::bounded(1);
        // Removed from here on, the section's retire withdraws this request
        // from the scheduler's queue (`Scheduler::withdraw_queued_section`).
        let sent = self
            .scheduler_tx
            .send(SchedulerRequest::IngestSection {
                sequence_id: slot,
                section_id: self.section,
                prefix: sealed_prefix,
                tokens,
                address,
                debug_name: if self.sharing.is_shared() {
                    shared_stream_name(&self.name)
                } else {
                    Substrate::owned_stream_name(self.owner, &self.name)
                },
                seal: SectionSeal::Member { level: self.level },
                start,
                continued: true,
                band: self.band,
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone);
        let sealed = sent.and_then(|()| rx.recv().map_err(|_| ConversationError::SchedulerGone)?);
        let ingest_ms = millis(ingesting);
        let _ = self
            .scheduler_tx
            .send(SchedulerRequest::FreeSequence { sequence_id: slot });
        let seal = sealed?;
        *self.settled.end.lock().unwrap() = seal.end_state.map(SharedState::from);
        Ok(Sealed {
            blocks: seal.block_to.saturating_sub(seal.block_from),
            stream,
            how: "prefilled",
            waited_ms,
            start_ms,
            encode_ms,
            slot_ms,
            ingest_ms,
        })
    }

    /// `Ok` while the section has not been removed. A removed section's prefill
    /// would seal what nobody holds, so it is not asked for: a caller that gives
    /// a seal up and submits it again would otherwise queue a prefill each time
    /// for the scheduler to run long after the section had gone.
    fn still_wanted(&self) -> crate::Result<()> {
        if self.settled.get() == SectionState::Removed {
            return Err(ConversationError::Other(format!(
                "section {:?} was removed before its prefill was asked for",
                self.name
            )));
        }
        Ok(())
    }

    /// The content hash of the sections this one seals against — the chain a
    /// section of the schema's collection is addressed under, the members that
    /// stand before it, then the sections it continues, so a section sealed
    /// after other sections is a different section from the same text sealed
    /// after none, or after others.
    fn prefix_hash(&self) -> ContentHash {
        let mut ids = self.prompt_prefix();
        ids.extend(self.standing.iter().copied().map(PrefixItem::Section));
        ids.extend(
            self.after
                .iter()
                .map(|s| PrefixItem::Section(s.section_id())),
        );
        chain_of(&self.substrate, &ids).0
    }

    /// Release a section that was removed or tombstoned while it was sealing.
    /// The claim was already dropped, so it is retaken under a key of its own —
    /// the owner may have submitted a new section under the same name since.
    fn discard(&self) {
        let key = format!("{}#discarded-{}", self.name, self.section.raw());
        self.substrate
            .register_owned_section(self.owner, &key, self.section);
        if let Err(e) = self
            .substrate
            .release_owned_section(self.owner, self.section)
        {
            tracing::warn!(section = %self.name, "release of a discarded section failed: {e}");
        }
        let _ = self.scheduler_tx.send(SchedulerRequest::RetireSections {
            conversation: self.substrate.clone(),
            sections: vec![self.section],
        });
    }
}

impl Sequence {
    /// Submit a section to a collection of this conversation's schema and return
    /// at once.
    ///
    /// The section is sealed in the background — [`SectionRef::wait`] blocks
    /// until it is — and joins `collection`'s projection candidates from the
    /// next turn after it is sealed. Other conversations never see it. It is
    /// addressed in the substrate by this conversation's timeline, its `name`
    /// and the section's position in the prompt, so it is persisted like any
    /// sealed section: submitting the same `content` under the same `name` after
    /// a restart restores it from disk instead of prefilling it again.
    ///
    /// A collection selects its members by name, so the section can be pinned
    /// with a named selection. `name` is unique among this conversation's
    /// submitted sections and must not collide with a section of the schema;
    /// submitting a name again replaces the earlier section. The collection must
    /// be a top-level collection of the system prompt, not one inside a section
    /// tree.
    ///
    /// `after` names the sections of this conversation the new one continues,
    /// in order — the entries of a journal before this one. It is sealed once
    /// they have sealed, against them as well as the prompt before the
    /// collection: it attends to them, and its recurrence runs on from the
    /// state they leave, so read straight after them it is computed as it is
    /// read. Empty for a section that stands alone; it still starts from the
    /// state the prompt before the collection leaves. A section's address
    /// includes what it continues, so the same text after other sections is
    /// sealed afresh.
    ///
    /// `standing` names members of earlier collections the section is sealed
    /// behind: the stand-ins for what those collections hold when it is read
    /// (`docs/placed_section_layout.md` §3.5j). The section attends them in
    /// their ranges as it is sealed, where the prompt alone leaves the ranges
    /// empty, and its address names them, so a shared section sealed behind the
    /// same stand-ins is one section whoever reads it. The recurrence leaves
    /// them out, as a turn's does. A name the schema has no member by is left
    /// out and warned of.
    ///
    /// `sharing` says whose the text is. A [`Sharing::Shared`] section is
    /// addressed by content alone — the same text after the same sections
    /// restores whatever conversation sealed it first — and a
    /// [`Sharing::SharedEnd`] one also keeps the state its seal ends on, for
    /// the owned section that continues it (`docs/shared_journal_sections.md`).
    #[allow(clippy::too_many_arguments)]
    pub fn submit_section(
        &mut self,
        collection: &str,
        name: &str,
        content: &str,
        priority: f32,
        standing: &[String],
        after: &[SectionRef],
        sharing: Sharing,
    ) -> crate::Result<SectionRef> {
        if content.is_empty() {
            return Err(ConversationError::Other(format!(
                "section {name:?} has no content"
            )));
        }
        if priority <= 0.0 {
            return Err(ConversationError::Other(format!(
                "section {name:?} needs a priority above zero, got {priority}"
            )));
        }
        let base = Arc::clone(&self.base_projection);
        if base.id_for_system_section(name).is_some()
            && self.submitted.position_of_name(name).is_none()
        {
            return Err(ConversationError::Other(format!(
                "{name:?} is already a section of the schema"
            )));
        }
        let collection_id = base.id_for_system_collection(collection).ok_or_else(|| {
            ConversationError::Other(format!("the schema has no collection {collection:?}"))
        })?;
        let native = self.substrate.read().trained_window();
        let prefix = prefix_before_collection(
            &base.schema().system_prompt.items,
            collection_id,
            native,
            |s| self.section_tokens(s),
        )
        .ok_or_else(|| {
            ConversationError::Other(format!(
                "collection {collection:?} is inside a section tree, which seals each \
                     member once per branch; submit to a top-level collection"
            ))
        })?;
        let standing: Vec<SectionId> = standing
            .iter()
            .filter_map(|member| {
                let id = base.id_for_system_section(member);
                if id.is_none() {
                    tracing::warn!(section = %name, member, "no such member to seal it behind");
                }
                id
            })
            .collect();
        let peopled = prefix_with_standing(
            &base.schema().system_prompt.items,
            collection_id,
            native,
            &standing,
            |s| self.section_tokens(s),
        )
        .unwrap_or_else(|| prefix.clone());
        // Read straight behind the collection's lead, as every member of it is
        // (`docs/placed_section_layout.md` §3.5f); addressed without it.
        let lead = base
            .schema()
            .system_prompt
            .collection_named(collection)
            .map(|c| c.lead_ids())
            .unwrap_or_default();

        if let Some(at) = self.submitted.position_of_name(name) {
            let earlier = self.submitted.entries.remove(at);
            self.release_submitted(&earlier);
        }
        self.flush_deferred_releases();

        let owner = self.timeline_id();
        let section = self
            .substrate
            .allocate_owned_section()
            .ok_or_else(|| ConversationError::Other("owned section ids are exhausted".into()))?;
        self.substrate.register_owned_section(owner, name, section);

        // At the conversation's own band, as its frame is: a person's
        // conversation records `Urgent`, and its mission, journal and catch-up
        // sealed at its layer's `High` stood behind every character's turn
        // before the turn a person waits on could start.
        let band = self.band();
        let level = self.collection_kv_level(collection);
        let settled = Settled::new();
        let job = SealJob {
            scheduler_tx: self.scheduler_tx.clone(),
            substrate: self.substrate.clone(),
            tokenizer: Arc::clone(&self.tokenizer),
            schema: base,
            owner,
            section,
            name: name.to_string(),
            content: content.to_string(),
            prefix,
            peopled,
            standing,
            lead,
            after: after.to_vec(),
            band,
            sharing,
            level,
            settled: Arc::clone(&settled),
        };
        if let Err(e) = std::thread::Builder::new()
            .name("submitted-section-seal".into())
            .spawn(move || {
                #[cfg(feature = "memory-census")]
                set_thread(Scope::SectionSeal);
                job.run()
            })
        {
            let _ = self.substrate.release_owned_section(owner, section);
            return Err(ConversationError::Other(format!(
                "could not start the seal of section {name:?}: {e}"
            )));
        }

        let entry = Submitted {
            collection: collection_id,
            name: name.to_string(),
            content: content.to_string(),
            priority,
            section,
            settled,
        };
        let handle = entry.handle();
        self.submitted.entries.push(entry);
        Ok(handle)
    }

    /// Remove a submitted section from this conversation: it leaves the
    /// collection, its K/V is dropped from the substrate, and its stream is
    /// tombstoned so a restart does not restore it. Returns whether the
    /// conversation held it.
    ///
    /// While a turn is in flight the substrate keeps the K/V — the turn may be
    /// attending it — and drops it when the next turn is submitted.
    pub fn remove_section(&mut self, section: &SectionRef) -> bool {
        match self.submitted.position_of_section(section.section) {
            Some(at) => self.remove_at(at),
            None => false,
        }
    }

    /// [`Self::remove_section`] by the name the section was submitted under.
    ///
    /// A name this conversation has not submitted since it was opened may still
    /// have been sealed by an earlier run of the process; those streams are
    /// tombstoned too, and the call reports whether it found any.
    pub fn remove_section_named(&mut self, name: &str) -> bool {
        match self.submitted.position_of_name(name) {
            Some(at) => self.remove_at(at),
            None => {
                match self.substrate.release_persisted_owned_sections(
                    self.timeline_id(),
                    Some(name),
                    None,
                ) {
                    Ok(released) => released > 0,
                    Err(e) => {
                        tracing::warn!(section = %name, "release of a persisted section failed: {e}");
                        false
                    }
                }
            }
        }
    }

    /// The sections submitted to this conversation, in submission order.
    pub fn submitted_sections(&self) -> Vec<SectionRef> {
        self.submitted
            .entries
            .iter()
            .map(Submitted::handle)
            .collect()
    }

    fn remove_at(&mut self, at: usize) -> bool {
        let entry = self.submitted.entries.remove(at);
        self.release_submitted(&entry);
        self.rebuild_projection();
        true
    }

    /// Release `entry`'s claim and substrate residence, or hold the release back
    /// until the in-flight turn is over.
    fn release_submitted(&mut self, entry: &Submitted) {
        entry.settled.remove();
        if self.turn_in_flight {
            self.submitted.deferred.push(entry.section);
        } else {
            self.release_now(entry.section);
        }
    }

    fn release_now(&self, section: SectionId) {
        if let Err(e) = self
            .substrate
            .release_owned_section(self.timeline_id(), section)
        {
            tracing::warn!(?section, "release of a submitted section failed: {e}");
        }
        let _ = self.scheduler_tx.send(SchedulerRequest::RetireSections {
            conversation: self.substrate.clone(),
            sections: vec![section],
        });
    }

    fn flush_deferred_releases(&mut self) {
        if self.turn_in_flight {
            return;
        }
        for section in std::mem::take(&mut self.submitted.deferred) {
            self.release_now(section);
        }
    }

    /// Bring the projection up to date with the submitted sections: drop the
    /// failed ones, release anything held back for a turn that has ended, and
    /// merge in the ones that have sealed. Called when a turn is submitted.
    pub(super) fn sync_submitted_sections(&mut self) {
        for section in self.submitted.prune() {
            self.release_now(section);
        }
        self.flush_deferred_releases();
        self.rebuild_projection();
    }

    /// Bring the projection an ask reads up to date with the sections sealed
    /// since the last submit, without submitting a turn.
    ///
    /// A section [`Carried::reconcile`](super::carried::Carried::reconcile)
    /// waited on is sealed but not yet in the projection an
    /// [`UnsealedAsker`](super::ephemeral_turn::UnsealedAsker) asks over: that
    /// projection is republished at a submit or a removal. A caller that
    /// carries a section and then asks before its next turn calls this between
    /// the two, or the ask is made without the section it just carried.
    pub fn publish_sections(&mut self) {
        self.sync_submitted_sections();
    }

    /// Recompute the projection as the base schema plus the sealed submitted
    /// sections, what fills its view in the blanks' places.
    pub(super) fn rebuild_projection(&mut self) {
        self.projection = self
            .view
            .over(self.submitted.merged_into(&self.base_projection));
        self.publish_ask_state();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::{SelectionRule, MEMBER_KV_LEVEL};
    use tokenizers::models::wordlevel::WordLevel;
    use tokenizers::Tokenizer;

    const YAML: &str = r#"
system_prompt:
  sections:
    - id: alpha
      content: "alpha"
layers:
  - name: dialogue
    window: 4000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 100
    groups:
      - id: convo
        selection:
          kind: conversation
          recent: 4
          historical_top_k: 4
"#;

    fn entry(collection: CollectionId, name: &str, raw: u32) -> Submitted {
        Submitted {
            collection,
            name: name.into(),
            content: format!("content of {name}"),
            priority: 50.0,
            section: SectionId::new(raw),
            settled: Settled::new(),
        }
    }

    fn base_with_collection() -> (Arc<Builder>, CollectionId) {
        let mut b = Builder::from_yaml(YAML).unwrap();
        let c = b
            .add_collection("mail", SelectionRule::AlwaysVisible, 0.0)
            .unwrap();
        (Arc::new(b), c)
    }

    #[test]
    fn a_section_settles_once_and_wait_reports_it() {
        let settled = Settled::new();
        let handle = SectionRef {
            section: SectionId::new(7),
            name: "inbox".into(),
            settled: Arc::clone(&settled),
        };
        assert_eq!(handle.state(), SectionState::Pending);
        assert!(settled.settle(SectionState::Ready { blocks: 3 }));
        assert!(!settled.settle(SectionState::Failed("late".into())));
        assert_eq!(handle.wait().unwrap(), 3);
        assert_eq!(handle.state(), SectionState::Ready { blocks: 3 });
    }

    #[test]
    fn wait_blocks_until_another_thread_settles() {
        let settled = Settled::new();
        let handle = SectionRef {
            section: SectionId::new(7),
            name: "inbox".into(),
            settled: Arc::clone(&settled),
        };
        let sealer = std::thread::spawn(move || {
            std::thread::sleep(std::time::Duration::from_millis(20));
            settled.settle(SectionState::Ready { blocks: 2 });
        });
        assert_eq!(handle.wait().unwrap(), 2);
        sealer.join().unwrap();
    }

    #[test]
    fn wait_reports_a_failed_or_removed_section() {
        let failed = Settled::new();
        failed.settle(SectionState::Failed("no tokens".into()));
        let handle = SectionRef {
            section: SectionId::new(7),
            name: "inbox".into(),
            settled: failed,
        };
        assert!(handle.wait().unwrap_err().to_string().contains("no tokens"));

        let removed = Settled::new();
        removed.remove();
        let handle = SectionRef {
            section: SectionId::new(8),
            name: "gone".into(),
            settled: removed,
        };
        assert!(handle.wait().unwrap_err().to_string().contains("removed"));
    }

    fn sealed_with_end(name: &str, raw: u32) -> SectionRef {
        let settled = Settled::new();
        *settled.end.lock().unwrap() = Some(SharedState {
            schedule_hash: u64::from(raw),
            layers: Arc::from(Vec::new()),
            aux: Arc::from(vec![0xA5u8; 4]),
        });
        settled.settle(SectionState::Ready { blocks: 1 });
        SectionRef {
            section: SectionId::new(raw),
            name: name.into(),
            settled,
        }
    }

    /// **A seal lets go of every end state it passed but the last**: a chain
    /// of three keeps only the end of the link a new entry would continue.
    #[test]
    fn a_seal_keeps_only_the_end_state_it_may_be_asked_for_again() {
        let chain = [
            sealed_with_end("journal/1", 1),
            sealed_with_end("journal/2", 2),
            sealed_with_end("journal/3", 3),
        ];
        forget_passed_end_states(&chain);
        assert!(chain[0].end_state().is_none());
        assert!(chain[1].end_state().is_none());
        assert_eq!(
            chain[2]
                .end_state()
                .map(|s| (s.schedule_hash, s.aux.to_vec())),
            Some((3, vec![0xA5; 4]))
        );
    }

    /// **A section sealed after nothing, or after one, lets go of nothing.**
    #[test]
    fn a_seal_after_one_section_or_none_keeps_its_end_state() {
        forget_passed_end_states(&[]);
        let one = [sealed_with_end("journal/1", 1)];
        forget_passed_end_states(&one);
        assert!(one[0].end_state().is_some());
    }

    /// The seal of one section that is settled through `settled`.
    fn job(settled: &Arc<Settled>) -> SealJob {
        let (base, _) = base_with_collection();
        SealJob {
            scheduler_tx: flume::unbounded().0,
            substrate: Conversation::new(),
            tokenizer: Arc::new(Tokenizer::new(WordLevel::default())),
            schema: base,
            owner: TimelineId::for_test(1),
            section: SectionId::new(0x8000_0001),
            name: "journal/history".into(),
            content: "x".into(),
            prefix: Vec::new(),
            peopled: Vec::new(),
            standing: Vec::new(),
            lead: Vec::new(),
            after: Vec::new(),
            band: DecodePriority::Low,
            sharing: Sharing::Shared,
            level: MEMBER_KV_LEVEL,
            settled: Arc::clone(settled),
        }
    }

    /// **A seal whose thread panics is told as a failed one**, and one that
    /// settled its section first leaves it as it settled it.
    #[test]
    fn a_seal_that_stops_half_way_fails_its_section() {
        let settled = Settled::new();
        let stopped = job(&settled);
        let sealer = std::thread::spawn(move || {
            let _job = stopped;
            panic!("a seal that stops half way");
        });
        assert!(sealer.join().is_err());
        assert!(matches!(settled.wait_settled(), SectionState::Failed(_)));

        let ready = Settled::new();
        let done = job(&ready);
        ready.settle(SectionState::Ready { blocks: 3 });
        drop(done);
        assert_eq!(ready.get(), SectionState::Ready { blocks: 3 });
    }

    /// **A removed section asks for no prefill**; a pending one may.
    #[test]
    fn a_removed_section_is_no_longer_wanted() {
        let settled = Settled::new();
        let job = job(&settled);
        assert!(job.still_wanted().is_ok());
        settled.remove();
        let refused = job.still_wanted().unwrap_err().to_string();
        assert!(refused.contains("removed before its prefill"), "{refused}");
    }

    #[test]
    fn a_removed_section_stays_removed() {
        let settled = Settled::new();
        settled.remove();
        assert!(!settled.settle(SectionState::Ready { blocks: 1 }));
        assert_eq!(settled.get(), SectionState::Removed);
    }

    #[test]
    fn only_sealed_sections_merge_into_the_projection() {
        let (base, mail) = base_with_collection();
        let mut submitted = SubmittedSections::default();
        let sealed = entry(mail, "sealed", 0x8000_0001);
        let pending = entry(mail, "pending", 0x8000_0002);
        sealed.settled.settle(SectionState::Ready { blocks: 1 });
        submitted.entries.push(sealed);
        submitted.entries.push(pending);

        let merged = submitted.merged_into(&base);
        assert_eq!(
            merged.id_for_system_section("sealed"),
            Some(SectionId::new(0x8000_0001))
        );
        assert_eq!(merged.id_for_system_section("pending"), None);
        assert_eq!(base.id_for_system_section("sealed"), None);
    }

    #[test]
    fn nothing_sealed_leaves_the_base_schema_untouched() {
        let (base, mail) = base_with_collection();
        let mut submitted = SubmittedSections::default();
        submitted.entries.push(entry(mail, "pending", 0x8000_0001));
        assert!(Arc::ptr_eq(&submitted.merged_into(&base), &base));
    }

    #[test]
    fn merging_twice_gives_the_same_schema() {
        let (base, mail) = base_with_collection();
        let mut submitted = SubmittedSections::default();
        let e = entry(mail, "sealed", 0x8000_0001);
        e.settled.settle(SectionState::Ready { blocks: 1 });
        submitted.entries.push(e);
        let first = submitted.merged_into(&base);
        let second = submitted.merged_into(&base);
        assert_eq!(
            first.id_for_system_section("sealed"),
            second.id_for_system_section("sealed")
        );
    }

    #[test]
    fn pruning_drops_failed_and_removed_entries_and_reports_them() {
        let (_, mail) = base_with_collection();
        let mut submitted = SubmittedSections::default();
        let failed = entry(mail, "failed", 0x8000_0001);
        failed.settled.settle(SectionState::Failed("x".into()));
        let removed = entry(mail, "removed", 0x8000_0002);
        removed.settled.remove();
        let ready = entry(mail, "ready", 0x8000_0003);
        ready.settled.settle(SectionState::Ready { blocks: 1 });
        submitted
            .entries
            .extend([failed, removed, ready, entry(mail, "pending", 0x8000_0004)]);

        let gone = submitted.prune();
        assert_eq!(
            gone,
            vec![SectionId::new(0x8000_0001), SectionId::new(0x8000_0002)]
        );
        let kept: Vec<&str> = submitted.entries.iter().map(|e| e.name.as_str()).collect();
        assert_eq!(kept, ["ready", "pending"]);
    }

    #[test]
    fn entries_are_found_by_name_and_by_section() {
        let (_, mail) = base_with_collection();
        let mut submitted = SubmittedSections::default();
        submitted.entries.push(entry(mail, "a", 0x8000_0001));
        submitted.entries.push(entry(mail, "b", 0x8000_0002));
        assert_eq!(submitted.position_of_name("b"), Some(1));
        assert_eq!(
            submitted.position_of_section(SectionId::new(0x8000_0001)),
            Some(0)
        );
        assert_eq!(submitted.position_of_name("c"), None);
    }
}
