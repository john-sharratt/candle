//! Opens and rejoins a character's trunk — the one conversation it lives in
//! (`docs/fork_and_merge.md` §11.3) — so a restart continues its life rather
//! than abandoning it.
//!
//! A trunk is named for the character and its generation, and tagged with a
//! fingerprint of the frame it was opened under. A restart rejoins the newest
//! generation when it was written under the frame the process now runs; under
//! another frame, the next generation is opened, continuing the last by lineage
//! from its last sealed turn ([`trunk`]). Every generation is kept, since each
//! carries the history the next continues; the conversations a character held
//! per day and chapter before it had a trunk are retired once one continues
//! them. Retirement tombstones a conversation rather than deleting it. Forks a
//! restart left unmerged (`docs/fork_and_merge.md` §3) are merged into the
//! trunk they continue before it takes another turn.

use super::trunk::{self, Held, HeldKind, Opening};
use super::*;
use crate::engine::mind::fork::META_REQUEST;
use candle_conversation::substrate::Substrate;
use candle_conversation::{ConversationError, ForkSource};

/// How many completed exchanges the GPU sequence carries per turn.
///
/// Matches [`crate::engine::window::DEFAULT_TURNS`] in intent — a bounded
/// verbatim tail, with continuity coming from the gather — but counts exchanges
/// rather than turns, so it is half the number.
pub const CONTEXT_WINDOW_TURNS: usize = 32;

/// The GPU tail and the perception window are two bounds with one intent,
/// counted in different units — exchanges here, turns there. Held at compile
/// time rather than by a test, so a change to either constant has to reckon with
/// the other even in a build nobody runs the tests for.
const _: () = assert!(CONTEXT_WINDOW_TURNS * 2 <= crate::engine::window::DEFAULT_TURNS);

/// The metadata key carrying a conversation's name.
///
/// The same string as its `conv_id`, deliberately duplicated into the free-form
/// bag: `conv_id` is a display name and answering "which timeline is this?" from
/// it means walking every conversation the workspace knows, where the metadata
/// side is an indexed lookup that already excludes tombstones.
pub(super) const META_CONVERSATION: &str = "npc_conversation";

/// The metadata key carrying the fingerprint of the frame a conversation was
/// opened under — see [`frame_fingerprint`].
pub(super) const META_FRAME: &str = "frame_sha256";

impl Minds {
    /// Retire every conversation this character has, so the next one it opens
    /// starts fresh instead of rejoining where it stopped.
    ///
    /// **Before the character has thought this process**, which is the only
    /// place it is called: the conversation it holds in memory is opened on its
    /// first turn, so at startup there is none to strand.
    ///
    /// Tombstoned, not deleted: the turns become reclaimable and compaction
    /// takes them. The character's memory, beliefs and relationships are
    /// untouched; only the conversation it was carrying on is gone.
    ///
    /// Returns how many conversations it retired.
    pub fn forget_conversations(&self, npc_id: u64) -> usize {
        let every: Vec<(TimelineId, String)> = [
            trunk::trunks_of(npc_id),
            trunk::days_of(npc_id),
            narrators_of(npc_id),
        ]
        .iter()
        .flat_map(|prefix| self.engine.conversations_with_conv_id_prefix(prefix))
        .collect();
        retire_all(&self.engine, &every)
    }

    /// Every conversation of this character's that the log holds live: its
    /// trunk's generations, and the day conversations it held before them.
    fn held(&self, npc_id: u64) -> Vec<Held> {
        let engine = &self.engine;
        let trunks = engine
            .conversations_with_conv_id_prefix(&trunk::trunks_of(npc_id))
            .into_iter()
            .filter_map(|(tl, id)| Some((tl, HeldKind::Trunk(trunk::generation_of(npc_id, &id)?))));
        let days = engine
            .conversations_with_conv_id_prefix(&trunk::days_of(npc_id))
            .into_iter()
            .filter_map(|(tl, id)| {
                let (day, chapter) = trunk::day_of(npc_id, &id)?;
                Some((tl, HeldKind::Day { day, chapter }))
            });
        trunks
            .chain(days)
            .map(|(timeline, kind)| Held {
                timeline,
                kind,
                frame: engine.conversation_metadata_value(timeline, META_FRAME),
            })
            .collect()
    }

    /// Rejoin this character's trunk, or open its next generation.
    ///
    /// # Why the frame is checked and not just the name
    ///
    /// A conversation is only worth continuing under the frame that wrote it.
    /// Change the prompt, the act catalog or the call syntax and the history on
    /// disk is a history *this* character would never have produced. So a
    /// generation written under another frame is not rejoined: the next one is
    /// opened, and continues it by lineage — its turns are the new
    /// generation's history, read as they were written, and every turn from
    /// here on is written under the frame the character now has.
    ///
    /// # Order
    ///
    /// The rejoin is attempted before anything is retired, so what gets
    /// retired is decided by the conversation actually held. A generation whose
    /// resume fails is tombstoned and the next is opened with nothing to
    /// continue, rather than failing again on every restart. **A stop is no
    /// such failure**: what fails because the engine is stopping
    /// ([`Self::is_stopped`]) fails the opening and changes nothing.
    pub(super) fn open_conversation(
        &self,
        npc_id: u64,
        persona: &Persona<'_>,
        mode: Mode,
    ) -> anyhow::Result<Live> {
        let mut cfg = self.base_config.clone();
        cfg.context_window_turns = CONTEXT_WINDOW_TURNS;
        // The mind's own schema when there is one; a daemon with no
        // `projection.yaml` has no schema to open against, and the rendered
        // copy is the only prompt there is. The same envelope
        // `compile_act_loop` compiles, so what the prompt shows a character is
        // what the grammar will hold it to.
        let under = self.projected();
        let (system, projected) = match under.as_ref() {
            Some(p) => (p.prompt.clone(), Some(p)),
            None => (
                prompt::build(
                    persona,
                    mode,
                    &for_mode(mode),
                    &ToolCallEnvelope::for_dialect(&self.base_config.dialect),
                ),
                None,
            ),
        };
        let frame = match projected {
            Some(p) => p.frame_of(persona),
            None => frame_fingerprint(&system),
        };
        // The layer it is kept on: a generation that continues one kept on
        // another layer is minted on its own, its history following by lineage.
        let home = projected.map(|p| p.home_of(persona));
        // Resumed against the same schema it is held under: a conversation
        // minted on the projection and rejoined on the synthetic one would
        // carry a different prompt under the same fingerprint.
        let resume = |timeline: TimelineId| match projected {
            Some(p) => self.engine.resume_conversation_with_projection(
                timeline,
                &system,
                self.scoped_for(&p.builder, npc_id),
                cfg.clone(),
            ),
            None => self
                .engine
                .resume_conversation(timeline, &system, cfg.clone()),
        };

        let held = self.held(npc_id);
        let plan = trunk::opening(&held, &frame);
        let left: Vec<(TimelineId, String)> = trunk::left_behind(&held, &plan)
            .into_iter()
            .map(|tl| (tl, format!("npc {npc_id}'s day conversation {tl}")))
            .chain(
                self.engine
                    .conversations_with_conv_id_prefix(&narrators_of(npc_id)),
            )
            .collect();

        // Whether the trunk is new: a rejoined one already holds the sections
        // its last turns carried, and reconciles against them.
        let (mut sequence, fresh) = match plan {
            Opening::Rejoin {
                timeline,
                generation,
            } => match resume(timeline) {
                Ok(sequence) => {
                    tracing::info!(
                        depth = self.engine.timeline_turn_count(timeline),
                        "npc {npc_id}: trunk generation {generation} rejoined — the character \
                         carries on from where it stopped"
                    );
                    (sequence, false)
                }
                Err(e) if self.is_stopped(&e) => return Err(e.into()),
                Err(e) => {
                    tracing::warn!(
                        "npc {npc_id}: trunk generation {generation} could not be rejoined: {e:?} \
                         — it is retired, and the next generation starts with nothing to continue"
                    );
                    retire_all(
                        &self.engine,
                        &[(timeline, trunk::trunk_id(npc_id, generation))],
                    );
                    let sequence = self.mint(&system, projected.zip(home), npc_id, cfg.clone())?;
                    self.tag(npc_id, &sequence, generation + 1, &frame);
                    (sequence, true)
                }
            },
            Opening::Mint {
                generation,
                continues,
            } => {
                let continued = continues.map(|parent| {
                    let sequence = resume(parent).and_then(|mut p| {
                        self.settle_forks(npc_id, &mut p);
                        let source = p.fork_source();
                        match home {
                            Some((layer, group)) => source.continuation_on(layer, group),
                            None => source.continuation(),
                        }
                    });
                    (parent, sequence)
                });
                let sequence = match continued {
                    Some((parent, Ok(sequence))) => {
                        tracing::info!(
                            "npc {npc_id}: trunk generation {generation} opened under a new \
                             frame, continuing {parent} from its last sealed turn"
                        );
                        sequence
                    }
                    Some((_, Err(e))) if self.is_stopped(&e) => return Err(e.into()),
                    Some((parent, Err(e))) => {
                        tracing::warn!(
                            "npc {npc_id}: {parent} could not be continued: {e:#} — trunk \
                             generation {generation} starts with nothing behind it"
                        );
                        self.mint(&system, projected.zip(home), npc_id, cfg.clone())?
                    }
                    None => self.mint(&system, projected.zip(home), npc_id, cfg.clone())?,
                };
                self.tag(npc_id, &sequence, generation, &frame);
                (sequence, true)
            }
        };
        retire_all(&self.engine, &left);
        self.settle_forks(npc_id, &mut sequence);
        let stand_ins = self.stand_ins();
        Ok(Live {
            sequence,
            mission: Carried::behind(fresh, stand_ins.clone()),
            journal: Carried::behind(fresh, stand_ins),
            channels: Carried::new(fresh),
            journal_record: String::new(),
            pending: Vec::new(),
        })
    }

    /// Whether `e` came of the engine stopping, and says nothing of the
    /// conversation: that one stays as it is, and the next start opens it.
    fn is_stopped(&self, e: &ConversationError) -> bool {
        self.engine.is_shut_down() || is_of_a_stop(e)
    }

    /// A conversation with nothing behind it, on the schema it is held under
    /// and the layer and group it is kept on.
    fn mint(
        &self,
        system: &str,
        projected: Option<(&Arc<Projected>, (LayerId, GroupId))>,
        npc_id: u64,
        cfg: SequenceConfig,
    ) -> anyhow::Result<Sequence> {
        Ok(match projected {
            // Its own dreams and nobody else's, a few lines deep — a turn in
            // the room is reminded of one when something resonates.
            Some((p, (layer, group))) => self.engine.new_conversation_with_projection(
                system,
                self.scoped_for(&p.builder, npc_id),
                layer,
                group,
                cfg,
            )?,
            None => self.engine.new_conversation(system, cfg)?,
        })
    }

    /// Name a new trunk generation in the log, and tag it so the next restart
    /// can find it.
    ///
    /// The fingerprint is the shape and the name is what is searched on, and
    /// they are written in that order deliberately: the name is the commit
    /// marker, so a generation [`Self::held`] finds is one whose fingerprint is
    /// already down. A failed tag costs continuity, not correctness — the
    /// generation is simply continued by the next rather than rejoined.
    fn tag(&self, npc_id: u64, sequence: &Sequence, generation: u32, frame: &str) {
        let timeline = sequence.timeline_id();
        let id = trunk::trunk_id(npc_id, generation);
        if let Err(e) = self.engine.set_conversation_conv_id(timeline, &id) {
            tracing::warn!("{id} could not be named in the log: {e:?}");
        }
        for (key, value) in [(META_FRAME, frame), (META_CONVERSATION, id.as_str())] {
            if let Err(e) = self.engine.set_conversation_metadata(timeline, key, value) {
                tracing::warn!(
                    "{id} could not be tagged {key}: {e:?} — a restart will continue it with the \
                     next generation rather than rejoining it"
                );
            }
        }
    }

    /// Merge into `trunk` what a restart left of its forks: the merge it had
    /// recorded and not finished, then every fork of it that a request was
    /// being worked on, with what it sealed. Their requests are not taken up on
    /// them again: a request still unanswered on its thread is a fresh fork's,
    /// which finds this one's work right behind the head
    /// (`docs/fork_and_merge.md` §3).
    pub(super) fn settle_forks(&self, npc_id: u64, trunk: &mut Sequence) {
        match trunk.finish_pending_merge() {
            Ok(Some(merged)) => tracing::info!(
                "npc {npc_id}: an unfinished merge of {} was finished",
                merged.fork
            ),
            Ok(None) => {}
            Err(e) => tracing::warn!(
                "npc {npc_id}: an unfinished merge could not be finished: {e:#} — the forks it \
                 would have placed wait for the next restart"
            ),
        }
        let forks: Vec<TimelineId> = self
            .engine
            .find_conversations_by_metadata(
                Substrate::FORKED_FROM_KEY,
                &trunk.timeline_id().raw().to_string(),
            )
            .into_iter()
            .filter(|tl| {
                self.engine
                    .conversation_metadata_value(*tl, META_REQUEST)
                    .is_some()
                    && !self.is_working(*tl)
            })
            .collect();
        for fork in forks {
            match trunk.merge_fork(fork) {
                Ok(merged) => tracing::info!(
                    "npc {npc_id}: request fork {fork} left by a restart was merged, turns {:?}",
                    merged.fork_turns
                ),
                Err(e) => tracing::warn!(
                    "npc {npc_id}: request fork {fork} left by a restart could not be merged: \
                     {e:#}"
                ),
            }
        }
    }

    /// This character's trunk, opened on its first turn here.
    ///
    /// **One opening a character at a time.** The character's own turn, a
    /// trial put to it and a request forked from it all open its trunk here,
    /// so two of them arriving together never adopt a second conversation over
    /// the first's slot. Only the opening is held; each character opens on its
    /// own.
    pub(super) async fn resident_for(
        &self,
        npc_id: u64,
        persona: &Persona<'_>,
        mode: Mode,
    ) -> anyhow::Result<Arc<Resident>> {
        let lock = Arc::clone(
            self.openings
                .pin()
                .get_or_insert_with(npc_id, || Arc::new(ConversationLock::new(()))),
        );
        let _opening = lock.lock().await;
        if let Some(current) = self.resident_of(npc_id) {
            return Ok(current);
        }
        let live = self.open_conversation(npc_id, persona, mode)?;
        Ok(self.adopt(npc_id, live))
    }

    /// Let a character's conversation go without retiring it, because the
    /// character now thinks on another member.
    ///
    /// Its slot and resident K/V are freed here; the conversation stays live in
    /// the log, and whichever member runs the character next rejoins it from
    /// there. Kept instead, the conversation stood on this member's slot as it
    /// was when the character left, while the member it went to wrote its next
    /// turns — and when the character came back, its first turn continued that
    /// stale slot against a record turns ahead of it, and failed every turn
    /// after (`slot 1 parked at turn 1025 but its record holds turn 1038`).
    ///
    /// A turn in flight keeps its own handle and finishes; only the next turn
    /// is affected, and it is the next holder's.
    pub fn let_go(&self, npc_id: u64) -> bool {
        self.release(npc_id).is_some()
    }

    /// Retire a character's conversations, because the character is gone.
    ///
    /// **On delete only, and deliberately not on shutdown.** A tombstone is the
    /// record that a conversation is finished, and a daemon stopping is not that
    /// — the cast is meant to still be there when it starts again. Retiring here
    /// would make [`Minds::open_conversation`]'s rejoin unreachable, since the
    /// lookup it runs on excludes tombstoned timelines by design.
    ///
    /// Returns how many conversations it retired.
    pub async fn retire_npc(&self, npc_id: u64) -> usize {
        // Taken out of the map first, then locked: a character mid-decode is
        // awaited rather than tombstoned underneath.
        if let Some(l) = self.release(npc_id) {
            drop(l.conversation.lock().await);
        }
        // What it was opened and tried under goes with it.
        self.openings.pin().remove(&npc_id);
        self.trial_selections.pin().remove(&npc_id);
        self.forget_conversations(npc_id) + self.retire_talks(npc_id)
    }

    /// What this character's trunk is forked from, as of its last sealed turn
    /// — without waiting on a turn in progress (`docs/fork_and_merge.md` §4).
    pub(super) fn fork_source_of(&self, resident: &Resident) -> Arc<ForkSource> {
        resident.forker.load_full()
    }
}

/// Whether `e` says by itself that the scheduler has stopped.
fn is_of_a_stop(e: &ConversationError) -> bool {
    matches!(
        e,
        ConversationError::SchedulerGone | ConversationError::IngestCancelled
    )
}

/// The prefix a character's narrator threads are named under. A narrator
/// thread is never rejoined — its prose is derived and cheaply rebuilt — so
/// every one a previous process left is retired when the trunk opens.
fn narrators_of(npc_id: u64) -> String {
    format!("narrator-{npc_id}-day-")
}

/// A fingerprint of the frame a character thinks under.
///
/// The fingerprint of a conversation's whole frame, which is everything that
/// decides what a turn in it looks like: who the character is, which acts
/// exist, what a call to one is spelled as. Change any of them and a history
/// written before the change is a history the character can no longer produce —
/// see [`Minds::open_conversation`] for what is done about that.
///
/// `frame` is the rendered prompt for a daemon with no mind, and
/// [`crate::engine::schema::frame`] under the projection.
///
/// Content-addressed rather than versioned, so nothing has to remember to bump a
/// number when it edits a prompt. That is the property zend's ingest cache
/// relies on for the same job.
pub fn frame_fingerprint(frame: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(frame.as_bytes());
    format!("{:x}", hasher.finalize())
}

/// Tombstone each of `timelines`, named for the log by the second of each pair.
///
/// Failure is logged, never propagated — a tombstone that did not land leaves
/// bulk on disk, and refusing to let a character think over its bookkeeping
/// would be far worse.
///
/// Returns how many it retired.
fn retire_all(engine: &Arc<ConversationEngine>, timelines: &[(TimelineId, String)]) -> usize {
    let mut retired = 0;
    for (tl, conv) in timelines {
        match engine.tombstone_timeline(*tl) {
            Ok(()) => retired += 1,
            Err(e) => tracing::warn!(
                "{conv} could not be retired: {e:?} — its turns stay live in the log and nothing \
                 will read them"
            ),
        }
    }
    if retired > 0 {
        tracing::info!(
            retired,
            "conversations retired; their turns are now reclaimable"
        );
    }
    retired
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A scheduler that stopped says nothing of the conversation**, so it is neither
    /// retired nor left behind for it. What a conversation itself fails with is.
    #[test]
    fn a_stop_is_no_fault_of_the_conversation() {
        assert!(is_of_a_stop(&ConversationError::SchedulerGone));
        let tombstoned = ConversationError::Channel("it is tombstoned".into());
        assert!(!is_of_a_stop(&tombstoned));
    }
}
