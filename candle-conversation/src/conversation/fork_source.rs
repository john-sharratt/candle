//! What a conversation is forked from, held apart from the conversation so a
//! fork never waits on its turn (`docs/fork_and_merge.md` §3, §4).
//!
//! A [`Sequence`] is borrowed mutably for the whole of a turn, and a turn may
//! take minutes; a request forked from a character's trunk is meant to start in
//! seconds whatever the trunk is doing. A fork onto a fresh timeline takes
//! nothing live from its parent — its history is what the substrate has sealed
//! and its memory a sealed snapshot — so what it needs of the parent is the
//! parent's shape: its schema, its tree, its frame, its slot's channel. A
//! [`ForkSource`] is that shape, taken with [`Sequence::fork_source`]. Taken at a
//! boundary, it describes the parent as of its last sealed turn, which is the
//! fork point.
//!
//! Every fork is made through here, [`Sequence::fork_onto`]'s included, so there
//! is one way a child sequence is built.

use std::collections::BTreeMap;
use std::thread;
use std::time::{Duration, Instant};

use super::sequence_fork::{fork_wants_branch_checkpoint, InheritsHistory};
use super::sequence_merge::last_sealed;
use super::*;
use crate::projection::{GroupId, LayerId};
use crate::substrate::Substrate;

/// How long a fork waits for its base turn's snapshot to be durable.
const SNAPSHOT_WAIT: Duration = Duration::from_secs(5);

/// How often the wait looks.
const SNAPSHOT_POLL: Duration = Duration::from_millis(2);

/// A conversation's shape, as a fork of it is built from.
#[derive(Clone)]
pub struct ForkSource {
    submitter: TurnSubmitter,
    tree: ConversationTree,
    selection: SelectionState,
    turn_counter: u64,
    current_blocks: BlockCount,
    chunk_size: usize,
    model_core: ModelCoreProperties,
    vision: Option<&'static PinnedPack>,
    base_projection: Arc<Builder>,
    substrate: Conversation,
    target: ProjectionTarget,
    birth_prefix: Arc<Vec<PrefixItem>>,
    birth_ranges: Vec<BirthRange>,
    frame: Option<Arc<Vec<PrefixItem>>>,
    branch_spans: Vec<(usize, usize)>,
}

impl Sequence {
    /// This conversation's shape as a fork of it is built from, as it stands
    /// now. Taken between turns, it is the shape as of the last sealed turn.
    pub fn fork_source(&self) -> ForkSource {
        ForkSource {
            submitter: self.submitter.clone(),
            tree: self.tree.clone(),
            selection: self.selection.clone(),
            turn_counter: self.turn_counter,
            current_blocks: self.current_blocks,
            chunk_size: self.chunk_size,
            model_core: self.model_core,
            vision: self.vision,
            base_projection: Arc::clone(&self.base_projection),
            substrate: self.substrate.clone(),
            target: self.target,
            birth_prefix: Arc::clone(&self.birth_prefix),
            birth_ranges: self.birth_ranges.clone(),
            frame: self.frame.clone(),
            branch_spans: self.branch_spans.clone(),
        }
    }
}

impl ForkSource {
    /// The timeline this is the shape of.
    pub fn timeline(&self) -> TimelineId {
        self.target.timeline
    }

    /// Fork the conversation at its last sealed turn onto a fresh timeline that
    /// continues it (`docs/fork_and_merge.md` §4, §11.1).
    ///
    /// The fork's history is the conversation's turns up to that turn, and its
    /// memory the snapshot the conversation sealed with it. A turn in flight on
    /// the conversation is no obstacle: nothing of it is sealed, so nothing of
    /// it is the fork's. The fork is durable — it seals, persists and resumes
    /// like any conversation — and keeps its turns' hot copies until it is
    /// merged ([`Sequence::merge_fork`]) or tombstoned, so the merge finds them
    /// resident.
    ///
    /// A conversation that has sealed nothing has nothing to continue: its fork
    /// starts from the system prompt, as [`Sequence::fork`]'s does, and merges
    /// onto it the same way.
    pub fn fork_continuing(&self) -> crate::Result<Sequence> {
        let fork_timeline = self
            .substrate
            .mint_timeline(self.target.layer, self.target.group);
        self.substrate.mark_timeline_splice_source(fork_timeline);
        self.continuing_onto(fork_timeline)
    }

    /// A new conversation that continues this one from its last sealed turn as
    /// [`Self::fork_continuing`]'s does, and is kept as an ordinary
    /// conversation: never merged, its turns tiered like any other's — the
    /// next generation of a conversation whose frame changed.
    pub fn continuation(&self) -> crate::Result<Sequence> {
        let timeline = self
            .substrate
            .mint_timeline(self.target.layer, self.target.group);
        self.continuing_onto(timeline)
    }

    /// [`Self::continuation`] projected at another layer's group: the next
    /// generation of a conversation whose history is now selected, and its
    /// thinking kept, by that layer's rules. Its past turns stay where they
    /// were sealed and are its own history as any continuation's are.
    pub fn continuation_on(&self, layer: LayerId, group: GroupId) -> crate::Result<Sequence> {
        ForkSource {
            target: ProjectionTarget {
                layer,
                group,
                timeline: self.target.timeline,
            },
            ..self.clone()
        }
        .continuation()
    }

    /// Record `fork_timeline`'s lineage from this conversation's last sealed
    /// turn, and make its slot.
    fn continuing_onto(&self, fork_timeline: TimelineId) -> crate::Result<Sequence> {
        let trunk = self.target.timeline;
        let base = last_sealed(&self.substrate.read(), trunk);
        if let Some(base) = base {
            self.await_snapshot_of(base);
            // Both halves of the lineage in one record: a fork whose parent is
            // known and whose fork point is not would inherit the whole trunk,
            // later turns included.
            let lineage = BTreeMap::from([
                (
                    Substrate::FORKED_FROM_KEY.to_string(),
                    trunk.raw().to_string(),
                ),
                (Substrate::FORKED_AT_KEY.to_string(), base.0.to_string()),
            ]);
            self.substrate
                .set_conversation_metadata_many(fork_timeline, &lineage)
                .map_err(ConversationError::Model)?;
        }
        // The lineage is recorded before the slot is made, so the slot's own
        // creation seeds its memory from the trunk's snapshot through it; only
        // a fork of a trunk with nothing sealed takes the prompt branch.
        self.onto(fork_timeline, None, InheritsHistory::No, base.is_none())
    }

    /// Wait, at most [`SNAPSHOT_WAIT`], for the snapshot the conversation's
    /// turn `base` sealed to be durable — the record a fork's memory is seeded
    /// from.
    ///
    /// A seal enqueues its snapshot and returns, so a fork made right after a
    /// turn seals would read the turn before's and continue from that turn,
    /// one turn short (`fork_point_matches`). The record lands within a group
    /// commit; past the wait the fork goes ahead and continues from whichever
    /// turn's snapshot it finds, its K/V and memory still agreeing.
    fn await_snapshot_of(&self, base: TurnIndex) {
        if !self.model_core.carries_recurrent_state {
            return;
        }
        let trunk = self.target.timeline;
        let until = Instant::now() + SNAPSHOT_WAIT;
        while !self.substrate.snapshot_durable(trunk, base.0) {
            if Instant::now() >= until {
                tracing::warn!(
                    "fork of {trunk}: turn {}'s snapshot was not durable within \
                     {SNAPSHOT_WAIT:?} — the fork continues from the newest turn whose \
                     snapshot is",
                    base.0
                );
                return;
            }
            thread::sleep(SNAPSHOT_POLL);
        }
    }

    /// Allocate a fresh slot bound to the workspace substrate and
    /// `fork_timeline`, shaped as this conversation is.
    ///
    /// `parent` is the live sequence whose memory the slot takes
    /// device-to-device — only ever the conversation itself, forking onto its
    /// own timeline (`inherits` is `Yes`); every other fork's memory is the
    /// timeline's, or its lineage's, sealed snapshot.
    pub(super) fn onto(
        &self,
        fork_timeline: TimelineId,
        parent: Option<SequenceId>,
        inherits: InheritsHistory,
        seed_recurrent_from_branch: bool,
    ) -> crate::Result<Sequence> {
        let fork_target = ProjectionTarget {
            layer: self.target.layer,
            group: self.target.group,
            timeline: fork_timeline,
        };

        let (tx, rx) = flume::bounded(1);
        self.submitter
            .scheduler_tx
            .send(SchedulerRequest::NewSequence {
                conversation: self.substrate.clone(),
                target: Some(fork_target),
                parent,
                response_tx: tx,
            })
            .map_err(|_| ConversationError::SchedulerGone)?;

        let new_seq_id = replied(&rx).map_err(|_| ConversationError::SchedulerGone)??;

        let fork_conv = Sequence {
            submitter: self.submitter.clone(),
            ask_state: Arc::new(Mutex::new(AskState {
                projection: Arc::clone(&self.base_projection),
                selection: self.selection.clone(),
                view: ViewArea::default(),
            })),
            id: new_seq_id,
            tree: self.tree.clone(),
            selection: self.selection.clone(),
            pending_user: None,
            turn_counter: self.turn_counter,
            turn_in_flight: false,
            freed: false,
            current_blocks: self.current_blocks,
            chunk_size: self.chunk_size,
            model_core: self.model_core,
            vision: self.vision,
            // A fork starts from the schema its parent was given: the parent's
            // submitted sections belong to the parent and go when it does.
            base_projection: Arc::clone(&self.base_projection),
            projection: Arc::clone(&self.base_projection),
            submitted: SubmittedSections::default(),
            // It reads the blanks until it is given a view of its own.
            view: ViewArea::default(),
            // Forks share the same substrate (Arc clone) so cross-fork
            // history aggregation continues to work.
            substrate: self.substrate.clone(),
            target: fork_target,
            birth_prefix: Arc::clone(&self.birth_prefix),
            birth_ranges: self.birth_ranges.clone(),
            // A fork of a slot that holds K/V borrows it and never reads this;
            // one of an empty slot (an ingest base that never ran a turn) is
            // framed as its parent would have been.
            frame: self.frame.clone(),
            frame_window: None,
            branch_spans: self.branch_spans.clone(),
            // A fork's state is real — the parent's live state or the
            // timeline's snapshot, never exactly the prompt checkpoint — so
            // the branch-swap window is closed.
            state_is_prompt_only: false,
            installed_branch: None,
            // Forks start with a fresh scanner state — scoring will refresh
            // on the next provenance scan.  No need to clone the parent's scores.
        };

        // Give a fork onto a genuinely fresh timeline the same recurrent head
        // start a schema-built conversation gets: the branch checkpoint
        // computed once for this exact system-prompt content (§4.6), copied
        // device-to-device into the fork's own recurrent state. Never a share
        // of the parent's live memory — `state_is_prompt_only: false` above
        // already says this fork's state is real and starts diverging from
        // the first token it decodes. See [`fork_wants_branch_checkpoint`]
        // for why the timeline/recurrence conditions are required, and
        // `fork_scope`'s call site for why `seed_recurrent_from_branch` exists.
        //
        // The two cheap checks gate the substrate lock + timeline lookup
        // below, rather than the other way round: every fork of every plain
        // transformer, and every same-timeline fork, would otherwise pay that
        // read for a predicate that was always going to be `false` anyway.
        if seed_recurrent_from_branch
            && matches!(inherits, InheritsHistory::No)
            && fork_conv.model_core.carries_recurrent_state
        {
            let turn_count = fork_conv.substrate.read().turn_count(fork_timeline);
            if fork_wants_branch_checkpoint(
                inherits,
                fork_conv.model_core.carries_recurrent_state,
                turn_count,
            ) {
                // Read where it is stored, computed again where it is not:
                // maintenance keeps the newest checkpoints alone, so a prompt
                // in use for days may find its own gone.
                let installed = fork_conv
                    .build_branch_checkpoint(&fork_conv.birth_prefix, &fork_conv.branch_spans)
                    .and_then(|built| match built {
                        Some((prefix, payload)) => {
                            fork_conv.restore_branch_checkpoint(prefix, payload)
                        }
                        None => Ok(()),
                    });
                if let Err(e) = installed {
                    tracing::warn!(
                        "fork onto a fresh timeline: branch checkpoint install failed ({e}) — \
                         the fork starts with zero recurrent state, exactly as it did before \
                         this existed"
                    );
                }
            }
        }

        Ok(fork_conv)
    }
}
