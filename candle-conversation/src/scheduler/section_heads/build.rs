//! Giving a range's sections their heads.
//!
//! A section that enters is read on by its slot's run (`runs`) from where the
//! last head ended. A slot with no run reads its whole range: from the trunk
//! that has read the range's mandatory sections, or from the prompt. A range
//! whose every head another conversation has made costs nothing.
//!
//! A pass the device has no room for ends the run: the heads made stand, the
//! sections left are placed as they were sealed, and the next layout asks
//! again.

use std::collections::HashSet;
use std::time::Instant;

use candle_nn::kv_cache::SealedSequence;

use super::super::own_layers::waits_for_ground;
use super::super::projection_assembler::kb_sections;
use super::super::*;
use super::chain::{Chain, HeadKey};
use super::overlay::aligned;
use super::runs::{Run, IDLE_RUNS, RUN_SECTIONS};
use super::store::{PlacedHeads, UNPLACED_BYTES};
use super::HEAD_KV_LAYERS;
use crate::persistence::streams::StreamId;
use crate::projection::SubstrateRef;

/// What the knowledge base's range is read behind on one substrate: the prompt
/// before it as its members are sealed behind it, the recurrent state that
/// prompt leaves, and the level a member is sealed at.
#[derive(Clone)]
pub(crate) struct HeadRoot {
    pub(crate) prefix: Vec<PrefixItem>,
    pub(crate) state: Option<SharedState>,
    pub(crate) level: u8,
    /// The prompt's content.
    pub(crate) key: u64,
}

/// One placed section as a run reads it.
#[derive(Clone, Copy)]
pub(super) struct Placed {
    pub(super) id: SectionId,
    pub(super) stream: StreamId,
    /// Never leaves the range: what a trunk reads.
    mandatory: bool,
    /// The head it was given when it entered, still held.
    pub(super) held: Option<HeadKey>,
}

/// Why a head was not made.
pub(super) enum Unmade {
    /// The device has no room now.
    NoRoom(String),
    /// Anything else.
    Fault(ConversationError),
}

impl From<candle::Error> for Unmade {
    fn from(e: candle::Error) -> Self {
        match waits_for_ground(&e) {
            true => Unmade::NoRoom(e.to_string()),
            false => Unmade::Fault(ConversationError::Model(e)),
        }
    }
}

impl From<ConversationError> for Unmade {
    fn from(e: ConversationError) -> Self {
        match e {
            ConversationError::Model(e) => e.into(),
            e => Unmade::Fault(e),
        }
    }
}

impl Scheduler {
    /// Read the knowledge base of `substrate` behind `root` from now on. The
    /// runs behind another prompt are let go of.
    pub(in super::super) fn set_head_root(&mut self, substrate: SubstrateRef, root: HeadRoot) {
        let same = self
            .head_roots
            .iter()
            .any(|(s, r)| s.same(&substrate) && r.key == root.key);
        if !same {
            let runs = self.head_runs.take_all();
            self.release_runs(runs);
        }
        self.head_roots
            .retain(|(s, _)| !s.same(&substrate) && !s.is_gone());
        self.head_roots.push((substrate, root));
    }

    /// The model layers `[0, end)` that write the head's KV layers, and how
    /// many KV layers it has: [`HEAD_KV_LAYERS`], or all of a smaller stack's.
    pub(super) fn head_layers(&self) -> (usize, usize) {
        let props = self.model.model_core_properties();
        let kv = HEAD_KV_LAYERS.min(self.session.num_layers());
        let end = props.capture_first + (kv - 1) * props.capture_step + 1;
        (kv, end.min(self.model.num_layers()))
    }

    /// Give every knowledge-base section `segments` places on `slot` its head,
    /// making those not held, and record them as the slot's: what the
    /// assembly lays over each section and what each one's identity names. A
    /// section whose head could not be made has none.
    pub(in super::super) fn place_heads(
        &mut self,
        slot: SequenceId,
        conversation: &Conversation,
        segments: &[ProjectionSegment],
    ) {
        let root = self
            .head_roots
            .iter()
            .find(|(s, _)| s.is(conversation))
            .map(|(_, r)| r.clone());
        let Some(root) = root else {
            return;
        };
        let was = self
            .slot_projection_state
            .get_mut(&slot)
            .map(|s| std::mem::take(&mut s.heads))
            .unwrap_or_default();
        let placed = self.placed_sections(slot, conversation, segments, &was);
        let mut heads: PlacedHeads = placed
            .iter()
            .filter_map(|p| p.held.map(|k| (p.id, k)))
            .collect();
        self.head_placed(slot, conversation, &root, &placed, &mut heads);
        self.section_heads.touch(heads.values().copied());
        self.slot_projection_state.entry(slot).or_default().heads = heads;
        let placed = self.placed_heads(Some(slot));
        self.section_heads.trim(&placed, UNPLACED_BYTES);
        let mut idle: HashSet<SequenceId> = self.head_runs.slots().collect();
        idle.retain(|&s| s != slot && self.slot_idle(s));
        let runs = self.head_runs.take_idle(|s| idle.contains(&s), IDLE_RUNS);
        self.release_runs(runs);
    }

    /// The knowledge-base sections `segments` places on `slot`, from the front
    /// of the range, each with the head `was` gave it if that is still held.
    fn placed_sections(
        &self,
        slot: SequenceId,
        conversation: &Conversation,
        segments: &[ProjectionSegment],
        was: &PlacedHeads,
    ) -> Vec<Placed> {
        let target = self.slot_targets.get(&slot).copied();
        let read = conversation.read();
        let keys = kb_sections(&read, target);
        let scope = target
            .and_then(|t| read.files_set_of(t.timeline))
            .and_then(|s| s.scope.as_ref());
        segments
            .iter()
            .filter_map(|s| match s {
                ProjectionSegment::Sealed(SealedKind::Section(rs)) => Some(rs.id),
                _ => None,
            })
            .filter_map(|id| {
                let key = keys.get(&id)?;
                // A section of one token would run on the decode path.
                if read.section_tokens_of(id).len() < 2 {
                    return None;
                }
                Some(Placed {
                    id,
                    stream: read.section_stream(id)?,
                    mandatory: scope
                        .and_then(|s| s.entry(*key))
                        .is_some_and(|e| e.mandatory),
                    held: was
                        .get(&id)
                        .copied()
                        .filter(|&k| self.section_heads.holds(k)),
                })
            })
            .collect()
    }

    /// Name in `heads` the head of each of `placed` that lacks one, reading on
    /// `slot`'s run, or a new one, for those not held.
    fn head_placed(
        &mut self,
        slot: SequenceId,
        conversation: &Conversation,
        root: &HeadRoot,
        placed: &[Placed],
        heads: &mut PlacedHeads,
    ) {
        if placed.iter().all(|p| p.held.is_some()) {
            return;
        }
        let began = Instant::now();
        let run = self.head_runs.take(slot);
        let outcome = match run {
            Some(run) if run.chain.streams().len() < RUN_SECTIONS => {
                let entered: Vec<Placed> = placed
                    .iter()
                    .filter(|p| p.held.is_none())
                    .copied()
                    .collect();
                self.read_on(run, conversation, root, &entered, heads)
            }
            run => {
                self.release_runs(run);
                let mut chain = Chain::new(root.key);
                let keys: Vec<HeadKey> = placed
                    .iter()
                    .map(|p| chain.read(p.stream, p.held))
                    .collect();
                if keys.iter().all(|&k| self.section_heads.holds(k)) {
                    heads.extend(placed.iter().map(|p| p.id).zip(keys));
                    return;
                }
                self.read_whole(conversation, root, placed, heads)
            }
        };
        let (held, bytes) = self.section_heads.census();
        match outcome {
            Ok((run, read)) => {
                tracing::info!(
                    target: "candle_conversation::scheduler::section_heads",
                    slot = slot.0,
                    sections = placed.len(),
                    entered = placed.iter().filter(|p| p.held.is_none()).count(),
                    read,
                    run = run.chain.streams().len(),
                    ms = began.elapsed().as_millis() as u64,
                    held,
                    held_mib = bytes >> 20,
                    "section heads read"
                );
                let old = self.head_runs.keep(slot, run);
                self.release_runs(old);
            }
            Err(e) => {
                let left = placed.iter().filter(|p| !heads.contains_key(&p.id)).count();
                match e {
                    Unmade::NoRoom(why) => tracing::warn!(
                        target: "candle_conversation::scheduler::section_heads",
                        slot = slot.0,
                        "no room for {left} section head(s) now, placed as sealed: {why}"
                    ),
                    Unmade::Fault(e) => tracing::error!(
                        target: "candle_conversation::scheduler::section_heads",
                        slot = slot.0,
                        "{left} section head(s) not made, placed as sealed: {e}"
                    ),
                }
            }
        }
    }

    /// Read a whole range, `placed`, on a run of its own: on from the trunk it
    /// begins with, or from the prompt, a trunk kept where its mandatory
    /// sections end. The run and how many sections it read.
    fn read_whole(
        &mut self,
        conversation: &Conversation,
        root: &HeadRoot,
        placed: &[Placed],
        heads: &mut PlacedHeads,
    ) -> Result<(Run, usize), Unmade> {
        let streams: Vec<StreamId> = placed.iter().map(|p| p.stream).collect();
        let trunk = self
            .head_runs
            .trunk_of(&streams)
            .map(|t| (t.seq, t.chain.clone()));
        let run = match trunk {
            Some((seq, chain)) => self.fork_run(seq, chain)?,
            None => self.new_run(conversation, root)?,
        };
        let start = run.chain.streams().len();
        // What the trunk read is named here; the rest as it is read.
        let mut chain = Chain::new(root.key);
        for p in &placed[..start] {
            let key = chain.read(p.stream, p.held);
            if self.section_heads.holds(key) {
                heads.insert(p.id, key);
            }
        }
        let common = placed.iter().take_while(|p| p.mandatory).count();
        if common <= start {
            return self.read_on(run, conversation, root, &placed[start..], heads);
        }
        let (run, first) = self.read_on(run, conversation, root, &placed[start..common], heads)?;
        match self.fork_run(run.seq, run.chain.clone()) {
            Ok(trunk) => {
                let old = self.head_runs.keep_trunk(trunk);
                self.release_runs(old);
            }
            Err(e) => {
                self.release_runs(Some(run));
                return Err(e);
            }
        }
        let (run, rest) = self.read_on(run, conversation, root, &placed[common..], heads)?;
        Ok((run, first + rest))
    }

    /// Read `sections` on `run`, naming each one's head in `heads`; the run and
    /// how many it read. A run that fails is let go of: what it holds is no
    /// longer what its chain says.
    fn read_on(
        &mut self,
        mut run: Run,
        conversation: &Conversation,
        root: &HeadRoot,
        sections: &[Placed],
        heads: &mut PlacedHeads,
    ) -> Result<(Run, usize), Unmade> {
        let ids: Vec<SectionId> = sections.iter().map(|p| p.id).collect();
        let outcome = self
            .bring_hot(conversation, &ids)
            .and_then(|()| self.read_heads(&mut run, conversation, root.level, sections, heads));
        match outcome {
            Ok(()) => Ok((run, sections.len())),
            Err(e) => {
                self.release_runs(Some(run));
                Err(e)
            }
        }
    }

    /// A run that has read `root`'s prompt and no section.
    fn new_run(&mut self, conversation: &Conversation, root: &HeadRoot) -> Result<Run, Unmade> {
        let run = Run {
            seq: SequenceId(self.session.create_sequence()?),
            chain: Chain::new(root.key),
        };
        match self.lay_prompt(run.seq, conversation, root) {
            Ok(()) => Ok(run),
            Err(e) => {
                self.release_runs(Some(run));
                Err(e)
            }
        }
    }

    /// Another run that has read what `seq` has, `chain`.
    fn fork_run(&mut self, seq: SequenceId, chain: Chain) -> Result<Run, Unmade> {
        let blocks = self.session.sequence_block_count(seq.0).unwrap_or(0);
        let view = self.session.create_view_sequence(seq.0, &[(0, blocks)])?;
        let run = Run {
            seq: SequenceId(view.view_idx),
            chain,
        };
        match self.model.fork_recurrent(seq.0, run.seq.0) {
            Ok(()) => {
                self.seal_section_natively(run.seq);
                Ok(run)
            }
            Err(e) => {
                self.release_runs(Some(run));
                Err(e.into())
            }
        }
    }

    /// Let go of `runs`.
    pub(in super::super) fn release_runs(&mut self, runs: impl IntoIterator<Item = Run>) {
        for run in runs {
            let _ = self.model.release_sequence(run.seq.0);
            let _ = self.session.free_sequence(run.seq.0);
        }
    }

    /// The heads `slot`'s placed sections are read under.
    pub(in super::super) fn heads_of(&self, slot: SequenceId) -> PlacedHeads {
        self.slot_projection_state
            .get(&slot)
            .map(|s| s.heads.clone())
            .unwrap_or_default()
    }

    /// The heads of every slot that is not idle, and of `slot`, whose turn may
    /// not have begun: those never let go of. An idle slot's are kept as any
    /// other is, by their use, as its working set is.
    fn placed_heads(&self, slot: Option<SequenceId>) -> HashSet<HeadKey> {
        self.slot_projection_state
            .iter()
            .filter(|&(&s, _)| Some(s) == slot || !self.slot_idle(s))
            .flat_map(|(_, state)| state.heads.values().copied())
            .collect()
    }

    /// Let go of every head and run no slot at work needs; the bytes let go of.
    pub(in super::super) fn shed_heads(&mut self) -> u64 {
        let mut idle: HashSet<SequenceId> = self.head_runs.slots().collect();
        idle.retain(|&s| self.slot_idle(s));
        let runs = self.head_runs.take_idle(|s| idle.contains(&s), 0);
        let stores = runs.len() as u64 * self.recurrent_cost();
        self.release_runs(runs);
        let placed = self.placed_heads(None);
        stores + self.section_heads.trim(&placed, 0)
    }

    /// Stage `seq` with the state `root`'s prompt leaves and lay that prompt
    /// on it.
    fn lay_prompt(
        &mut self,
        seq: SequenceId,
        conversation: &Conversation,
        root: &HeadRoot,
    ) -> Result<(), Unmade> {
        self.seal_section_natively(seq);
        if let Some(state) = &root.state {
            self.stage_state(seq.0, state)?;
        }
        self.model.claim_carried_state(seq.0)?;
        // The staged state brings the index rows of its own prompt's end; the
        // prompt's pages are laid below.
        self.model.reset_positional_state(seq.0)?;
        self.bring_hot(conversation, &prefix_sections(&root.prefix))?;
        for item in &root.prefix {
            match *item {
                PrefixItem::Section(id) => {
                    let stream = conversation.read().section_stream(id);
                    let sealed = sealed_of(conversation, id)?;
                    let tokens = sealed.first().map_or(0, |s| s.token_count);
                    self.session.inject_sealed_at_tail(seq.0, &sealed)?;
                    self.push_prefix_section_index(seq, id, stream, tokens, None);
                }
                PrefixItem::Hole(positions) => {
                    self.session.push_sequence_position_gap(seq.0, positions)?;
                    self.model.push_positional_gap(seq.0, positions)?;
                }
            }
        }
        Ok(())
    }

    /// Bring `sections` onto the card.
    fn bring_hot(
        &mut self,
        conversation: &Conversation,
        sections: &[SectionId],
    ) -> Result<(), Unmade> {
        let backings = self.session.backings().to_vec();
        let device = self.session.device().clone();
        let ring = warm_lift_ring(&mut self.warm_lift_ring)?;
        elevate_to_hot(
            conversation,
            &backings,
            &device,
            ring,
            &mut self.cold_load_stager,
            sections,
            &[],
        )
        .map_err(ConversationError::Model)?;
        Ok(())
    }
}

/// Section `id`'s layers on the card, cut into the same chunks on every layer
/// ([`aligned`]).
pub(super) fn sealed_of(
    conversation: &Conversation,
    id: SectionId,
) -> Result<Arc<Vec<SealedSequence>>, ConversationError> {
    let sealed = conversation.read().section_sealed_of(id).ok_or_else(|| {
        ConversationError::Channel(format!("section {} has no K/V on the card", id.raw()))
    })?;
    aligned(sealed).map_err(|e| ConversationError::Channel(format!("section {}: {e}", id.raw())))
}
