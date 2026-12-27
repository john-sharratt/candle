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

use std::collections::hash_map::DefaultHasher;
use std::collections::HashSet;
use std::hash::{Hash, Hasher};
use std::ops::Range;
use std::slice::from_ref;
use std::time::Instant;

use candle_nn::kv_cache::SealedSequence;

use super::super::own_layers::waits_for_ground;
use super::super::projection_assembler::kb_sections;
use super::super::*;
use super::chain::{Chain, HeadKey};
use super::overlay::aligned;
use super::prefill::Lane;
use super::runs::{Run, IDLE_RUNS, RUN_SECTIONS};
use super::spans::{live_spans, AnchorRead};
use super::store::{PlacedHeads, UNPLACED_BYTES};
use super::times::ReadPart;
use super::HEADS_REST;
use crate::files::files_owner;
use crate::files::names::chunk_name;
use crate::persistence::streams::StreamId;
use crate::projection::SubstrateRef;

/// The conversations read another way that are remembered.
const OWN_ROOTS: usize = 64;

/// What the knowledge base's range is read behind on one substrate: the prompt
/// before it as its members are sealed behind it, the recurrent state that
/// prompt leaves, and the level a member is sealed at.
#[derive(Clone)]
pub(crate) struct HeadRoot {
    pub(crate) prefix: Vec<PrefixItem>,
    pub(crate) state: Option<SharedState>,
    pub(crate) level: u8,
    /// How much of each section is its head.
    pub(crate) read: HeadRead,
    /// The prompt's content, and what is read.
    pub(crate) key: u64,
}

/// How much of a placed section is read live as its head.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HeadRead {
    /// Its header, as its file's record gives it; nothing of a section with
    /// none.
    Header,
    /// Its first tokens, this many: a measurement's own choice
    /// (`docs/section_scaffold.md` §4).
    First(usize),
    /// Its header and its parts' fences, over the sealed bodies between
    /// (`docs/knots_and_twigs.md`).
    Anchors(AnchorRead),
}

impl HeadRead {
    /// What tells one reading's heads from another's.
    pub(crate) fn key(self) -> u64 {
        match self {
            HeadRead::Header => 0,
            HeadRead::First(n) => n as u64 + 1,
            HeadRead::Anchors(read) => {
                let mut h = DefaultHasher::new();
                read.hash(&mut h);
                h.finish()
            }
        }
    }
}

impl HeadRead {
    /// Whether the sealed bodies stand on the run between what is read live.
    pub(super) fn bodies(self) -> bool {
        matches!(self, HeadRead::Anchors(read) if read.bodies)
    }

    /// The live tokens of a section whose chunks hold `widths` tokens, `head` of them
    /// its header's or what else is read of its front, `words` its tokens as the
    /// vocabulary spells them.
    ///
    /// Read without the bodies the live rows are all the run holds, and a page of the
    /// index is cut only where its rows end: each span is then whole chunks.
    pub(super) fn spans(
        self,
        widths: &[u16],
        head: usize,
        words: impl FnOnce() -> Vec<String>,
    ) -> Vec<Range<usize>> {
        match self {
            HeadRead::Anchors(read) => {
                let spans = live_spans(&words(), head, read.twigs);
                match read.bodies {
                    true => spans,
                    false => whole_chunks(widths, &spans),
                }
            }
            HeadRead::Header | HeadRead::First(_) => whole_chunks(widths, from_ref(&(0..head))),
        }
    }
}

/// The tokens of the chunks, of `widths` tokens, that `spans` touch.
fn whole_chunks(widths: &[u16], spans: &[Range<usize>]) -> Vec<Range<usize>> {
    let mut out: Vec<Range<usize>> = Vec::new();
    let mut at = 0;
    for &w in widths {
        let end = at + usize::from(w);
        if spans.iter().any(|s| s.start < end && at < s.end) {
            match out.last_mut() {
                Some(l) if l.end == at => l.end = end,
                _ => out.push(at..end),
            }
        }
        at = end;
    }
    out
}

/// One placed section as a run reads it.
#[derive(Clone)]
pub(super) struct Placed {
    pub(super) id: SectionId,
    pub(super) stream: StreamId,
    /// The tokens its head holds.
    pub(super) head: usize,
    /// Never leaves the range: what a trunk reads.
    mandatory: bool,
    /// The head it was given when it entered, still held.
    pub(super) held: Option<HeadKey>,
}

/// What a layout brings to a slot's run.
pub(super) struct Entering {
    pub(super) level: u8,
    pub(super) read: HeadRead,
    /// Everything it places.
    pub(super) placed: Vec<Placed>,
    /// The sections of it with no head yet.
    pub(super) sections: Vec<Placed>,
}

/// Why a head was not made.
pub(super) enum Unmade {
    /// The device has no room now.
    NoRoom(String),
    /// Anything else.
    Fault(ConversationError),
}

impl Unmade {
    /// As the error it is, for a read with no later pass to wait for room.
    pub(super) fn into_error(self) -> ConversationError {
        match self {
            Unmade::NoRoom(why) => ConversationError::Channel(why),
            Unmade::Fault(e) => e,
        }
    }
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
            let mut runs = self.head_runs.take_all();
            runs.extend(self.head_runs.ride.take_runs());
            self.release_runs(runs);
        }
        self.head_roots
            .retain(|(s, _)| !s.same(&substrate) && !s.is_gone());
        self.head_roots.push((substrate, root));
    }

    /// Read `timeline`'s knowledge base behind `root` instead, from its next
    /// layout on. The oldest past [`OWN_ROOTS`] is forgotten.
    pub(in super::super) fn set_own_head_root(&mut self, timeline: TimelineId, root: HeadRoot) {
        self.own_head_roots.retain(|(t, _)| *t != timeline);
        self.own_head_roots.push((timeline, root));
        if self.own_head_roots.len() > OWN_ROOTS {
            self.own_head_roots.remove(0);
        }
    }

    /// What `slot`'s knowledge base, `conversation`'s, is read behind.
    pub(super) fn head_root(
        &self,
        slot: SequenceId,
        conversation: &Conversation,
    ) -> Option<&HeadRoot> {
        let target = self.slot_targets.get(&slot).map(|t| t.timeline);
        self.own_head_roots
            .iter()
            .find(|(t, _)| Some(*t) == target)
            .map(|(_, r)| r)
            .or_else(|| {
                self.head_roots
                    .iter()
                    .find(|(s, _)| s.is(conversation))
                    .map(|(_, r)| r)
            })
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
        let Some(root) = self.head_root(slot, conversation).cloned() else {
            return;
        };
        // They stay the slot's while it is read on, for what relief a pass
        // meets to see them placed.
        let was = {
            let state = self.slot_projection_state.entry(slot).or_default();
            state.heads_asked = Some(Instant::now());
            state.heads.clone()
        };
        let placed = self.placed_sections(slot, conversation, segments, &was, root.read);
        let mut heads: PlacedHeads = placed
            .iter()
            .filter_map(|p| p.held.map(|k| (p.id, k)))
            .collect();
        self.head_placed(slot, conversation, &root, &placed, &mut heads);
        self.section_heads.touch(heads.values().copied());
        let state = self.slot_projection_state.entry(slot).or_default();
        state.heads = heads;
        state.heads_asked = Some(Instant::now());
        let placed = self.placed_heads();
        self.section_heads.trim(&placed, UNPLACED_BYTES);
        let runs = self.take_idle_runs(IDLE_RUNS);
        self.release_runs(runs);
    }

    /// The knowledge-base sections `segments` places on `slot`, from the front
    /// of the range that `read_as` gives a head, each with the head `was` gave it
    /// if that is still held.
    pub(super) fn placed_sections(
        &self,
        slot: SequenceId,
        conversation: &Conversation,
        segments: &[ProjectionSegment],
        was: &PlacedHeads,
        read_as: HeadRead,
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
                let record = read.file_section_where(*key, |r, i| {
                    let name = chunk_name(&r.path, &r.blob, r.chunks[i].lines);
                    read.owned_section_named(files_owner(), &name) == Some(id)
                });
                let header = record.as_ref().map_or(0, |(r, i)| r.header_tokens(*i));
                let head = match read_as {
                    HeadRead::First(n) => n,
                    HeadRead::Header | HeadRead::Anchors(_) => header,
                };
                // Read live or not, every section stands on an anchored run.
                if head == 0 && !matches!(read_as, HeadRead::Anchors(_)) {
                    return None;
                }
                Some(Placed {
                    id,
                    head,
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
        self.recall_heads(slot);
        let run = self.head_runs.take(slot);
        let outcome = match run {
            Some(mut run) if run.laid.len() < RUN_SECTIONS => {
                if let Err(e) = self.leave(&mut run, root.read, placed) {
                    self.release_runs(Some(run));
                    self.report_unmade(slot, placed, heads, e);
                    return;
                }
                let entered: Vec<Placed> = placed
                    .iter()
                    .filter(|p| p.held.is_none())
                    .cloned()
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
        let times = self.head_runs.times.take();
        match outcome {
            Ok((run, read)) => {
                tracing::info!(
                    target: "candle_conversation::scheduler::section_heads",
                    slot = slot.0,
                    sections = placed.len(),
                    entered = placed.iter().filter(|p| p.held.is_none()).count(),
                    read,
                    run = run.laid.len(),
                    ms = began.elapsed().as_millis() as u64,
                    split = %times,
                    held,
                    held_mib = bytes >> 20,
                    "section heads read"
                );
                let old = self.head_runs.keep(slot, run);
                self.release_runs(old);
            }
            Err(e) => self.report_unmade(slot, placed, heads, e),
        }
    }

    /// Say why sections of `placed` have no head in `heads`.
    fn report_unmade(&self, slot: SequenceId, placed: &[Placed], heads: &PlacedHeads, e: Unmade) {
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

    /// Take off `run`, which holds bodies, every section it was not to keep: those
    /// `placed` no longer holds, and those it does without the head it was given.
    pub(super) fn leave(
        &mut self,
        run: &mut Run,
        read: HeadRead,
        placed: &[Placed],
    ) -> Result<(), Unmade> {
        if !read.bodies() {
            return Ok(());
        }
        let stays: HashSet<StreamId> = placed
            .iter()
            .filter(|p| p.held.is_some())
            .map(|p| p.stream)
            .collect();
        let gone = run.left(&stays);
        if gone.is_empty() {
            return Ok(());
        }
        self.close_run(run.seq)?;
        for (of, blocks, positions) in gone {
            self.cut_run(run.seq.0, blocks, positions)?;
            run.laid.drain(of);
        }
        Ok(())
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
        let trunk = self.head_runs.trunk_of(root.key, &streams).map(Run::shared);
        let run = match trunk {
            Some(trunk) => self.fork_run(trunk)?,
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
        match self.fork_run(run.shared()) {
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
        run: Run,
        conversation: &Conversation,
        root: &HeadRoot,
        sections: &[Placed],
        heads: &mut PlacedHeads,
    ) -> Result<(Run, usize), Unmade> {
        let ids: Vec<SectionId> = sections.iter().map(|p| p.id).collect();
        let mut lanes = [Lane {
            run,
            conversation: conversation.clone(),
            level: root.level,
            sections: sections.to_vec(),
            heads: PlacedHeads::default(),
            read: 0,
            read_as: root.read,
        }];
        let outcome = self
            .bring_hot(conversation, &ids)
            .and_then(|()| self.read_lanes(&mut lanes));
        let [lane] = lanes;
        heads.extend(lane.heads);
        match outcome {
            Ok(()) => Ok((lane.run, lane.read)),
            Err(e) => {
                self.release_runs(Some(lane.run));
                Err(e)
            }
        }
    }

    /// Read side by side what each of `asks` — a slot and the segments it is
    /// about to be laid out from — brings to its run, so that each one's own
    /// [`Self::place_heads`] finds its heads held. A slot with no run is left
    /// to it, and so is every slot when only one brings anything.
    pub(in super::super) fn read_together(
        &mut self,
        asks: &[(SequenceId, Conversation, Vec<ProjectionSegment>)],
    ) {
        let mut slots: Vec<SequenceId> = Vec::new();
        let mut entering: Vec<(Conversation, Entering)> = Vec::new();
        for (slot, conversation, segments) in asks {
            let Some(entered) = self.entering(*slot, conversation, segments) else {
                continue;
            };
            if !slots.contains(slot) {
                slots.push(*slot);
                entering.push((conversation.clone(), entered));
            }
        }
        if slots.len() < 2 {
            return;
        }
        let began = Instant::now();
        let mut brought = entering.iter().try_for_each(|(conversation, e)| {
            let ids: Vec<SectionId> = e.sections.iter().map(|p| p.id).collect();
            self.bring_hot(conversation, &ids)
        });
        let mut lanes: Vec<Lane> = Vec::with_capacity(slots.len());
        let mut riders: Vec<SequenceId> = Vec::with_capacity(slots.len());
        for (slot, (conversation, e)) in slots.into_iter().zip(entering) {
            if let Some(mut run) = self.head_runs.take(slot) {
                brought = brought.and_then(|()| self.leave(&mut run, e.read, &e.placed));
                riders.push(slot);
                lanes.push(Lane {
                    run,
                    conversation,
                    level: e.level,
                    read_as: e.read,
                    sections: e.sections,
                    heads: PlacedHeads::default(),
                    read: 0,
                });
            }
        }
        let outcome = brought.and_then(|()| self.read_lanes(&mut lanes));
        let times = self.head_runs.times.take();
        let (n, read) = (
            lanes.len(),
            lanes.iter().map(|l| l.heads.len()).sum::<usize>(),
        );
        for (slot, lane) in riders.into_iter().zip(lanes) {
            // What was read stands, whatever failed after it.
            let state = self.slot_projection_state.entry(slot).or_default();
            state.heads.extend(lane.heads);
            state.heads_asked = Some(Instant::now());
            let old = match &outcome {
                Ok(()) => self.head_runs.keep(slot, lane.run),
                Err(_) => Some(lane.run),
            };
            self.release_runs(old);
        }
        match outcome {
            Ok(()) => tracing::info!(
                target: "candle_conversation::scheduler::section_heads",
                slots = n,
                read,
                ms = began.elapsed().as_millis() as u64,
                split = %times,
                "section heads read together"
            ),
            Err(Unmade::NoRoom(why)) => tracing::warn!(
                target: "candle_conversation::scheduler::section_heads",
                slots = n,
                "no room to read section heads together, each slot reads its own: {why}"
            ),
            Err(Unmade::Fault(e)) => tracing::error!(
                target: "candle_conversation::scheduler::section_heads",
                slots = n,
                "section heads not read together, each slot reads its own: {e}"
            ),
        }
    }

    /// A run that has read `root`'s prompt and no section.
    pub(super) fn new_run(
        &mut self,
        conversation: &Conversation,
        root: &HeadRoot,
    ) -> Result<Run, Unmade> {
        let mut run = Run {
            seq: SequenceId(self.session.create_sequence()?),
            chain: Chain::new(root.key),
            prompt: (0, 0),
            laid: Vec::new(),
        };
        match self
            .lay_prompt(run.seq, conversation, root)
            .and_then(|()| self.close_run(run.seq))
        {
            Ok(()) => {
                run.prompt = (
                    self.session.sequence_block_count(run.seq.0).unwrap_or(0),
                    self.session.sequence_position(run.seq.0).unwrap_or(0),
                );
                Ok(run)
            }
            Err(e) => {
                self.release_runs(Some(run));
                Err(e)
            }
        }
    }

    /// Another run that has read what `of` has, on a sequence of its own.
    fn fork_run(&mut self, of: Run) -> Result<Run, Unmade> {
        let seq = of.seq;
        let blocks = self.session.sequence_block_count(seq.0).unwrap_or(0);
        let view = self.session.create_view_sequence(seq.0, &[(0, blocks)])?;
        let run = Run {
            seq: SequenceId(view.view_idx),
            ..of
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

    /// Whether nothing needs `slot`'s heads and run: it is idle, and no layout
    /// has asked after them for [`HEADS_REST`].
    ///
    /// **Idle alone does not say so.** A turn being laid out again stands on no
    /// view from the old one's going to the new one's carving, and one being
    /// admitted has none yet; relief runs in between. On BlackWorld
    /// (2026-12-25) it let a decoding conversation's go there, and each lost
    /// one was read whole again, 46 to 67 sections at 15 to 20 s a time.
    fn heads_rest(&self, slot: SequenceId) -> bool {
        self.slot_idle(slot)
            && self
                .slot_projection_state
                .get(&slot)
                .and_then(|s| s.heads_asked)
                .is_none_or(|at| at.elapsed() >= HEADS_REST)
    }

    /// Take the runs no slot needs, past the `kept` last put back.
    fn take_idle_runs(&mut self, kept: usize) -> Vec<Run> {
        let mut idle: HashSet<SequenceId> = self.head_runs.slots().collect();
        idle.retain(|&s| self.heads_rest(s));
        self.head_runs.take_idle(|s| idle.contains(&s), kept)
    }

    /// The heads of every slot that needs its own ([`Self::heads_rest`]): never
    /// let go of. Another's are kept as any head is, by their use, as its
    /// working set is.
    fn placed_heads(&self) -> HashSet<HeadKey> {
        self.slot_projection_state
            .iter()
            .filter(|&(&s, _)| !self.heads_rest(s))
            .flat_map(|(_, state)| state.heads.values().copied())
            .collect()
    }

    /// Let go of every head and run no slot at work needs; the bytes let go of.
    pub(in super::super) fn shed_heads(&mut self) -> u64 {
        let runs = self.take_idle_runs(0);
        let stores = runs.len() as u64 * self.recurrent_cost();
        self.release_runs(runs);
        let placed = self.placed_heads();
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
    pub(super) fn bring_hot(
        &mut self,
        conversation: &Conversation,
        sections: &[SectionId],
    ) -> Result<(), Unmade> {
        let began = Instant::now();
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
        self.head_runs.times.since(ReadPart::Lift, began);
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

#[cfg(test)]
#[allow(clippy::single_range_in_vec_init)]
mod tests {
    use super::super::spans::{TwigPart, Twigs};
    use super::*;

    /// **Heads read otherwise are other heads**: over one prompt, each reading gives the
    /// same section a key of its own, so none is served for another.
    #[test]
    fn each_reading_has_its_own_heads() {
        let mut keys = HashSet::new();
        let anchors = |twigs, bodies| HeadRead::Anchors(AnchorRead { twigs, bodies });
        let twigs = Twigs {
            least: 16,
            part: TwigPart::Line,
            cool_off: 0,
        };
        let reads = [
            HeadRead::Header,
            HeadRead::First(1),
            HeadRead::First(1024),
            anchors(Some(twigs), true),
            anchors(None, true),
            anchors(Some(twigs), false),
            anchors(
                Some(Twigs {
                    part: TwigPart::Scope,
                    ..twigs
                }),
                true,
            ),
            anchors(
                Some(Twigs {
                    cool_off: 64,
                    ..twigs
                }),
                true,
            ),
        ];
        for read in reads {
            let root = 7u64.wrapping_add(read.key());
            keys.insert(Chain::new(root).read(StreamId(1), None));
        }
        assert_eq!(keys.len(), reads.len());
    }

    /// **Over the bodies a header is its own tokens; alone on the run, whole chunks**:
    /// 40 of a section of 32, 32 and 9.
    #[test]
    fn a_header_alone_on_its_run_is_whole_chunks() {
        let spans = |read: HeadRead| read.spans(&[32, 32, 9], 40, || vec!["a".into(); 73]);
        let anchors = |bodies| {
            HeadRead::Anchors(AnchorRead {
                twigs: None,
                bodies,
            })
        };
        assert_eq!(spans(anchors(true)), [0..40]);
        assert_eq!(spans(anchors(false)), [0..64]);
        assert_eq!(spans(HeadRead::Header), [0..64]);
        let two = whole_chunks(&[32, 32, 32, 9], &[0..5, 100..104]);
        assert_eq!(two, [0..32, 96..105]);
    }
}
