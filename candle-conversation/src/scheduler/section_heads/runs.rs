//! The runs the heads were computed in, kept so the next section to enter is
//! computed on from where the last one ended.
//!
//! A run is a sequence holding the prompt and the heads read so far, with the
//! recurrent state they leave. A section that enters a range costs its own head
//! on its slot's run; without it, every head before it would be read again for
//! the state alone. Its K/V is the store's own copies and the sections' sealed
//! chunks, so what a run costs is its recurrent store, ~144 MiB on the 35B. A section
//! that leaves the range leaves a run that holds bodies, or its K/V would stay on the
//! card for the run alone.
//!
//! **A trunk** is a run that read a range's mandatory sections and no more:
//! every conversation opens on them, so each opening's run starts from it.

use std::collections::{HashMap, HashSet};
use std::ops::Range;

use super::chain::Chain;
use super::ride::HeadRide;
use crate::persistence::streams::StreamId;
use crate::sequence_handle::SequenceId;

/// The most sections' heads one run reads before the next entry starts a new
/// one from what is then placed: a run keeps the heads of the sections that
/// have left, and is read whole by each head after them.
pub(super) const RUN_SECTIONS: usize = 512;

/// The runs kept for slots with nothing at work, each for its conversation's
/// next question: without one, the section it brings has the whole range read again for
/// the state it is read on from. Relief lets go of them when the card is short.
pub(super) const IDLE_RUNS: usize = 6;

/// The trunks kept: a range's mandatory sections with tools and without.
const TRUNKS: usize = 2;

/// One section laid on a run.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in super::super) struct Laid {
    pub(super) stream: StreamId,
    pub(super) blocks: usize,
    pub(super) tokens: usize,
}

/// One run: its sequence, what it has read, and what stands on it.
pub(in super::super) struct Run {
    pub(super) seq: SequenceId,
    pub(super) chain: Chain,
    /// The blocks the prompt takes, and the position it ends at.
    pub(super) prompt: (usize, usize),
    /// The sections on it, in order, behind the prompt.
    pub(super) laid: Vec<Laid>,
}

impl Run {
    /// What it is, on the sequence it is on: what a fork starts from.
    pub(super) fn shared(&self) -> Self {
        Self {
            seq: self.seq,
            chain: self.chain.clone(),
            prompt: self.prompt,
            laid: self.laid.clone(),
        }
    }

    /// The sections on it that `stays` does not hold, those that meet as one, the last
    /// first: their place among [`Self::laid`], their blocks and their positions.
    pub(super) fn left(&self, stays: &HashSet<StreamId>) -> Vec<Gone> {
        let mut out: Vec<Gone> = Vec::new();
        let (mut block, mut position) = self.prompt;
        for (i, l) in self.laid.iter().enumerate() {
            let (b, p) = (block + l.blocks, position + l.tokens);
            if !stays.contains(&l.stream) {
                match out.last_mut() {
                    Some((of, blocks, positions)) if of.end == i => {
                        (of.end, blocks.end, positions.end) = (i + 1, b, p);
                    }
                    _ => out.push((i..i + 1, block..b, position..p)),
                }
            }
            (block, position) = (b, p);
        }
        out.reverse();
        out
    }
}

/// Sections to be taken off a run: their places among its, their blocks and their
/// positions.
pub(super) type Gone = (Range<usize>, Range<usize>, Range<usize>);

/// See the module documentation.
#[derive(Default)]
pub(in super::super) struct HeadRuns {
    /// Each slot's, with the clock when it was last put back.
    slots: HashMap<SequenceId, (Run, u64)>,
    /// Oldest first.
    trunks: Vec<Run>,
    clock: u64,
    /// The sections waves are reading (`ride`): their runs are here, not in `slots`,
    /// until they are read.
    pub(super) ride: HeadRide,
}

impl HeadRuns {
    /// Whether `slot` has a run the next section is read on by, not one that
    /// has read [`RUN_SECTIONS`].
    #[cfg(test)]
    pub(super) fn reads_on(&self, slot: SequenceId) -> bool {
        self.slots
            .get(&slot)
            .is_some_and(|(run, _)| run.laid.len() < RUN_SECTIONS)
    }

    /// The slots with a run.
    pub(super) fn slots(&self) -> impl Iterator<Item = SequenceId> + '_ {
        self.slots.keys().copied()
    }

    /// `slot`'s run, when none reads on it.
    pub(super) fn of(&self, slot: SequenceId) -> Option<&Run> {
        self.slots.get(&slot).map(|(run, _)| run)
    }

    /// Take `slot`'s run, to be read on or let go of.
    pub(in super::super) fn take(&mut self, slot: SequenceId) -> Option<Run> {
        self.slots.remove(&slot).map(|(run, _)| run)
    }

    /// Keep `run` as `slot`'s; the one it had, to let go of.
    pub(super) fn keep(&mut self, slot: SequenceId, run: Run) -> Option<Run> {
        self.clock += 1;
        self.slots
            .insert(slot, (run, self.clock))
            .map(|(old, _)| old)
    }

    /// The trunk that has read, behind the prompt `root`, the most of what a
    /// range of `streams` begins with, and nothing else.
    pub(super) fn trunk_of(&self, root: u64, streams: &[StreamId]) -> Option<&Run> {
        self.trunks
            .iter()
            .filter(|t| t.chain.root() == root && streams.starts_with(t.chain.streams()))
            .max_by_key(|t| t.chain.streams().len())
    }

    /// Keep `trunk`; the oldest past [`TRUNKS`], to let go of.
    pub(super) fn keep_trunk(&mut self, trunk: Run) -> Option<Run> {
        self.trunks.push(trunk);
        (self.trunks.len() > TRUNKS).then(|| self.trunks.remove(0))
    }

    /// Take the runs of the slots `idle` names past the `kept` last put back.
    pub(super) fn take_idle(&mut self, idle: impl Fn(SequenceId) -> bool, kept: usize) -> Vec<Run> {
        let mut out: Vec<(u64, SequenceId)> = self
            .slots
            .iter()
            .filter(|(&slot, _)| idle(slot))
            .map(|(&slot, &(_, at))| (at, slot))
            .collect();
        out.sort_unstable_by_key(|&(at, _)| at);
        out.truncate(out.len().saturating_sub(kept));
        out.into_iter().filter_map(|(_, s)| self.take(s)).collect()
    }

    /// Take every run and trunk: the prompt they read is no longer the range's.
    pub(super) fn take_all(&mut self) -> Vec<Run> {
        self.slots
            .drain()
            .map(|(_, (run, _))| run)
            .chain(self.trunks.drain(..))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(seq: usize, streams: &[u64]) -> Run {
        let mut chain = Chain::new(7);
        for &s in streams {
            chain.read(StreamId(s), None);
        }
        Run {
            seq: SequenceId(seq),
            chain,
            prompt: (0, 0),
            laid: Vec::new(),
        }
    }

    fn seqs(runs: Vec<Run>) -> Vec<usize> {
        runs.into_iter().map(|r| r.seq.0).collect()
    }

    /// **What left a run is named by where it stands**, sections that meet as one and
    /// the last first: behind a prompt of 3 blocks ending at 100, sections 2 and 3, of
    /// 2 blocks and 50 tokens each, and 5.
    #[test]
    fn what_left_a_run_is_named_by_where_it_stands() {
        let run = Run {
            prompt: (3, 100),
            laid: (1..=5)
                .map(|s| Laid {
                    stream: StreamId(s),
                    blocks: 2,
                    tokens: 50,
                })
                .collect(),
            ..run(1, &[])
        };
        let stays = |s: &[u64]| -> HashSet<StreamId> { s.iter().map(|&s| StreamId(s)).collect() };
        assert_eq!(
            run.left(&stays(&[1, 4])),
            [(4..5, 11..13, 300..350), (1..3, 5..9, 150..250)]
        );
        assert!(run.left(&stays(&[1, 2, 3, 4, 5, 6])).is_empty());
    }

    /// **An opening starts from the trunk that has read the most of what it
    /// begins with**, and from none that read anything else.
    #[test]
    fn an_opening_starts_from_the_longest_trunk_it_begins_with() {
        let mut r = HeadRuns::default();
        assert!(r.keep_trunk(run(1, &[10])).is_none());
        assert!(r.keep_trunk(run(2, &[10, 11])).is_none());
        let of = |streams: &[u64]| {
            let streams: Vec<StreamId> = streams.iter().map(|&s| StreamId(s)).collect();
            r.trunk_of(7, &streams).map(|t| t.seq.0)
        };
        assert_eq!(of(&[10, 11, 12]), Some(2));
        assert_eq!(of(&[10, 12]), Some(1));
        assert_eq!(of(&[12]), None);
        assert_eq!(r.keep_trunk(run(3, &[9])).map(|t| t.seq.0), Some(1));
    }

    /// **The idle slots' oldest runs go first, and a slot at work keeps its
    /// own.**
    #[test]
    fn the_oldest_idle_runs_go_first() {
        let mut r = HeadRuns::default();
        for slot in 0..4 {
            assert!(r.keep(SequenceId(slot), run(10 + slot, &[1])).is_none());
        }
        let taken = r.take(SequenceId(1)).unwrap();
        assert!(r.keep(SequenceId(1), taken).is_none());
        let gone = r.take_idle(|s| s != SequenceId(0), 1);
        assert_eq!(seqs(gone), vec![12, 13]);
        let mut left = seqs(r.take_all());
        left.sort_unstable();
        assert_eq!(left, vec![10, 11]);
    }
}
