//! The prompt that groups keep passing over, and the turn it is owed.
//!
//! A group is filled for speed: the highest band leads it, a live band's group
//! carries nothing below it, the prompt nearest its first token goes first, one
//! adapter rides, and a creep set aside waits out everything above it. Each rule is
//! right for one group, and none of them looks at how long a prompt has waited, so a
//! steady stream of short or live prompts holds the same one out of every group: on
//! BlackWorld (2027-01-02) a prompt of 4,442 tokens stood at its first token for
//! eleven minutes, admitted, while groups ran with room.
//!
//! **So a prompt [`OVERDUE_AFTER`] groups went without is owed the next one.** It is
//! placed first, whatever its band, which makes the group's adapter its own; it takes
//! at most half the group's rows while others want them; and the creep that carries it
//! is neither set aside nor held aside. Once that group has run it waits its turn again.
//! The count is of groups, not of seconds: a group is a sweep of the layers, and what
//! a sweep takes differs by a hundred times with what rides and what decodes beside it.

use std::collections::HashSet;

use super::*;

/// Groups a prompt may be left out of before the next one is its own.
pub(super) const OVERDUE_AFTER: u32 = 3;

/// Why a group formed without a prompt that could have advanced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(in super::super) enum Skip {
    /// No group has formed without it since it was admitted or had its turn.
    #[default]
    None,
    /// It is mid-sweep in the creep set aside for a higher band.
    Paused,
    /// The group is a live band's, and it is of a lower one.
    Band,
    /// Its rows' tables are still being read off disk.
    Tables,
    /// The group runs another adapter.
    Adapter,
    /// The prompts and sections ahead of it took the group's rows.
    Rows,
    /// The group was cut to the ground its tier will find.
    Ground,
}

impl Skip {
    /// Whether the group carried others in its place. One waiting for its tables is
    /// behind a disk read, and a turn of its own would not help it.
    fn passed(self) -> bool {
        self != Skip::Tables
    }

    /// The word the log says.
    pub(in super::super) fn name(self) -> &'static str {
        match self {
            Skip::None => "no-group-formed",
            Skip::Paused => "paused-creep",
            Skip::Band => "live-bands-group",
            Skip::Tables => "tables-on-disk",
            Skip::Adapter => "other-adapter",
            Skip::Rows => "rows-taken",
            Skip::Ground => "cut-to-ground",
        }
    }
}

/// The groups that formed without a prompt since its last turn.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub(in super::super) struct PassedOver {
    pub(in super::super) groups: u32,
    /// What kept it out of the last of them.
    pub(in super::super) why: Skip,
    /// The creep that carries it is its turn.
    turn: bool,
}

impl PassedOver {
    /// A group formed without it, for `why`.
    fn note(&mut self, why: Skip) {
        self.why = why;
        if why.passed() {
            self.groups = self.groups.saturating_add(1);
        }
    }

    /// A group that carried it has run. If that was its turn it counts afresh; if not
    /// it keeps its count, or the last rows of a full group, a block at a time, would
    /// put its turn off for ever.
    pub(super) fn advanced(&mut self) {
        if self.turn {
            *self = Self::default();
        }
    }

    /// Whether the next group is its own.
    pub(super) fn overdue(&self) -> bool {
        self.groups >= OVERDUE_AFTER
    }
}

impl Scheduler {
    /// The prompt the next group is owed to: of the overdue ones that can advance, are
    /// in no creep and whose rows are ready, the one submitted first.
    ///
    /// **First submitted, not passed over most.** With more prompts coming than the
    /// card takes, every one of them is overdue, and a count starts again at each
    /// turn: a long prompt would then wait out the whole queue for each of its
    /// pieces. By age it has one group in every [`OVERDUE_AFTER`] + 1 until it is done,
    /// whatever comes behind it.
    pub(super) fn owed_prompt(&self, paused: &HashSet<usize>) -> Option<usize> {
        self.active_prefills
            .iter()
            .filter(|p| {
                let seq = p.work.sequence_id.0;
                let advance = p.advance_cap().min(self.max_prefill_pass_tokens);
                p.passed.overdue()
                    && p.can_advance()
                    && !paused.contains(&seq)
                    && self.rows_ready_beside_decodes(seq, &p.work.tokens, p.offset, advance)
            })
            .min_by_key(|p| p.work.submitted_at)
            .map(|p| p.work.sequence_id.0)
    }

    /// Whether `members` carry a prompt that is owed its turn: such a creep runs to
    /// its boundary whatever waits above it.
    pub(super) fn carries_an_owed_prompt(&self, members: &[WaveMember]) -> bool {
        members.iter().any(|m| {
            self.active_prefills.iter().any(|p| {
                p.work.sequence_id.0 == m.seq_id() && p.can_advance() && p.passed.overdue()
            })
        })
    }

    /// The creep of `members` is the turn of those among them that are overdue.
    pub(super) fn grant_turn(&mut self, members: &[WaveMember]) {
        for p in self.active_prefills.iter_mut() {
            let seq = p.work.sequence_id.0;
            p.passed.turn = p.passed.overdue() && members.iter().any(|m| m.seq_id() == seq);
        }
    }

    /// Count the group of `members` against every prompt that could have advanced and
    /// is not in it, or is there for the last of its rows, `skips` naming what kept each
    /// out. One that is neither in the group nor named was dropped by the cut to the
    /// ground.
    pub(super) fn note_passed_over(&mut self, members: &[WaveMember], skips: &[(usize, Skip)]) {
        for p in self.active_prefills.iter_mut().filter(|p| p.can_advance()) {
            let seq = p.work.sequence_id.0;
            let named = skips.iter().find(|(s, _)| *s == seq).map(|&(_, why)| why);
            match named {
                Some(why) => p.passed.note(why),
                None if members.iter().any(|m| m.seq_id() == seq) => {}
                None => p.passed.note(Skip::Ground),
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A prompt is owed its turn once [`OVERDUE_AFTER`] groups carried others in its
    /// place; a group it missed for its tables names them and counts for nothing.
    #[test]
    fn only_groups_that_carried_others_count() {
        let mut p = PassedOver::default();
        for _ in 0..10 {
            p.note(Skip::Tables);
        }
        assert_eq!((p.groups, p.why, p.overdue()), (0, Skip::Tables, false));
        p.note(Skip::Rows);
        p.note(Skip::Band);
        assert!(!p.overdue());
        p.advanced();
        assert_eq!(p.groups, 2, "a few rows before its turn do not put it off");
        p.note(Skip::Paused);
        assert_eq!((p.groups, p.why, p.overdue()), (3, Skip::Paused, true));
        p.advanced();
        assert!(p.overdue(), "nor do they stand for it");
        p.turn = true;
        p.advanced();
        assert_eq!(p, PassedOver::default(), "its turn is had");
    }
}
