//! The record a merge writes on its trunk before it moves anything, so a
//! restart finishes it (`docs/fork_and_merge.md` §5.2, §11.2).
//!
//! A merge places a fork's turns at the trunk's next indices and re-records the
//! trunk's turns since the fork's base after them. Every placement is its own
//! write, so a process that dies part way leaves some placed and some not. The
//! record names everything needed to finish from the trunk alone: the fork, the
//! trunk's turn count when the merge began (every placement lands at or after
//! it, in a fixed order), the first trunk turn after the base (where the moved
//! tail starts), and how many turns the merge places in all. The trunk's turn
//! count then says how far it got.
//!
//! It rides the trunk's conversation metadata under [`MERGING_KEY`], which is
//! durable and replicates; an empty value is no merge.

use std::fmt;
use std::str::FromStr;

use crate::projection::TimelineId;

/// The trunk metadata key a merge's record is written under.
pub const MERGING_KEY: &str = "merging";

/// One merge, as its trunk records it while the merge is unfinished.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MergeRecord {
    /// The fork whose turns are merged.
    pub fork: TimelineId,
    /// The trunk's turn count when the merge began: its first placement's
    /// index.
    pub start: u32,
    /// The first trunk turn after the fork's base — where the tail the merge
    /// re-records starts. `start` when the trunk sealed nothing since.
    pub tail_from: u32,
    /// How many turns the merge places: the fork's, then the tail's.
    pub placements: u32,
}

impl MergeRecord {
    /// The index the merge's last placement lands at, which is the trunk's head
    /// once it is done. `None` for a merge that places nothing.
    pub fn head(&self) -> Option<u32> {
        (self.start + self.placements).checked_sub(1)
    }

    /// How many placements a trunk holding `turn_count` turns has done.
    pub fn placed(&self, turn_count: u32) -> u32 {
        turn_count.saturating_sub(self.start).min(self.placements)
    }
}

impl fmt::Display for MergeRecord {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{}:{}:{}:{}",
            self.fork.raw(),
            self.start,
            self.tail_from,
            self.placements
        )
    }
}

impl FromStr for MergeRecord {
    type Err = String;

    fn from_str(s: &str) -> Result<Self, Self::Err> {
        let fields: Vec<&str> = s.split(':').collect();
        let [fork, start, tail_from, placements] = fields.as_slice() else {
            return Err(format!("a merge record has four fields, not {s:?}"));
        };
        let number = |field: &str| {
            field
                .parse::<u32>()
                .map_err(|e| format!("merge record {s:?}: {field:?}: {e}"))
        };
        let fork = fork
            .parse::<u64>()
            .ok()
            .and_then(TimelineId::from_raw)
            .ok_or_else(|| format!("merge record {s:?}: no fork timeline"))?;
        let record = Self {
            fork,
            start: number(start)?,
            tail_from: number(tail_from)?,
            placements: number(placements)?,
        };
        if record.tail_from > record.start {
            return Err(format!(
                "merge record {s:?}: its tail starts after the trunk's head"
            ));
        }
        Ok(record)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn record() -> MergeRecord {
        MergeRecord {
            fork: TimelineId::for_test(20),
            start: 7,
            tail_from: 5,
            placements: 4,
        }
    }

    #[test]
    fn a_record_writes_its_four_fields() {
        let raw = TimelineId::for_test(20).raw();
        assert_eq!(record().to_string(), format!("{raw}:7:5:4"));
    }

    #[test]
    fn a_record_reads_back_what_it_wrote() {
        assert_eq!(record().to_string().parse::<MergeRecord>(), Ok(record()));
    }

    #[test]
    fn a_malformed_record_is_refused() {
        assert!("".parse::<MergeRecord>().is_err());
        assert!("1:2:3".parse::<MergeRecord>().is_err());
        assert!("1:2:3:x".parse::<MergeRecord>().is_err());
        assert!("0:2:1:1".parse::<MergeRecord>().is_err(), "no timeline 0");
        let raw = TimelineId::for_test(20).raw();
        assert!(
            format!("{raw}:5:7:1").parse::<MergeRecord>().is_err(),
            "a tail after the head"
        );
    }

    /// The trunk's turn count says how far a merge got, never past its end.
    #[test]
    fn progress_is_the_turns_placed_since_its_start() {
        let r = record();
        assert_eq!(r.placed(7), 0);
        assert_eq!(r.placed(9), 2);
        assert_eq!(r.placed(11), 4);
        assert_eq!(r.placed(12), 4);
        assert_eq!(r.head(), Some(10));
        let empty = MergeRecord {
            start: 0,
            placements: 0,
            ..r
        };
        assert_eq!(empty.head(), None);
    }
}
