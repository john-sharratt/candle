//! Where a seal's time goes, part by part.
//!
//! The step census files all of cleanup under one activity. These laps split it:
//! each [`SealLaps::lap`] names the time since the one before, and the whole is
//! written as one line, so the parts of a line always sum to its total.

use std::fmt;
use std::time::Instant;

/// Consecutive named spans of one seal.
#[derive(Debug)]
pub(super) struct SealLaps {
    last: Instant,
    parts: Vec<(&'static str, u64)>,
}

impl SealLaps {
    pub(super) fn start() -> Self {
        Self::start_at(Instant::now())
    }

    fn start_at(at: Instant) -> Self {
        Self {
            last: at,
            parts: Vec::with_capacity(12),
        }
    }

    /// File the time since the last lap under `part`. A part named twice sums.
    pub(super) fn lap(&mut self, part: &'static str) {
        self.lap_at(part, Instant::now());
    }

    fn lap_at(&mut self, part: &'static str, at: Instant) {
        let us = at.saturating_duration_since(self.last).as_micros() as u64;
        self.last = at;
        match self.parts.iter_mut().find(|(name, _)| *name == part) {
            Some((_, sum)) => *sum += us,
            None => self.parts.push((part, us)),
        }
    }

    /// Microseconds over every part.
    pub(super) fn total_us(&self) -> u64 {
        self.parts.iter().map(|(_, us)| us).sum()
    }
}

/// `part=us` for each part, in the order they were first named.
impl fmt::Display for SealLaps {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        for (i, (part, us)) in self.parts.iter().enumerate() {
            let gap = if i == 0 { "" } else { " " };
            write!(f, "{gap}{part}={us}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    #[test]
    fn the_parts_sum_to_the_total_in_the_order_named() {
        let t0 = Instant::now();
        let at = |us: u64| t0 + Duration::from_micros(us);
        let mut laps = SealLaps::start_at(t0);
        laps.lap_at("gap", at(1_500));
        laps.lap_at("record", at(1_700));
        laps.lap_at("gap", at(2_000));
        assert_eq!(laps.to_string(), "gap=1800 record=200");
        assert_eq!(laps.total_us(), 2_000);
    }

    #[test]
    fn a_seal_with_no_lap_says_nothing() {
        let laps = SealLaps::start();
        assert_eq!(laps.to_string(), "");
        assert_eq!(laps.total_us(), 0);
    }
}
