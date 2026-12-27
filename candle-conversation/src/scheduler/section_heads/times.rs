//! Where reading a layout's heads took its time, for the line that reports it.

use std::fmt;
use std::mem::take;
use std::time::{Duration, Instant};

/// One part of a read, in the order it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadPart {
    /// The sections' stored layers brought onto the card.
    Lift,
    /// The pass laid out: the layers above the heads', the residual, the ids.
    Lay,
    /// The forward's launches.
    Forward,
    /// The device's work on the forward waited out.
    Settle,
    /// The run's rows taken as heads.
    Keep,
    /// Those rows quantized.
    Quantize,
    /// The kept copies given to the run in place of its rows.
    Splice,
}

const PARTS: [(ReadPart, &str); 7] = [
    (ReadPart::Lift, "lift"),
    (ReadPart::Lay, "lay"),
    (ReadPart::Forward, "forward"),
    (ReadPart::Settle, "settle"),
    (ReadPart::Keep, "keep"),
    (ReadPart::Quantize, "quantize"),
    (ReadPart::Splice, "splice"),
];

/// Each part's time, and the live tokens read, since it was last
/// [taken](Self::take).
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub(super) struct ReadTimes {
    spent: [Duration; PARTS.len()],
    passes: u32,
    tokens: usize,
}

impl ReadTimes {
    /// `part` ran from `since` until now.
    pub(super) fn since(&mut self, part: ReadPart, since: Instant) {
        self.add(part, since.elapsed());
    }

    /// A pass reads `tokens` live tokens.
    pub(super) fn tokens(&mut self, tokens: usize) {
        self.tokens += tokens;
    }

    fn add(&mut self, part: ReadPart, took: Duration) {
        self.spent[part as usize] += took;
        self.passes += u32::from(part == ReadPart::Forward);
    }

    /// What was spent, and start again.
    pub(super) fn take(&mut self) -> Self {
        take(self)
    }
}

impl fmt::Display for ReadTimes {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "passes={} tokens={}", self.passes, self.tokens)?;
        for (part, name) in PARTS {
            write!(f, " {name}={}", self.spent[part as usize].as_millis())?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every part is summed and named, in the order a read runs**, and
    /// taking them starts again.
    #[test]
    fn the_parts_are_summed_and_named() {
        let mut t = ReadTimes::default();
        t.tokens(40);
        t.tokens(2);
        t.add(ReadPart::Lift, Duration::from_millis(3));
        t.add(ReadPart::Forward, Duration::from_millis(20));
        t.add(ReadPart::Forward, Duration::from_millis(5));
        t.add(ReadPart::Keep, Duration::from_millis(9));
        assert_eq!(
            t.take().to_string(),
            "passes=2 tokens=42 lift=3 lay=0 forward=25 settle=0 keep=9 quantize=0 splice=0"
        );
        assert_eq!(t, ReadTimes::default());
    }
}
