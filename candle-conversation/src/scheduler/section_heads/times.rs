//! Where reading a layout's heads took its time, for the line that reports it.

use std::fmt;
use std::time::{Duration, Instant};

/// One part of a read, in the order it runs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum ReadPart {
    /// The sections' stored layers brought onto the card.
    Lift,
    /// The passes laid on the run.
    Lay,
    /// The run's rows taken as heads.
    Keep,
    /// Those rows quantized.
    Quantize,
    /// The kept copies given to the run in place of its rows.
    Splice,
}

const PARTS: [(ReadPart, &str); 5] = [
    (ReadPart::Lift, "lift"),
    (ReadPart::Lay, "lay"),
    (ReadPart::Keep, "keep"),
    (ReadPart::Quantize, "quantize"),
    (ReadPart::Splice, "splice"),
];

/// Each part's time, the passes waves ran and the live tokens in them. The waves' own time
/// is theirs: a pass shares it with whatever else rides.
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

    /// A wave ran a pass of `tokens` live tokens.
    pub(super) fn pass(&mut self, tokens: usize) {
        self.passes += 1;
        self.tokens += tokens;
    }

    fn add(&mut self, part: ReadPart, took: Duration) {
        self.spent[part as usize] += took;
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

    /// **Every part is summed and named, in the order a pass runs.**
    #[test]
    fn the_parts_are_summed_and_named() {
        let mut t = ReadTimes::default();
        t.pass(40);
        t.pass(2);
        t.add(ReadPart::Lift, Duration::from_millis(3));
        t.add(ReadPart::Quantize, Duration::from_millis(20));
        t.add(ReadPart::Quantize, Duration::from_millis(5));
        t.add(ReadPart::Keep, Duration::from_millis(9));
        assert_eq!(
            t.to_string(),
            "passes=2 tokens=42 lift=3 lay=0 keep=9 quantize=25 splice=0"
        );
    }
}
