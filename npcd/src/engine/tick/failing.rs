//! How long a character whose turns fail is left before the next is tried.
//!
//! A turn that could not be decoded is taken again on the same events, and what made it
//! fail has often passed by then. A cause that stands fails it again each time, at the
//! cost of a whole turn's prefill, so each failure alike waits longer than the last.

/// The waits after the first, the second, the third, and every further failure alike.
const WAITS_MS: [u64; 4] = [5_000, 30_000, 120_000, 600_000];

/// The failures of one character's turns that stand in a row.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Failing {
    /// The reason without its numbers, which differ between two failures of one cause.
    alike: String,
    /// How many times in a row it has failed for that.
    pub times: u32,
    /// Whether somebody's calling it has cut one of these waits short.
    cut: bool,
}

impl Failing {
    /// One more failure, for `reason`, after those of `before`.
    pub(super) fn after(before: Option<&Failing>, reason: &str) -> Self {
        let alike: String = reason.chars().filter(|c| !c.is_ascii_digit()).collect();
        let before = before.filter(|b| b.alike == alike);
        Self {
            alike,
            times: before.map_or(1, |b| b.times.saturating_add(1)),
            cut: before.is_some_and(|b| b.cut),
        }
    }

    /// Whether somebody who calls the character cuts its wait short: once in a row of
    /// failures alike. Whoever speaks to it is not left for ten minutes by a cause that
    /// has passed, and one that stands costs one turn more, not one for each word.
    pub(super) fn cuts(&mut self) -> bool {
        !std::mem::replace(&mut self.cut, true)
    }

    /// How long until the turn is tried again.
    pub fn wait_ms(&self) -> u64 {
        let at = (self.times as usize).clamp(1, WAITS_MS.len());
        WAITS_MS[at - 1]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each failure alike waits longer, up to ten minutes, and another cause begins
    /// anew.**
    #[test]
    fn the_same_failure_waits_longer_each_time() {
        let mut held: Option<Failing> = None;
        let mut fails = |reason: &str| {
            let now = Failing::after(held.as_ref(), reason);
            held = Some(now.clone());
            now.wait_ms() / 1000
        };
        let waits: Vec<u64> = (1..=5)
            .map(|n| fails(&format!("turn 9#{n} misses its pages")))
            .collect();
        assert_eq!(waits, [5, 30, 120, 600, 600]);
        assert_eq!(fails("no room"), 5);
    }
}
