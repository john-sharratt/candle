//! A window's request handling by kind: the wall clock each kind of request
//! took on the scheduler thread, and how many there were, beside the openings
//! projected for a drain's batch of submits. The phase timeline carries the
//! band's total (`requests`); this says what it is made of.

use std::cmp::Reverse;

/// The window's tally.
#[derive(Debug, Default, Clone)]
pub(super) struct RequestTally {
    /// Per kind (`SchedulerRequest::span_name`): microseconds and count.
    kinds: Vec<(&'static str, u64, u32)>,
    /// Microseconds the drains spent projecting their submits' openings
    /// (`opening_batch::project_openings`), and the drains that did.
    openings_us: u64,
    openings: u32,
}

impl RequestTally {
    /// A request of `kind` took `us`.
    pub(super) fn note(&mut self, kind: &'static str, us: u64) {
        match self.kinds.iter_mut().find(|(k, _, _)| *k == kind) {
            Some((_, t, n)) => {
                *t += us;
                *n += 1;
            }
            None => self.kinds.push((kind, us, 1)),
        }
    }

    /// A drain's openings took `us` to project.
    pub(super) fn note_openings(&mut self, us: u64) {
        self.openings_us += us;
        self.openings += 1;
    }

    /// Whether the window handled anything.
    pub(super) fn is_empty(&self) -> bool {
        self.kinds.is_empty() && self.openings == 0
    }

    /// The window as one line: the openings, then each kind by time spent,
    /// most first — `kind=total_ms/count (mean_ms)`.
    pub(super) fn summary(&self) -> String {
        let mut kinds = self.kinds.clone();
        kinds.sort_by_key(|&(_, us, _)| Reverse(us));
        let mut parts = vec![entry("openings", self.openings_us, self.openings)];
        parts.extend(kinds.iter().map(|&(k, us, n)| entry(k, us, n)));
        parts.join(" ")
    }

    /// The window's tally, leaving an empty one for the next.
    pub(super) fn take(&mut self) -> Self {
        std::mem::take(self)
    }
}

fn entry(kind: &str, us: u64, n: u32) -> String {
    let ms = us as f64 / 1000.0;
    let mean = if n == 0 { 0.0 } else { ms / n as f64 };
    format!("{kind}={ms:.1}ms/{n} ({mean:.2}ms)")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Kinds sum by name and are listed by time, most first**, after the
    /// openings, each with its mean.
    #[test]
    fn kinds_sum_and_list_by_time() {
        let mut t = RequestTally::default();
        t.note("req:submit_turn", 3_000);
        t.note("req:free_sequence", 500);
        t.note("req:submit_turn", 1_000);
        t.note_openings(2_000);
        assert_eq!(
            t.summary(),
            "openings=2.0ms/1 (2.00ms) req:submit_turn=4.0ms/2 (2.00ms) \
             req:free_sequence=0.5ms/1 (0.50ms)"
        );
    }

    /// **A taken tally starts the next window empty.**
    #[test]
    fn a_taken_tally_starts_empty() {
        let mut t = RequestTally::default();
        assert!(t.is_empty());
        t.note("req:wake", 10);
        assert!(!t.take().is_empty());
        assert!(t.is_empty());
    }
}
