//! Where one projection's time goes, step by step — logged per projection
//! (debug), so a slow projection names the step that made it slow.

use std::time::Instant;

use crate::projection::ProjectionTarget;

/// The pipeline's steps, in the order they run.
pub(super) const STEPS: [&str; 8] = [
    "score",
    "working_set",
    "group_filter",
    "system_prompt",
    "files",
    "budget",
    "fill",
    "emit",
];

/// Each step's microseconds, timed lap by lap.
#[derive(Debug)]
pub(super) struct StepSplit {
    last: Instant,
    us: [u64; STEPS.len()],
}

impl StepSplit {
    pub(super) fn new() -> Self {
        Self {
            last: Instant::now(),
            us: [0; STEPS.len()],
        }
    }

    /// Step `i` of [`STEPS`] ran from the last lap to now.
    pub(super) fn lap(&mut self, i: usize) {
        let now = Instant::now();
        self.us[i] += now.saturating_duration_since(self.last).as_micros() as u64;
        self.last = now;
    }

    /// Log the split of `target`'s projection.
    pub(super) fn log(&self, target: ProjectionTarget) {
        tracing::debug!(
            target: "candle_conversation::projection::split",
            timeline = target.timeline.raw(),
            "projection split: {}",
            self.summary()
        );
    }

    /// The split as `step=us` pairs, in step order.
    pub(super) fn summary(&self) -> String {
        STEPS
            .iter()
            .zip(self.us)
            .map(|(name, us)| format!("{name}={us}"))
            .collect::<Vec<_>>()
            .join(" ")
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each lap is charged to its step**, and the summary names every step
    /// in order.
    #[test]
    fn each_lap_is_charged_to_its_step() {
        let mut s = StepSplit::new();
        std::thread::sleep(std::time::Duration::from_millis(2));
        s.lap(4);
        let summary = s.summary();
        assert!(summary.starts_with("score=0 working_set=0 group_filter=0 system_prompt=0 files="));
        let files: u64 = summary
            .split(' ')
            .find_map(|p| p.strip_prefix("files="))
            .unwrap()
            .parse()
            .unwrap();
        assert!(files >= 2_000, "{files}");
    }
}
