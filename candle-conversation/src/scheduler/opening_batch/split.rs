//! Where one opening projection's time goes: the substrate read, the
//! projection, the event's composition, its materialized text, and the walk
//! that lays the segments out — logged per opening (debug), so a slow opening
//! names the stage that made it slow.

use std::time::Instant;

use super::SequenceId;

/// A stage of [`super::project_opening`].
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum OpeningStage {
    Read,
    Project,
    Event,
    Materialize,
    Segments,
}

const STAGES: usize = 5;

/// Each stage's microseconds, timed lap by lap.
#[derive(Debug)]
pub(super) struct OpeningSplit {
    last: Instant,
    us: [u64; STAGES],
}

impl OpeningSplit {
    pub(super) fn new() -> Self {
        Self {
            last: Instant::now(),
            us: [0; STAGES],
        }
    }

    /// `stage` ran from the last lap to now.
    pub(super) fn lap(&mut self, stage: OpeningStage) {
        let now = Instant::now();
        self.us[stage as usize] += now.saturating_duration_since(self.last).as_micros() as u64;
        self.last = now;
    }

    /// Each stage's microseconds, in stage order.
    pub(super) fn stages(&self) -> [u64; STAGES] {
        self.us
    }

    /// Log the split for the opening of `parent`: `segments` laid out over a
    /// conversation of `tokens`.
    pub(super) fn log(&self, parent: SequenceId, segments: usize, tokens: u32) {
        let [read, project, event, materialize, walk] = self.stages();
        tracing::debug!(
            target: "candle_conversation::scheduler::opening",
            slot = parent.0,
            segments,
            tokens,
            read_us = read,
            project_us = project,
            event_us = event,
            materialize_us = materialize,
            segments_us = walk,
            "opening split"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each lap is charged to its stage**, and only to it.
    #[test]
    fn each_lap_is_charged_to_its_stage() {
        let mut s = OpeningSplit::new();
        s.lap(OpeningStage::Read);
        std::thread::sleep(std::time::Duration::from_millis(3));
        s.lap(OpeningStage::Materialize);
        let [read, project, event, materialize, walk] = s.stages();
        assert!(materialize >= 3_000, "{materialize}");
        assert!(read < 3_000);
        assert_eq!((project, event, walk), (0, 0, 0));
    }
}
