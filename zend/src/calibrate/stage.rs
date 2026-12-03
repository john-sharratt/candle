//! Where each calibration worker stands, for `/v1/status`.
//!
//! A pass's workers wait at several gates before a file is calibrated — a
//! file of the pass, a draft permit, a failure's cooldown, the cluster's
//! lease — and then draft, think and seal. When the pass stops moving, the
//! status says at which of them, and on which file, each worker waits and
//! since when: a stall then names its step instead of leaving only a counter
//! that does not move.

use std::sync::Mutex;
use std::thread::{self, ThreadId};
use std::time::Instant;

use serde::Serialize;

/// A step a worker can be at.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Stage {
    /// Waiting for a file of the pass to be let in.
    File,
    /// Waiting for a draft permit.
    Permit,
    /// Waiting out a failure's cooldown.
    Cooldown,
    /// Asking the cluster for the file's lease.
    Lease,
    /// Drafting a section's questions.
    Draft,
    /// Thinking about each question.
    Think,
    /// Sealing the section's calibration.
    Seal,
}

/// One worker's place: its step, since when, and the file it is on.
#[derive(Debug, Clone, PartialEq, Eq)]
struct Place {
    stage: Stage,
    since: Instant,
    subject: String,
}

/// One worker's place as the status shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct WorkerView {
    pub stage: Stage,
    /// Whole seconds at this step.
    pub secs: u64,
    /// The file, empty before a worker has one.
    pub subject: String,
}

/// Every worker's place, by its thread — a pass holds a few dozen at most.
#[derive(Debug, Default)]
pub struct Board {
    places: Mutex<Vec<(ThreadId, Place)>>,
}

static BOARD: Board = Board::new();

impl Board {
    pub const fn new() -> Self {
        Self {
            places: Mutex::new(Vec::new()),
        }
    }

    /// The calling worker is at `stage` on `subject` from `now`.
    fn at(&self, stage: Stage, subject: &str, now: Instant) {
        let place = Place {
            stage,
            since: now,
            subject: subject.to_string(),
        };
        let me = thread::current().id();
        let mut places = self.places.lock().unwrap_or_else(|e| e.into_inner());
        match places.iter_mut().find(|(t, _)| *t == me) {
            Some((_, p)) => *p = place,
            None => places.push((me, place)),
        }
    }

    /// Every worker has left the pass.
    fn clear(&self) {
        self.places
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .clear();
    }

    /// Every worker's place at `now`, the longest at its step first.
    fn view(&self, now: Instant) -> Vec<WorkerView> {
        let places = self.places.lock().unwrap_or_else(|e| e.into_inner());
        let mut out: Vec<WorkerView> = places
            .iter()
            .map(|(_, p)| WorkerView {
                stage: p.stage,
                secs: now.saturating_duration_since(p.since).as_secs(),
                subject: p.subject.clone(),
            })
            .collect();
        out.sort_by(|a, b| b.secs.cmp(&a.secs).then(a.subject.cmp(&b.subject)));
        out
    }
}

/// The calling worker is at `stage` on `subject` — on the board from its
/// first mark until the pass clears it.
pub fn at(stage: Stage, subject: &str) {
    BOARD.at(stage, subject, Instant::now());
}

/// The pass's workers have all ended: the board is empty until the next.
pub fn clear() {
    BOARD.clear();
}

/// Every calibration worker's place now, the longest at its step first.
pub fn workers() -> Vec<WorkerView> {
    BOARD.view(Instant::now())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::Duration;

    /// **Each worker shows its own step, the longest at it first; a worker's
    /// next mark replaces its last; the pass's end clears them all.**
    #[test]
    fn each_worker_shows_its_own_step_until_the_pass_clears_them() {
        let board = Board::new();
        let t0 = Instant::now();
        board.at(Stage::Lease, "candle/a.rs", t0);
        thread::scope(|s| {
            s.spawn(|| board.at(Stage::Draft, "candle/b.rs", t0 + Duration::from_secs(5)));
        });
        let at = |secs: u64| t0 + Duration::from_secs(secs);
        assert_eq!(
            board.view(at(70)),
            vec![
                WorkerView {
                    stage: Stage::Lease,
                    secs: 70,
                    subject: "candle/a.rs".into()
                },
                WorkerView {
                    stage: Stage::Draft,
                    secs: 65,
                    subject: "candle/b.rs".into()
                },
            ]
        );
        board.at(Stage::Seal, "candle/a.rs", at(71));
        let view = board.view(at(72));
        assert_eq!(view.len(), 2, "one place a worker");
        assert_eq!(
            view[1],
            WorkerView {
                stage: Stage::Seal,
                secs: 1,
                subject: "candle/a.rs".into()
            }
        );
        board.clear();
        assert!(board.view(at(80)).is_empty());
    }

    /// **The board's view serialises as the status shows it**: the step's
    /// name, whole seconds and the file.
    #[test]
    fn a_workers_place_serialises_as_the_status_shows_it() {
        let v = WorkerView {
            stage: Stage::Cooldown,
            secs: 12,
            subject: "candle/x.md".into(),
        };
        assert_eq!(
            serde_json::to_string(&v).unwrap(),
            r#"{"stage":"cooldown","secs":12,"subject":"candle/x.md"}"#
        );
    }
}
