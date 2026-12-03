//! A condition held over time: a fault only when it lasts past its bound,
//! told once, when it ends, with its start and its length.

use chrono::{DateTime, Local};

use super::phase::Phase;

/// A run of steps a condition held for.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Span {
    pub from: DateTime<Local>,
    pub phase: Phase,
    pub ms: f64,
}

/// A condition's current run.
#[derive(Debug, Clone, Default)]
pub struct Episode {
    open: Option<Span>,
}

impl Episode {
    /// One step of `step_ms` at `at`: `on` when the condition holds. When a
    /// run ends having lasted past `over_ms`, the run.
    pub fn step(
        &mut self,
        on: bool,
        at: DateTime<Local>,
        phase: Phase,
        step_ms: f64,
        over_ms: f64,
    ) -> Option<Span> {
        match (on, self.open.as_mut()) {
            (true, Some(s)) => {
                s.ms += step_ms;
                None
            }
            (true, None) => {
                self.open = Some(Span {
                    from: at,
                    phase,
                    ms: step_ms,
                });
                None
            }
            (false, _) => self.close(over_ms),
        }
    }

    /// The run ended where it stands — the night over, or what it was of
    /// changed.
    pub fn close(&mut self, over_ms: f64) -> Option<Span> {
        self.open.take().filter(|s| s.ms > over_ms)
    }

    pub fn running(&self) -> bool {
        self.open.is_some()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::TimeZone;

    #[test]
    fn a_run_past_its_bound_is_told_once_when_it_ends() {
        let t = Local.timestamp_opt(1_000_000, 0).unwrap();
        let mut e = Episode::default();
        assert_eq!(e.step(true, t, Phase::DuringParty, 5.0, 12.0), None);
        assert_eq!(e.step(true, t, Phase::DuringParty, 5.0, 12.0), None);
        assert_eq!(
            e.step(false, t, Phase::DuringParty, 5.0, 12.0),
            None,
            "10 ms"
        );
        for _ in 0..3 {
            e.step(true, t, Phase::WindDown, 5.0, 12.0);
        }
        assert!(e.running());
        assert_eq!(
            e.step(false, t, Phase::End, 5.0, 12.0),
            Some(Span {
                from: t,
                phase: Phase::WindDown,
                ms: 15.0
            })
        );
        assert_eq!(e.close(12.0), None);
    }
}
