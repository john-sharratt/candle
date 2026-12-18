//! What admission and the background phases are doing, for `/v1/status`.
//!
//! A card whose prompts stall is told apart from one whose prompts are turned
//! away only by what admission saw, and that was in no reading a member gives:
//! the phases' flips and every refusal are logged at `debug`, and a member
//! logging at `info` — WhiteWorld — showed a 14,500-token draft declared
//! stalled after 60 s with nothing to say whether the prefill period ever came
//! or which rule turned it away (2026-12-17). So the scheduler publishes, at
//! the wave window's cadence, the phase it stands in, what waits and for how
//! long, and admission's verdicts since it started, counted by the rule that
//! gave them; the zend tenant puts it in its line of `/v1/status`. Nothing is
//! logged: a reader diffs two readings' counts for a window of its own.

use std::sync::Arc;
use std::time::Instant;

use arc_swap::ArcSwapOption;
use serde::Serialize;

use super::admit::rate::TradeWindow;

/// Admission's verdicts on offers, counted by what decided them.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Verdicts {
    /// Offers admitted.
    pub admitted: u64,
    /// Refused: residency would fall under a floor.
    pub floor: u64,
    /// Refused: the row or decode cap.
    pub cap: u64,
    /// Refused: the wave's rate would fall, or not rise enough.
    pub rate: u64,
    /// Refused: the wave had latched full on an earlier refusal.
    pub full: u64,
}

impl Verdicts {
    /// Add one wave window's trades.
    pub(super) fn add(&mut self, w: &TradeWindow) {
        self.admitted += w.offers_admitted;
        self.floor += w.refused_floor;
        self.cap += w.refused_cap;
        self.rate += w.refused_rate;
        self.full += w.refused_full;
    }
}

/// The oldest of some turns, and how many tokens it is.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Serialize)]
pub struct Oldest {
    /// How many there are.
    pub count: usize,
    /// How long the oldest has stood, ms; 0 with none.
    pub oldest_ms: u64,
    /// The oldest one's tokens: a waiting turn's projected context, a
    /// prefilling turn's prompt.
    pub oldest_tokens: usize,
}

impl Oldest {
    /// Of `turns`, each `(since, tokens)`, at `now`.
    pub(super) fn of(turns: impl Iterator<Item = (Instant, usize)>, now: Instant) -> Self {
        let mut out = Oldest::default();
        let mut first: Option<Instant> = None;
        for (since, tokens) in turns {
            out.count += 1;
            if first.is_none_or(|f| since < f) {
                first = Some(since);
                out.oldest_tokens = tokens;
            }
        }
        out.oldest_ms = first.map_or(0, |f| now.saturating_duration_since(f).as_millis() as u64);
        out
    }
}

/// The background phase as it stands (`prefill::handoff`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize)]
pub struct PhaseState {
    /// `blend`, `prefill` or `decode`.
    pub phase: &'static str,
    /// How long it has held, ms.
    pub held_ms: u64,
    /// Whether the engine is cycling the periods itself (`handoff.auto`).
    pub cycling: bool,
    /// The periods it cycles on, prefill then decode, ms.
    pub periods_ms: Option<[u64; 2]>,
    /// Background turns checkpointed, waiting for a decode period.
    pub parked: usize,
    /// Background turns decoding.
    pub background_decodes: usize,
}

/// What admission and the phases are doing.
#[derive(Clone, Copy, Debug, PartialEq, Serialize)]
pub struct AdmissionView {
    pub phase: PhaseState,
    /// Turns decoding, every band.
    pub decodes: usize,
    /// The most background decodes checkpointed turns resume into
    /// (`handoff::decode_ceiling`), and whether the expert cache missed in
    /// the last window — what lowers it under the decode width.
    pub decode_ceiling: usize,
    pub experts_missed: bool,
    /// Turns waiting to be admitted: queued, or submitted and not yet carved.
    pub waiting: Oldest,
    /// Turns admitted and still prefilling.
    pub prefilling: Oldest,
    /// How long one prefill cohort takes here, as measured, ms.
    pub sweep_ms: Option<u64>,
    /// Whether this card streams its experts: every prefill is held to the
    /// decode floor.
    pub streams_experts: bool,
    /// Admission's verdicts since the scheduler started.
    pub verdicts: Verdicts,
}

/// The newest view, and when it was published.
static VIEW: ArcSwapOption<(Instant, AdmissionView)> = ArcSwapOption::const_empty();

/// Publish `view` as the newest.
pub(super) fn publish(view: AdmissionView) {
    VIEW.store(Some(Arc::new((Instant::now(), view))));
}

/// The newest view and its age in seconds; `None` before the first.
pub fn admission_view() -> Option<(AdmissionView, f64)> {
    let (at, view) = *VIEW.load_full()?;
    Some((view, at.elapsed().as_secs_f64()))
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use serde_json::json;

    use super::*;

    /// **The verdicts sum the windows by rule**, and keep nothing a window did
    /// not count.
    #[test]
    fn the_verdicts_sum_the_windows_by_rule() {
        let mut v = Verdicts::default();
        let w = TradeWindow {
            offers_admitted: 3,
            refused_floor: 7,
            refused_cap: 1,
            refused_rate: 2,
            refused_full: 5,
            judged: 99,
            ..TradeWindow::default()
        };
        v.add(&w);
        v.add(&w);
        assert_eq!(
            v,
            Verdicts {
                admitted: 6,
                floor: 14,
                cap: 2,
                rate: 4,
                full: 10,
            }
        );
    }

    /// **The oldest is the earliest, with its own tokens**; none is zero.
    #[test]
    fn the_oldest_is_the_earliest_with_its_tokens() {
        let now = Instant::now();
        let at = |s: u64| now - Duration::from_secs(s);
        let o = Oldest::of(
            [(at(5), 100), (at(52), 14_500), (at(9), 300)].into_iter(),
            now,
        );
        assert_eq!(
            o,
            Oldest {
                count: 3,
                oldest_ms: 52_000,
                oldest_tokens: 14_500,
            }
        );
        assert_eq!(Oldest::of(std::iter::empty(), now), Oldest::default());
    }

    /// **The view reads as the status line carries it.**
    #[test]
    fn the_view_reads_as_the_status_line_carries_it() {
        let view = AdmissionView {
            phase: PhaseState {
                phase: "prefill",
                held_ms: 1_200,
                cycling: true,
                periods_ms: Some([2_000, 8_000]),
                parked: 4,
                background_decodes: 58,
            },
            decodes: 58,
            decode_ceiling: 28,
            experts_missed: true,
            waiting: Oldest {
                count: 2,
                oldest_ms: 52_000,
                oldest_tokens: 14_500,
            },
            prefilling: Oldest::default(),
            sweep_ms: Some(61_000),
            streams_experts: true,
            verdicts: Verdicts {
                admitted: 10,
                floor: 40,
                cap: 0,
                rate: 3,
                full: 1,
            },
        };
        assert_eq!(
            serde_json::to_value(view).unwrap(),
            json!({
                "phase": {"phase": "prefill", "held_ms": 1200, "cycling": true,
                          "periods_ms": [2000, 8000], "parked": 4, "background_decodes": 58},
                "decodes": 58,
                "decode_ceiling": 28,
                "experts_missed": true,
                "waiting": {"count": 2, "oldest_ms": 52000, "oldest_tokens": 14500},
                "prefilling": {"count": 0, "oldest_ms": 0, "oldest_tokens": 0},
                "sweep_ms": 61000,
                "streams_experts": true,
                "verdicts": {"admitted": 10, "floor": 40, "cap": 0, "rate": 3, "full": 1},
            })
        );
    }
}
