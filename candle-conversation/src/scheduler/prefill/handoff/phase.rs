//! Background phases (`docs/prefill_decode_handoff.md` §6): background work —
//! every band below `High` — alternates between a prefill phase and a decode
//! phase instead of blending both in every forward.
//!
//! In a **prefill phase** background prompts are admitted and run, and every
//! background turn that finishes its prefill is checkpointed rather than handed
//! to decode, so the backlog it builds holds warm memory, not the card. Once the
//! backlog reaches `handoff.backlog_turns`, or nothing is left to prefill, the
//! engine flips to a **decode phase**: no new background prompt is admitted, and
//! the backlog resumes into decode. Once it has resumed and the background
//! decodes have drained to `handoff.drain_decodes`, the engine flips back. No
//! phase holds longer than `handoff.max_phase_ms`. At a backlog of 0 there are no
//! phases, and background prefill and decode blend as the airtime split decides.
//!
//! **Timed periods** (`handoff.prefill_period_ms`, `handoff.decode_period_ms`,
//! both above 0) flip the phases on the clock, whatever the backlog — sooner
//! only when the period has nothing left to run. A
//! timed prefill period is prefill only: it checkpoints every background turn
//! that finishes, and while a background prompt prefills the background decode
//! rows still on the card are held out of the steps, which then run as prefill
//! waves (`holds_background_decodes`).
//!
//! **Neither phase touches `High` or `Urgent` work.** Its prompts are admitted
//! in every phase, its decodes ride every forward, and none of its turns is ever
//! checkpointed — the forward an urgent prefill rides is blended or prefill, and
//! the one an urgent decode rides is blended or decode, never one that waits.

use std::time::{Duration, Instant};

use super::auto::{contends, decode_period, disengages, prefill_period};
use super::*;
use crate::scheduler::admission_view::PhaseState;
use crate::scheduler::prefill::rate_model::RATES_LOG_EVERY;
use crate::tuning::handoff::{
    auto_periods, timed_periods, AUTO_PREFILL_MS, BACKLOG_TURNS, DRAIN_DECODES, ENGAGE_MS,
    MAX_PHASE_MS, PREFILL_SHARE,
};

/// Which half of background work the engine is running.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(in crate::scheduler) enum Phase {
    /// Both, in every forward, as the airtime split decides.
    Blend,
    /// Background prompts; their finished turns are checkpointed.
    Prefill,
    /// The checkpointed backlog, resumed into decode; no new background prompt.
    Decode,
}

/// What a phase's next step is decided from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub(super) struct PhaseInputs {
    /// `handoff.backlog_turns`.
    pub(super) backlog_target: usize,
    /// `handoff.drain_decodes`.
    pub(super) drain_decodes: usize,
    /// `handoff.max_phase_ms`.
    pub(super) max_ms: u64,
    /// Background turns checkpointed now.
    pub(super) parked: usize,
    /// Background turns decoding now.
    pub(super) decodes: usize,
    /// Whether any background prompt is queued, waiting or prefilling.
    pub(super) prefill_work: bool,
    /// Whether a background prompt is prefilling now: admitted, not finished.
    pub(super) prefilling: bool,
    /// Whether a timed prefill period finishes what it admitted before it
    /// ends ([`finishes_admitted`]): while the card's expert cache misses.
    pub(super) finishes: bool,
    /// The background decodes below which a timed decode period refills
    /// ([`refills`]) — [`refill_below`] — or `None` on a card whose cache
    /// misses nothing.
    pub(super) refill_below: Option<usize>,
    /// How long the phase has held, ms.
    pub(super) held_ms: u64,
    /// The timed periods, prefill then decode, ms — fixed (`timed_periods`) or
    /// the engine's (`auto`).
    pub(super) timed: Option<(u64, u64)>,
    /// Whether an `Urgent` turn is queued, prefilling or decoding.
    pub(super) urgent: bool,
}

/// The phase after `phase`, given `i`.
pub(super) fn next_phase(phase: Phase, i: PhaseInputs) -> Phase {
    // **An `Urgent` turn ignores the forward mode.** While a person waits on
    // one, the engine blends — the forwards it rides are the ones it would
    // ride with no phases at all — and the phases pick up again after it.
    if i.urgent {
        return Phase::Blend;
    }
    // A timed period holds at most its time: one with nothing left to run in
    // it ends then, rather than hold the other half back for nothing.
    if let Some((prefill_ms, decode_ms)) = i.timed {
        return match phase {
            Phase::Blend => Phase::Prefill,
            Phase::Prefill
                if (i.held_ms >= prefill_ms && !finishes_admitted(i)) || !i.prefill_work =>
            {
                Phase::Decode
            }
            Phase::Decode
                if i.held_ms >= decode_ms
                    || (i.parked == 0 && i.decodes == 0)
                    || refills(i, prefill_ms) =>
            {
                Phase::Prefill
            }
            held => held,
        };
    }
    if i.backlog_target == 0 {
        return Phase::Blend;
    }
    let expired = i.held_ms >= i.max_ms;
    match phase {
        Phase::Blend => Phase::Prefill,
        Phase::Prefill if i.parked >= i.backlog_target || !i.prefill_work || expired => {
            Phase::Decode
        }
        Phase::Decode if (i.parked == 0 && i.decodes <= i.drain_decodes) || expired => {
            Phase::Prefill
        }
        held => held,
    }
}

/// Whether a timed prefill period past its time holds on to finish the
/// prompts it admitted: it [`PhaseInputs::finishes`], one is still
/// prefilling, and the phase has not held `max_ms`. It admits nothing more
/// meanwhile (`Scheduler::holds_background_admission`).
///
/// **A cohort that straddles into the decode period crawls there.** Its rows
/// ride decode steps a share at a time, and on a card whose cache misses a
/// decode step is slow: on WhiteWorld (2026-12-17) a cohort admitted late in a
/// 7 s prefill period stood 72 s through the 17 s decode period after it and
/// its turns were declared stalled — and the sweep it was measured at, wall
/// time, sized the next prefill period longer still. A card whose cache holds
/// every expert decodes fast enough that the straddle costs nothing, and its
/// periods end on the clock as before.
pub(super) fn finishes_admitted(i: PhaseInputs) -> bool {
    i.finishes && i.prefilling && i.held_ms < i.max_ms
}

/// The background decodes below which a timed decode period refills, while
/// the card's expert cache has `missed`: half the width it has measured
/// stepping the most decodes a second (`best`,
/// `step_census::WidthSteps::best_width`). `None` on a card that misses
/// nothing, or before a width is measured.
pub(super) fn refill_below(best: Option<usize>, missed: bool) -> Option<usize> {
    best.filter(|_| missed).map(|b| b / 2)
}

/// Whether a timed decode period ends before its time to refill: its
/// background decodes have drained below [`PhaseInputs::refill_below`],
/// nothing is left checkpointed to resume, prompts wait, and it has held at
/// least as long as a prefill period (`prefill_ms`), so decode keeps half
/// the cycle at the least.
///
/// **A drained decode period steps a fraction of what the card can.** Decode
/// periods are sized to keep prefill a share of the cycle, and the turns in
/// them finish as they go; on WhiteWorld (2026-12-18) a 14.6 s period drained
/// 22 decodes to 4 while 69 prompts waited behind it — 22 stepped in 186 ms,
/// 118 a second, and 4 in 64 ms, 62 a second. A card whose cache misses
/// nothing keeps its periods on the clock.
pub(super) fn refills(i: PhaseInputs, prefill_ms: u64) -> bool {
    i.refill_below.is_some_and(|below| {
        i.decodes < below && i.parked == 0 && i.prefill_work && i.held_ms >= prefill_ms
    })
}

/// Whether a step holds background decode rows out, in `phase`: only in a
/// timed prefill period with a background prompt prefilling.
pub(super) fn holds_decodes(phase: Phase, timed: bool, prefilling: bool) -> bool {
    timed && phase == Phase::Prefill && prefilling
}

/// Whether `band` is background work the phases govern: below `High`.
pub(in crate::scheduler) fn is_background(band: DecodePriority) -> bool {
    rank(band) < rank(DecodePriority::High)
}

/// The phase and when it began.
#[derive(Clone, Copy, Debug)]
pub(in crate::scheduler) struct PhaseClock {
    pub(in crate::scheduler) phase: Phase,
    since: Instant,
}

impl PhaseClock {
    pub(in crate::scheduler) fn new() -> Self {
        Self {
            phase: Phase::Blend,
            since: Instant::now(),
        }
    }
}

impl Scheduler {
    /// Step the background phase from what the engine holds now.
    pub(in crate::scheduler) fn step_phase(&mut self) {
        let urgent = self.urgent_in_flight();
        let prefill_work = self.background_prefill_work();
        let decodes = self.background_decodes();
        let auto = auto_periods();
        if !auto && self.auto_periods.engaged {
            self.auto_periods.disengage();
        }
        // Automatic periods start once background prompts and decodes have
        // contended for the engage time while blending.
        if auto
            && !urgent
            && !self.auto_periods.engaged
            && self.background_phase.phase == Phase::Blend
        {
            let engage = Duration::from_secs_f64(ENGAGE_MS.get().max(0.0) / 1000.0);
            if self
                .auto_periods
                .engages(contends(prefill_work, decodes), Instant::now(), engage)
            {
                self.auto_periods.engage();
                tracing::debug!(
                    target: "candle_conversation::scheduler::handoff",
                    decodes,
                    "auto periods: start, background prompts beside background decodes"
                );
            }
        }
        let inputs = PhaseInputs {
            backlog_target: BACKLOG_TURNS.count(),
            drain_decodes: DRAIN_DECODES.count(),
            max_ms: MAX_PHASE_MS.get().max(0.0) as u64,
            parked: self.parked_turns.len(),
            decodes,
            prefill_work,
            prefilling: self.background_prefills_running(),
            finishes: self.experts_missed,
            refill_below: refill_below(
                self.width_steps.best_width(Instant::now(), RATES_LOG_EVERY),
                self.experts_missed,
            ),
            held_ms: self.background_phase.since.elapsed().as_millis() as u64,
            timed: self.periods(),
            urgent,
        };
        let mut next = next_phase(self.background_phase.phase, inputs);
        if auto && self.auto_periods.engaged {
            next = self.step_auto(self.background_phase.phase, next, inputs);
        }
        if next != self.background_phase.phase {
            note("background phase", || {
                format!(
                    "{:?} -> {next:?} after {} ms: parked={} decodes={} prefill_work={}",
                    self.background_phase.phase,
                    inputs.held_ms,
                    inputs.parked,
                    inputs.decodes,
                    inputs.prefill_work
                )
            });
            self.background_phase = PhaseClock {
                phase: next,
                since: Instant::now(),
            };
            // What the new phase admits is offered at the next pass.
            self.settled_since_admit = true;
        }
    }

    /// The periods background work cycles on now, prefill then decode, ms:
    /// the engine's while it is cycling (`handoff.auto`), the fixed ones
    /// otherwise.
    fn periods(&self) -> Option<(u64, u64)> {
        if !auto_periods() {
            return timed_periods();
        }
        self.auto_periods.engaged.then(|| {
            (
                prefill_period(
                    AUTO_PREFILL_MS.get().max(0.0) as u64,
                    self.sweep_forecast
                        .sweep_secs()
                        .map(|s| (s * 1e3).round() as u64),
                    MAX_PHASE_MS.get().max(0.0) as u64,
                ),
                self.auto_periods.decode_ms,
            )
        })
    }

    /// The automatic periods at a phase step from `phase` to `next`: a
    /// prefill period's end sizes the decode period after it, and a decode
    /// period's end that leaves everything fitting stops the cycling.
    fn step_auto(&mut self, phase: Phase, next: Phase, i: PhaseInputs) -> Phase {
        match (phase, next) {
            (Phase::Prefill, Phase::Decode) => {
                let auto = &mut self.auto_periods;
                auto.decode_ms = decode_period(i.held_ms, PREFILL_SHARE.get(), i.max_ms);
                tracing::debug!(
                    target: "candle_conversation::scheduler::handoff",
                    prefill_ms = i.held_ms,
                    parked = i.parked,
                    decode_ms = auto.decode_ms,
                    "auto periods: the decode period"
                );
                next
            }
            (Phase::Decode, Phase::Prefill) if disengages(i.parked, i.prefill_work) => {
                self.auto_periods.disengage();
                tracing::debug!(
                    target: "candle_conversation::scheduler::handoff",
                    "auto periods: stop, nothing checkpointed and nothing to prefill"
                );
                Phase::Blend
            }
            _ => next,
        }
    }

    /// The background phase as it stands, for `/v1/status`
    /// (`admission_view`).
    pub(in crate::scheduler) fn phase_state(&self) -> PhaseState {
        PhaseState {
            phase: match self.background_phase.phase {
                Phase::Blend => "blend",
                Phase::Prefill => "prefill",
                Phase::Decode => "decode",
            },
            held_ms: self.background_phase.since.elapsed().as_millis() as u64,
            cycling: self.auto_periods.engaged,
            periods_ms: self.periods().map(|(p, d)| [p, d]),
            parked: self.parked_turns.len(),
            background_decodes: self.background_decodes(),
        }
    }

    /// Whether an `Urgent` turn is queued, prefilling or decoding: a person
    /// waits on it, and the forward mode steps aside for it.
    fn urgent_in_flight(&self) -> bool {
        let urgent = |id: SequenceId| self.decode_priority_or_high(id) == DecodePriority::Urgent;
        self.an_urgent_prompt_prefills()
            || self
                .active_decodes
                .iter()
                .any(|(&id, s)| !s.finished && urgent(id))
            || self.pending_submits.iter().any(|p| urgent(p.parent()))
    }

    /// Whether admission holds background prompts back now: in a decode phase,
    /// in a timed prefill period past its time — finishing what it admitted
    /// ([`finishes_admitted`]) — and while blending, whenever a checkpointed
    /// turn waits: a prompt already paid for is finished before another
    /// background one is begun.
    pub(in crate::scheduler) fn holds_background_admission(&self) -> bool {
        match self.background_phase.phase {
            Phase::Prefill => self.periods().is_some_and(|(prefill_ms, _)| {
                self.background_phase.since.elapsed().as_millis() as u64 >= prefill_ms
            }),
            Phase::Decode => true,
            Phase::Blend => !self.parked_turns.is_empty(),
        }
    }

    /// Whether the decode step holds background rows out now: in a timed
    /// prefill period, while a background prompt is prefilling. With none
    /// running — none left, or none admitted yet — the rows ride rather than
    /// leave a step with nothing in it.
    pub(in crate::scheduler) fn holds_background_decodes(&self) -> bool {
        holds_decodes(
            self.background_phase.phase,
            self.periods().is_some(),
            self.background_prefills_running(),
        )
    }

    /// Whether a background prompt is prefilling now.
    fn background_prefills_running(&self) -> bool {
        self.active_prefills.iter().any(|p| {
            p.finished.is_none()
                && p.error.is_none()
                && is_background(self.decode_priority_or_high(p.work.sequence_id))
        })
    }

    /// Background turns decoding now.
    fn background_decodes(&self) -> usize {
        self.active_decodes
            .keys()
            .filter(|&&id| is_background(self.decode_priority_or_high(id)))
            .count()
    }

    /// Whether any background prompt is queued, waiting to be admitted, or
    /// still prefilling.
    fn background_prefill_work(&self) -> bool {
        let bg = |id: SequenceId| is_background(self.decode_priority_or_high(id));
        self.prefill_queue.iter().any(|w| bg(w.sequence_id))
            || self.pending_submits.iter().any(|p| bg(p.parent()))
            || self
                .active_prefills
                .iter()
                .any(|p| p.finished.is_none() && p.error.is_none() && bg(p.work.sequence_id))
    }
}
