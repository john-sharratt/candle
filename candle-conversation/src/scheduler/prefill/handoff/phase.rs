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
//! timed prefill period is prefill only and checkpoints nothing: while a
//! background prompt prefills, background decode rows — those its finished
//! turns joined among them — are held out of the steps, which then run as
//! prefill waves (`holds_background_decodes`).
//!
//! **Neither phase touches `High` or `Urgent` work.** Its prompts are admitted
//! in every phase, its decodes ride every forward, and none of its turns is ever
//! checkpointed — the forward an urgent prefill rides is blended or prefill, and
//! the one an urgent decode rides is blended or decode, never one that waits.

use std::time::Instant;

use super::*;
use crate::tuning::handoff::{timed_periods, BACKLOG_TURNS, DRAIN_DECODES, MAX_PHASE_MS};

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
    /// How long the phase has held, ms.
    pub(super) held_ms: u64,
    /// The timed periods, prefill then decode, ms (`timed_periods`).
    pub(super) timed: Option<(u64, u64)>,
}

/// The phase after `phase`, given `i`.
pub(super) fn next_phase(phase: Phase, i: PhaseInputs) -> Phase {
    // A timed period holds at most its time: one with nothing left to run in
    // it ends then, rather than hold the other half back for nothing.
    if let Some((prefill_ms, decode_ms)) = i.timed {
        return match phase {
            Phase::Blend => Phase::Prefill,
            Phase::Prefill if i.held_ms >= prefill_ms || !i.prefill_work => Phase::Decode,
            Phase::Decode if i.held_ms >= decode_ms || (i.parked == 0 && i.decodes == 0) => {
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

/// Whether `phase` checkpoints every background turn that finishes its
/// prefill: a backlog's prefill phase does, building the backlog its decode
/// phase runs; a timed prefill period does not, holding the turn's decode rows
/// out of the steps instead.
pub(super) fn phase_checkpoints(phase: Phase, timed: bool) -> bool {
    phase == Phase::Prefill && !timed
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
        let inputs = PhaseInputs {
            backlog_target: BACKLOG_TURNS.count(),
            drain_decodes: DRAIN_DECODES.count(),
            max_ms: MAX_PHASE_MS.get().max(0.0) as u64,
            parked: self.parked_turns.len(),
            decodes: self.background_decodes(),
            prefill_work: self.background_prefill_work(),
            held_ms: self.background_phase.since.elapsed().as_millis() as u64,
            timed: timed_periods(),
        };
        let next = next_phase(self.background_phase.phase, inputs);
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

    /// Whether admission holds background prompts back now: in a decode phase,
    /// and while blending, whenever a checkpointed turn waits — a prompt
    /// already paid for is finished before another background one is begun.
    pub(in crate::scheduler) fn holds_background_admission(&self) -> bool {
        match self.background_phase.phase {
            Phase::Prefill => false,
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
            timed_periods().is_some(),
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
