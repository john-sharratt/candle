//! The prefill-to-decode handoff's tunables (`docs/prefill_decode_handoff.md`):
//! which finished prefills are judged at the handoff, how often one the decode
//! floor cannot carry is checkpointed rather than handed to decode, and how
//! background work alternates between prefill and decode phases.

use super::Tunable;

/// The fewest prompt tokens a finished prefill holds before the handoff judges
/// it. A short turn's tail is too small for its checkpoint to free ground worth
/// the round trip through warm memory.
pub static LARGE_TOKENS: Tunable = Tunable::new(
    "handoff.large_tokens",
    "fewest prompt tokens a finished prefill holds before the handoff judges it",
    4096.0,
    32.0,
    1_048_576.0,
);

/// The chance a judged prefill the decode floor cannot carry is checkpointed —
/// its K/V tail moved to warm memory and its recurrent state parked — and
/// resumed when the floor holds again. At 0 every turn goes straight to
/// decode, as a turn did before the handoff judged anything.
pub static PARK_CHANCE: Tunable = Tunable::new(
    "handoff.park_chance",
    "chance a large prefill the decode floor cannot carry is checkpointed until it can",
    0.0,
    0.0,
    1.0,
);

/// The background turns a prefill phase checkpoints before the engine flips to
/// a decode phase (`docs/prefill_decode_handoff.md` §6). At 0 there are no
/// phases: background prefill and decode blend in every forward.
pub static BACKLOG_TURNS: Tunable = Tunable::new(
    "handoff.backlog_turns",
    "background turns a prefill phase checkpoints before flipping to decode; 0 blends",
    0.0,
    0.0,
    4096.0,
);

/// The background decodes at or below which a decode phase, its backlog
/// resumed, hands back to prefill.
pub static DRAIN_DECODES: Tunable = Tunable::new(
    "handoff.drain_decodes",
    "background decodes at or below which a drained decode phase flips to prefill",
    4.0,
    0.0,
    1024.0,
);

/// The longest a phase holds before it flips whatever it has reached, ms.
pub static MAX_PHASE_MS: Tunable = Tunable::new(
    "handoff.max_phase_ms",
    "longest ms a prefill or decode phase holds before it flips",
    60_000.0,
    1_000.0,
    3_600_000.0,
);

/// How long a timed prefill period holds, ms (`docs/prefill_decode_handoff.md`
/// §6.2): background work only prefills — its decode rows held out of the
/// steps while it has prompts to run, its finished turns checkpointed. With
/// [`DECODE_PERIOD_MS`] above 0 too, the phases flip on the clock alone; at 0
/// they follow the backlog.
pub static PREFILL_PERIOD_MS: Tunable = Tunable::new(
    "handoff.prefill_period_ms",
    "ms a timed prefill-only period holds; with decode_period_ms, the phases flip on the clock",
    0.0,
    0.0,
    600_000.0,
);

/// How long a timed decode period holds, ms: no new background prompt is
/// admitted, and the checkpointed backlog resumes into decode.
pub static DECODE_PERIOD_MS: Tunable = Tunable::new(
    "handoff.decode_period_ms",
    "ms a timed decode-only period holds; with prefill_period_ms, the phases flip on the clock",
    0.0,
    0.0,
    600_000.0,
);

/// Whether the periods are chosen by the engine (`docs/prefill_decode_handoff.md`
/// §6.3): at 1 the default, they start when background prompts and decodes
/// contend, are sized to the load and stop when they no longer do; at 0
/// [`PREFILL_PERIOD_MS`] and
/// [`DECODE_PERIOD_MS`] set them, or the backlog does.
pub static AUTO: Tunable = Tunable::new(
    "handoff.auto",
    "1: the engine starts, sizes and stops the prefill/decode periods; 0: the fixed periods or the backlog do",
    1.0,
    0.0,
    1.0,
);

/// The longest an automatic prefill period holds, ms — the longest a
/// background decode is held for prompts. It ends sooner once nothing is left
/// to prefill, which is what sizes it to the load.
pub static AUTO_PREFILL_MS: Tunable = Tunable::new(
    "handoff.auto_prefill_ms",
    "longest ms an automatic prefill period holds background decodes for prompts",
    2_000.0,
    100.0,
    600_000.0,
);

/// The share of an automatic cycle its prefill period takes — the share of
/// the time a background decode is held for prompts. The decode period is the
/// prefill period's `(1 − share) / share`: at 0.2, calibration's ~2 s prefill
/// periods take 8 s of decode. On BlackWorld (2026-11-29), with calibration no
/// longer reprojecting, 0.2 scored ~10% above 2/15 (prefill ~275 against
/// ~230 tok/s); 0.3 took prefill past 300 tok/s but the gap between a stream's
/// tokens past 160 ms.
pub static PREFILL_SHARE: Tunable = Tunable::new(
    "handoff.prefill_share",
    "share of an automatic cycle its prefill period takes; the decode period is the rest",
    0.2,
    0.01,
    0.9,
);

/// How long background prompts and decodes must contend while blending
/// before automatic periods start, ms.
pub static ENGAGE_MS: Tunable = Tunable::new(
    "handoff.engage_ms",
    "ms background prompts and decodes must contend while blending before automatic periods start",
    2_000.0,
    0.0,
    600_000.0,
);

/// Whether the engine chooses the periods.
pub fn auto_periods() -> bool {
    AUTO.get() >= 0.5
}

/// The fixed periods, prefill then decode, ms — `None` unless both are set.
pub fn timed_periods() -> Option<(u64, u64)> {
    let ms = |t: &Tunable| t.get().max(0.0) as u64;
    let (prefill, decode) = (ms(&PREFILL_PERIOD_MS), ms(&DECODE_PERIOD_MS));
    (prefill > 0 && decode > 0).then_some((prefill, decode))
}

/// Every handoff tunable, for the tuning API's listing.
pub static HANDOFF: [&Tunable; 11] = [
    &LARGE_TOKENS,
    &PARK_CHANCE,
    &BACKLOG_TURNS,
    &DRAIN_DECODES,
    &MAX_PHASE_MS,
    &PREFILL_PERIOD_MS,
    &DECODE_PERIOD_MS,
    &AUTO,
    &AUTO_PREFILL_MS,
    &PREFILL_SHARE,
    &ENGAGE_MS,
];
