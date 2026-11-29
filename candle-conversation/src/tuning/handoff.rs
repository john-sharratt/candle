//! The prefill-to-decode handoff's tunables (`docs/prefill_decode_handoff.md`):
//! which finished prefills are judged at the handoff, and how often one the
//! decode floor cannot carry is checkpointed rather than handed to decode.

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

/// Every handoff tunable, for the tuning API's listing.
pub static HANDOFF: [&Tunable; 2] = [&LARGE_TOKENS, &PARK_CHANCE];
