//! The class bias as a model holds it (`docs/kv_placed_unmask.md` §9): the
//! installed class offsets on the device, each sequence's class table, and a
//! wave group's launch arguments read from both. The kernels and their launch
//! arguments are in `prefill_utils` (`AdapterLaunch`); the fit is
//! `candle-conversation`'s.
//!
//! - `tables`: each sequence's class table, as its placement declared it.
//! - `offsets_host`: fitted class offsets as the model is handed them
//!   (`docs/kv_placed_unmask_theory.md` §4), and their checks.
//! - `offsets`: the model's class offsets on the held ground, zero and bound
//!   to no launch until fitted.
//! - `wave`: one wave group's tables and class offsets, per attention layer —
//!   the launch arguments of the CUDA attention kernels.
//!
//! The device side lives on the reservation's held ground and is CUDA-only;
//! the host side is what a model of any build is handed.

#[cfg(feature = "cuda")]
mod offsets;
mod offsets_host;
#[cfg(feature = "cuda")]
mod tables;
#[cfg(feature = "cuda")]
mod wave;

#[cfg(feature = "cuda")]
pub use offsets::OffsetsBuffer;
pub use offsets_host::OffsetsHost;
#[cfg(feature = "cuda")]
pub use tables::{ClassTable, ClassTables};
#[cfg(feature = "cuda")]
pub use wave::{table_pairs, WaveAdapter};
