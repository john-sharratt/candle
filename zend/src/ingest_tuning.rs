//! The reading passes' tunables: how many units — files, layer units, folders
//! — are read at once. Read when a pass starts its workers, and set while it
//! runs through the daemon's tuning API.
//!
//! The workers only offer width: each unit's prefills are admitted against
//! the card like any conversation's, so a wider pool queues more turns behind
//! the engine's batches rather than forcing more onto the card.

use candle_conversation::tuning::Tunable;

use crate::code_read::CODE_READ_PARALLELISM;

/// Units a reading pass works on at once.
pub static READ_WORKERS: Tunable = Tunable::new(
    "ingest.read_workers",
    "files, layer units or folders a reading pass reads at once (read when the pass starts)",
    CODE_READ_PARALLELISM as f64,
    1.0,
    256.0,
);

/// Every reading-pass tunable, in the order the API lists them.
pub static INGEST: [&Tunable; 1] = [&READ_WORKERS];
