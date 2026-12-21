//! The reading calibration (`docs/kv_placed_unmask.md` §12): the reading
//! cascade — what corrects a reading slot's placed sections at its first KV
//! layer — fitted over the knowledge base once the questions' calibration has
//! drained, stored for the model's trunk and the frame the knowledge base is
//! addressed behind, and installed by every member.
//!
//! - `phase`: when the pass may go.
//! - `progress`: the draws a running pass has made, for the status's bar.
//! - `record`: the stored cascade and the last pass's attempt.

pub mod phase;
pub mod progress;
pub mod record;

use candle_conversation::reading_cascade::CascadeConfig;

/// Draws the pass fits the cascade on.
pub const FIT_DRAWS: usize = 36;

/// Draws, apart from those, that choose its ridge and score it.
pub const HELD_DRAWS: usize = 12;

/// The cascade the pass fits (`docs/kv_placed_unmask.md` §11.4): twelve
/// context directions, the whole prefix read at a decay of 0.7 a section,
/// each row's section predecessors at 0.98 a row, ten depth bands.
pub fn cascade_config() -> CascadeConfig {
    CascadeConfig {
        rank: 12,
        bounds: vec![4, 16, 32, 64, 128, 256, 512, 1024, 2048],
        decay: 0.7,
        intra: 0.98,
    }
}
