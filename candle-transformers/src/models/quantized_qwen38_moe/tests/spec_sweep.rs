//! **Flash-Next's speculation swept by width, one width per process.**
//!
//! What `models::qwen38_flash_next_sweep` is fitted from: each card's draft
//! ceiling at each wave width, measured on that card. Every width here is its
//! own `#[test]`, so a sweep driver runs them one process at a time, widest
//! last, and stops once speculation stops paying. The width itself is the
//! shared instrument (`batch_test::utils::spec_sweep`).

use super::*;
use crate::models::batch_test::utils::spec_sweep::sweep_width;
use crate::models::qwen4exp::{Qwen4ExpBatched, Qwen4ExpGpu};

/// One width's sweep of Flash-Next.
fn flash_next_width(width: usize) -> Result<()> {
    let pack = engine()?;
    let device = Device::new_cuda(0)?;
    let int8mode = Int8Mode::auto(&device);
    let tok = tokenizer_json()?;
    let model = account_model_load(&device, || {
        let gpu = Qwen4ExpGpu::load(&pack, &device)?;
        Qwen4ExpBatched::new(gpu)
    })?;
    sweep_width(&model, &tok, int8mode, width, QWEN38_MAX_DRAFT)
}

/// One `#[test]` per width, so each runs in its own process; a macro because
/// thirty-two hand-written copies is where a transposed width hides.
macro_rules! sweep {
    ($($name:ident = $width:expr),* $(,)?) => {
        $(
            #[test]
            #[ignore = "one width of the speculation sweep: loads this card's engine and \
                        needs the card alone. Run widths in ascending order, one process \
                        each, and stop when the gain stops paying."]
            fn $name() -> Result<()> {
                flash_next_width($width)
            }
        )*
    };
}

sweep!(
    spec_sweep_w01 = 1,
    spec_sweep_w02 = 2,
    spec_sweep_w03 = 3,
    spec_sweep_w04 = 4,
    spec_sweep_w05 = 5,
    spec_sweep_w06 = 6,
    spec_sweep_w07 = 7,
    spec_sweep_w08 = 8,
    spec_sweep_w09 = 9,
    spec_sweep_w10 = 10,
    spec_sweep_w11 = 11,
    spec_sweep_w12 = 12,
    spec_sweep_w13 = 13,
    spec_sweep_w14 = 14,
    spec_sweep_w15 = 15,
    spec_sweep_w16 = 16,
    spec_sweep_w17 = 17,
    spec_sweep_w18 = 18,
    spec_sweep_w19 = 19,
    spec_sweep_w20 = 20,
    spec_sweep_w21 = 21,
    spec_sweep_w22 = 22,
    spec_sweep_w23 = 23,
    spec_sweep_w24 = 24,
    spec_sweep_w25 = 25,
    spec_sweep_w26 = 26,
    spec_sweep_w27 = 27,
    spec_sweep_w28 = 28,
    spec_sweep_w29 = 29,
    spec_sweep_w30 = 30,
    spec_sweep_w31 = 31,
    spec_sweep_w32 = 32,
);
