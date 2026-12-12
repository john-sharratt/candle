//! **Qwen4-35B-A3B's speculation swept by width, one width per process.**
//!
//! What `models::qwen4_35b_sweep` is fitted from. Its draft head is the
//! release's own NextN block, published beside the trunk and folded into the
//! pack, so its acceptance — and the depth that pays at each width — is this
//! checkpoint's, not Flash-Next's. Every width is its own `#[test]`, run one
//! process at a time, ascending, stopping once speculation stops paying. Each
//! width sweeps budgets up to what the DeltaNet timeline can verify; the sweep
//! stops at the first budget slower than the one before it.

#[cfg(test)]
mod tests {
    use super::super::tests_gate::tests::{tokenizer_json, uncensored_pack};
    use super::super::{Qwen4ExpBatched, Qwen4ExpGpu};
    use crate::models::batch_test::utils::account_model_load;
    use crate::models::batch_test::utils::spec_sweep::sweep_width;
    use crate::models::delta_net::TIMELINE_ROWS;
    use candle::quantized::Int8Mode;
    use candle::{Device, Result};

    fn qwen4_width(width: usize) -> Result<()> {
        let device = Device::new_cuda(0)?;
        let int8mode = Int8Mode::auto(&device);
        let pack = uncensored_pack(&device)?;
        let tok = tokenizer_json()?;
        let model = account_model_load(&device, || {
            Qwen4ExpBatched::new(Qwen4ExpGpu::load(&pack, &device)?)
        })?;
        sweep_width(&model, &tok, int8mode, width, TIMELINE_ROWS - 1)
    }

    /// One `#[test]` per width, so each runs in its own process.
    macro_rules! sweep {
        ($($name:ident = $width:expr),* $(,)?) => {
            $(
                #[test]
                #[ignore = "one width of Qwen4-35B's speculation sweep: loads its pack and \
                            needs the card alone. Run widths in ascending order, one process \
                            each, and stop when the gain stops paying."]
                fn $name() -> Result<()> {
                    qwen4_width($width)
                }
            )*
        };
    }

    sweep!(
        qwen4_sweep_w01 = 1,
        qwen4_sweep_w02 = 2,
        qwen4_sweep_w03 = 3,
        qwen4_sweep_w04 = 4,
        qwen4_sweep_w05 = 5,
        qwen4_sweep_w06 = 6,
        qwen4_sweep_w07 = 7,
        qwen4_sweep_w08 = 8,
        qwen4_sweep_w09 = 9,
        qwen4_sweep_w10 = 10,
        qwen4_sweep_w11 = 11,
        qwen4_sweep_w12 = 12,
        qwen4_sweep_w13 = 13,
        qwen4_sweep_w14 = 14,
        qwen4_sweep_w15 = 15,
        qwen4_sweep_w16 = 16,
        qwen4_sweep_w17 = 17,
        qwen4_sweep_w18 = 18,
        qwen4_sweep_w19 = 19,
        qwen4_sweep_w20 = 20,
        qwen4_sweep_w24 = 24,
        qwen4_sweep_w28 = 28,
        qwen4_sweep_w32 = 32,
    );
}
