//! The guest block on the card: lent, it is a gap the engine never reads, and
//! returned, the zone serves on as before (`docs/voice_ground_compaction.md` §6).
//!
//! The test loads Flash-Next with a block set aside above the pinned rows, takes
//! a greedy continuation, lends the block and fills every byte of it with `0xFF`
//! — NaN in any float format, nonsense in any integer one — and takes the same
//! continuation again. Any read of the lent ground by the engine would change a
//! token. The block is then returned and lent a second time, which must land at
//! the same addresses.

use super::*;

#[cfg(test)]
pub(super) mod tests {
    use super::*;

    use super::super::tests_support::tests::{engine, tokenizer};
    use crate::models::batched_inference::{BatchedConfig, ManagedBatchedModel};
    use crate::models::expert_lre::set_guest_block_bytes;
    use crate::models::qwen4exp::{Qwen4ExpBatched, Qwen4ExpGpu};
    use candle::cuda_backend::cudarc::driver::result::memset_d8_async;
    use candle::{IndexOp, Tensor};

    /// The block the test sets aside: large enough to hold far more than one
    /// layer's experts, so a lend that left one named in the live table would be
    /// read by the very next forward.
    const BLOCK_BYTES: usize = 2 << 30;

    /// `steps` greedy tokens after `ids`, on a fresh session and sequence.
    fn continuation(model: &Qwen4ExpBatched, ids: &[u32], steps: usize) -> Result<Vec<u32>> {
        let mut session = model.create_batched_session(BatchedConfig::default())?;
        let seq = session.create_sequence()?;
        let n_layers = ManagedBatchedModel::num_layers(model);
        let prompt = Tensor::from_vec(ids.to_vec(), (1, ids.len()), &Device::Cpu)?;
        let step = model.forward_wave(
            &mut session,
            &[],
            &[],
            &[seq],
            std::slice::from_ref(&prompt),
            &[],
            &[],
            0,
            n_layers,
            None,
        )?;
        session.advance_sequence(seq, ids.len())?;
        let mut next = step.logits_owned()?[0]
            .i(0)?
            .argmax(0)?
            .to_scalar::<u32>()?;
        let mut out = vec![next];
        for _ in 1..steps {
            let t = Tensor::from_vec(vec![next], (1, 1), &Device::Cpu)?;
            let step = model.forward_wave(
                &mut session,
                &[seq],
                std::slice::from_ref(&t),
                &[],
                &[],
                &[],
                &[],
                0,
                n_layers,
                None,
            )?;
            session.advance_sequence(seq, 1)?;
            next = step.logits_owned()?[0]
                .i(0)?
                .argmax(0)?
                .to_scalar::<u32>()?;
            out.push(next);
        }
        Ok(out)
    }

    #[test]
    #[ignore = "loads this card's engine artifact and needs the card alone. Run with: \
                cargo test --release --features cuda,hub -p candle-transformers --lib \
                tests_guest_block -- --ignored --nocapture --test-threads=1"]
    fn a_lent_block_is_never_read_and_comes_back_at_the_same_addresses() -> Result<()> {
        let pack = engine()?;
        let device = Device::new_cuda(0)?;
        set_guest_block_bytes(0, BLOCK_BYTES);
        let loaded = Qwen4ExpGpu::load(&pack, &device);
        set_guest_block_bytes(0, 0);
        let model = Qwen4ExpBatched::new(loaded?)?;

        let block = model.guest_block().expect("the block was set aside");
        let len = (block.end - block.start) as usize;
        assert!(
            len >= BLOCK_BYTES,
            "{len} bytes for a {BLOCK_BYTES}-byte block"
        );
        println!(
            "guest block {:#x}..{:#x}, {} MiB",
            block.start,
            block.end,
            len >> 20
        );

        let tok = tokenizer()?;
        let ids: Vec<u32> = tok
            .encode("The capital of France is", true)
            .map_err(|e| candle::Error::Msg(format!("encode: {e}")))?
            .get_ids()
            .to_vec();
        let before = continuation(&model, &ids, 12)?;

        assert!(
            model.lend_guest_block(),
            "the block is lent between forwards"
        );
        assert_eq!(model.guest_block(), Some(block.clone()));
        let Device::Cuda(cd) = &device else {
            unreachable!("a CUDA device")
        };
        let stream = cd.cuda_stream();
        // SAFETY: the block is lent: no entry of the live table names it, and
        // nothing of the engine's writes there until it is returned.
        unsafe { memset_d8_async(block.start, 0xFF, len, stream.cu_stream()) }
            .map_err(candle::Error::wrap)?;
        stream.synchronize().map_err(candle::Error::wrap)?;
        let lent = continuation(&model, &ids, 12)?;
        assert_eq!(lent, before, "a forward read the lent block");

        model.return_guest_block();
        let after = continuation(&model, &ids, 12)?;
        assert_eq!(after, before, "the returned block served a wrong expert");

        assert!(model.lend_guest_block(), "lent a second time");
        assert_eq!(
            model.guest_block(),
            Some(block),
            "a second lend at other addresses"
        );
        model.return_guest_block();
        Ok(())
    }
}
