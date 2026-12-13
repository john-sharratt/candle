//! **Where a Qwen4-35B speculative step spends its host time.**
//!
//! The Qwen4 counterpart of Flash-Next's `profile_single_session_decode_host_issue`:
//! one session's StoryRewrite at a pinned draft budget, run cold and then warm
//! in one load, with the GPU event spans sampled on no forward at all
//! (`set_gpu_span_period(u32::MAX)`) so the step runs as the release build runs
//! it while the host timers (`q4e:host:*`, `moe:hold_ring`, `spec:*`) fill.
//! Under `--features cuda,profile` the harness prints the span tables; read the
//! host spans per step against the step's wall time.

#[cfg(test)]
mod tests {
    use super::super::tests_gate::tests::{tokenizer_json, uncensored_pack};
    use super::super::{Qwen4ExpBatched, Qwen4ExpGpu};
    use crate::models::batch_test::utils::{TestConfig, TestMode, TestParams};
    use crate::models::batched_inference::InferenceMode;
    use crate::models::dialect::Dialect;
    use crate::models::profile::set_gpu_span_period;
    use candle::quantized::Int8Mode;
    use candle::{Device, Result};

    fn host_issue_at(budget: usize) -> Result<()> {
        set_gpu_span_period(u32::MAX);
        let device = Device::new_cuda(0)?;
        let pack = uncensored_pack(&device)?;
        let params = TestParams::new(256, &tokenizer_json()?, Dialect::qwen35())
            .map_err(|e| candle::Error::Msg(format!("TestParams: {e}")))?
            .with_suppress_thinking(true)
            .with_int8mode(Int8Mode::auto(&device))
            .with_timeout_secs(3600)
            .with_speculative(budget)
            .with_warmup(1);
        let one = || TestConfig {
            mode: InferenceMode::BF16,
            use_batched: true,
            num_contexts: 1,
            num_repeats: 1,
            test_mode: Some(TestMode::StoryRewrite),
        };
        params.run(vec![one(), one()], || {
            Qwen4ExpBatched::new(Qwen4ExpGpu::load(&pack, &device)?)
        })
    }

    /// Decode the rows `(mode, width)` with GPU spans sampled one forward in
    /// eight — every forward would make the step the span events'
    /// (`set_gpu_span_period`) — and the totals scaled back by the period.
    /// `budget` pins the draft budget; `None` drafts as the gate does, at the
    /// model's own budget for the width. The first row is the warm-up — the
    /// cold run that loads kernels, learns the graph library and fills the
    /// expert tier — and is marked so in the table; every caller repeats it.
    fn decode_device(budget: Option<usize>, rows: &[(InferenceMode, usize)]) -> Result<()> {
        set_gpu_span_period(8);
        let device = Device::new_cuda(0)?;
        let pack = uncensored_pack(&device)?;
        let params = TestParams::new(256, &tokenizer_json()?, Dialect::qwen35())
            .map_err(|e| candle::Error::Msg(format!("TestParams: {e}")))?
            .with_suppress_thinking(true)
            .with_int8mode(Int8Mode::auto(&device))
            .with_timeout_secs(3600)
            .with_warmup(1);
        let params = match budget {
            Some(budget) => params.with_speculative(budget),
            None => params,
        };
        let configs = rows
            .iter()
            .map(|&(mode, num_contexts)| TestConfig {
                mode,
                use_batched: true,
                num_contexts,
                num_repeats: 1,
                test_mode: Some(TestMode::StoryRewrite),
            })
            .collect();
        params.run(configs, || {
            Qwen4ExpBatched::new(Qwen4ExpGpu::load(&pack, &device)?)
        })
    }

    /// **Where a plain decode step spends its time**, and what the compressed
    /// path adds to it: BF16 ×1 (a warm-up, then measured), BF16 ×8 and C5 ×8, all at
    /// draft budget 0 so the step is the trunk's alone.
    #[test]
    #[ignore = "profiling run: loads the Qwen4-35B pack. Run with: cargo test --release \
                --features cuda,profile -p candle-transformers --lib \
                qwen4exp::tests_profile::tests::profile_plain_decode_device \
                -- --ignored --nocapture --test-threads=1"]
    fn profile_plain_decode_device() -> Result<()> {
        decode_device(
            Some(0),
            &[
                (InferenceMode::BF16, 1),
                (InferenceMode::BF16, 1),
                (InferenceMode::BF16, 8),
                (InferenceMode::C5, 8),
            ],
        )
    }

    /// **What drafting costs the compressed path**: BF16 ×8 against C5 ×8 at
    /// the model's own draft budget, the pair the gate's ladder shows apart.
    #[test]
    #[ignore = "profiling run: loads the Qwen4-35B pack. Run with: cargo test --release \
                --features cuda,profile -p candle-transformers --lib \
                qwen4exp::tests_profile::tests::profile_drafted_decode_device \
                -- --ignored --nocapture --test-threads=1"]
    fn profile_drafted_decode_device() -> Result<()> {
        decode_device(
            None,
            &[
                (InferenceMode::BF16, 8),
                (InferenceMode::BF16, 8),
                (InferenceMode::C5, 8),
            ],
        )
    }

    #[test]
    #[ignore = "profiling run: loads the Qwen4-35B pack. Run with: cargo test --release \
                --features cuda,profile -p candle-transformers --lib \
                qwen4exp::tests_profile::tests::profile_draft_budget_1 \
                -- --ignored --nocapture --test-threads=1"]
    fn profile_draft_budget_1() -> Result<()> {
        host_issue_at(1)
    }

    #[test]
    #[ignore = "profiling run: loads the Qwen4-35B pack. Run with: cargo test --release \
                --features cuda,profile -p candle-transformers --lib \
                qwen4exp::tests_profile::tests::profile_draft_budget_2 \
                -- --ignored --nocapture --test-threads=1"]
    fn profile_draft_budget_2() -> Result<()> {
        host_issue_at(2)
    }
}
