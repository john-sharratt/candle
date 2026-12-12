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
            .with_speculative(budget);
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
