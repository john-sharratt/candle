//! One width of a speculation sweep over a loaded model.
//!
//! What each checkpoint's draft table is fitted from (`super::super::super::
//! draft_blend`): at a width, budget 0, then 1, 2, … up to the head's ceiling,
//! stopping at the first budget slower than the one before it, then budget 0
//! again. The closing baseline is the drift check — on a card that sheds clock
//! as a load goes on, the two baselines disagree and the width's figures say
//! so, rather than reading the decay as a budget's cost. Every point is
//! validated by the StoryRewrite verdict: speculation is lossless, so a budget
//! that goes red is a rewind bug, never a tradeoff.
//!
//! Each width ends with one `SPEC_SWEEP` line a sweep driver reads: the width,
//! each budget's decode rate, the closing baseline, the best budget and its
//! gain. The line is the instrument's output; a card's sweep table is fitted
//! from it.

use super::{TestConfig, TestMode, TestParams};
use crate::models::batched_inference::{InferenceMode, ManagedBatchedModel};
use crate::models::dialect::Dialect;
use candle::quantized::Int8Mode;
use candle::Result;

/// Decode tokens each session generates at a point: the gate's own length.
pub const SWEEP_TOKENS: usize = 256;

/// Sweep `model` at `width`, budgets `0..=max_draft`, printing the width's
/// `SPEC_SWEEP` line.
pub fn sweep_width<M: ManagedBatchedModel>(
    model: &M,
    tok: &str,
    int8mode: Int8Mode,
    width: usize,
    max_draft: usize,
) -> Result<()> {
    // A drafter that is not there reports every budget as plain decode, and the
    // sweep would read as "speculation never pays".
    assert!(
        model.draft_budget(1) > 0,
        "this model carries no draft head: every budget would be plain decode"
    );
    let point = |budget: usize| -> Result<f64> {
        let mut params = TestParams::new(SWEEP_TOKENS, tok, Dialect::qwen35())
            .map_err(|e| candle::Error::Msg(format!("TestParams: {e}")))?
            .with_suppress_thinking(true)
            .with_int8mode(int8mode)
            .with_timeout_secs(3600)
            .with_speculative(budget)
            // A garbage detector, as at `cold_speculative_point`: a wide cohort
            // cannot match a fixed string at a useful rate, and a broken accept
            // rule matches it in none of the cohort.
            .with_majority_pass_threshold(25);
        let mut results = params.run_loaded_collect(
            vec![TestConfig {
                mode: InferenceMode::BF16,
                use_batched: true,
                num_contexts: width,
                num_repeats: 1,
                test_mode: Some(TestMode::StoryRewrite),
            }],
            model,
        )?;
        params.validate_and_print(&mut results)?;
        Ok(results[0].generate_tokens_per_sec)
    };

    let base = point(0)?;
    let mut rates = vec![base];
    for budget in 1..=max_draft {
        let rate = point(budget)?;
        rates.push(rate);
        if rate < rates[budget - 1] {
            break;
        }
    }
    let base_after = point(0)?;
    let (best, best_rate) = rates
        .iter()
        .copied()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .expect("budget 0 was measured");
    // Gain against the mean of the two baselines, so drift across the load
    // cannot read as a budget's win or loss.
    let baseline = (base + base_after) / 2.0;
    let by_budget: Vec<String> = rates
        .iter()
        .enumerate()
        .map(|(b, r)| format!("b{b}={r:.1}"))
        .collect();
    println!(
        "SPEC_SWEEP width={width} {} b0_after={base_after:.1} drift={:.3} best={best} gain={:.3}",
        by_budget.join(" "),
        base_after / base - 1.0,
        best_rate / baseline - 1.0,
    );
    Ok(())
}
