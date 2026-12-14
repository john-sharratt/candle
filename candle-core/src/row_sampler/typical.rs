//! The typical-acceptance rule, and the distribution the sampling kernel draws
//! from, computed on the host.
//!
//! A draft is accepted when its probability exceeds the smaller of the rule's
//! epsilon and delta times e^(-H), where H is the row's entropy. The
//! distribution is the top-k candidates, none more than a fixed dead zone below
//! the best, softmaxed at the row's temperature and cut to its nucleus, then
//! renormalised. A draft outside that set has probability zero and is never
//! accepted. The constants name the kernel's own candidate cap and dead zone,
//! so this rule and the kernel's `typical_accepts` stay in step.

/// The Medusa typical-acceptance thresholds: a draft is accepted when its
/// probability under the row's sampling distribution exceeds
/// `min(epsilon, delta · exp(−entropy))`.
///
/// `epsilon` caps the bar on a peaked distribution; `delta · exp(−entropy)`
/// lowers it as the distribution flattens, where many tokens are plausible and
/// demanding a high probability of any one of them would reject good drafts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TypicalAcceptance {
    pub epsilon: f32,
    pub delta: f32,
}

impl TypicalAcceptance {
    /// The Medusa reference values.
    pub const MEDUSA: Self = Self {
        epsilon: 0.09,
        delta: 0.3,
    };

    /// Panics unless `0 < epsilon <= 1` and `0 < delta < 1`.
    ///
    /// Outside that range the rule stops meaning what it says: a zero bar
    /// accepts every draft the row gives any mass at all, and `delta >= 1`
    /// breaks the property that the argmax always clears the bar. Thresholds
    /// are a model constant, so a value out of range is a bug in that model,
    /// caught where the engine loads it rather than as quietly worse text.
    pub fn assert_valid(&self) {
        let Self { epsilon, delta } = *self;
        assert!(
            epsilon > 0.0 && epsilon <= 1.0 && delta > 0.0 && delta < 1.0,
            "typical acceptance needs 0 < epsilon <= 1 and 0 < delta < 1, got \
             epsilon = {epsilon}, delta = {delta}"
        );
    }
}

/// The kernel's candidate cap (`batched_sampling::MAX_TOP_K`): with top-k off
/// it still samples the best this many.
pub const KERNEL_MAX_TOP_K: usize = 256;

/// The kernel's candidate floor (`radix_select_logit_threshold`'s
/// `DEAD_ZONE`): no candidate sits more than this far below the row's best.
pub const KERNEL_DEAD_ZONE: f32 = 50.0;

/// The distribution the kernel draws one row from: the top-k candidates (at
/// most [`KERNEL_MAX_TOP_K`], none more than [`KERNEL_DEAD_ZONE`] below the
/// best), softmaxed at `temperature`, cut to the nucleus at `top_p`,
/// renormalised. `(token, probability)` pairs, most probable first, ties to
/// the lower token. Empty for a row with no finite maximum.
pub fn kernel_distribution(
    logits: &[f32],
    temperature: f32,
    top_k: i32,
    top_p: f32,
) -> Vec<(u32, f32)> {
    let max = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
    if !max.is_finite() {
        return Vec::new();
    }
    let mut candidates: Vec<(usize, f32)> = logits
        .iter()
        .copied()
        .enumerate()
        .filter(|&(_, l)| l >= max - KERNEL_DEAD_ZONE)
        .collect();
    candidates.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    let k = if top_k > 0 {
        (top_k as usize).min(KERNEL_MAX_TOP_K)
    } else {
        KERNEL_MAX_TOP_K
    };
    candidates.truncate(k);

    let inv_t = 1.0 / temperature;
    let weights: Vec<f32> = candidates
        .iter()
        .map(|&(_, l)| ((l - max) * inv_t).exp())
        .collect();
    let total: f32 = weights.iter().sum();
    let mut nucleus = candidates.len();
    if top_p < 1.0 {
        let mut cumsum = 0.0;
        for (i, w) in weights.iter().enumerate() {
            cumsum += w / total;
            if cumsum >= top_p {
                nucleus = i + 1;
                break;
            }
        }
    }
    let kept: f32 = weights[..nucleus].iter().sum();
    candidates[..nucleus]
        .iter()
        .zip(&weights)
        .map(|(&(id, _), w)| (id as u32, w / kept))
        .collect()
}

/// The typical-acceptance rule over one row of logits: true when `draft`'s
/// probability under [`kernel_distribution`] exceeds `min(ε, δ·e^(−H))`. The
/// host twin of the kernel's `typical_accepts`. A draft outside the
/// distribution has probability zero.
pub fn typical_accepts_row(
    logits: &[f32],
    temperature: f32,
    top_k: i32,
    top_p: f32,
    draft: u32,
    typical: TypicalAcceptance,
) -> bool {
    let dist = kernel_distribution(logits, temperature, top_k, top_p);
    let mut entropy = 0.0f32;
    let mut p_draft = 0.0f32;
    for &(id, p) in &dist {
        if p > 0.0 {
            entropy -= p * p.ln();
        }
        if id == draft {
            p_draft = p;
        }
    }
    !dist.is_empty() && p_draft > typical.epsilon.min(typical.delta * (-entropy).exp())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ln(ps: &[f32]) -> Vec<f32> {
        ps.iter().map(|p| p.ln()).collect()
    }

    /// The typical-acceptance rule on raw probabilities. `[0.5, 0.3, 0.2]` has
    /// entropy 1.0297, so `δ·e^(−H)` = 0.1071 and the bar is ε = 0.09: the 0.2
    /// draft clears it. `[0.9, 0.05, 0.05]` has entropy 0.3944, the bar is again
    /// 0.09, and a 0.05 draft does not.
    #[test]
    fn typical_rule_accepts_on_mass_against_the_entropy_bar() {
        let m = TypicalAcceptance::MEDUSA;
        let accepts =
            |ps: &[f32], t: f32, draft: u32| typical_accepts_row(&ln(ps), t, 0, 1.0, draft, m);
        assert!(accepts(&[0.5, 0.3, 0.2], 1.0, 2));
        assert!(!accepts(&[0.9, 0.05, 0.05], 1.0, 2));
        // Temperature sharpens the row: at 0.5, [0.5, 0.3, 0.2] becomes
        // [0.658, 0.237, 0.105] (entropy 0.8533, bar 0.09), and 0.105 still
        // clears it; [0.9, 0.05, 0.05] becomes [0.994, 0.003, 0.003].
        assert!(accepts(&[0.5, 0.3, 0.2], 0.5, 2));
        assert!(!accepts(&[0.9, 0.05, 0.05], 0.5, 1));
        // A draft past the row is not a token.
        assert!(!accepts(&[0.5, 0.5], 1.0, 7));
    }

    /// **The rule is measured over the distribution the kernel samples, not
    /// the whole row.** `[0.5, 0.3, 0.2]` accepts its 0.2 draft over the whole
    /// row, but a nucleus at 0.75 keeps `[0.5, 0.3]` (cumulative 0.8) and top-k
    /// 2 keeps the same two: the draft is outside either, has probability zero,
    /// and is not accepted — exactly as the kernel decides it.
    #[test]
    fn typical_rule_is_measured_over_the_truncated_distribution() {
        let row = ln(&[0.5, 0.3, 0.2]);
        let m = TypicalAcceptance::MEDUSA;
        assert!(typical_accepts_row(&row, 1.0, 0, 1.0, 2, m));
        assert!(!typical_accepts_row(&row, 1.0, 0, 0.75, 2, m));
        assert!(!typical_accepts_row(&row, 1.0, 2, 1.0, 2, m));
        // Renormalised over the nucleus `[0.625, 0.375]` (entropy 0.6616, bar
        // 0.09), the 0.375 draft clears it.
        assert!(typical_accepts_row(&row, 1.0, 0, 0.75, 1, m));
    }

    /// The distribution, token by token: ranked by logit with ties to the lower
    /// token, nothing past the dead zone, cut to the nucleus and renormalised
    /// over what it kept. Tied logits weigh exactly one each, so every value
    /// is an exact binary fraction.
    #[test]
    fn the_distribution_is_the_renormalised_nucleus_in_rank_order() {
        let flat = [0.0f32; 4];
        assert_eq!(
            kernel_distribution(&flat, 1.0, 0, 1.0),
            vec![(0, 0.25), (1, 0.25), (2, 0.25), (3, 0.25)]
        );
        // The nucleus at 0.5 stops at the second candidate.
        assert_eq!(
            kernel_distribution(&flat, 1.0, 0, 0.5),
            vec![(0, 0.5), (1, 0.5)]
        );
        // Top-k 1 keeps the first-ranked alone, at probability one.
        assert_eq!(kernel_distribution(&flat, 1.0, 1, 1.0), vec![(0, 1.0)]);
        // A candidate 100 below the best is past the dead zone, and the best
        // rank first whatever their position in the row.
        assert_eq!(
            kernel_distribution(&[0.0, 100.0, 100.0], 0.7, 0, 1.0),
            vec![(1, 0.5), (2, 0.5)]
        );
        // A row with no finite maximum has nothing to draw.
        assert!(kernel_distribution(&[f32::NEG_INFINITY; 3], 1.0, 0, 1.0).is_empty());
        assert!(!typical_accepts_row(
            &[f32::NEG_INFINITY; 3],
            1.0,
            0,
            1.0,
            0,
            TypicalAcceptance::MEDUSA
        ));
    }

    #[test]
    fn the_medusa_thresholds_are_valid() {
        TypicalAcceptance::MEDUSA.assert_valid();
    }

    /// A zero bar would accept every draft the row gives any mass.
    #[test]
    #[should_panic(expected = "typical acceptance needs")]
    fn a_zero_epsilon_is_refused() {
        TypicalAcceptance {
            epsilon: 0.0,
            delta: 0.3,
        }
        .assert_valid();
    }

    /// `delta >= 1` would let the bar rise above the argmax's probability.
    #[test]
    #[should_panic(expected = "typical acceptance needs")]
    fn a_delta_of_one_is_refused() {
        TypicalAcceptance {
            epsilon: 0.09,
            delta: 1.0,
        }
        .assert_valid();
    }
}
