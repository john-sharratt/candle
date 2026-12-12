//! Qwen4-35B-A3B's speculation, swept on each card it runs on.
//!
//! Its NextN head is the release's own block, published as a sidecar GGUF
//! beside the trunk and folded into the pack as `blk.40`
//! (`docs/qwen4_35b_a3b.md` §3). Its acceptance — and so the depth that pays
//! at each wave width — is this checkpoint's, not Flash-Next's, and its draft
//! ceiling is fitted from these sweeps ([`super::draft_blend`]).
//!
//! **Measured** by `qwen4exp::tests_sweep::qwen4_sweep_wNN` (2026-12-12): one
//! process per width, 256 generated tokens a session, StoryRewrite, every point
//! passing the rewrite verdict, the pack on NVMe. Each width's rates are decode
//! tokens a second at budgets 0, 1, 2, …, the sweep stopping at the first budget
//! slower than the one before it. Budget 0 is the width's *closing* baseline,
//! measured after every budget, as Flash-Next's is.
//!
//! **One card is measured.** Every card reads the RTX 3090's row until another
//! card's sweep is recorded here beside it. Its ceiling is 3 at width 1 and 2
//! from width 2 through 32, at 1.6–1.9× plain throughout; past 32 the last
//! ceiling is carried on (`DraftTable::budget`).
//!
//! **Ceilings, not depths.** The rewrite is the text the head predicts best, so
//! the sweep finds the most depth that ever pays at a width; each sequence
//! drafts below it at its own acceptance (`super::draft_depth`), priced by
//! [`TOKEN_COST`].

use super::draft_blend::{CardSweep, SweepWidth};

/// What one drafted token costs relative to a step's fixed cost — the `c / T0`
/// the depth rule prices a depth with (`super::draft_depth`). Measured from the
/// width-1 sweep on the RTX 3090 at the rewrite's ~1.3K context: a plain step is
/// 11.6 ms (the closing baseline), and each drafted token adds 2.5, 2.7, 1.9 and
/// 1.8 ms at budgets 1–4 (step time over plain, per token drafted a step) —
/// 2.2 ms on average, so `2.2 / 11.6 ≈ 0.19`.
pub const TOKEN_COST: f32 = 0.19;

const fn w(width: usize, rates: &'static [f64]) -> SweepWidth {
    SweepWidth { width, rates }
}

/// The GeForce RTX 3090, 24 GB, behind PCIe 3.0 (WhiteWorld), Precision
/// (`Q5_KO` experts): widths 1–20, then 24, 28 and 32 — its ceiling had settled
/// at 2 from width 2, and the widths between take the one before them.
pub const CARD_24GB: CardSweep = CardSweep {
    vram_mib: 24_576,
    widths: &[
        w(1, &[86.3, 140.6, 159.3, 177.9, 172.9]),
        w(2, &[170.8, 271.1, 303.5, 289.4]),
        w(3, &[238.9, 374.4, 415.4, 390.1]),
        w(4, &[293.4, 458.8, 478.7, 459.9]),
        w(5, &[346.5, 505.1, 551.1, 536.1]),
        w(6, &[401.9, 600.6, 662.0, 608.1]),
        w(7, &[446.0, 662.3, 724.1, 675.6]),
        w(8, &[486.8, 698.6, 765.6, 760.0]),
        w(9, &[468.7, 778.7, 848.3, 761.4]),
        w(10, &[489.7, 791.7, 865.2, 789.2]),
        w(11, &[530.1, 830.6, 884.8, 830.2]),
        w(12, &[545.8, 867.7, 919.3, 892.8]),
        w(13, &[602.2, 888.8, 955.8, 923.1]),
        w(14, &[595.7, 919.1, 1000.3, 946.7]),
        w(15, &[614.4, 959.4, 1041.0, 980.6]),
        w(16, &[636.8, 993.6, 1053.7, 1000.9]),
        w(17, &[644.1, 993.4, 1061.7, 998.1]),
        w(18, &[661.4, 1026.9, 1062.1, 1042.0]),
        w(19, &[684.9, 1047.7, 1144.7, 1066.6]),
        w(20, &[701.7, 1084.4, 1202.4, 1118.3]),
        w(24, &[763.5, 1172.2, 1272.8, 1197.4]),
        w(28, &[794.6, 1183.7, 1359.9, 1227.0]),
        w(32, &[833.7, 1270.1, 1353.1, 1257.3]),
    ],
};

#[cfg(test)]
mod tests {
    use super::*;
    use crate::models::delta_net::TIMELINE_ROWS;
    use crate::models::draft_blend::blend;

    /// **The measured card reads its own fitted row**: 3 at width 1, 2 from
    /// width 2 to 32, and every card reads it while it is the only one swept.
    #[test]
    fn the_3090_reads_its_own_row() {
        let mut row = vec![3];
        row.extend([2; 31]);
        assert_eq!(blend(&CARD_24GB, &CARD_24GB, CARD_24GB.vram_mib), row);
        assert_eq!(blend(&CARD_24GB, &CARD_24GB, 73_415), row);
        assert_eq!(blend(&CARD_24GB, &CARD_24GB, 16_384), row);
        assert!(row.iter().all(|&b| b < TIMELINE_ROWS));
    }
}
