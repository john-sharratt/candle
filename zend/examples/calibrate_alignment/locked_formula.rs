//! §31–§36, the weighted sign-XOR formula, locked and swept.
//!
//! §31 scans weighted sign-XOR-popcount formulas for one token against the
//! definitions; §32 locks the winning formula; §33 sweeps it for robustness;
//! §34–§36 differentiate per layer, sum the target-positive layers, and
//! combine layers by signed |z|.

use super::*;

pub(super) fn s31(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §31 — weighted sign-XOR-pop formula scan: 1 token → def, frozen 2026-06-27.
    //
    //  The rebuild after §30 cleaned the def list. Fix ONE call token (mid-tool-call)
    //  and score the correct def against all 93 by SEPARATION z, to make the mechanism
    //  legible before trusting any aggregate. Three pieces:
    //
    //  (1) ATOM — per head, the WEIGHTED sign disagreement against ONLY the def's own
    //      tokens: score(head) = Σ_d w[d]·[sign(Q[d]) ≠ sign(K[d])] over the head's 128
    //      dims. w[d]=1 recovers the plain 128-bit XOR-popcount (the production BDP atom).
    //  (2) WEIGHT — w[d] is a bounded integer from the importance |Q[d]| (the query
    //      magnitude IS how much a key dim matters to Q·K; it also kills the random
    //      sign-noise of near-zero-|Q| dims). Normalised within a group (head's 128 or
    //      layer's 512) and capped to [0,8] so the roll-up can never overflow. 13 weights
    //      = {uniform, rank, top, lin, sq, sqrt, log} × {head-, layer-(L:)normalised}.
    //  (3) ROLL-UP — def-tokens→head, heads→layer, layers→def, each reduced by one of 16
    //      formulas (sum, mean, p10…p100). Scan all 13×16³ ≈ 53k combos, rank the correct
    //      def by z, parallel over the combo space.
    //
    //  FROZEN RESULT (case 0 = telnet_session_list, tok 75, 93 defs): uniform 4.4σ →
    //  head-norm sq 6.8σ → LAYER-norm sq 9.6σ (rank 1). Levers, compounding: a high-tail
    //  roll-up (never sum/sum/sum) + the magnitude weight (steep `sq`) + LAYER
    //  normalisation (loud heads carry the signal; per-head norm flattens it).
    //  CAVEAT: one token, best-of-53k (noise floor ≈ 4.7σ) — 9.6σ is real on THIS token
    //  but NOT an accuracy; the cross-case k-fold (pick combo on train, score held-out)
    //  is the unrun generalisation test. Run `S21_ONLY=1 S31=1`. See docs §21.3–§21.5.
    if std::env::var("S31").is_ok() {
        use rayon::prelude::*;
        // Roll-up formula family: percentiles (fine grid, dense near the top end where
        // the winners clustered) plus sum/mean. `Pct(1.0)` = max, `Pct(0.0)` = min.
        #[derive(Clone, Copy)]
        enum F {
            Pct(f32),
            Sum,
            Mean,
        }
        impl F {
            fn apply(self, xs: &[f32]) -> f32 {
                match self {
                    F::Sum => xs.iter().sum(),
                    F::Mean => xs.iter().sum::<f32>() / xs.len().max(1) as f32,
                    F::Pct(p) => {
                        let mut v = xs.to_vec();
                        v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        let idx = (((v.len().max(1) - 1) as f32) * p).round() as usize;
                        v[idx.min(v.len().saturating_sub(1))]
                    }
                }
            }
            fn label(self) -> String {
                match self {
                    F::Sum => "sum".to_string(),
                    F::Mean => "mean".to_string(),
                    F::Pct(p) => format!("p{:.0}", p * 100.0),
                }
            }
        }
        let grid: Vec<F> = {
            let mut g = vec![F::Sum, F::Mean];
            for &p in &[
                0.10f32, 0.25, 0.50, 0.65, 0.75, 0.80, 0.85, 0.88, 0.90, 0.92, 0.94, 0.96, 0.98,
                1.00,
            ] {
                g.push(F::Pct(p));
            }
            g
        };
        let ng = grid.len();
        const LW: usize = PER_LAYER_DIM / 64; // 8 words/layer
        const HW: usize = HEAD_DIM / 64; // 2 words/head
        let n_layers = BAND_HI - BAND_LO; // 16
        let n_heads = n_layers * N_KV_HEAD; // 64

        // One case, one probe token (mid tool-use), sign-packed.
        let i: usize = std::env::var("S31_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S31_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].as_str();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        // 4th scan axis: per-head_dim integer weight w[d] ∈ [0,8] from the importance
        // |Q[d]|, via a family of formulas, under TWO normalizations — within-head and
        // within-layer (L:) — so the scan picks which grouping sharpens the signal.
        const WN: usize = 13;
        let wlabel = [
            "uniform", "rank", "top", "lin", "sq", "sqrt", "log", "L:rank", "L:top", "L:lin",
            "L:sq", "L:sqrt", "L:log",
        ];
        let qmag: Vec<f32> = tool_q_float[i][tk].iter().map(|x| x.abs()).collect();
        // Fill the 6 formula slots wv[base..base+6] for one normalization group (the global
        // dim indices `group` — a head's 128 or a layer's 512), normalized over that group.
        fn fill(wv: &mut [Vec<u32>], base: usize, group: &[usize], qmag: &[f32]) {
            let mags: Vec<f32> = group.iter().map(|&d| qmag[d]).collect();
            let mh = mags.iter().cloned().fold(f32::MIN, f32::max).max(1e-9);
            let mut order: Vec<usize> = (0..group.len()).collect();
            order.sort_by(|&a, &b| mags[a].partial_cmp(&mags[b]).unwrap());
            let mut rank = vec![0usize; group.len()];
            for (r, &j) in order.iter().enumerate() {
                rank[j] = r;
            }
            let n = group.len();
            let topk = (n / 8).max(1); // top 12.5%: 16 of 128 (head), 64 of 512 (layer)
            for (j, &d) in group.iter().enumerate() {
                let m = mags[j];
                let r = m / mh;
                wv[base][d] = ((8.0 * rank[j] as f32) / (n as f32 - 1.0)).round() as u32;
                wv[base + 1][d] = if rank[j] >= n - topk { 8 } else { 1 };
                wv[base + 2][d] = (8.0 * r).round() as u32;
                wv[base + 3][d] = (8.0 * r * r).round() as u32;
                wv[base + 4][d] = (8.0 * r.sqrt()).round() as u32;
                wv[base + 5][d] = (8.0 * (1.0 + m).ln() / (1.0 + mh).ln().max(1e-9)).round() as u32;
            }
        }
        let weight_vecs: Vec<Vec<u32>> = {
            let mut wv = vec![vec![1u32; qmag.len()]; WN]; // wv[0] = uniform
            for hh in 0..n_heads {
                let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                let group: Vec<usize> = (base..base + HEAD_DIM).collect();
                fill(&mut wv, 1, &group, &qmag); // head-normalized → wv[1..7]
            }
            for lp in 0..n_layers {
                let base = lp * PER_LAYER_DIM;
                let group: Vec<usize> = (base..base + PER_LAYER_DIM).collect();
                fill(&mut wv, 7, &group, &qmag); // layer-normalized → wv[7..13]
            }
            wv
        };
        fn wmis(x0: u64, x1: u64, wts: &[u32]) -> u32 {
            let mut s = 0u32;
            let mut m = x0;
            while m != 0 {
                s += wts[m.trailing_zeros() as usize];
                m &= m - 1;
            }
            let mut m = x1;
            while m != 0 {
                s += wts[64 + m.trailing_zeros() as usize];
                m &= m - 1;
            }
            s
        }

        println!(
            "\n══ §31 — weighted sign-XOR formula scan: 1 token → def, weight × 3-level roll-up ══"
        );
        println!(
            "  case {i} · tool={truth} · probe token {tk} · {} defs · atom = Σ_d w[d]·[sign Q ≠ sign K] per head",
            def_sign.len()
        );
        println!("  weight w[d] from |Q[d]| ∈ {wlabel:?}");

        // Per def: head_f1[head][weight][f1] — F1 reductions (over def tokens) of the
        // per-head weighted mismatch, for each weight formula. Parallel over defs.
        let per_def: Vec<Vec<Vec<Vec<f32>>>> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                let mut sc: Vec<Vec<Vec<f32>>> =
                    vec![vec![Vec::with_capacity(toks.len()); WN]; n_heads];
                for tw in toks {
                    for hh in 0..n_heads {
                        let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                        let x0 = q_sign[wb] ^ tw[wb];
                        let x1 = q_sign[wb + 1] ^ tw[wb + 1];
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        for w in 0..WN {
                            sc[hh][w]
                                .push(wmis(x0, x1, &weight_vecs[w][base..base + HEAD_DIM]) as f32);
                        }
                    }
                }
                (0..n_heads)
                    .map(|hh| {
                        (0..WN)
                            .map(|w| {
                                let mut s = sc[hh][w].clone();
                                s.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                let sum: f32 = s.iter().sum();
                                let n = s.len().max(1) as f32;
                                grid.iter()
                                    .map(|f| match f {
                                        F::Sum => sum,
                                        F::Mean => sum / n,
                                        F::Pct(p) => {
                                            s[((((s.len().max(1) - 1) as f32) * p).round()
                                                as usize)
                                                .min(s.len().saturating_sub(1))]
                                        }
                                    })
                                    .collect::<Vec<f32>>()
                            })
                            .collect::<Vec<Vec<f32>>>()
                    })
                    .collect()
            })
            .collect();

        // Scan F1 × F2 × F3 → a score per def; rank the correct def by separation (z).
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| t == truth)
            .map(|(j, _)| j)
            .collect();
        // Scan weight × head × layer × def (parallel over the flattened combo space).
        let total = WN * ng * ng * ng;
        let mut rows: Vec<(f64, f64, usize, usize, usize, usize, usize)> = (0..total)
            .into_par_iter()
            .map(|ci| {
                let c = ci % ng;
                let b = (ci / ng) % ng;
                let a = (ci / (ng * ng)) % ng;
                let w = ci / (ng * ng * ng);
                let scores: Vec<f32> = per_def
                    .iter()
                    .map(|hf| {
                        let layers: Vec<f32> = (0..n_layers)
                            .map(|l| {
                                let heads: [f32; N_KV_HEAD] =
                                    std::array::from_fn(|h| hf[l * N_KV_HEAD + h][w][a]);
                                grid[b].apply(&heads)
                            })
                            .collect();
                        grid[c].apply(&layers)
                    })
                    .collect();
                let (mean, std) = mean_std(&scores);
                let mut bz = 0f64;
                let mut brank = scores.len();
                for &td in &truth_defs {
                    let z = (scores[td] - mean) as f64 / std.max(1e-6) as f64;
                    let rank = if z < 0.0 {
                        1 + scores.iter().filter(|&&v| v < scores[td]).count()
                    } else {
                        1 + scores.iter().filter(|&&v| v > scores[td]).count()
                    };
                    if z.abs() > bz.abs() {
                        bz = z;
                        brank = rank;
                    }
                }
                (bz.abs(), bz, brank, w, a, b, c)
            })
            .collect();
        rows.sort_by(|x, y| y.0.partial_cmp(&x.0).unwrap());
        println!(
            "  top combos by |z| of the correct def among {} defs:",
            def_sign.len()
        );
        println!(
            "  {:>7} {:>6}   {:<7} {:<5} {:<5} {:<5}",
            "z", "rank", "weight", "head", "layer", "def"
        );
        for (_, z, rank, w, a, b, c) in rows.iter().take(20) {
            println!(
                "  {:>7.2} {:>6}   {:<7} {:<5} {:<5} {:<5}",
                z,
                rank,
                wlabel[*w],
                grid[*a].label(),
                grid[*b].label(),
                grid[*c].label()
            );
        }
        if let Some(r) = rows
            .iter()
            .find(|(_, _, _, w, a, b, c)| *w == 0 && *a == 0 && *b == 0 && *c == 0)
        {
            println!(
                "  baseline uniform sum/sum/sum:  z={:.2}  rank={}",
                r.1, r.2
            );
        }
    }
    Ok(())
}

pub(super) fn s32(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §32 — LOCKED formula (frozen §31, 2026-06-27): the positive test on one token.
    //
    //  §31's scan answered the formula question; §32 fixes that answer and DROPS the
    //  four scanned dimensions (weight/head/layer/def formulas), leaving a clean
    //  single-score test we extend with NEW dimensions next. Locked:
    //    weight = uniform (w[d]=1, the plain sign-XOR-popcount atom),
    //    head   = p25     (percentile over the def's tokens → per-head value),
    //    layer  = p75     (percentile over the 4 heads      → per-layer value),
    //    def    = p100    (max over the 16 layers           → def score).
    //  We moved here from the §31 negative-z L:sq winner after a robustness probe: a
    //  one-notch def percentile shift (p10→p20) collapsed L:sq to chance, exposing it
    //  as a knife-edge fluke. This positive-z uniform formula is the sturdier candidate
    //  under test. The one probe token is scored against EVERY def (its target + all
    //  distractors); the correct def is ranked by separation z, direction chosen from
    //  the target's own z sign. Run `S21_ONLY=1 S32=1` (`S32_CASE`/`S32_TOK` pick the
    //  case/token). See docs §21.4.
    if std::env::var("S32").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S32_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S32_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].as_str();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        // Locked weight: uniform (w[d]=1) — the plain sign-XOR-popcount atom. The
        // negative-z L:sq winner was knife-edge (a one-notch percentile shift collapsed
        // it), so we move to the positive-z uniform formula to test for robustness.
        let w = vec![1u32; tool_q_float[i][tk].len()];
        fn wmis(x0: u64, x1: u64, wts: &[u32]) -> u32 {
            let mut s = 0u32;
            let mut m = x0;
            while m != 0 {
                s += wts[m.trailing_zeros() as usize];
                m &= m - 1;
            }
            let mut m = x1;
            while m != 0 {
                s += wts[64 + m.trailing_zeros() as usize];
                m &= m - 1;
            }
            s
        }
        fn pct(v: &mut [f32], p: f32) -> f32 {
            v.sort_by(|a, b| a.partial_cmp(b).unwrap());
            v[((((v.len().max(1) - 1) as f32) * p).round() as usize).min(v.len().saturating_sub(1))]
        }

        // Locked score per def: p100_layers( p75_heads( p25_deftokens( mismatch ) ) ).
        let scores: Vec<f32> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                let mut head_val = vec![0f32; n_heads];
                for hh in 0..n_heads {
                    let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                    let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                    let mut pops: Vec<f32> = toks
                        .iter()
                        .map(|tw| {
                            wmis(
                                q_sign[wb] ^ tw[wb],
                                q_sign[wb + 1] ^ tw[wb + 1],
                                &w[base..base + HEAD_DIM],
                            ) as f32
                        })
                        .collect();
                    head_val[hh] = pct(&mut pops, 0.25);
                }
                let mut layer_val: Vec<f32> = (0..n_layers)
                    .map(|l| {
                        let mut hs: Vec<f32> = (0..N_KV_HEAD)
                            .map(|h| head_val[l * N_KV_HEAD + h])
                            .collect();
                        pct(&mut hs, 0.75)
                    })
                    .collect();
                pct(&mut layer_val, 1.00)
            })
            .collect();

        // Positive test: rank the correct def among ALL defs (target + distractors).
        // This formula separates the target with POSITIVE z (correct def scores HIGH),
        // so higher = better; pick the direction from the target's own z sign.
        let (mean, std) = mean_std(&scores);
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| t == truth)
            .map(|(j, _)| j)
            .collect();
        let hi_is_better = truth_defs
            .iter()
            .map(|&td| (scores[td] - mean) / std.max(1e-6))
            .sum::<f32>()
            >= 0.0;
        let mut order: Vec<usize> = (0..scores.len()).collect();
        if hi_is_better {
            order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        } else {
            order.sort_by(|&a, &b| scores[a].partial_cmp(&scores[b]).unwrap());
        }

        println!("\n══ §32 — LOCKED formula (uniform · head p25 · layer p75 · def p100) — positive test ══");
        println!(
            "  case {i} · tool={truth} · probe token {tk} · 1 target + {} distractor defs",
            scores.len() - truth_defs.len()
        );
        println!(
            "  {} defs — target marked ◀:",
            if hi_is_better {
                "highest-scoring (best-matching)"
            } else {
                "lowest-scoring (best-matching)"
            }
        );
        for (rank, &d) in order.iter().take(8).enumerate() {
            let z = (scores[d] - mean) as f64 / std.max(1e-6) as f64;
            let mark = if truth_defs.contains(&d) {
                " ◀ TARGET"
            } else {
                ""
            };
            println!(
                "  {:>3}. {:<28} score={:>7.1}  z={:>6.2}{}",
                rank + 1,
                def_sign[d].0,
                scores[d],
                z,
                mark
            );
        }
        for &td in &truth_defs {
            let z = (scores[td] - mean) as f64 / std.max(1e-6) as f64;
            let rank = if hi_is_better {
                1 + scores.iter().filter(|&&v| v > scores[td]).count()
            } else {
                1 + scores.iter().filter(|&&v| v < scores[td]).count()
            };
            println!(
                "  target '{}': rank {}/{}  z={:.2}",
                def_sign[td].0,
                rank,
                scores.len(),
                z
            );
        }
    }
    Ok(())
}

pub(super) fn s33(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §33 — ROBUSTNESS sweep of the §32 uniform p25/p75/p100 formula.
    //
    //  The L:sq winner collapsed when one percentile moved a notch (def p10→p20). §33
    //  perturbs EACH of the three percentiles around the locked uniform point, holding
    //  the other two fixed, and reports the target's rank + z AND the same-family
    //  siblings' mean z (does the `*_session_list` cluster stay elevated?). Robust =
    //  holds rank 1 with the family clustered across the neighborhood; fluke = collapses
    //  to chance. `family` = defs sharing the target's last-two `_`-segments (its stem).
    //  Run `S21_ONLY=1 S33=1` (`S33_CASE`/`S33_TOK`).
    if std::env::var("S33").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S33_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S33_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        // Per-(def,head) sorted popcounts (uniform weight), precomputed once so the
        // percentile sweep is just index lookups.
        let sorted_pops: Vec<Vec<Vec<f32>>> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                (0..n_heads)
                    .map(|hh| {
                        let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                        let mut p: Vec<f32> = toks
                            .iter()
                            .map(|tw| {
                                ((q_sign[wb] ^ tw[wb]).count_ones()
                                    + (q_sign[wb + 1] ^ tw[wb + 1]).count_ones())
                                    as f32
                            })
                            .collect();
                        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        p
                    })
                    .collect()
            })
            .collect();

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let tstem = stem(&truth);
        let family: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(j, (t, _))| stem(t) == tstem && !truth_defs.contains(j))
            .map(|(j, _)| j)
            .collect();

        // (target rank, target z, family mean z) for one percentile triple.
        let eval = |hp: f32, lp: f32, dp: f32| -> (usize, f64, f64) {
            let scores: Vec<f32> = (0..def_sign.len())
                .map(|di| {
                    let head_val: Vec<f32> = (0..n_heads)
                        .map(|hh| {
                            let s = &sorted_pops[di][hh];
                            s[pidx(s.len(), hp)]
                        })
                        .collect();
                    let mut layer_val: Vec<f32> = (0..n_layers)
                        .map(|l| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, lp)]
                        })
                        .collect();
                    layer_val.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    layer_val[pidx(n_layers, dp)]
                })
                .collect();
            let (mean, std) = mean_std(&scores);
            let mut tz = 0f64;
            let mut trank = scores.len();
            for &td in &truth_defs {
                let z = (scores[td] - mean) as f64 / std.max(1e-6) as f64;
                let rank = if z >= 0.0 {
                    1 + scores.iter().filter(|&&v| v > scores[td]).count()
                } else {
                    1 + scores.iter().filter(|&&v| v < scores[td]).count()
                };
                if z.abs() > tz.abs() {
                    tz = z;
                    trank = rank;
                }
            }
            let fam_z = if family.is_empty() {
                0.0
            } else {
                family
                    .iter()
                    .map(|&f| (scores[f] - mean) as f64 / std.max(1e-6) as f64)
                    .sum::<f64>()
                    / family.len() as f64
            };
            (trank, tz, fam_z)
        };

        println!(
            "\n══ §33 — robustness sweep around uniform p25/p75/p100 (case {i}, tool={truth}) ══"
        );
        println!(
            "  family = {} sibling defs sharing stem '{}'  ·  {} defs, chance rank ~{}",
            family.len(),
            tstem,
            def_sign.len(),
            def_sign.len() / 2
        );
        let row = |label: String, r: usize, z: f64, fz: f64| {
            println!(
                "    {:<6} target rank {:>3}  z={:>6.2}   family ⟨z⟩={:>5.2}",
                label, r, z, fz
            );
        };
        println!("  axis = HEAD percentile (layer p75, def p100):");
        for &hp in &[0.10f32, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40] {
            let (r, z, fz) = eval(hp, 0.75, 1.00);
            row(format!("p{:.0}", hp * 100.0), r, z, fz);
        }
        println!("  axis = LAYER percentile (head p25, def p100):");
        for &lp in &[0.55f32, 0.65, 0.70, 0.75, 0.80, 0.85, 0.95] {
            let (r, z, fz) = eval(0.25, lp, 1.00);
            row(format!("p{:.0}", lp * 100.0), r, z, fz);
        }
        println!("  axis = DEF percentile (head p25, layer p75):");
        for &dp in &[0.80f32, 0.85, 0.90, 0.94, 0.96, 0.98, 1.00] {
            let (r, z, fz) = eval(0.25, 0.75, dp);
            row(format!("p{:.0}", dp * 100.0), r, z, fz);
        }
    }
    Ok(())
}

pub(super) fn s34(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §34 — per-LAYER differentiation, head LOCKED at p25.
    //
    //  §33 showed the def-axis signal collapses to one max-over-layers layer. So rank
    //  the 16 routing-band layers (L24–L39) by how strongly EACH ONE ALONE separates
    //  the target from the field: with head locked p25 and the head→layer roll-up p75,
    //  each layer gives one score per def; report the target's z + rank and the family
    //  ⟨z⟩ at that layer, sorted by the target's differentiating z. This says which
    //  layers carry the routing signal (keep) vs. which are dead weight (drop), so we
    //  can replace the fragile max-over-all-16 with a combine over the good layers.
    //  Run `S21_ONLY=1 S34=1` (`S34_CASE`/`S34_TOK`).
    if std::env::var("S34").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S34_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S34_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        const HEAD_P: f32 = 0.25; // LOCKED
        const LAYER_P: f32 = 0.75; // head→layer roll-up (kept)

        // head_val[def][head] = p25 over the def's tokens of the uniform mismatch.
        let head_val: Vec<Vec<f32>> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                (0..n_heads)
                    .map(|hh| {
                        let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                        let mut p: Vec<f32> = toks
                            .iter()
                            .map(|tw| {
                                ((q_sign[wb] ^ tw[wb]).count_ones()
                                    + (q_sign[wb + 1] ^ tw[wb + 1]).count_ones())
                                    as f32
                            })
                            .collect();
                        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        p[pidx(p.len(), HEAD_P)]
                    })
                    .collect()
            })
            .collect();

        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let tstem = stem(&truth);
        let family: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(j, (t, _))| stem(t) == tstem && !truth_defs.contains(j))
            .map(|(j, _)| j)
            .collect();

        // Per layer: one score per def = p75 over its 4 heads; rank the target.
        let mut rows: Vec<(f64, usize, usize, f64)> = Vec::new(); // (target z, layer, rank, family z)
        for l in 0..n_layers {
            let scores: Vec<f32> = (0..def_sign.len())
                .map(|di| {
                    let mut hs: Vec<f32> = (0..N_KV_HEAD)
                        .map(|h| head_val[di][l * N_KV_HEAD + h])
                        .collect();
                    hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    hs[pidx(N_KV_HEAD, LAYER_P)]
                })
                .collect();
            let (mean, std) = mean_std(&scores);
            let mut tz = 0f64;
            let mut trank = scores.len();
            for &td in &truth_defs {
                let z = (scores[td] - mean) as f64 / std.max(1e-6) as f64;
                let rank = if z >= 0.0 {
                    1 + scores.iter().filter(|&&v| v > scores[td]).count()
                } else {
                    1 + scores.iter().filter(|&&v| v < scores[td]).count()
                };
                if z.abs() > tz.abs() {
                    tz = z;
                    trank = rank;
                }
            }
            let fam_z = if family.is_empty() {
                0.0
            } else {
                family
                    .iter()
                    .map(|&f| (scores[f] - mean) as f64 / std.max(1e-6) as f64)
                    .sum::<f64>()
                    / family.len() as f64
            };
            rows.push((tz, l, trank, fam_z));
        }
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap()); // most-differentiating first

        println!("\n══ §34 — layers ranked by differentiating score (case {i}, tool={truth}) ══");
        println!(
            "  head LOCKED p25 · head→layer p75 · {} defs · family = {} siblings (stem '{}')",
            def_sign.len(),
            family.len(),
            tstem
        );
        println!(
            "  {:>5}   {:>7}   {:>9}   {:>9}",
            "layer", "tgt z", "tgt rank", "fam ⟨z⟩"
        );
        for (tz, l, trank, fz) in &rows {
            println!(
                "   L{:<3}   {:>7.2}   {:>5}/{:<3}   {:>9.2}",
                BAND_LO + l,
                tz,
                trank,
                def_sign.len(),
                fz
            );
        }
    }
    Ok(())
}

pub(super) fn s35(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §35 — sum the target-positive layers (head LOCKED p25, head→layer p75).
    //
    //  §34 ranks each layer by how well it differentiates the target. §35 SELECTS the
    //  layers where the target scores positively (it stands out HIGH there), takes the
    //  top-K by differentiating z, and SUMS their per-def scores into one combined
    //  score — replacing the fragile max-over-all-layers with a consensus over the good
    //  layers. Then the positive test: rank the target by the combined score.
    //  CAVEAT: layers are selected using the target's own z (in-sample for this token);
    //  the honest version selects layers on TRAIN cases and scores held-out. `S35_K`
    //  caps the layer count (default 8). Run `S21_ONLY=1 S35=1` (`S35_CASE`/`S35_TOK`).
    if std::env::var("S35").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S35_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S35_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let kk: usize = std::env::var("S35_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;

        // head_val[def][head] = p25 over the def's tokens of the uniform mismatch.
        let head_val: Vec<Vec<f32>> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                (0..n_heads)
                    .map(|hh| {
                        let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                        let mut p: Vec<f32> = toks
                            .iter()
                            .map(|tw| {
                                ((q_sign[wb] ^ tw[wb]).count_ones()
                                    + (q_sign[wb + 1] ^ tw[wb + 1]).count_ones())
                                    as f32
                            })
                            .collect();
                        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        p[pidx(p.len(), HEAD_P)]
                    })
                    .collect()
            })
            .collect();

        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let tstem = stem(&truth);
        let family: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(j, (t, _))| stem(t) == tstem && !truth_defs.contains(j))
            .map(|(j, _)| j)
            .collect();

        // Per-layer score per def, and the target's z at each layer.
        let layer_scores: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                (0..def_sign.len())
                    .map(|di| {
                        let mut hs: Vec<f32> = (0..N_KV_HEAD)
                            .map(|h| head_val[di][l * N_KV_HEAD + h])
                            .collect();
                        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        hs[pidx(N_KV_HEAD, LAYER_P)]
                    })
                    .collect()
            })
            .collect();
        let mut lz: Vec<(f64, usize)> = (0..n_layers)
            .map(|l| {
                let (mean, std) = mean_std(&layer_scores[l]);
                let mut tz = 0f64;
                for &td in &truth_defs {
                    let z = (layer_scores[l][td] - mean) as f64 / std.max(1e-6) as f64;
                    if z.abs() > tz.abs() {
                        tz = z;
                    }
                }
                (tz, l)
            })
            .collect();
        lz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        let selected: Vec<usize> = lz
            .iter()
            .filter(|(z, _)| *z > 0.0)
            .take(kk)
            .map(|(_, l)| *l)
            .collect();

        // Combined score = SUM over the selected (target-positive) layers.
        let combined: Vec<f32> = (0..def_sign.len())
            .map(|di| selected.iter().map(|&l| layer_scores[l][di]).sum())
            .collect();
        let (mean, std) = mean_std(&combined);
        let mut order: Vec<usize> = (0..combined.len()).collect();
        order.sort_by(|&a, &b| combined[b].partial_cmp(&combined[a]).unwrap()); // hi = better

        println!("\n══ §35 — sum of target-positive layers (case {i}, tool={truth}) ══");
        let sel_lbl: Vec<String> = selected
            .iter()
            .map(|&l| format!("L{}", BAND_LO + l))
            .collect();
        println!(
            "  selected {} layers (target z>0, top-{}): {}",
            selected.len(),
            kk,
            sel_lbl.join(" ")
        );
        println!("  highest-scoring defs (combined) — target ◀:");
        for (rank, &d) in order.iter().take(8).enumerate() {
            let z = (combined[d] - mean) as f64 / std.max(1e-6) as f64;
            let mark = if truth_defs.contains(&d) {
                " ◀ TARGET"
            } else {
                ""
            };
            println!(
                "  {:>3}. {:<28} score={:>7.1}  z={:>6.2}{}",
                rank + 1,
                def_sign[d].0,
                combined[d],
                z,
                mark
            );
        }
        let fam_z = if family.is_empty() {
            0.0
        } else {
            family
                .iter()
                .map(|&f| (combined[f] - mean) as f64 / std.max(1e-6) as f64)
                .sum::<f64>()
                / family.len() as f64
        };
        for &td in &truth_defs {
            let z = (combined[td] - mean) as f64 / std.max(1e-6) as f64;
            let rank = 1 + combined.iter().filter(|&&v| v > combined[td]).count();
            println!(
                "  target '{}': rank {}/{}  z={:.2}   family ⟨z⟩={:.2}",
                def_sign[td].0,
                rank,
                combined.len(),
                z,
                fam_z
            );
        }
    }
    Ok(())
}

pub(super) fn s36(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §36 — signed-|z| layer combine (head LOCKED p25, head→layer p75).
    //
    //  §34 showed the layers split on direction: some single out the target by HIGH
    //  mismatch (+z, e.g. L32), others by LOW mismatch (−z, e.g. L34). §35 summed only
    //  the +z half and threw the −z half away. §36 ranks layers by |target z| (strength
    //  in EITHER direction), and combines each layer's per-def z folded by the layer's
    //  target-direction sign: combined = Σ_l sign(tz_l)·z_l[def]. The target then
    //  accumulates |tz_l| from every layer (both directions reinforce); distractors get
    //  random-signed z that cancels. Swept over layer count K.
    //  CAVEAT: layers AND their signs are picked from the target's own z — maximally
    //  in-sample for this token; this is the CEILING of layer-combination, the honest
    //  number needs train/holdout layer selection. Run `S21_ONLY=1 S36=1`.
    if std::env::var("S36").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S36_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S36_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;

        let head_val: Vec<Vec<f32>> = def_sign
            .par_iter()
            .map(|(_, toks)| {
                (0..n_heads)
                    .map(|hh| {
                        let wb = (hh / N_KV_HEAD) * LW + (hh % N_KV_HEAD) * HW;
                        let mut p: Vec<f32> = toks
                            .iter()
                            .map(|tw| {
                                ((q_sign[wb] ^ tw[wb]).count_ones()
                                    + (q_sign[wb + 1] ^ tw[wb + 1]).count_ones())
                                    as f32
                            })
                            .collect();
                        p.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        p[pidx(p.len(), HEAD_P)]
                    })
                    .collect()
            })
            .collect();

        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let tstem = stem(&truth);
        let family: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(j, (t, _))| stem(t) == tstem && !truth_defs.contains(j))
            .map(|(j, _)| j)
            .collect();

        // Per-layer score per def, and per-layer (mean, std, target z).
        let layer_scores: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                (0..def_sign.len())
                    .map(|di| {
                        let mut hs: Vec<f32> = (0..N_KV_HEAD)
                            .map(|h| head_val[di][l * N_KV_HEAD + h])
                            .collect();
                        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        hs[pidx(N_KV_HEAD, LAYER_P)]
                    })
                    .collect()
            })
            .collect();
        let layer_stats: Vec<(f32, f32, f64)> = (0..n_layers)
            .map(|l| {
                let (mean, std) = mean_std(&layer_scores[l]);
                let mut tz = 0f64;
                for &td in &truth_defs {
                    let z = (layer_scores[l][td] - mean) as f64 / std.max(1e-6) as f64;
                    if z.abs() > tz.abs() {
                        tz = z;
                    }
                }
                (mean, std, tz)
            })
            .collect();
        // Layers ranked by |target z| (strength in either direction).
        let mut by_abs: Vec<usize> = (0..n_layers).collect();
        by_abs.sort_by(|&a, &b| {
            layer_stats[b]
                .2
                .abs()
                .partial_cmp(&layer_stats[a].2.abs())
                .unwrap()
        });

        // Signed-|z| combine over the top-k layers.
        let eval_k = |k: usize| -> (usize, f64, f64) {
            let sel = &by_abs[..k.min(n_layers)];
            let combined: Vec<f32> = (0..def_sign.len())
                .map(|di| {
                    sel.iter()
                        .map(|&l| {
                            let (mean, std, tz) = layer_stats[l];
                            let s = if tz >= 0.0 { 1.0 } else { -1.0 };
                            s * (layer_scores[l][di] - mean) / std.max(1e-6)
                        })
                        .sum()
                })
                .collect();
            let (mean, std) = mean_std(&combined);
            let mut tz = 0f64;
            let mut trank = combined.len();
            for &td in &truth_defs {
                let z = (combined[td] - mean) as f64 / std.max(1e-6) as f64;
                let rank = 1 + combined.iter().filter(|&&v| v > combined[td]).count();
                if z.abs() > tz.abs() {
                    tz = z;
                    trank = rank;
                }
            }
            let fam_z = if family.is_empty() {
                0.0
            } else {
                family
                    .iter()
                    .map(|&f| (combined[f] - mean) as f64 / std.max(1e-6) as f64)
                    .sum::<f64>()
                    / family.len() as f64
            };
            (trank, tz, fam_z)
        };

        println!("\n══ §36 — signed-|z| layer combine (case {i}, tool={truth}) ══");
        let top12: Vec<String> = by_abs
            .iter()
            .take(12)
            .map(|&l| {
                format!(
                    "L{}{}",
                    BAND_LO + l,
                    if layer_stats[l].2 >= 0.0 { "+" } else { "-" }
                )
            })
            .collect();
        println!(
            "  layers by |target z| (sign = direction): {}",
            top12.join(" ")
        );
        println!(
            "  {:>4}   {:>9}   {:>7}   {:>9}",
            "K", "tgt rank", "tgt z", "fam ⟨z⟩"
        );
        for &k in &[1usize, 2, 4, 8, 12, 16, 24, 48] {
            let (r, z, fz) = eval_k(k);
            println!(
                "  {:>4}   {:>5}/{:<3}   {:>7.2}   {:>9.2}",
                k,
                r,
                def_sign.len(),
                z,
                fz
            );
        }
    }
    Ok(())
}
