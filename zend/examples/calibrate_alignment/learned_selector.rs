//! §51–§54, baked and learned blind layer selectors.
//!
//! §51 bakes §36's layer selection to score spread; §52 runs a per-layer
//! property battery against target rank; §53 compares low- and high-std
//! selection across cases; §54 fits a logistic layer selector on train cases.

use super::*;

pub(super) fn s51(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §51 — §36 with the layer selection BAKED to score-spread (blind).
    //
    //  §36 ranked layers by |target z| and signed by sign(target z) — both use the
    //  label. §51 replaces the ranking with §38's blind score-spread (std), and tests
    //  blind signs too. Four variants, ceiling → fully blind:
    //    A |tz|-select · tz-sign          = §36 (label ceiling)
    //    B  std-select · tz-sign          (selection blind, sign still label)
    //    C  std-select · skew-sign        (BLIND — skew<0 ⇒ target a low outlier)
    //    D  std-select · global-low sign  (BLIND — assume target always low)
    //  Run `S21_ONLY=1 S51=1` (`S51_CASE`, `S51_TOK`).
    if std::env::var("S51").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let i: usize = std::env::var("S51_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S51_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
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
        let layer_scores: Vec<Vec<f32>> = (0..n_layers)
            .map(|l| {
                (0..n_defs)
                    .map(|d| {
                        let mut hs: Vec<f32> = (0..N_KV_HEAD)
                            .map(|h| head_val[d][l * N_KV_HEAD + h])
                            .collect();
                        hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                        hs[pidx(N_KV_HEAD, LAYER_P)]
                    })
                    .collect()
            })
            .collect();
        // per layer: (mean, std, target z, skew)
        let lstat: Vec<(f32, f32, f64, f64)> = (0..n_layers)
            .map(|l| {
                let (m, s) = mean_std(&layer_scores[l]);
                let zs: Vec<f64> = layer_scores[l]
                    .iter()
                    .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                    .collect();
                let mut tz = 0f64;
                for &td in &truth_defs {
                    if zs[td].abs() > tz.abs() {
                        tz = zs[td];
                    }
                }
                let skew = zs.iter().map(|z| z.powi(3)).sum::<f64>() / n_defs as f64;
                (m, s, tz, skew)
            })
            .collect();

        // rank_by_std: order key. sign_mode: 0=tz, 1=skew, 2=global-low.
        let run = |rank_by_std: bool, sign_mode: u8, label: &str| {
            let mut ord: Vec<usize> = (0..n_layers).collect();
            if rank_by_std {
                ord.sort_by(|&a, &b| lstat[b].1.partial_cmp(&lstat[a].1).unwrap());
            } else {
                ord.sort_by(|&a, &b| lstat[b].2.abs().partial_cmp(&lstat[a].2.abs()).unwrap());
            }
            let sgn = |l: usize| -> f64 {
                match sign_mode {
                    0 => {
                        if lstat[l].2 >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    1 => {
                        if lstat[l].3 >= 0.0 {
                            1.0
                        } else {
                            -1.0
                        }
                    }
                    _ => -1.0,
                }
            };
            print!("  {:<42}", label);
            for &k in &[1usize, 2, 4, 8, 16, 24, 48] {
                let sel = &ord[..k.min(n_layers)];
                let comb: Vec<f64> = (0..n_defs)
                    .map(|d| {
                        sel.iter()
                            .map(|&l| {
                                let (m, s, _, _) = lstat[l];
                                sgn(l) * (layer_scores[l][d] - m) as f64 / s.max(1e-6) as f64
                            })
                            .sum()
                    })
                    .collect();
                let cm = comb.iter().sum::<f64>() / n_defs as f64;
                let mut crank = n_defs;
                let mut best = f64::MIN;
                for &td in &truth_defs {
                    let rank = 1 + comb.iter().filter(|&&v| v > comb[td]).count();
                    if comb[td] - cm > best {
                        best = comb[td] - cm;
                        crank = rank;
                    }
                }
                print!(" {:>5}", crank);
            }
            println!();
        };

        println!("\n══ §51 — §36 with blind (std) layer selection (case {i}, tool={truth}) ══");
        println!(
            "  target rank/93 at K = {:>5} {:>5} {:>5} {:>5} {:>5} {:>5} {:>5}",
            1, 2, 4, 8, 16, 24, 48
        );
        run(false, 0, "A |tz|-select · tz-sign (§36 ceiling)");
        run(true, 0, "B  std-select · tz-sign (semi-blind)");
        run(true, 1, "C  std-select · skew-sign (BLIND)");
        run(true, 2, "D  std-select · global-low (BLIND)");
    }
    Ok(())
}

pub(super) fn s52(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §52 — per-layer property battery, predicting target RANK (not |z|).
    //
    //  The math: std (variance) is biased toward family-CLUSTER layers (F outliers give
    //  F× the variance of a lone outlier), so std-selection picks the layers where the
    //  target is buried in its family. Kurtosis is the opposite — high for an ISOLATED
    //  outlier (≈N), low for a cluster (≈N/F). §52 gathers, per (case × layer), the
    //  target's true rank plus blind shape props, and reports which prop best separates
    //  the rank-1 layers (AUC). One token (mid) per case. Run `S21_ONLY=1 S52=1`.
    if std::env::var("S52").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        const NP: usize = 6;
        let pnames = [
            "raw_std",
            "kurtosis",
            "max|z|",
            "gap1(top1-2)",
            "gap8(top8-9)",
            "Kiso8(div)",
        ];

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;

        // Def-def cosine (content-only K) for the K-isolation prop.
        let unit: Vec<Vec<f32>> = def_content
            .iter()
            .map(|(_, v)| {
                let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v.iter().map(|x| x / nrm).collect()
            })
            .collect();
        let smat: Vec<Vec<f64>> = (0..n_defs)
            .into_par_iter()
            .map(|a| {
                (0..n_defs)
                    .map(|b| {
                        unit[a]
                            .iter()
                            .zip(&unit[b])
                            .map(|(x, y)| x * y)
                            .sum::<f32>() as f64
                    })
                    .collect()
            })
            .collect();

        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        // Per (case, layer): (target rank, [props]).
        let samples: Vec<(usize, [f64; NP])> = (0..n_cases)
            .into_par_iter()
            .flat_map_iter(|ci| {
                let mut out: Vec<(usize, [f64; NP])> = Vec::new();
                let truth = tool_phase_tool[ci].as_str();
                let truth_defs: Vec<usize> = def_sign
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| t == truth)
                    .map(|(j, _)| j)
                    .collect();
                let resp = &tool_ranges[ci][3];
                if truth_defs.is_empty() || resp.is_empty() {
                    return out.into_iter();
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return out.into_iter();
                }
                let q_sign = sign_pack(&tool_q_float[ci][tk]);
                let head_val: Vec<Vec<f32>> = def_sign
                    .iter()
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
                for l in 0..n_layers {
                    let scores: Vec<f32> = (0..n_defs)
                        .map(|d| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[d][l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, LAYER_P)]
                        })
                        .collect();
                    let (mean, std) = mean_std(&scores);
                    let zs: Vec<f64> = scores
                        .iter()
                        .map(|&s| (s - mean) as f64 / std.max(1e-6) as f64)
                        .collect();
                    let nf = n_defs as f64;
                    let kurt = zs.iter().map(|z| z.powi(4)).sum::<f64>() / nf - 3.0;
                    let mut absz: Vec<(f64, usize)> =
                        zs.iter().enumerate().map(|(d, &z)| (z.abs(), d)).collect();
                    absz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                    let maxz = absz[0].0;
                    let gap1 = absz[0].0 - absz[1].0;
                    let gap8 = absz[7].0 - absz[8].0;
                    let top8: Vec<usize> = absz[..8].iter().map(|(_, d)| *d).collect();
                    let (mut sc, mut cnt) = (0.0, 0.0);
                    for a in 0..8 {
                        for b in a + 1..8 {
                            sc += smat[top8[a]][top8[b]];
                            cnt += 1.0;
                        }
                    }
                    let kiso = 1.0 - sc / cnt; // high = leaders diverse (isolated target)
                                               // target rank in its deviation direction (best over copies).
                    let mut rank = n_defs;
                    for &td in &truth_defs {
                        let tz = zs[td];
                        let r = if tz >= 0.0 {
                            1 + zs.iter().filter(|&&z| z > tz).count()
                        } else {
                            1 + zs.iter().filter(|&&z| z < tz).count()
                        };
                        rank = rank.min(r);
                    }
                    out.push((rank, [std as f64, kurt, maxz, gap1, gap8, kiso]));
                }
                out.into_iter()
            })
            .collect();

        // AUC (Mann-Whitney) that prop separates "rank ≤ thr" from the rest.
        let auc = |j: usize, thr: usize| -> f64 {
            let mut v: Vec<(f64, bool)> = samples.iter().map(|(r, p)| (p[j], *r <= thr)).collect();
            v.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let (n1, n0) = (
                v.iter().filter(|x| x.1).count(),
                v.iter().filter(|x| !x.1).count(),
            );
            if n1 == 0 || n0 == 0 {
                return 0.5;
            }
            let mut rsum = 0.0;
            let mut i = 0;
            while i < v.len() {
                let mut j2 = i;
                while j2 < v.len() && v[j2].0 == v[i].0 {
                    j2 += 1;
                }
                let avg_rank = (i + 1 + j2) as f64 / 2.0; // 1-based average rank over the tie block
                for k in i..j2 {
                    if v[k].1 {
                        rsum += avg_rank;
                    }
                }
                i = j2;
            }
            (rsum - n1 as f64 * (n1 as f64 + 1.0) / 2.0) / (n1 as f64 * n0 as f64)
        };

        let ns = samples.len();
        let n1 = samples.iter().filter(|(r, _)| *r == 1).count();
        let n5 = samples.iter().filter(|(r, _)| *r <= 5).count();
        println!("\n══ §52 — per-layer property → target-RANK predictiveness ══");
        println!("  {ns} (case×layer) samples · {n1} rank-1, {n5} rank≤5 layers · AUC>0.5 ⇒ prop predicts good layers");
        println!(
            "  {:<14} {:>10} {:>10}   {:>12} {:>12}",
            "property", "AUC(=1)", "AUC(≤5)", "mean@rank1", "mean@rest"
        );
        let mut rows: Vec<(f64, usize)> = (0..NP).map(|j| (auc(j, 1), j)).collect();
        rows.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
        for (a1, j) in rows {
            let a5 = auc(j, 5);
            let (mut sg, mut ng, mut sr, mut nr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
            for (r, p) in &samples {
                if *r == 1 {
                    sg += p[j];
                    ng += 1.0;
                } else {
                    sr += p[j];
                    nr += 1.0;
                }
            }
            println!(
                "  {:<14} {:>10.3} {:>10.3}   {:>12.3} {:>12.3}",
                pnames[j],
                a1,
                a5,
                sg / ng.max(1.0),
                sr / nr.max(1.0)
            );
        }
    }
    Ok(())
}

pub(super) fn s53(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §53 — cross-case: LOW-std vs HIGH-std layer selection (§52's flip).
    //
    //  §52 confirmed std is anti-predictive for rank (rank-1 layers have LOWER std), so
    //  flip §51's selection. Per case (one mid token), build the §36 signed combine
    //  under three orderings and report Top-1/5 across K:
    //    ceiling : |tz|-select · tz-sign   (label)
    //    hi-std  :  std↓-select · skew-sign (blind, §51)
    //    lo-std  :  std↑-select · skew-sign (blind, the §52 flip)
    //  Run `S21_ONLY=1 S53=1`.
    if std::env::var("S53").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let ks = [1usize, 2, 4, 8];

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        // results[case] = [[rank; K]; 3 variants]
        let results: Vec<[[usize; 4]; 3]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let truth_defs: Vec<usize> = def_sign
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| t == truth)
                    .map(|(j, _)| j)
                    .collect();
                let resp = &tool_ranges[ci][3];
                if truth_defs.is_empty() || resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let q_sign = sign_pack(&tool_q_float[ci][tk]);
                let head_val: Vec<Vec<f32>> = def_sign
                    .iter()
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
                // per layer: (std, tz, skew, zs[def])
                let layer: Vec<(f64, f64, f64, Vec<f64>)> = (0..n_layers)
                    .map(|l| {
                        let scores: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[d][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let (m, s) = mean_std(&scores);
                        let zs: Vec<f64> = scores
                            .iter()
                            .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                            .collect();
                        let mut tz = 0f64;
                        for &td in &truth_defs {
                            if zs[td].abs() > tz.abs() {
                                tz = zs[td];
                            }
                        }
                        let skew = zs.iter().map(|z| z.powi(3)).sum::<f64>() / n_defs as f64;
                        (s as f64, tz, skew, zs)
                    })
                    .collect();
                let rank_at = |order: &[usize], use_skew: bool, k: usize| -> usize {
                    let sel = &order[..k.min(n_layers)];
                    let comb: Vec<f64> = (0..n_defs)
                        .map(|d| {
                            sel.iter()
                                .map(|&l| {
                                    let s = if use_skew { layer[l].2 } else { layer[l].1 };
                                    let sg = if s >= 0.0 { 1.0 } else { -1.0 };
                                    sg * layer[l].3[d]
                                })
                                .sum()
                        })
                        .collect();
                    let mut r = n_defs;
                    for &td in &truth_defs {
                        r = r.min(1 + comb.iter().filter(|&&v| v > comb[td]).count());
                    }
                    r
                };
                let mut ord_tz: Vec<usize> = (0..n_layers).collect();
                ord_tz.sort_by(|&a, &b| layer[b].1.abs().partial_cmp(&layer[a].1.abs()).unwrap());
                let mut ord_hi: Vec<usize> = (0..n_layers).collect();
                ord_hi.sort_by(|&a, &b| layer[b].0.partial_cmp(&layer[a].0).unwrap());
                let mut ord_lo: Vec<usize> = (0..n_layers).collect();
                ord_lo.sort_by(|&a, &b| layer[a].0.partial_cmp(&layer[b].0).unwrap());
                let mut r = [[0usize; 4]; 3];
                for (ki, &k) in ks.iter().enumerate() {
                    r[0][ki] = rank_at(&ord_tz, false, k); // ceiling
                    r[1][ki] = rank_at(&ord_hi, true, k); // hi-std blind
                    r[2][ki] = rank_at(&ord_lo, true, k); // lo-std blind
                }
                Some(r)
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!(
            "\n══ §53 — low-std vs high-std layer selection, {} cases (chance T1/T5 1.1/5.4%) ══",
            n
        );
        let vnames = ["ceiling |tz|", "hi-std (blind)", "lo-std (blind)"];
        println!(
            "  {:<16}{}",
            "variant",
            ks.iter()
                .map(|k| format!("   K={k} T1/T5"))
                .collect::<String>()
        );
        for v in 0..3 {
            print!("  {:<16}", vnames[v]);
            for ki in 0..4 {
                let t1 = pct(results.iter().filter(|r| r[v][ki] == 1).count());
                let t5 = pct(results.iter().filter(|r| r[v][ki] <= 5).count());
                print!("  {:>4.1}/{:<4.1}", t1, t5);
            }
            println!();
        }
    }
    Ok(())
}

pub(super) fn s54(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §54 — LEARNED blind layer-selector (close the §53 gap toward the ceiling).
    //
    //  §53: ceiling (label) Top-5 96%, blind lo-std 19.5%. The gap is selection quality.
    //  §54 fits a logistic model on TRAIN cases — P(layer ranks target ≤5) from blind
    //  shape features [−std, kurtosis, |skew|, max|z|, gap1, gap8, Kiso] + a learned
    //  per-layer prior — then on HELD-OUT cases picks the max-predicted layer and reads
    //  the target's (skew-signed) rank there. Baselines: lo-std, fixed-best-prior-layer,
    //  and the |tz| ceiling. 50/50 case split. Run `S21_ONLY=1 S54=1`.
    if std::env::var("S54").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        const NF: usize = 7;

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let unit: Vec<Vec<f32>> = def_content
            .iter()
            .map(|(_, v)| {
                let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v.iter().map(|x| x / nrm).collect()
            })
            .collect();
        let smat: Vec<Vec<f64>> = (0..n_defs)
            .into_par_iter()
            .map(|a| {
                (0..n_defs)
                    .map(|b| {
                        unit[a]
                            .iter()
                            .zip(&unit[b])
                            .map(|(x, y)| x * y)
                            .sum::<f32>() as f64
                    })
                    .collect()
            })
            .collect();

        // Per layer: (features[NF], rank_blind (skew-sign), rank_tz (label-sign), std, |tz|).
        type Layer = ([f64; NF], usize, usize, f64, f64);
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let per_case: Vec<Option<Vec<Layer>>> = (0..n_cases)
            .into_par_iter()
            .map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let truth_defs: Vec<usize> = def_sign
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| t == truth)
                    .map(|(j, _)| j)
                    .collect();
                let resp = &tool_ranges[ci][3];
                if truth_defs.is_empty() || resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let q_sign = sign_pack(&tool_q_float[ci][tk]);
                let head_val: Vec<Vec<f32>> = def_sign
                    .iter()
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
                let layers: Vec<Layer> = (0..n_layers)
                    .map(|l| {
                        let scores: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[d][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let (m, s) = mean_std(&scores);
                        let zs: Vec<f64> = scores
                            .iter()
                            .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                            .collect();
                        let nf = n_defs as f64;
                        let kurt = zs.iter().map(|z| z.powi(4)).sum::<f64>() / nf - 3.0;
                        let skew = zs.iter().map(|z| z.powi(3)).sum::<f64>() / nf;
                        let mut absz: Vec<(f64, usize)> =
                            zs.iter().enumerate().map(|(d, &z)| (z.abs(), d)).collect();
                        absz.sort_by(|a, b| b.0.partial_cmp(&a.0).unwrap());
                        let (maxz, gap1, gap8) =
                            (absz[0].0, absz[0].0 - absz[1].0, absz[7].0 - absz[8].0);
                        let top8: Vec<usize> = absz[..8].iter().map(|(_, d)| *d).collect();
                        let (mut cs, mut cn) = (0.0, 0.0);
                        for a in 0..8 {
                            for b in a + 1..8 {
                                cs += smat[top8[a]][top8[b]];
                                cn += 1.0;
                            }
                        }
                        let kiso = 1.0 - cs / cn;
                        let (mut rb, mut rt, mut abstz) = (n_defs, n_defs, 0f64);
                        for &td in &truth_defs {
                            let z = zs[td];
                            // skew-signed (blind) rank
                            let r = if skew >= 0.0 {
                                1 + zs.iter().filter(|&&v| v > z).count()
                            } else {
                                1 + zs.iter().filter(|&&v| v < z).count()
                            };
                            rb = rb.min(r);
                            // label-signed (ceiling) rank
                            let rl = if z >= 0.0 {
                                1 + zs.iter().filter(|&&v| v > z).count()
                            } else {
                                1 + zs.iter().filter(|&&v| v < z).count()
                            };
                            rt = rt.min(rl);
                            if z.abs() > abstz {
                                abstz = z.abs();
                            }
                        }
                        (
                            [-(s as f64), kurt, skew.abs(), maxz, gap1, gap8, kiso],
                            rb,
                            rt,
                            s as f64,
                            abstz,
                        )
                    })
                    .collect();
                Some(layers)
            })
            .collect();
        let valid: Vec<usize> = (0..n_cases).filter(|&ci| per_case[ci].is_some()).collect();

        // 50/50 case split (even index = train).
        let train: Vec<usize> = valid.iter().copied().filter(|ci| ci % 2 == 0).collect();
        let test: Vec<usize> = valid.iter().copied().filter(|ci| ci % 2 == 1).collect();

        // Learned per-layer prior from train: P(rank_blind ≤ 5).
        let prior: Vec<f64> = (0..n_layers)
            .map(|l| {
                let c = train
                    .iter()
                    .filter(|&&ci| per_case[ci].as_ref().unwrap()[l].1 <= 5)
                    .count();
                c as f64 / train.len().max(1) as f64
            })
            .collect();

        // Standardise features over the train (case,layer) population (+ prior as feature NF).
        let mut mean = [0f64; NF + 1];
        let mut var = [0f64; NF + 1];
        let mut cnt = 0f64;
        for &ci in &train {
            for (l, ld) in per_case[ci].as_ref().unwrap().iter().enumerate() {
                for j in 0..NF {
                    mean[j] += ld.0[j];
                }
                mean[NF] += prior[l];
                cnt += 1.0;
            }
        }
        for m in mean.iter_mut() {
            *m /= cnt.max(1.0);
        }
        for &ci in &train {
            for (l, ld) in per_case[ci].as_ref().unwrap().iter().enumerate() {
                for j in 0..NF {
                    var[j] += (ld.0[j] - mean[j]).powi(2);
                }
                var[NF] += (prior[l] - mean[NF]).powi(2);
            }
        }
        let sd: Vec<f64> = var
            .iter()
            .map(|v| (v / cnt.max(1.0)).sqrt().max(1e-9))
            .collect();
        let feat = |ld: &Layer, l: usize| -> [f64; NF + 1] {
            let mut x = [0f64; NF + 1];
            for j in 0..NF {
                x[j] = (ld.0[j] - mean[j]) / sd[j];
            }
            x[NF] = (prior[l] - mean[NF]) / sd[NF];
            x
        };

        // Logistic regression (full-batch GD).
        let mut w = [0f64; NF + 2]; // weights + bias
        for _ in 0..400 {
            let mut grad = [0f64; NF + 2];
            let mut nn = 0f64;
            for &ci in &train {
                for (l, ld) in per_case[ci].as_ref().unwrap().iter().enumerate() {
                    let x = feat(ld, l);
                    let z = w[NF + 1] + (0..NF + 1).map(|j| x[j] * w[j]).sum::<f64>();
                    let p = 1.0 / (1.0 + (-z).exp());
                    let e = p - if ld.1 <= 5 { 1.0 } else { 0.0 };
                    for j in 0..NF + 1 {
                        grad[j] += e * x[j];
                    }
                    grad[NF + 1] += e;
                    nn += 1.0;
                }
            }
            for j in 0..NF + 2 {
                w[j] -= 0.5 * grad[j] / nn.max(1.0);
            }
        }

        // Evaluate on test: each selector picks one layer/case, read its rank.
        let best_prior_layer = (0..n_layers)
            .max_by(|&a, &b| prior[a].partial_cmp(&prior[b]).unwrap())
            .unwrap();
        let pick_eval = |sel: &dyn Fn(&[Layer]) -> usize, use_tz: bool| -> (f64, f64) {
            let (mut t1, mut t5) = (0.0, 0.0);
            for &ci in &test {
                let ld = per_case[ci].as_ref().unwrap();
                let l = sel(ld);
                let r = if use_tz { ld[l].2 } else { ld[l].1 };
                if r == 1 {
                    t1 += 1.0;
                }
                if r <= 5 {
                    t5 += 1.0;
                }
            }
            let n = test.len().max(1) as f64;
            (100.0 * t1 / n, 100.0 * t5 / n)
        };

        let (c1, c5) = pick_eval(
            &|ld| {
                (0..n_layers)
                    .max_by(|&a, &b| ld[a].4.partial_cmp(&ld[b].4).unwrap())
                    .unwrap()
            },
            true,
        );
        let (l1, l5) = pick_eval(
            &|ld| {
                (0..n_layers)
                    .min_by(|&a, &b| ld[a].3.partial_cmp(&ld[b].3).unwrap())
                    .unwrap()
            },
            false,
        );
        let (p1, p5) = pick_eval(&|_| best_prior_layer, false);
        let (m1, m5) = pick_eval(
            &|ld| {
                (0..n_layers)
                    .max_by(|&a, &b| {
                        let za =
                            w[NF + 1] + (0..NF + 1).map(|j| feat(&ld[a], a)[j] * w[j]).sum::<f64>();
                        let zb =
                            w[NF + 1] + (0..NF + 1).map(|j| feat(&ld[b], b)[j] * w[j]).sum::<f64>();
                        za.partial_cmp(&zb).unwrap()
                    })
                    .unwrap()
            },
            false,
        );

        println!(
            "\n══ §54 — learned blind layer-selector ({} train / {} test cases) ══",
            train.len(),
            test.len()
        );
        println!(
            "  best-prior layer = L{} (prior {:.2})  ·  chance T1/T5 1.1/5.4%",
            BAND_LO + best_prior_layer,
            prior[best_prior_layer]
        );
        println!("  {:<22} {:>8} {:>8}", "selector", "Top-1%", "Top-5%");
        println!("  {:<22} {:>8.1} {:>8.1}", "ceiling |tz| (label)", c1, c5);
        println!("  {:<22} {:>8.1} {:>8.1}", "lo-std (blind)", l1, l5);
        println!("  {:<22} {:>8.1} {:>8.1}", "fixed best-prior layer", p1, p5);
        println!("  {:<22} {:>8.1} {:>8.1}", "LEARNED LR (blind)", m1, m5);
    }
    Ok(())
}
