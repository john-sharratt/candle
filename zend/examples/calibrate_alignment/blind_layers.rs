//! §37–§42, selecting layers without labels and aggregating tokens.
//!
//! §37 follows the differentiating layer set as the decode token changes;
//! §38 looks for a label-free score property that picks the best layer; §39
//! is the first blind readout; §40–§42 aggregate tokens by hit-count vote,
//! confidence weight and top-N hits.

use super::*;

pub(super) fn s37(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §37 — does the differentiating layer set change as the DECODE TOKEN changes?
    //
    //  §31–§36 all locked one token (mid tool-call). §37 adds the token dimension:
    //  for EVERY token in the tool-call span, recompute the per-layer target z (head
    //  LOCKED p25, head→layer p75) and the §36 signed-|z| K=4 combine rank. Then a
    //  LAYER-CONSENSUS: per layer, its mean signed z across tokens and how many tokens
    //  rank it a top-6 differentiator. If L32+/L34− recur across tokens, the layer set
    //  is a property of the CALL (stable, calibratable); if it scatters, it is per-token
    //  noise. Run `S21_ONLY=1 S37=1` (`S37_CASE`).
    if std::env::var("S37").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S37_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let n_defs = def_sign.len();

        // Per token: (token pos, per-layer signed target z, K=4 signed-combine rank/z).
        let per_token: Vec<(usize, Vec<f64>, usize, f64)> = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
                // head_val[def][head] = p25 over def tokens of the uniform mismatch.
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
                let layer_scores: Vec<Vec<f32>> = (0..n_layers)
                    .map(|l| {
                        (0..n_defs)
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
                let stats: Vec<(f32, f32, f64)> = (0..n_layers)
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
                let layer_z: Vec<f64> = stats.iter().map(|s| s.2).collect();
                // K=4 signed-|z| combine for this token.
                let mut by_abs: Vec<usize> = (0..n_layers).collect();
                by_abs.sort_by(|&a, &b| layer_z[b].abs().partial_cmp(&layer_z[a].abs()).unwrap());
                let sel = &by_abs[..4.min(n_layers)];
                let combined: Vec<f32> = (0..n_defs)
                    .map(|di| {
                        sel.iter()
                            .map(|&l| {
                                let (mean, std, tz) = stats[l];
                                let s = if tz >= 0.0 { 1.0 } else { -1.0 };
                                s * (layer_scores[l][di] - mean) / std.max(1e-6)
                            })
                            .sum()
                    })
                    .collect();
                let (cm, cs) = mean_std(&combined);
                let mut cz = 0f64;
                let mut crank = n_defs;
                for &td in &truth_defs {
                    let z = (combined[td] - cm) as f64 / cs.max(1e-6) as f64;
                    let rank = 1 + combined.iter().filter(|&&v| v > combined[td]).count();
                    if z.abs() > cz.abs() {
                        cz = z;
                        crank = rank;
                    }
                }
                (tk, layer_z, crank, cz)
            })
            .collect();

        println!(
            "\n══ §37 — layer set vs decode token (case {i}, tool={truth}, {} tokens) ══",
            resp.len()
        );
        println!("  per token: top-4 layers by |z| (signed) · K=4 signed-combine rank/z:");
        for (tk, lz, crank, cz) in per_token.iter() {
            let mut by_abs: Vec<usize> = (0..n_layers).collect();
            by_abs.sort_by(|&a, &b| lz[b].abs().partial_cmp(&lz[a].abs()).unwrap());
            let top: Vec<String> = by_abs
                .iter()
                .take(4)
                .map(|&l| format!("L{}{}", BAND_LO + l, if lz[l] >= 0.0 { "+" } else { "-" }))
                .collect();
            println!(
                "    tok {:>3}:  {:<24}  rank {:>3}/{}  z={:>5.2}",
                tk,
                top.join(" "),
                crank,
                n_defs,
                cz
            );
        }

        // Layer consensus across tokens: mean signed z + top-6 recurrence count.
        let nt = per_token.len().max(1);
        let mut cons: Vec<(usize, f64, usize)> = (0..n_layers)
            .map(|l| {
                let mean_z: f64 =
                    per_token.iter().map(|(_, lz, _, _)| lz[l]).sum::<f64>() / nt as f64;
                let top6 = per_token
                    .iter()
                    .filter(|(_, lz, _, _)| {
                        let mut idx: Vec<usize> = (0..n_layers).collect();
                        idx.sort_by(|&a, &b| lz[b].abs().partial_cmp(&lz[a].abs()).unwrap());
                        idx[..6.min(n_layers)].contains(&l)
                    })
                    .count();
                (l, mean_z, top6)
            })
            .collect();
        cons.sort_by(|a, b| {
            b.2.cmp(&a.2)
                .then(b.1.abs().partial_cmp(&a.1.abs()).unwrap())
        });
        println!("  LAYER CONSENSUS across {nt} tokens (sorted by top-6 recurrence):");
        println!(
            "    {:>5}   {:>8}   {:>11}",
            "layer", "mean z", "top-6 in N"
        );
        for (l, mz, t6) in cons.iter().take(14) {
            println!(
                "     L{:<3}   {:>8.2}   {:>4}/{:<4}",
                BAND_LO + l,
                mz,
                t6,
                nt
            );
        }
    }
    Ok(())
}

pub(super) fn s38(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §38 — can a BLIND (label-free) score property select the best layer?
    //
    //  §37 showed the best layer changes per token, and selecting it by target z is
    //  in-sample cheating. §38 asks the holdout question: is there a property of a
    //  layer's score distribution over ALL 93 candidate defs — computable WITHOUT
    //  knowing which is correct — that CORRELATES with the layer's true discriminative
    //  power (target |z|)? For each (token × layer) we compute the oracle quality
    //  (target |z|) and several blind shape props of the 93-def z-distribution
    //  (raw std, max|z|, isolation-margin of the most extreme def, kurtosis, range).
    //  Report (a) the per-token correlation of each prop with target |z|, and (b) how
    //  much of the oracle's best-layer quality each prop RECOVERS when used to pick the
    //  layer blind. A high-correlation prop is the holdout layer-selector. Run
    //  `S21_ONLY=1 S38=1` (`S38_CASE`).
    if std::env::var("S38").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S38_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let n_defs = def_sign.len();

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        fn pearson(x: &[f64], y: &[f64]) -> f64 {
            let n = x.len() as f64;
            let mx = x.iter().sum::<f64>() / n;
            let my = y.iter().sum::<f64>() / n;
            let (mut sxy, mut sxx, mut syy) = (0.0, 0.0, 0.0);
            for k in 0..x.len() {
                let (dx, dy) = (x[k] - mx, y[k] - my);
                sxy += dx * dy;
                sxx += dx * dx;
                syy += dy * dy;
            }
            if sxx <= 0.0 || syy <= 0.0 {
                0.0
            } else {
                sxy / (sxx.sqrt() * syy.sqrt())
            }
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        const NPROP: usize = 5;
        let pnames = ["raw_std", "max|z|", "margin", "kurtosis", "range"];

        // per_token[t][layer] = (target |z|, [5 blind props]).
        let per_token: Vec<Vec<(f64, [f64; NPROP])>> = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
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
                (0..n_layers)
                    .map(|l| {
                        let scores: Vec<f32> = (0..n_defs)
                            .map(|di| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[di][l * N_KV_HEAD + h])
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
                        let mut tz = 0f64;
                        for &td in &truth_defs {
                            if zs[td].abs() > tz {
                                tz = zs[td].abs();
                            }
                        }
                        let mut absz: Vec<f64> = zs.iter().map(|z| z.abs()).collect();
                        absz.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        let max_absz = absz[0];
                        let margin = absz[0] - absz.get(1).copied().unwrap_or(0.0);
                        let kurt = zs.iter().map(|z| z.powi(4)).sum::<f64>() / n_defs as f64 - 3.0;
                        let lo = zs.iter().cloned().fold(f64::MAX, f64::min);
                        let hi = zs.iter().cloned().fold(f64::MIN, f64::max);
                        (tz, [std as f64, max_absz, margin, kurt, hi - lo])
                    })
                    .collect()
            })
            .collect();

        // (a) per-token correlation of each prop with target |z|, averaged.
        let nt = per_token.len().max(1);
        let mut corr = [0f64; NPROP];
        for tokrows in &per_token {
            let y: Vec<f64> = tokrows.iter().map(|(tz, _)| *tz).collect();
            for (j, c) in corr.iter_mut().enumerate() {
                let x: Vec<f64> = tokrows.iter().map(|(_, p)| p[j]).collect();
                *c += pearson(&x, &y);
            }
        }
        for c in corr.iter_mut() {
            *c /= nt as f64;
        }
        // (b) recovery: pick the layer by each prop (blind) → target |z| there; vs oracle/mean.
        let mut recov = [0f64; NPROP];
        let (mut oracle, mut meanq) = (0f64, 0f64);
        for tokrows in &per_token {
            let argmax = |key: &dyn Fn(&(f64, [f64; NPROP])) -> f64| -> f64 {
                let l = (0..tokrows.len())
                    .max_by(|&a, &b| key(&tokrows[a]).partial_cmp(&key(&tokrows[b])).unwrap())
                    .unwrap();
                tokrows[l].0
            };
            for (j, r) in recov.iter_mut().enumerate() {
                *r += argmax(&|row| row.1[j]);
            }
            oracle += argmax(&|row| row.0);
            meanq += tokrows.iter().map(|(tz, _)| *tz).sum::<f64>() / tokrows.len() as f64;
        }

        println!("\n══ §38 — blind score-property → best-layer selection (case {i}, tool={truth}, {nt} tokens) ══");
        println!("  (a) mean per-token Pearson r ( blind prop  vs  layer's target |z| ):");
        for j in 0..NPROP {
            println!("       {:<9} r = {:>6.3}", pnames[j], corr[j]);
        }
        println!("  (b) target |z| recovered by picking the layer BLIND via each prop:");
        println!("       {:<9} {:>6.2}", "ORACLE", oracle / nt as f64);
        for j in 0..NPROP {
            println!("       {:<9} {:>6.2}", pnames[j], recov[j] / nt as f64);
        }
        println!(
            "       {:<9} {:>6.2}  (random-layer baseline)",
            "mean",
            meanq / nt as f64
        );
    }
    Ok(())
}

pub(super) fn s39(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §39 — first end-to-end BLIND readout: spread-weighted layers × all tokens.
    //
    //  §38 found raw_std (a layer's score spread over the 93 candidates) is a label-free
    //  proxy for that layer's discriminative power. §39 uses it for real: aggregate the
    //  per-def z over ALL the call's tokens, weighting each layer by its spread — NO
    //  label anywhere (no target z, no hand-picked layers). Variants:
    //    A sum_z     Σ_tok Σ_layer z              (all layers equal)
    //    B std·z     Σ_tok Σ_layer std·z          (spread-weighted)
    //    C std²·z    Σ_tok Σ_layer std²·z         (spread-weighted harder)
    //    D topK_std  Σ_tok Σ_{top-K std layers} z (hard-select high-spread layers)
    //  Report the target's honest rank for each (direction is a single global bit,
    //  calibratable on train; we show the target's natural direction). Run
    //  `S21_ONLY=1 S39=1` (`S39_CASE`, `S39_K` for D's layer count).
    if std::env::var("S39").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S39_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let kk: usize = std::env::var("S39_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let n_defs = def_sign.len();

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

        // Per token: the four variant contributions over defs. Summed across tokens.
        let zero4 = || {
            [
                vec![0f64; n_defs],
                vec![0f64; n_defs],
                vec![0f64; n_defs],
                vec![0f64; n_defs],
            ]
        };
        let totals = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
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
                // per-layer z over defs + raw std.
                let mut zl: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
                let mut stds: Vec<f64> = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let scores: Vec<f32> = (0..n_defs)
                        .map(|di| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[di][l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, LAYER_P)]
                        })
                        .collect();
                    let (mean, std) = mean_std(&scores);
                    zl.push(
                        scores
                            .iter()
                            .map(|&s| (s - mean) as f64 / std.max(1e-6) as f64)
                            .collect(),
                    );
                    stds.push(std as f64);
                }
                // top-K layers by std (this token) for variant D.
                let mut by_std: Vec<usize> = (0..n_layers).collect();
                by_std.sort_by(|&a, &b| stds[b].partial_cmp(&stds[a]).unwrap());
                let topk: Vec<usize> = by_std[..kk.min(n_layers)].to_vec();
                let mut acc = zero4();
                for l in 0..n_layers {
                    for d in 0..n_defs {
                        let z = zl[l][d];
                        acc[0][d] += z;
                        acc[1][d] += stds[l] * z;
                        acc[2][d] += stds[l] * stds[l] * z;
                    }
                }
                for &l in &topk {
                    for d in 0..n_defs {
                        acc[3][d] += zl[l][d];
                    }
                }
                acc
            })
            .reduce(zero4, |mut a, b| {
                for v in 0..4 {
                    for d in 0..n_defs {
                        a[v][d] += b[v][d];
                    }
                }
                a
            });

        println!(
            "\n══ §39 — blind spread-weighted readout, all {} tokens (case {i}, tool={truth}) ══",
            resp.len()
        );
        println!(
            "  {:<10} {:>9} {:>4}  {:>7}  {:>9}",
            "variant", "tgt rank", "dir", "tgt z", "fam ⟨z⟩"
        );
        let names = ["A sum_z", "B std·z", "C std²·z", &format!("D top{kk}_std")];
        for v in 0..4 {
            let comb = &totals[v];
            let (mean, std) = {
                let m = comb.iter().sum::<f64>() / n_defs as f64;
                let sd = (comb.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n_defs as f64).sqrt();
                (m, sd.max(1e-9))
            };
            let mut tz = 0f64;
            let mut trank = n_defs;
            let mut tdir = "hi";
            for &td in &truth_defs {
                let z = (comb[td] - mean) / std;
                let rhi = 1 + comb.iter().filter(|&&v| v > comb[td]).count();
                let rlo = 1 + comb.iter().filter(|&&v| v < comb[td]).count();
                let (rank, dir) = if rhi <= rlo { (rhi, "hi") } else { (rlo, "lo") };
                if z.abs() > tz.abs() {
                    tz = z;
                    trank = rank;
                    tdir = dir;
                }
            }
            let fam_z = if family.is_empty() {
                0.0
            } else {
                family.iter().map(|&f| (comb[f] - mean) / std).sum::<f64>() / family.len() as f64
            };
            println!(
                "  {:<10} {:>5}/{:<3} {:>4}  {:>7.2}  {:>9.2}",
                names[v], trank, n_defs, tdir, tz, fam_z
            );
        }
    }
    Ok(())
}

pub(super) fn s40(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §40 — per-token HIT-COUNT vote (keep the §38 spread layer-selection).
    //
    //  §39 summed magnitudes across tokens. §40 votes instead: each decode token
    //  computes its blind score (top-K std layers by §38, z summed), picks its single
    //  best def (LOW direction — §39's calibration: target sits low), and that def gets
    //  a hit. Rank defs by hit count → the def the most tokens land on wins. Robust to
    //  noisy tokens (one vote each, not magnitude). Also a top-3 vote for the family.
    //  Run `S21_ONLY=1 S40=1` (`S40_CASE`, `S40_K` = std-layer count).
    if std::env::var("S40").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S40_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let kk: usize = std::env::var("S40_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let n_defs = def_sign.len();

        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();

        // Per token: its top-3 best defs (lowest blind score) → votes.
        let votes: Vec<[usize; 3]> = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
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
                let mut zl: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
                let mut stds: Vec<f64> = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let scores: Vec<f32> = (0..n_defs)
                        .map(|di| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[di][l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, LAYER_P)]
                        })
                        .collect();
                    let (mean, std) = mean_std(&scores);
                    zl.push(
                        scores
                            .iter()
                            .map(|&s| (s - mean) as f64 / std.max(1e-6) as f64)
                            .collect(),
                    );
                    stds.push(std as f64);
                }
                let mut by_std: Vec<usize> = (0..n_layers).collect();
                by_std.sort_by(|&a, &b| stds[b].partial_cmp(&stds[a]).unwrap());
                let topk = &by_std[..kk.min(n_layers)];
                let tscore: Vec<f64> = (0..n_defs)
                    .map(|d| topk.iter().map(|&l| zl[l][d]).sum())
                    .collect();
                let mut order: Vec<usize> = (0..n_defs).collect();
                order.sort_by(|&a, &b| tscore[a].partial_cmp(&tscore[b]).unwrap()); // LOW = best
                [order[0], order[1], order[2]]
            })
            .collect();

        let nt = votes.len();
        let mut hits1 = vec![0u32; n_defs];
        let mut hits3 = vec![0u32; n_defs];
        for v in &votes {
            hits1[v[0]] += 1;
            for &h in v {
                hits3[h] += 1;
            }
        }
        let rank_of = |hits: &[u32], td: usize| -> usize {
            1 + hits.iter().filter(|&&h| h > hits[td]).count()
        };
        let mut order1: Vec<usize> = (0..n_defs).collect();
        order1.sort_by(|&a, &b| hits1[b].cmp(&hits1[a]));

        println!("\n══ §40 — per-token hit-count vote (case {i}, tool={truth}, {nt} tokens, top-{kk} std layers) ══");
        println!("  direction = lo · each token votes its single best def:");
        for (rank, &d) in order1.iter().take(8).enumerate() {
            if hits1[d] == 0 {
                break;
            }
            let mark = if truth_defs.contains(&d) {
                " ◀ TARGET"
            } else {
                ""
            };
            println!(
                "  {:>3}. {:<28} hits {:>3}/{}{}",
                rank + 1,
                def_sign[d].0,
                hits1[d],
                nt,
                mark
            );
        }
        for &td in &truth_defs {
            println!(
                "  target '{}':  top-1 vote rank {}/{} ({} hits)  ·  top-3 vote rank {}/{} ({} hits)",
                def_sign[td].0,
                rank_of(&hits1, td),
                n_defs,
                hits1[td],
                rank_of(&hits3, td),
                n_defs,
                hits3[td]
            );
        }
    }
    Ok(())
}

pub(super) fn s41(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §41 — CONFIDENCE-weighted token aggregation.
    //
    //  §40's top-1 vote gave the target 0 (never the single best), so re-weighting
    //  votes can't help. Instead weight each token's SCORE CONTRIBUTION to the §39 sum
    //  by the token's confidence — keep "near-top accumulates" (got rank 6–7) but let
    //  confident/discriminative tokens dominate and generic ones fade. Confidence
    //  candidates: layer-spread (mean raw_std of the token's top-K std layers — §38 at
    //  the token level), def-spread (how separated the token's 93 def-scores are),
    //  margin (its top-1 vs top-2 gap). combined[def] = Σ_tok conf·(Σ_{topK} z[def]).
    //  Run `S21_ONLY=1 S41=1` (`S41_CASE`, `S41_K`).
    if std::env::var("S41").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S41_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let kk: usize = std::env::var("S41_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let n_defs = def_sign.len();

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

        // Per token: (def scores from top-K std layers, layer-spread, def-spread, margin).
        let per_token: Vec<(Vec<f64>, f64, f64, f64)> = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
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
                let mut zl: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
                let mut stds: Vec<f64> = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let scores: Vec<f32> = (0..n_defs)
                        .map(|di| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[di][l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, LAYER_P)]
                        })
                        .collect();
                    let (mean, std) = mean_std(&scores);
                    zl.push(
                        scores
                            .iter()
                            .map(|&s| (s - mean) as f64 / std.max(1e-6) as f64)
                            .collect(),
                    );
                    stds.push(std as f64);
                }
                let mut by_std: Vec<usize> = (0..n_layers).collect();
                by_std.sort_by(|&a, &b| stds[b].partial_cmp(&stds[a]).unwrap());
                let topk = &by_std[..kk.min(n_layers)];
                let layerspread = topk.iter().map(|&l| stds[l]).sum::<f64>() / kk as f64;
                let tscore: Vec<f64> = (0..n_defs)
                    .map(|d| topk.iter().map(|&l| zl[l][d]).sum())
                    .collect();
                let m = tscore.iter().sum::<f64>() / n_defs as f64;
                let defspread =
                    (tscore.iter().map(|x| (x - m).powi(2)).sum::<f64>() / n_defs as f64).sqrt();
                let mut sorted = tscore.clone();
                sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let margin = sorted.get(1).copied().unwrap_or(0.0) - sorted[0]; // lo: 2nd − 1st ≥ 0
                (tscore, layerspread, defspread, margin)
            })
            .collect();

        type Wf = Box<dyn Fn(f64, f64, f64) -> f64>;
        let schemes: Vec<(&str, Wf)> = vec![
            ("uniform", Box::new(|_, _, _| 1.0)),
            ("layerspread", Box::new(|ls, _, _| ls)),
            ("defspread", Box::new(|_, ds, _| ds)),
            ("margin", Box::new(|_, _, m| m)),
            ("lspr*margin", Box::new(|ls, _, m| ls * m)),
            ("dspr*margin", Box::new(|_, ds, m| ds * m)),
        ];

        println!("\n══ §41 — confidence-weighted aggregation (case {i}, tool={truth}, {} tokens, top-{kk}) ══", resp.len());
        println!(
            "  {:<13} {:>9} {:>4}  {:>7}  {:>9}",
            "confidence", "tgt rank", "dir", "tgt z", "fam ⟨z⟩"
        );
        for (name, wf) in &schemes {
            let mut comb = vec![0f64; n_defs];
            for (ts, ls, ds, m) in &per_token {
                let w = wf(*ls, *ds, *m);
                for d in 0..n_defs {
                    comb[d] += w * ts[d];
                }
            }
            let mean = comb.iter().sum::<f64>() / n_defs as f64;
            let std = (comb.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / n_defs as f64)
                .sqrt()
                .max(1e-9);
            let mut tz = 0f64;
            let mut trank = n_defs;
            let mut tdir = "hi";
            for &td in &truth_defs {
                let z = (comb[td] - mean) / std;
                let rhi = 1 + comb.iter().filter(|&&v| v > comb[td]).count();
                let rlo = 1 + comb.iter().filter(|&&v| v < comb[td]).count();
                let (rank, dir) = if rhi <= rlo { (rhi, "hi") } else { (rlo, "lo") };
                if z.abs() > tz.abs() {
                    tz = z;
                    trank = rank;
                    tdir = dir;
                }
            }
            let fam_z = if family.is_empty() {
                0.0
            } else {
                family.iter().map(|&f| (comb[f] - mean) / std).sum::<f64>() / family.len() as f64
            };
            println!(
                "  {:<13} {:>5}/{:<3} {:>4}  {:>7.2}  {:>9.2}",
                name, trank, n_defs, tdir, tz, fam_z
            );
        }
    }
    Ok(())
}

pub(super) fn s42(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §42 — top-N hit count (each token adds +1 to each of its N best defs).
    //
    //  Per decode token: blind score (top-K std layers, §38), pick the N lowest-scoring
    //  defs (lo direction), +1 to each. After all tokens, rank defs by total hits. A
    //  softer vote than §40's top-1 — a def that is consistently *near* the top (top-N)
    //  every token accumulates, even if rarely #1. Full leaderboard shown (★=target,
    //  ·=family). Run `S21_ONLY=1 S42=1` (`S42_CASE`, `S42_K`=std layers, `S42_N`=top-N).
    if std::env::var("S42").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S42_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let kk: usize = std::env::var("S42_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(8);
        let nn: usize = std::env::var("S42_N")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(3);
        let n_defs = def_sign.len();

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
        let truth_defs: Vec<usize> = def_sign
            .iter()
            .enumerate()
            .filter(|(_, (t, _))| *t == truth)
            .map(|(j, _)| j)
            .collect();
        let tstem = stem(&truth);

        let votes: Vec<Vec<usize>> = resp
            .par_iter()
            .map(|&tk| {
                let q_sign = sign_pack(&tool_q_float[i][tk]);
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
                let mut zl: Vec<Vec<f64>> = Vec::with_capacity(n_layers);
                let mut stds: Vec<f64> = Vec::with_capacity(n_layers);
                for l in 0..n_layers {
                    let scores: Vec<f32> = (0..n_defs)
                        .map(|di| {
                            let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                .map(|h| head_val[di][l * N_KV_HEAD + h])
                                .collect();
                            hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                            hs[pidx(N_KV_HEAD, LAYER_P)]
                        })
                        .collect();
                    let (mean, std) = mean_std(&scores);
                    zl.push(
                        scores
                            .iter()
                            .map(|&s| (s - mean) as f64 / std.max(1e-6) as f64)
                            .collect(),
                    );
                    stds.push(std as f64);
                }
                let mut by_std: Vec<usize> = (0..n_layers).collect();
                by_std.sort_by(|&a, &b| stds[b].partial_cmp(&stds[a]).unwrap());
                let topk = &by_std[..kk.min(n_layers)];
                let tscore: Vec<f64> = (0..n_defs)
                    .map(|d| topk.iter().map(|&l| zl[l][d]).sum())
                    .collect();
                let mut order: Vec<usize> = (0..n_defs).collect();
                order.sort_by(|&a, &b| tscore[a].partial_cmp(&tscore[b]).unwrap()); // LOW = best
                order[..nn.min(n_defs)].to_vec()
            })
            .collect();

        let nt = votes.len();
        let mut hits = vec![0u32; n_defs];
        for v in &votes {
            for &d in v {
                hits[d] += 1;
            }
        }
        let mut order: Vec<usize> = (0..n_defs).collect();
        order.sort_by(|&a, &b| hits[b].cmp(&hits[a]));

        println!("\n══ §42 — top-{nn} hit count (case {i}, tool={truth}, {nt} tokens, top-{kk} std layers) ══");
        println!("  leaderboard (★=target, ·=family share stem '{tstem}'):");
        for (rank, &d) in order.iter().take(12).enumerate() {
            if hits[d] == 0 {
                break;
            }
            let mark = if truth_defs.contains(&d) {
                "★"
            } else if stem(&def_sign[d].0) == tstem {
                "·"
            } else {
                " "
            };
            println!(
                "  {} {:>3}. {:<28} hits {:>3}/{}",
                mark,
                rank + 1,
                def_sign[d].0,
                hits[d],
                nt
            );
        }
        for &td in &truth_defs {
            let rank = 1 + hits.iter().filter(|&&h| h > hits[td]).count();
            println!(
                "  target '{}': rank {}/{} ({} hits)",
                def_sign[td].0, rank, n_defs, hits[td]
            );
        }
    }
    Ok(())
}
