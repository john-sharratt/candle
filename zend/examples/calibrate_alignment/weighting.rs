//! §43–§45, layer weighting, z clamps and the cross-case sweep.
//!
//! §43 scans layer weightings by score spread; §44 clamps the per-layer z to
//! one sign of evidence; §45 sweeps the blind readout across all cases.

use super::*;

pub(super) fn s43(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §43 — WEIGHTED-sum scan: which layer weighting (by score-spread) wins?
    //
    //  Back to the §39 magnitude sum (best so far, rank 6–7), now scanning the per-layer
    //  weight as a function of that layer's score-spread (raw_std, the §38 selector):
    //  combined[def] = Σ_tok Σ_layer w(std_l)·z_l[def]. Tries uniform, std^{0.5,1,1.5,2},
    //  std-rank, top-{4,8,16} hard-select, std>median threshold, and relu of the
    //  standardized std. Reports each scheme's blind target rank, sorted best-first.
    //  Run `S21_ONLY=1 S43=1` (`S43_CASE`).
    if std::env::var("S43").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S43_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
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
        const NS: usize = 11;
        let snames = [
            "uniform",
            "sqrt(std)",
            "std",
            "std^1.5",
            "std^2",
            "std-rank",
            "top4",
            "top8",
            "top16",
            "std>med",
            "relu_zstd",
        ];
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

        let zeros = || vec![vec![0f64; n_defs]; NS];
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
                // derived: descending std rank, median, mean/sd of stds.
                let mut by_std: Vec<usize> = (0..n_layers).collect();
                by_std.sort_by(|&a, &b| stds[b].partial_cmp(&stds[a]).unwrap());
                let mut rank_desc = vec![0usize; n_layers];
                for (r, &l) in by_std.iter().enumerate() {
                    rank_desc[l] = r;
                }
                let mut ss = stds.clone();
                ss.sort_by(|a, b| a.partial_cmp(b).unwrap());
                let median = ss[n_layers / 2];
                let smean = stds.iter().sum::<f64>() / n_layers as f64;
                let ssd = (stds.iter().map(|x| (x - smean).powi(2)).sum::<f64>() / n_layers as f64)
                    .sqrt()
                    .max(1e-9);
                let wof = |s: usize, l: usize| -> f64 {
                    let sd = stds[l];
                    match s {
                        0 => 1.0,
                        1 => sd.sqrt(),
                        2 => sd,
                        3 => sd.powf(1.5),
                        4 => sd * sd,
                        5 => (n_layers - rank_desc[l]) as f64 / n_layers as f64,
                        6 => (rank_desc[l] < 4) as u8 as f64,
                        7 => (rank_desc[l] < 8) as u8 as f64,
                        8 => (rank_desc[l] < 16) as u8 as f64,
                        9 => {
                            if sd > median {
                                sd
                            } else {
                                0.0
                            }
                        }
                        _ => ((sd - smean) / ssd).max(0.0),
                    }
                };
                let mut acc = zeros();
                for s in 0..NS {
                    for l in 0..n_layers {
                        let w = wof(s, l);
                        if w == 0.0 {
                            continue;
                        }
                        for d in 0..n_defs {
                            acc[s][d] += w * zl[l][d];
                        }
                    }
                }
                acc
            })
            .reduce(zeros, |mut a, b| {
                for s in 0..NS {
                    for d in 0..n_defs {
                        a[s][d] += b[s][d];
                    }
                }
                a
            });

        let mut rows: Vec<(usize, f64, &str, f64, &str)> = Vec::new(); // (rank, z, dir, famz, name)
        for s in 0..NS {
            let comb = &totals[s];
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
            let famz = if family.is_empty() {
                0.0
            } else {
                family.iter().map(|&f| (comb[f] - mean) / std).sum::<f64>() / family.len() as f64
            };
            rows.push((trank, tz, tdir, famz, snames[s]));
        }
        rows.sort_by(|a, b| a.0.cmp(&b.0));
        println!(
            "\n══ §43 — layer-weighting scan, blind sum over {} tokens (case {i}, tool={truth}) ══",
            resp.len()
        );
        println!(
            "  {:<11} {:>9} {:>4} {:>7} {:>9}",
            "weighting", "tgt rank", "dir", "tgt z", "fam ⟨z⟩"
        );
        for (rank, z, dir, famz, name) in &rows {
            println!(
                "  {:<11} {:>5}/{:<3} {:>4} {:>7.2} {:>9.2}",
                name, rank, n_defs, dir, z, famz
            );
        }
    }
    Ok(())
}

pub(super) fn s44(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §44 — clamp the per-layer z: which sign of evidence to keep?
    //
    //  The layers split on direction (some +z, some −z); summing them partially cancels.
    //  Try clamping each per-def per-layer z before the blind sum over all tokens:
    //    raw  Σ z          (baseline)
    //    pos  Σ max(0,z)   (DITCH negative — keep only high-mismatch evidence)
    //    neg  Σ min(0,z)   (ditch positive — keep only good-match evidence)
    //    abs  Σ |z|        (magnitude of deviation, either way)
    //  Uniform layer weight to isolate the clamp. Run `S21_ONLY=1 S44=1` (`S44_CASE`).
    if std::env::var("S44").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let i: usize = std::env::var("S44_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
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
        const NS: usize = 4;
        let snames = ["raw Σz", "pos Σmax(0,z)", "neg Σmin(0,z)", "abs Σ|z|"];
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

        let zeros = || vec![vec![0f64; n_defs]; NS];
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
                let mut acc = zeros();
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
                    for d in 0..n_defs {
                        let z = (scores[d] - mean) as f64 / std.max(1e-6) as f64;
                        acc[0][d] += z;
                        acc[1][d] += z.max(0.0);
                        acc[2][d] += z.min(0.0);
                        acc[3][d] += z.abs();
                    }
                }
                acc
            })
            .reduce(zeros, |mut a, b| {
                for s in 0..NS {
                    for d in 0..n_defs {
                        a[s][d] += b[s][d];
                    }
                }
                a
            });

        println!(
            "\n══ §44 — z-clamp variants, blind sum over {} tokens (case {i}, tool={truth}) ══",
            resp.len()
        );
        println!(
            "  {:<14} {:>9} {:>4} {:>7} {:>9}",
            "variant", "tgt rank", "dir", "tgt z", "fam ⟨z⟩"
        );
        for s in 0..NS {
            let comb = &totals[s];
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
            let famz = if family.is_empty() {
                0.0
            } else {
                family.iter().map(|&f| (comb[f] - mean) / std).sum::<f64>() / family.len() as f64
            };
            println!(
                "  {:<14} {:>5}/{:<3} {:>4} {:>7.2} {:>9.2}",
                snames[s], trank, n_defs, tdir, tz, famz
            );
        }
    }
    Ok(())
}

pub(super) fn s45(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §45 — CROSS-CASE sweep of the blind readout (all 186 cases).
    //
    //  The §39–§44 readout, run on EVERY case: per token, p25-head / p75-layer mismatch
    //  → per-layer z, sqrt(std)-weighted (§38), summed over all the call's tokens; rank
    //  the target def (calibrated LOW direction). Reports Top-1/5/10 + median rank for
    //  the fixed-lo rule (and hi / per-case-best as references), plus a family-size
    //  breakdown — is rank driven by how many confusable siblings a tool has? This is
    //  the honest number telnet (rank 6, 8 siblings) was one hard point of. Run
    //  `S21_ONLY=1 S45=1` (`S45_MAXTOK` caps tokens/case, default all).
    if std::env::var("S45").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let maxtok: usize = std::env::var("S45_MAXTOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(usize::MAX);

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
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        // Per valid case: (rank_lo, rank_hi, family_size).
        let results: Vec<(usize, usize, usize)> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let truth_defs: Vec<usize> = def_sign
                    .iter()
                    .enumerate()
                    .filter(|(_, (t, _))| t == truth)
                    .map(|(j, _)| j)
                    .collect();
                if truth_defs.is_empty() {
                    return None;
                }
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tstem = stem(truth);
                let famsize = def_sign
                    .iter()
                    .enumerate()
                    .filter(|(j, (t, _))| stem(t) == tstem && !truth_defs.contains(j))
                    .count();
                let mut comb = vec![0f64; n_defs];
                for &tk in resp.iter().take(maxtok) {
                    if tk >= tool_q_float[ci].len() {
                        continue;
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
                            .map(|di| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[di][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let (mean, std) = mean_std(&scores);
                        let w = (std as f64).sqrt();
                        for d in 0..n_defs {
                            comb[d] += w * (scores[d] - mean) as f64 / std.max(1e-6) as f64;
                        }
                    }
                }
                let mut rlo = n_defs;
                let mut rhi = n_defs;
                for &td in &truth_defs {
                    rlo = rlo.min(1 + comb.iter().filter(|&&v| v < comb[td]).count());
                    rhi = rhi.min(1 + comb.iter().filter(|&&v| v > comb[td]).count());
                }
                Some((rlo, rhi, famsize))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        let stats = |sel: &dyn Fn(&(usize, usize, usize)) -> usize| -> (f64, f64, f64, usize) {
            let mut ranks: Vec<usize> = results.iter().map(sel).collect();
            ranks.sort_unstable();
            let t1 = pct(ranks.iter().filter(|&&r| r == 1).count());
            let t5 = pct(ranks.iter().filter(|&&r| r <= 5).count());
            let t10 = pct(ranks.iter().filter(|&&r| r <= 10).count());
            let med = ranks[ranks.len() / 2];
            (t1, t5, t10, med)
        };
        println!(
            "\n══ §45 — cross-case blind readout: {} valid cases (of {n_cases}), {} defs ══",
            n, n_defs
        );
        println!("  metric: spread(sqrt-std)-weighted z-sum over all call tokens · chance T1/T5 = {:.1}/{:.1}%", pct(1), pct(5));
        println!(
            "  {:<14} {:>7} {:>7} {:>7} {:>8}",
            "direction", "Top-1%", "Top-5%", "Top-10%", "med rank"
        );
        for (name, f) in [
            (
                "fixed-lo",
                &(|r: &(usize, usize, usize)| r.0) as &dyn Fn(&(usize, usize, usize)) -> usize,
            ),
            ("fixed-hi", &(|r: &(usize, usize, usize)| r.1)),
            ("per-case best", &(|r: &(usize, usize, usize)| r.0.min(r.1))),
        ] {
            let (t1, t5, t10, med) = stats(f);
            println!(
                "  {:<14} {:>6.1} {:>7.1} {:>7.1} {:>8}",
                name, t1, t5, t10, med
            );
        }
        // Family-size breakdown (fixed-lo rank).
        println!("  fixed-lo rank by family size (siblings sharing the stem):");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = results
                .iter()
                .filter(|r| r.2 >= lo && r.2 <= hi)
                .map(|r| r.0)
                .collect();
            if sub.is_empty() {
                continue;
            }
            let mut s = sub.clone();
            s.sort_unstable();
            let t1 = 100.0 * s.iter().filter(|&&r| r == 1).count() as f64 / s.len() as f64;
            let t5 = 100.0 * s.iter().filter(|&&r| r <= 5).count() as f64 / s.len() as f64;
            println!(
                "    fam {:<4} n={:<4} Top-1 {:>5.1}%  Top-5 {:>5.1}%  med rank {}",
                lbl,
                s.len(),
                t1,
                t5,
                s[s.len() / 2]
            );
        }
    }
    Ok(())
}
