//! §46–§49, streak rewards and similar-K hit sharing.
//!
//! §46 rewards a head's lock-on streak; §47 shares hits between similar-K
//! definitions so siblings stop stealing each other's hits; §48 shares them
//! per layer; §49 decouples the content-only cosine from all-token scoring.

use super::*;

pub(super) fn s46(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §46 — per-head lock-on with exponential streak reward.
    //
    //  For every decode token, each head picks its single best def (lowest mismatch).
    //  Per (head, def) the n-th hit is worth 1,2,4,8,16,16,… (doubling, capped at 16) —
    //  so a head that KEEPS committing to the same def is rewarded exponentially. Total
    //  the escalated reward across all heads per def, rank for Top-1/Top-5. Cross-case.
    //  Run `S21_ONLY=1 S46=1` (`S46_MAXTOK`).
    if std::env::var("S46").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let maxtok: usize = std::env::var("S46_MAXTOK")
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
        // n-th hit worth min(2^(n-1),16); cumulative reward for c hits by one head on one def.
        fn reward(c: u32) -> u64 {
            let mut total = 0u64;
            let mut inc = 1u64;
            for _ in 0..c {
                total += inc.min(16);
                inc = (inc * 2).min(16);
            }
            total
        }
        const HEAD_P: f32 = 0.25;
        const LAYER_P: f32 = 0.75;
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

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
                let mut hits_lo = vec![0u32; n_heads * n_defs];
                let mut hits_hi = vec![0u32; n_heads * n_defs];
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
                    let _ = LAYER_P;
                    for hh in 0..n_heads {
                        let (mut blo, mut bhi) = (0usize, 0usize);
                        let (mut vlo, mut vhi) = (f32::MAX, f32::MIN);
                        for d in 0..n_defs {
                            let v = head_val[d][hh];
                            if v < vlo {
                                vlo = v;
                                blo = d;
                            }
                            if v > vhi {
                                vhi = v;
                                bhi = d;
                            }
                        }
                        hits_lo[hh * n_defs + blo] += 1;
                        hits_hi[hh * n_defs + bhi] += 1;
                    }
                }
                let mut tot_lo = vec![0u64; n_defs];
                let mut tot_hi = vec![0u64; n_defs];
                for hh in 0..n_heads {
                    for d in 0..n_defs {
                        tot_lo[d] += reward(hits_lo[hh * n_defs + d]);
                        tot_hi[d] += reward(hits_hi[hh * n_defs + d]);
                    }
                }
                let mut rlo = n_defs;
                let mut rhi = n_defs;
                for &td in &truth_defs {
                    rlo = rlo.min(1 + tot_lo.iter().filter(|&&v| v > tot_lo[td]).count());
                    rhi = rhi.min(1 + tot_hi.iter().filter(|&&v| v > tot_hi[td]).count());
                }
                Some((rlo, rhi, famsize))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        let stats = |sel: &dyn Fn(&(usize, usize, usize)) -> usize| -> (f64, f64, f64, usize) {
            let mut r: Vec<usize> = results.iter().map(sel).collect();
            r.sort_unstable();
            (
                pct(r.iter().filter(|&&x| x == 1).count()),
                pct(r.iter().filter(|&&x| x <= 5).count()),
                pct(r.iter().filter(|&&x| x <= 10).count()),
                r[r.len() / 2],
            )
        };
        println!("\n══ §46 — per-head lock-on streak reward: {} cases, {} defs (chance T1/T5 1.1/5.4%) ══", n, n_defs);
        println!(
            "  {:<14} {:>7} {:>7} {:>7} {:>8}",
            "direction", "Top-1%", "Top-5%", "Top-10%", "med rank"
        );
        for (name, f) in [
            (
                "lo (argmin)",
                &(|r: &(usize, usize, usize)| r.0) as &dyn Fn(&(usize, usize, usize)) -> usize,
            ),
            ("hi (argmax)", &(|r: &(usize, usize, usize)| r.1)),
            ("per-case best", &(|r: &(usize, usize, usize)| r.0.min(r.1))),
        ] {
            let (t1, t5, t10, med) = stats(f);
            println!(
                "  {:<14} {:>6.1} {:>7.1} {:>7.1} {:>8}",
                name, t1, t5, t10, med
            );
        }
        println!("  lo rank by family size:");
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

pub(super) fn s47(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §47 — similar-K hit sharing (stop siblings stealing each other's hits).
    //
    //  Per token × per layer, get the top-1 hit def (lowest mismatch). Then boost EVERY
    //  def by its cosine similarity to the hit's K — so confusable defs (similar K, e.g.
    //  the session_list family) all get credited together instead of one stealing the
    //  vote. Def-def cosine from the mean def K (def_mw). Three variants: plain (no
    //  boost), soft (raw cosine), hard (cosine > thresh → +1). Cross-case Top-1/5.
    //  Run `S21_ONLY=1 S47=1` (`S47_THRESH` default 0.7).
    if std::env::var("S47").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let thresh: f64 = std::env::var("S47_THRESH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.7);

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

        // Def-def cosine similarity from the mean (non-structural) def K.
        let dnorm: Vec<Vec<f32>> = def_mw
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
                        dnorm[a]
                            .iter()
                            .zip(&dnorm[b])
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
        let results: Vec<([usize; 3], usize)> = (0..n_cases)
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
                let mut sc = [vec![0f64; n_defs], vec![0f64; n_defs], vec![0f64; n_defs]];
                for &tk in resp.iter() {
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
                        let ls: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[d][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let mut top1 = 0usize;
                        let mut best = f32::MAX;
                        for d in 0..n_defs {
                            if ls[d] < best {
                                best = ls[d];
                                top1 = d;
                            }
                        }
                        for d in 0..n_defs {
                            let s = smat[top1][d];
                            sc[0][d] += (d == top1) as u8 as f64;
                            sc[1][d] += s.max(0.0);
                            sc[2][d] += (s > thresh) as u8 as f64;
                        }
                    }
                }
                let rank = |score: &[f64]| -> usize {
                    let mut r = n_defs;
                    for &td in &truth_defs {
                        r = r.min(1 + score.iter().filter(|&&v| v > score[td]).count());
                    }
                    r
                };
                Some(([rank(&sc[0]), rank(&sc[1]), rank(&sc[2])], famsize))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §47 — similar-K hit sharing: {} cases, {} defs (chance T1/T5 1.1/5.4%), thresh={thresh} ══", n, n_defs);
        println!(
            "  {:<16} {:>7} {:>7} {:>7} {:>8}",
            "variant", "Top-1%", "Top-5%", "Top-10%", "med rank"
        );
        for (vi, name) in ["plain (no boost)", "soft (cosine)", "hard (>thresh)"]
            .iter()
            .enumerate()
        {
            let mut r: Vec<usize> = results.iter().map(|(ranks, _)| ranks[vi]).collect();
            r.sort_unstable();
            println!(
                "  {:<16} {:>6.1} {:>7.1} {:>7.1} {:>8}",
                name,
                pct(r.iter().filter(|&&x| x == 1).count()),
                pct(r.iter().filter(|&&x| x <= 5).count()),
                pct(r.iter().filter(|&&x| x <= 10).count()),
                r[r.len() / 2]
            );
        }
        println!("  soft-variant rank by family size:");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = results
                .iter()
                .filter(|(_, f)| *f >= lo && *f <= hi)
                .map(|(r, _)| r[1])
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

pub(super) fn s48(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §48 — PER-LAYER similar-K hit sharing (§47 refined).
    //
    //  §47 boosted by GLOBAL mean-K cosine (Top-1 2.2). Here the boost uses the
    //  similarity at the HIT'S OWN LAYER — sharper, because the relevant K-neighborhood
    //  is tighter per layer. Per token × layer, get the top-1 hit, then boost every def
    //  by its per-layer K cosine to the hit. Variants: per-layer cosine, per-layer
    //  cosine², and the global cosine (§47 baseline). Cross-case Top-1/5.
    //  Run `S21_ONLY=1 S48=1`.
    if std::env::var("S48").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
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

        // Per-(def, layer) unit K slice from the mean (non-structural) def K.
        let unit: Vec<Vec<Vec<f32>>> = def_mw
            .iter()
            .map(|(_, v)| {
                (0..n_layers)
                    .map(|l| {
                        let sl = &v[l * PER_LAYER_DIM..(l + 1) * PER_LAYER_DIM];
                        let nrm = sl.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                        sl.iter().map(|x| x / nrm).collect()
                    })
                    .collect()
            })
            .collect();
        // Per-layer cosine matrix smat[l][a][b].
        let smat: Vec<Vec<Vec<f64>>> = (0..n_layers)
            .into_par_iter()
            .map(|l| {
                (0..n_defs)
                    .map(|a| {
                        (0..n_defs)
                            .map(|b| {
                                unit[a][l]
                                    .iter()
                                    .zip(&unit[b][l])
                                    .map(|(x, y)| x * y)
                                    .sum::<f32>() as f64
                            })
                            .collect()
                    })
                    .collect()
            })
            .collect();
        // Global mean-K cosine (the §47 baseline).
        let gnorm: Vec<Vec<f32>> = def_mw
            .iter()
            .map(|(_, v)| {
                let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                v.iter().map(|x| x / nrm).collect()
            })
            .collect();
        let gmat: Vec<Vec<f64>> = (0..n_defs)
            .into_par_iter()
            .map(|a| {
                (0..n_defs)
                    .map(|b| {
                        gnorm[a]
                            .iter()
                            .zip(&gnorm[b])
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
        let results: Vec<([usize; 3], usize)> = (0..n_cases)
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
                let mut sc = [vec![0f64; n_defs], vec![0f64; n_defs], vec![0f64; n_defs]];
                for &tk in resp.iter() {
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
                        let ls: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[d][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let mut top1 = 0usize;
                        let mut best = f32::MAX;
                        for d in 0..n_defs {
                            if ls[d] < best {
                                best = ls[d];
                                top1 = d;
                            }
                        }
                        for d in 0..n_defs {
                            let sl = smat[l][top1][d].max(0.0);
                            sc[0][d] += sl;
                            sc[1][d] += sl * sl;
                            sc[2][d] += gmat[top1][d].max(0.0);
                        }
                    }
                }
                let rank = |score: &[f64]| -> usize {
                    let mut r = n_defs;
                    for &td in &truth_defs {
                        r = r.min(1 + score.iter().filter(|&&v| v > score[td]).count());
                    }
                    r
                };
                Some(([rank(&sc[0]), rank(&sc[1]), rank(&sc[2])], famsize))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §48 — per-layer similar-K hit sharing: {} cases, {} defs (chance T1/T5 1.1/5.4%) ══", n, n_defs);
        println!(
            "  {:<18} {:>7} {:>7} {:>7} {:>8}",
            "variant", "Top-1%", "Top-5%", "Top-10%", "med rank"
        );
        for (vi, name) in [
            "per-layer cosine",
            "per-layer cosine²",
            "global cosine (§47)",
        ]
        .iter()
        .enumerate()
        {
            let mut r: Vec<usize> = results.iter().map(|(ranks, _)| ranks[vi]).collect();
            r.sort_unstable();
            println!(
                "  {:<18} {:>6.1} {:>7.1} {:>7.1} {:>8}",
                name,
                pct(r.iter().filter(|&&x| x == 1).count()),
                pct(r.iter().filter(|&&x| x <= 5).count()),
                pct(r.iter().filter(|&&x| x <= 10).count()),
                r[r.len() / 2]
            );
        }
        println!("  per-layer-cosine rank by family size:");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = results
                .iter()
                .filter(|(_, f)| *f >= lo && *f <= hi)
                .map(|(r, _)| r[0])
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

pub(super) fn s49(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §49 — DECOUPLED similar-K boost: content-only cosine × all-token scoring.
    //
    //  §47/§48's def-def cosine came from the (all-token) mean K, which is scaffold-
    //  saturated (every pair ≈1). §49 computes the boost similarity from the CONTENT-only
    //  def mean K (def_content, structural always stripped) — a sharp neighborhood —
    //  while scoring still uses whatever token config is set (run with KEEP_STRUCT=1 for
    //  all-token scoring). Variants: content cosine (soft), the §47 all-token cosine
    //  (baseline), content cosine hard (>thresh, now meaningful). Cross-case Top-1/5.
    //  Run `S21_ONLY=1 KEEP_STRUCT=1 S49=1` (`S49_THRESH` default 0.5).
    if std::env::var("S49").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let thresh: f64 = std::env::var("S49_THRESH")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.5);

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

        // cosine matrix from a set of def vectors.
        let cos_mat = |src: &[(String, Vec<f32>)]| -> Vec<Vec<f64>> {
            let unit: Vec<Vec<f32>> = src
                .iter()
                .map(|(_, v)| {
                    let nrm = v.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-9);
                    v.iter().map(|x| x / nrm).collect()
                })
                .collect();
            (0..n_defs)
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
                .collect()
        };
        let cmat = cos_mat(def_content); // sharp, content-only
        let gmat = cos_mat(def_mw); // §47 baseline (all-token if KEEP_STRUCT)

        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let results: Vec<([usize; 3], usize)> = (0..n_cases)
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
                let mut sc = [vec![0f64; n_defs], vec![0f64; n_defs], vec![0f64; n_defs]];
                for &tk in resp.iter() {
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
                        let ls: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                let mut hs: Vec<f32> = (0..N_KV_HEAD)
                                    .map(|h| head_val[d][l * N_KV_HEAD + h])
                                    .collect();
                                hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                                hs[pidx(N_KV_HEAD, LAYER_P)]
                            })
                            .collect();
                        let mut top1 = 0usize;
                        let mut best = f32::MAX;
                        for d in 0..n_defs {
                            if ls[d] < best {
                                best = ls[d];
                                top1 = d;
                            }
                        }
                        for d in 0..n_defs {
                            sc[0][d] += cmat[top1][d].max(0.0);
                            sc[1][d] += gmat[top1][d].max(0.0);
                            sc[2][d] += (cmat[top1][d] > thresh) as u8 as f64;
                        }
                    }
                }
                let rank = |score: &[f64]| -> usize {
                    let mut r = n_defs;
                    for &td in &truth_defs {
                        r = r.min(1 + score.iter().filter(|&&v| v > score[td]).count());
                    }
                    r
                };
                Some(([rank(&sc[0]), rank(&sc[1]), rank(&sc[2])], famsize))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §49 — decoupled content-cosine boost: {} cases, {} defs (chance T1/T5 1.1/5.4%), thresh={thresh} ══", n, n_defs);
        println!(
            "  {:<20} {:>7} {:>7} {:>7} {:>8}",
            "variant", "Top-1%", "Top-5%", "Top-10%", "med rank"
        );
        for (vi, name) in [
            "content cosine (soft)",
            "all-token cosine (§47)",
            "content hard (>thr)",
        ]
        .iter()
        .enumerate()
        {
            let mut r: Vec<usize> = results.iter().map(|(ranks, _)| ranks[vi]).collect();
            r.sort_unstable();
            println!(
                "  {:<20} {:>6.1} {:>7.1} {:>7.1} {:>8}",
                name,
                pct(r.iter().filter(|&&x| x == 1).count()),
                pct(r.iter().filter(|&&x| x <= 5).count()),
                pct(r.iter().filter(|&&x| x <= 10).count()),
                r[r.len() / 2]
            );
        }
        println!("  content-cosine rank by family size:");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = results
                .iter()
                .filter(|(_, f)| *f >= lo && *f <= hi)
                .map(|(r, _)| r[0])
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
