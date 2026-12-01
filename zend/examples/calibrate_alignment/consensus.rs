//! §61–§64, head consensus as a blind layer selector.
//!
//! §61 uses head consensus to select layers; §62 weights layers by it; §63
//! picks layers for family-Top-1; §64 adds a per-definition null z against
//! promiscuous distractors.

use super::*;

pub(super) fn s61(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §61 — HEAD-CONSENSUS as a blind layer selector.
    //
    //  §56's clue: good layers have multiple heads independently agreeing on a winner;
    //  bad layers scatter. Blind, label-free. Per layer, each of its 4 heads names its
    //  top def (max Q·K); consensus = how many of the 4 agree on the modal def (0.25..1).
    //  Test: (a) does consensus predict the target's rank-1 layer (AUC)? (b) selecting
    //  the max-consensus layer, what Top-1/5? vs lo-spread and oracle. Cross-case.
    //  Run `S21_ONLY=1 S61=1`.
    if std::env::var("S61").is_ok() {
        use rayon::prelude::*;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let scale = (HEAD_DIM as f32).sqrt();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        // per case: Vec over layers of (consensus, target_rank_at_layer, std_of_layer)
        let per_case: Vec<Vec<(f64, usize, f64)>> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let target = def_sign.iter().position(|(t, _)| t == truth)?;
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                // head_qk[def][hh]
                let head_qk: Vec<Vec<f32>> = def_content
                    .iter()
                    .map(|(_, k)| {
                        (0..n_heads)
                            .map(|hh| {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                (0..HEAD_DIM)
                                    .map(|j| qf[base + j] * k[base + j])
                                    .sum::<f32>()
                                    / scale
                            })
                            .collect()
                    })
                    .collect();
                let out: Vec<(f64, usize, f64)> = (0..n_layers)
                    .map(|l| {
                        // each head's top def (max Q·K), consensus = modal agreement / 4.
                        let tops: Vec<usize> = (0..N_KV_HEAD)
                            .map(|h| {
                                let hh = l * N_KV_HEAD + h;
                                (0..n_defs)
                                    .max_by(|&a, &b| {
                                        head_qk[a][hh].partial_cmp(&head_qk[b][hh]).unwrap()
                                    })
                                    .unwrap()
                            })
                            .collect();
                        let mut best_cnt = 0;
                        for &d in &tops {
                            let c = tops.iter().filter(|&&x| x == d).count();
                            best_cnt = best_cnt.max(c);
                        }
                        let consensus = best_cnt as f64 / N_KV_HEAD as f64;
                        // layer score per def = mean Q·K over heads; target rank (high=good).
                        let ls: Vec<f32> = (0..n_defs)
                            .map(|d| {
                                (0..N_KV_HEAD)
                                    .map(|h| head_qk[d][l * N_KV_HEAD + h])
                                    .sum::<f32>()
                                    / N_KV_HEAD as f32
                            })
                            .collect();
                        let rank = 1 + ls.iter().filter(|&&v| v > ls[target]).count();
                        let (_, s) = mean_std(&ls);
                        (consensus, rank, s as f64)
                    })
                    .collect();
                Some(out)
            })
            .collect();
        let per_case: Vec<&Vec<(f64, usize, f64)>> = per_case.iter().collect();

        // (a) AUC: does consensus rank the rank-1 layers above the rest?
        let mut pos: Vec<f64> = Vec::new();
        let mut neg: Vec<f64> = Vec::new();
        for lc in &per_case {
            for &(cons, rank, _) in lc.iter() {
                if rank == 1 {
                    pos.push(cons);
                } else {
                    neg.push(cons);
                }
            }
        }
        let auc = {
            let mut all: Vec<(f64, bool)> = pos
                .iter()
                .map(|&x| (x, true))
                .chain(neg.iter().map(|&x| (x, false)))
                .collect();
            all.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
            let (n1, n0) = (pos.len(), neg.len());
            let mut rsum = 0.0;
            let mut i = 0;
            while i < all.len() {
                let mut j = i;
                while j < all.len() && all[j].0 == all[i].0 {
                    j += 1;
                }
                let ar = (i + 1 + j) as f64 / 2.0;
                for k in i..j {
                    if all[k].1 {
                        rsum += ar;
                    }
                }
                i = j;
            }
            if n1 == 0 || n0 == 0 {
                0.5
            } else {
                (rsum - n1 as f64 * (n1 as f64 + 1.0) / 2.0) / (n1 as f64 * n0 as f64)
            }
        };

        // (b) selectors: pick one layer/case, read target rank there.
        let n = per_case.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        let eval = |sel: &dyn Fn(&[(f64, usize, f64)]) -> usize| -> (f64, f64, usize) {
            let mut rr: Vec<usize> = per_case.iter().map(|lc| lc[sel(lc)].1).collect();
            rr.sort_unstable();
            (
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                rr[rr.len() / 2],
            )
        };
        let (cc1, cc5, ccm) = eval(&|lc| {
            (0..lc.len())
                .max_by(|&a, &b| lc[a].0.partial_cmp(&lc[b].0).unwrap())
                .unwrap()
        });
        let (ls1, ls5, lsm) = eval(&|lc| {
            (0..lc.len())
                .min_by(|&a, &b| lc[a].2.partial_cmp(&lc[b].2).unwrap())
                .unwrap()
        });
        let (or1, or5, orm) = eval(&|lc| (0..lc.len()).min_by_key(|&a| lc[a].1).unwrap());

        println!(
            "\n══ §61 — head-consensus blind layer selector ({n} cases, chance T1/T5 1.1/5.4%) ══"
        );
        println!(
            "  consensus → rank-1 layer  AUC = {:.3}  (0.5 = useless)",
            auc
        );
        println!(
            "  {:<22} {:>7} {:>7} {:>8}",
            "selector", "Top-1%", "Top-5%", "med rank"
        );
        println!(
            "  {:<22} {:>7.1} {:>7.1} {:>8}",
            "max-consensus (blind)", cc1, cc5, ccm
        );
        println!(
            "  {:<22} {:>7.1} {:>7.1} {:>8}",
            "lo-spread (blind)", ls1, ls5, lsm
        );
        println!(
            "  {:<22} {:>7.1} {:>7.1} {:>8}",
            "oracle best layer", or1, or5, orm
        );
    }
    Ok(())
}

pub(super) fn s62(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §62 — CONSENSUS-WEIGHTED layer aggregation (exploit §61's AUC 0.973).
    //
    //  Head-consensus marks decisive layers (AUC 0.973). Don't pick one — aggregate
    //  all layers weighted by consensus, so noise layers (~0 weight) drop out and the
    //  decisive layers vote. Variants (cross-case, Q·K):
    //    A sum            Σ_l z_l                          (unweighted baseline)
    //    B cons·z         Σ_l consensus_l · z_l            (consensus-weighted)
    //    C filter≥t       Σ_{cons≥t} z_l                   (hard-filter decisive)
    //    D winner-vote    Σ_{cons≥t} consensus_l·[winner]  (decisive layers vote winner)
    //  Run `S21_ONLY=1 S62=1` (`S62_T` filter threshold, default 0.5).
    if std::env::var("S62").is_ok() {
        use rayon::prelude::*;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let scale = (HEAD_DIM as f32).sqrt();
        let thr: f64 = std::env::var("S62_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.5);
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        let results: Vec<[usize; 4]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let target = def_sign.iter().position(|(t, _)| t == truth)?;
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                let head_qk: Vec<Vec<f32>> = def_content
                    .iter()
                    .map(|(_, k)| {
                        (0..n_heads)
                            .map(|hh| {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                (0..HEAD_DIM)
                                    .map(|j| qf[base + j] * k[base + j])
                                    .sum::<f32>()
                                    / scale
                            })
                            .collect()
                    })
                    .collect();
                let mut comb = [
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                ];
                for l in 0..n_layers {
                    // layer per-def score = mean Q·K over heads; z-normalise.
                    let ls: Vec<f32> = (0..n_defs)
                        .map(|d| {
                            (0..N_KV_HEAD)
                                .map(|h| head_qk[d][l * N_KV_HEAD + h])
                                .sum::<f32>()
                                / N_KV_HEAD as f32
                        })
                        .collect();
                    let (m, s) = mean_std(&ls);
                    let z: Vec<f64> = ls
                        .iter()
                        .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                        .collect();
                    // head consensus + the layer winner (modal head argmax).
                    let tops: Vec<usize> = (0..N_KV_HEAD)
                        .map(|h| {
                            let hh = l * N_KV_HEAD + h;
                            (0..n_defs)
                                .max_by(|&a, &b| {
                                    head_qk[a][hh].partial_cmp(&head_qk[b][hh]).unwrap()
                                })
                                .unwrap()
                        })
                        .collect();
                    let (mut winner, mut wc) = (tops[0], 0usize);
                    for &d in &tops {
                        let c = tops.iter().filter(|&&x| x == d).count();
                        if c > wc {
                            wc = c;
                            winner = d;
                        }
                    }
                    let cons = wc as f64 / N_KV_HEAD as f64;
                    for d in 0..n_defs {
                        comb[0][d] += z[d];
                        comb[1][d] += cons * z[d];
                        if cons >= thr {
                            comb[2][d] += z[d];
                        }
                    }
                    if cons >= thr {
                        comb[3][winner] += cons;
                    }
                }
                let mut r = [0usize; 4];
                for v in 0..4 {
                    r[v] = 1 + comb[v].iter().filter(|&&x| x > comb[v][target]).count();
                }
                Some(r)
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §62 — consensus-weighted layer aggregation ({n} cases, chance T1/T5 1.1/5.4%, thr={thr}) ══");
        println!(
            "  {:<16} {:>7} {:>7} {:>8}",
            "variant", "Top-1%", "Top-5%", "med rank"
        );
        for (v, name) in ["A sum", "B cons·z", "C filter≥t", "D winner-vote"]
            .iter()
            .enumerate()
        {
            let mut rr: Vec<usize> = results.iter().map(|r| r[v]).collect();
            rr.sort_unstable();
            println!(
                "  {:<16} {:>7.1} {:>7.1} {:>8}",
                name,
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                rr[rr.len() / 2]
            );
        }
    }
    Ok(())
}

pub(super) fn s63(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §63 — FAMILY-Top-1: blind-pick layers so the #1 def is in the right family.
    //
    //  Goal change: not telnet at rank 1, but ANY same-stem (`session_list`) def at
    //  rank 1 — i.e. retrieve the right neighborhood. Test blind layer-selection
    //  formulas and report Family-Top-1 (top def shares the target stem), Family-Top-3,
    //  and the family's best rank, broken down by family size. Run `S21_ONLY=1 S63=1`.
    if std::env::var("S63").is_ok() {
        use rayon::prelude::*;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let scale = (HEAD_DIM as f32).sqrt();
        let thr: f64 = std::env::var("S63_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.5);
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let stems: Vec<String> = def_sign.iter().map(|(t, _)| stem(t)).collect();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        // per case: (family_best_rank for each of 4 readouts, family_size)
        let results: Vec<([usize; 4], usize)> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let _target = def_sign.iter().position(|(t, _)| t == truth)?;
                let ts = stem(truth);
                let famset: Vec<usize> = (0..n_defs).filter(|&d| stems[d] == ts).collect();
                let famsize = famset.len() - 1; // siblings (excl. self)
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                let head_qk: Vec<Vec<f32>> = def_content
                    .iter()
                    .map(|(_, k)| {
                        (0..n_heads)
                            .map(|hh| {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                (0..HEAD_DIM)
                                    .map(|j| qf[base + j] * k[base + j])
                                    .sum::<f32>()
                                    / scale
                            })
                            .collect()
                    })
                    .collect();
                let mut comb = [
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                ];
                for l in 0..n_layers {
                    let ls: Vec<f32> = (0..n_defs)
                        .map(|d| {
                            (0..N_KV_HEAD)
                                .map(|h| head_qk[d][l * N_KV_HEAD + h])
                                .sum::<f32>()
                                / N_KV_HEAD as f32
                        })
                        .collect();
                    let (m, s) = mean_std(&ls);
                    let z: Vec<f64> = ls
                        .iter()
                        .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                        .collect();
                    let tops: Vec<usize> = (0..N_KV_HEAD)
                        .map(|h| {
                            let hh = l * N_KV_HEAD + h;
                            (0..n_defs)
                                .max_by(|&a, &b| {
                                    head_qk[a][hh].partial_cmp(&head_qk[b][hh]).unwrap()
                                })
                                .unwrap()
                        })
                        .collect();
                    let (mut winner, mut wc) = (tops[0], 0usize);
                    for &d in &tops {
                        let c = tops.iter().filter(|&&x| x == d).count();
                        if c > wc {
                            wc = c;
                            winner = d;
                        }
                    }
                    let cons = wc as f64 / N_KV_HEAD as f64;
                    for d in 0..n_defs {
                        comb[0][d] += z[d];
                        comb[1][d] += cons * z[d];
                        if cons >= thr {
                            comb[2][d] += z[d];
                        }
                    }
                    if cons >= thr {
                        comb[3][winner] += cons;
                    }
                }
                // family best rank for each readout = min over family members of their rank.
                let fam_rank = |sc: &[f64]| -> usize {
                    famset
                        .iter()
                        .map(|&fd| 1 + sc.iter().filter(|&&x| x > sc[fd]).count())
                        .min()
                        .unwrap_or(n_defs)
                };
                Some((
                    [
                        fam_rank(&comb[0]),
                        fam_rank(&comb[1]),
                        fam_rank(&comb[2]),
                        fam_rank(&comb[3]),
                    ],
                    famsize,
                ))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §63 — FAMILY-Top-1 by blind readout ({n} cases, thr={thr}) ══");
        println!("  metric: is the #1 def a same-stem (session_list etc.) tool?");
        println!(
            "  {:<16} {:>9} {:>9} {:>9}",
            "readout", "FamTop-1%", "FamTop-3%", "fam med"
        );
        for (v, name) in ["A sum", "B cons·z", "C filter≥t", "D winner-vote"]
            .iter()
            .enumerate()
        {
            let mut rr: Vec<usize> = results.iter().map(|r| r.0[v]).collect();
            rr.sort_unstable();
            println!(
                "  {:<16} {:>9.1} {:>9.1} {:>9}",
                name,
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 3).count()),
                rr[rr.len() / 2]
            );
        }
        // breakdown by family size for the best (winner-vote).
        println!("  winner-vote FamTop-1 by family size:");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = results
                .iter()
                .filter(|(_, f)| *f >= lo && *f <= hi)
                .map(|(r, _)| r[3])
                .collect();
            if sub.is_empty() {
                continue;
            }
            let t1 = 100.0 * sub.iter().filter(|&&x| x == 1).count() as f64 / sub.len() as f64;
            println!(
                "    fam {:<4} n={:<4} FamTop-1 {:>5.1}%",
                lbl,
                sub.len(),
                t1
            );
        }
    }
    Ok(())
}

pub(super) fn s64(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §64 — Family-Top-1 + per-def NULL-Z (kill the promiscuous distractors).
    //
    //  §63: the family sits at rank ~8 but promiscuous defs steal #1. Fix: per-def
    //  null-z — each def's baseline = its mean score across all OTHER cases (leave-one-
    //  out, leak-free); subtract it so a def that scores high for everyone drops out.
    //  Base readouts: C (consensus-filter z-sum) and D (winner-vote). Norms: raw,
    //  sub-mean, z-score. Report Family-Top-1 + fam-size breakdown. Run `S21_ONLY=1 S64=1`.
    if std::env::var("S64").is_ok() {
        use rayon::prelude::*;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let scale = (HEAD_DIM as f32).sqrt();
        let thr: f64 = std::env::var("S64_T")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0.5);
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let stems: Vec<String> = def_sign.iter().map(|(t, _)| stem(t)).collect();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        // pass 1: per case → (famset, C-scores, D-scores)
        let cases: Vec<(Vec<usize>, usize, Vec<f64>, Vec<f64>)> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                def_sign.iter().position(|(t, _)| t == truth)?;
                let ts = stem(truth);
                let famset: Vec<usize> = (0..n_defs).filter(|&d| stems[d] == ts).collect();
                let famsize = famset.len() - 1;
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                let head_qk: Vec<Vec<f32>> = def_content
                    .iter()
                    .map(|(_, k)| {
                        (0..n_heads)
                            .map(|hh| {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                (0..HEAD_DIM)
                                    .map(|j| qf[base + j] * k[base + j])
                                    .sum::<f32>()
                                    / scale
                            })
                            .collect()
                    })
                    .collect();
                let mut c = vec![0f64; n_defs];
                let mut d = vec![0f64; n_defs];
                for l in 0..n_layers {
                    let ls: Vec<f32> = (0..n_defs)
                        .map(|x| {
                            (0..N_KV_HEAD)
                                .map(|h| head_qk[x][l * N_KV_HEAD + h])
                                .sum::<f32>()
                                / N_KV_HEAD as f32
                        })
                        .collect();
                    let (m, s) = mean_std(&ls);
                    let z: Vec<f64> = ls
                        .iter()
                        .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                        .collect();
                    let tops: Vec<usize> = (0..N_KV_HEAD)
                        .map(|h| {
                            let hh = l * N_KV_HEAD + h;
                            (0..n_defs)
                                .max_by(|&a, &b| {
                                    head_qk[a][hh].partial_cmp(&head_qk[b][hh]).unwrap()
                                })
                                .unwrap()
                        })
                        .collect();
                    let (mut winner, mut wc) = (tops[0], 0usize);
                    for &x in &tops {
                        let cnt = tops.iter().filter(|&&y| y == x).count();
                        if cnt > wc {
                            wc = cnt;
                            winner = x;
                        }
                    }
                    let cons = wc as f64 / N_KV_HEAD as f64;
                    if cons >= thr {
                        for x in 0..n_defs {
                            c[x] += z[x];
                        }
                        d[winner] += cons;
                    }
                }
                Some((famset, famsize, c, d))
            })
            .collect();
        let nc = cases.len().max(1);

        // pass 2: per-def leave-one-out mean/std for each base readout (which: 0=C, 1=D).
        let loo_stats = |which: usize| -> (Vec<f64>, Vec<f64>) {
            let mut sum = vec![0f64; n_defs];
            let mut sq = vec![0f64; n_defs];
            for cse in &cases {
                let v = if which == 0 { &cse.2 } else { &cse.3 };
                for d in 0..n_defs {
                    sum[d] += v[d];
                    sq[d] += v[d] * v[d];
                }
            }
            (sum, sq)
        };
        let (c_sum, c_sq) = loo_stats(0);
        let (d_sum, d_sq) = loo_stats(1);

        // Family-Top-1 for a base readout under a normalisation.
        let famtop =
            |which: usize, sum: &[f64], sq: &[f64], norm: u8| -> (f64, Vec<(usize, usize)>) {
                let mut hits = 0.0;
                let mut detail: Vec<(usize, usize)> = Vec::new(); // (famsize, fam_rank)
                for cse in &cases {
                    let v = if which == 0 { &cse.2 } else { &cse.3 };
                    let sc: Vec<f64> = (0..n_defs)
                        .map(|d| {
                            let lm = (sum[d] - v[d]) / (nc as f64 - 1.0).max(1.0);
                            let lv = ((sq[d] - v[d] * v[d]) / (nc as f64 - 1.0).max(1.0) - lm * lm)
                                .max(1e-9);
                            match norm {
                                0 => v[d],
                                1 => v[d] - lm,
                                _ => (v[d] - lm) / lv.sqrt(),
                            }
                        })
                        .collect();
                    let fr = cse
                        .0
                        .iter()
                        .map(|&fd| 1 + sc.iter().filter(|&&x| x > sc[fd]).count())
                        .min()
                        .unwrap_or(n_defs);
                    if fr == 1 {
                        hits += 1.0;
                    }
                    detail.push((cse.1, fr));
                }
                (100.0 * hits / nc as f64, detail)
            };

        println!(
            "\n══ §64 — Family-Top-1 + per-def null-z ({nc} cases, chance ≈ 3.3%, thr={thr}) ══"
        );
        println!("  {:<22} {:>10}", "readout × norm", "FamTop-1%");
        let mut best_detail = Vec::new();
        for (name, which, sum, sq) in [
            ("C filter", 0usize, &c_sum, &c_sq),
            ("D winner", 1usize, &d_sum, &d_sq),
        ] {
            for (nm, norm) in [("raw", 0u8), ("sub-mean", 1), ("z-score", 2)] {
                let (ft, det) = famtop(which, sum, sq, norm);
                println!("  {:<22} {:>10.1}", format!("{name} · {nm}"), ft);
                if name == "D winner" && norm == 2 {
                    best_detail = det;
                }
            }
        }
        println!("  D winner · z-score, FamTop-1 by family size:");
        for (lo, hi, lbl) in [
            (0usize, 0usize, "0"),
            (1, 2, "1-2"),
            (3, 5, "3-5"),
            (6, usize::MAX, "6+"),
        ] {
            let sub: Vec<usize> = best_detail
                .iter()
                .filter(|(f, _)| *f >= lo && *f <= hi)
                .map(|(_, r)| *r)
                .collect();
            if sub.is_empty() {
                continue;
            }
            let t1 = 100.0 * sub.iter().filter(|&&x| x == 1).count() as f64 / sub.len() as f64;
            println!(
                "    fam {:<4} n={:<4} FamTop-1 {:>5.1}%",
                lbl,
                sub.len(),
                t1
            );
        }
    }
    Ok(())
}
