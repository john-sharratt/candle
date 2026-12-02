//! §65–§72, full attention simulation and the RoPE tests.
//!
//! §65–§68 simulate real softmax attention from a call's decode tokens over
//! each definition; §69 and §70 find which decode token carries the routing
//! query and dump its scores; §71 and §72 test and undo RoPE's rotation.

use super::*;

pub(super) fn s65(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §65 — FULL attention simulation (real softmax over all def tokens).
    //
    //  Not a per-def dot product — the actual operation: the probe's Q attends over
    //  EVERY definition's every token at once, softmax(Q·K/√d) per head, and we sum the
    //  attention mass that lands on each definition. "Where does the call look?" Reports
    //  the attention distribution over defs + the correct def's rank, for the mid token
    //  and summed over all call tokens. Run `S21_ONLY=1 S65=1` (`S65_CASE`).
    if std::env::var("S65").is_ok() {
        let band = BAND_HI - BAND_LO;
        let n_heads = band * N_KV_HEAD;
        let sq = (HEAD_DIM as f32).sqrt();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        // Re-read each def's per-token float K (all tokens).
        eprintln!(
            "  §65: re-reading per-token def K for {} defs…",
            def_streams.len()
        );
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let i: usize = std::env::var("S65_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = tool_ranges[i][3].clone();
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let target = def_ktok.iter().position(|(t, _)| t == &truth).unwrap_or(0);

        // Full attention for one probe Q: total attention mass per def, summed over heads.
        let attend = |qf: &[f32]| -> Vec<f64> {
            let mut total = vec![0f64; n_defs];
            for hh in 0..n_heads {
                let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                let mut logits: Vec<(usize, f32)> = Vec::new();
                let mut maxl = f32::MIN;
                for (di, (_, kt)) in def_ktok.iter().enumerate() {
                    for tok in kt {
                        let mut l = 0f32;
                        for j in 0..HEAD_DIM {
                            l += qf[base + j] * tok[base + j];
                        }
                        l /= sq;
                        logits.push((di, l));
                        if l > maxl {
                            maxl = l;
                        }
                    }
                }
                let exps: Vec<f64> = logits
                    .iter()
                    .map(|(_, l)| ((l - maxl) as f64).exp())
                    .collect();
                let s: f64 = exps.iter().sum::<f64>().max(1e-12);
                for ((di, _), e) in logits.iter().zip(&exps) {
                    total[*di] += e / s;
                }
            }
            total
        };

        let report = |label: &str, attn: &[f64]| {
            let mut ord: Vec<usize> = (0..n_defs).collect();
            ord.sort_by(|&a, &b| attn[b].partial_cmp(&attn[a]).unwrap());
            let trank = 1 + attn.iter().filter(|&&v| v > attn[target]).count();
            let tot: f64 = attn.iter().sum();
            println!(
                "  ── {label} ──  target '{truth}' attn {:.3} ({:.1}% of total), rank {}/{}",
                attn[target],
                100.0 * attn[target] / tot,
                trank,
                n_defs
            );
            println!("     top-10 by attention (★=target ·=family):");
            for (r, &d) in ord.iter().take(10).enumerate() {
                let mk = if d == target {
                    "★"
                } else if stem(&def_ktok[d].0) == tstem {
                    "·"
                } else {
                    " "
                };
                println!(
                    "     {} {:>2}. {:<28} attn {:.3} ({:.1}%)",
                    mk,
                    r + 1,
                    def_ktok[d].0,
                    attn[d],
                    100.0 * attn[d] / tot
                );
            }
        };

        println!("\n══ §65 — full attention simulation (case {i}, tool={truth}, {n_defs} defs, {n_heads} heads) ══");
        let tk = resp.get(resp.len() / 2).copied().unwrap_or(0);
        if tk < tool_q_float[i].len() {
            report(&format!("mid token {tk}"), &attend(&tool_q_float[i][tk]));
        }
        // summed over all call tokens
        let mut agg = vec![0f64; n_defs];
        let mut nt = 0;
        for &t in &resp {
            if t < tool_q_float[i].len() {
                let a = attend(&tool_q_float[i][t]);
                for d in 0..n_defs {
                    agg[d] += a[d];
                }
                nt += 1;
            }
        }
        report(&format!("summed over {nt} call tokens"), &agg);
    }
    Ok(())
}

pub(super) fn s66(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §66 — per-DEF parallel attention, formula iteration toward 100% match.
    //
    //  §65: global softmax → loud defs win. Fix: attend to each def separately, and
    //  take out the K-norm (cosine), since raw Q·K is norm-dominated and mean-sub is a
    //  no-op for Q·K. Per (probe mid-token, def, head): cosine(Q,K_tok) over the def's
    //  tokens, pooled (max / mean / logsumexp), summed over heads. Cross-case Top-1 +
    //  Family-Top-1 for each formula. `S66_BAND=routing` restricts to L24–39.
    //  Run `S21_ONLY=1 S66=1`.
    if std::env::var("S66").is_ok() {
        use rayon::prelude::*;
        let routing = std::env::var("S66_BAND")
            .map(|v| v == "routing")
            .unwrap_or(false);
        let (lo, hi) = if routing {
            (24 - BAND_LO, 40 - BAND_LO)
        } else {
            (0, BAND_HI - BAND_LO)
        };
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        eprintln!("  §66: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let stems: Vec<String> = def_ktok.iter().map(|(t, _)| stem(t)).collect();
        // Precompute per (def, token, head): cos-ready K-head (unit) — store unit K per head slice.
        // To bound memory we recompute the dot on the fly but precompute per-token-head norm.
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        const NF: usize = 4;
        let fnames = ["raw-max", "cos-max", "cos-mean", "cos-lse"];
        let results: Vec<([usize; NF], usize)> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let target = def_ktok.iter().position(|(t, _)| t == truth)?;
                let ts = stem(truth);
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                // per-head |Q|
                let qn: Vec<f32> = heads
                    .iter()
                    .map(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect();
                let mut score = [
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                    vec![0f64; n_defs],
                ];
                for (di, (_, kt)) in def_ktok.iter().enumerate() {
                    for (hi2, &hh) in heads.iter().enumerate() {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        let (mut rawmax, mut cmax, mut csum, mut clse) =
                            (f32::MIN, f32::MIN, 0f64, 0f64);
                        for tok in kt {
                            let mut dot = 0f32;
                            let mut kn = 0f32;
                            for j in 0..HEAD_DIM {
                                let k = tok[base + j];
                                dot += qf[base + j] * k;
                                kn += k * k;
                            }
                            let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                            if dot > rawmax {
                                rawmax = dot;
                            }
                            if cos > cmax {
                                cmax = cos;
                            }
                            csum += cos as f64;
                            clse += (cos as f64).exp();
                        }
                        let nt = kt.len().max(1) as f64;
                        score[0][di] += rawmax as f64;
                        score[1][di] += cmax as f64;
                        score[2][di] += csum / nt;
                        score[3][di] += clse.ln();
                    }
                }
                let mut r = [0usize; NF];
                let mut famr = [0usize; NF];
                let _ = &mut famr;
                for f in 0..NF {
                    r[f] = 1 + score[f].iter().filter(|&&x| x > score[f][target]).count();
                }
                // family rank (min over same-stem) for the best formula reported separately;
                // store target rank + a family-rank flag in the second slot via famsize encode.
                let fam_best = (0..NF)
                    .map(|f| {
                        (0..n_defs)
                            .filter(|&d| stems[d] == ts)
                            .map(|fd| 1 + score[f].iter().filter(|&&x| x > score[f][fd]).count())
                            .min()
                            .unwrap_or(n_defs)
                    })
                    .collect::<Vec<_>>();
                // pack: return target ranks + (encode family-top1 for cos-max in famsize slot)
                Some((r, fam_best[1]))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!(
            "\n══ §66 — per-def parallel attention ({n} cases, band={}, chance T1 1.1%) ══",
            if routing { "L24-39" } else { "all-48" }
        );
        println!(
            "  {:<10} {:>8} {:>8} {:>9}",
            "formula", "Top-1%", "Top-5%", "med rank"
        );
        for f in 0..NF {
            let mut rr: Vec<usize> = results.iter().map(|r| r.0[f]).collect();
            rr.sort_unstable();
            println!(
                "  {:<10} {:>8.1} {:>8.1} {:>9}",
                fnames[f],
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                rr[rr.len() / 2]
            );
        }
        let fam1 = pct(results.iter().filter(|r| r.1 == 1).count());
        println!("  (cos-max Family-Top-1 = {:.1}%)", fam1);
    }
    Ok(())
}

pub(super) fn s67(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §67 — per-def attention over ALL decode tokens (the whole tool-use).
    //
    //  §66 used one token; here the whole call attends. Per decode token: cosine-max
    //  attention to each def (sum over routing-band heads). Aggregate over tokens by
    //  SUM and by per-token VOTE (argmax def). Cross-case Top-1 + Family-Top-1.
    //  Run `S21_ONLY=1 S67=1`.
    if std::env::var("S67").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        eprintln!("  §67: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let stems: Vec<String> = def_ktok.iter().map(|(t, _)| stem(t)).collect();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        let results: Vec<([usize; 2], [usize; 2], usize)> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let target = def_ktok.iter().position(|(t, _)| t == truth)?;
                let ts = stem(truth);
                let resp: Vec<usize> = tool_ranges[ci][3]
                    .iter()
                    .copied()
                    .filter(|&t| t < tool_q_float[ci].len())
                    .collect();
                if resp.is_empty() {
                    return None;
                }
                let mut sumsc = vec![0f64; n_defs];
                let mut votes = vec![0f64; n_defs];
                for &tk in &resp {
                    let qf = &tool_q_float[ci][tk];
                    let qn: Vec<f32> = heads
                        .iter()
                        .map(|&hh| {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            (0..HEAD_DIM)
                                .map(|j| qf[base + j] * qf[base + j])
                                .sum::<f32>()
                                .sqrt()
                                .max(1e-6)
                        })
                        .collect();
                    let mut tokdef = vec![0f64; n_defs];
                    for (di, (_, kt)) in def_ktok.iter().enumerate() {
                        let mut s = 0f64;
                        for (hi2, &hh) in heads.iter().enumerate() {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            let mut cmax = f32::MIN;
                            for tok in kt {
                                let (mut dot, mut kn) = (0f32, 0f32);
                                for j in 0..HEAD_DIM {
                                    let k = tok[base + j];
                                    dot += qf[base + j] * k;
                                    kn += k * k;
                                }
                                let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                                if cos > cmax {
                                    cmax = cos;
                                }
                            }
                            s += cmax as f64;
                        }
                        tokdef[di] = s;
                        sumsc[di] += s;
                    }
                    let am = (0..n_defs)
                        .max_by(|&a, &b| tokdef[a].partial_cmp(&tokdef[b]).unwrap())
                        .unwrap();
                    votes[am] += 1.0;
                }
                let rank = |sc: &[f64], d: usize| 1 + sc.iter().filter(|&&x| x > sc[d]).count();
                let famrank = |sc: &[f64]| {
                    (0..n_defs)
                        .filter(|&d| stems[d] == ts)
                        .map(|fd| rank(sc, fd))
                        .min()
                        .unwrap_or(n_defs)
                };
                Some((
                    [rank(&sumsc, target), rank(&votes, target)],
                    [famrank(&sumsc), famrank(&votes)],
                    0,
                ))
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §67 — attention over all decode tokens (routing band, {n} cases) ══");
        println!(
            "  {:<12} {:>8} {:>8} {:>11}",
            "aggregate", "Top-1%", "Top-5%", "FamTop-1%"
        );
        for (idx, name) in ["sum", "vote"].iter().enumerate() {
            let mut rr: Vec<usize> = results.iter().map(|r| r.0[idx]).collect();
            rr.sort_unstable();
            let ft = pct(results.iter().filter(|r| r.1[idx] == 1).count());
            println!(
                "  {:<12} {:>8.1} {:>8.1} {:>11.1}",
                name,
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                ft
            );
        }
    }
    Ok(())
}

pub(super) fn s68(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §68 — postfix [def | whole call], no causal mask, one attention pass.
    //
    //  All call tokens attend to def d's tokens (+ their constant self-term, which
    //  cancels across defs). So the def-attention mass that selects d is, per head,
    //  Σ_{call t} Σ_{def k} exp(Q_t·K_k/√d) — the soft attention onto the def. Rank defs
    //  by it (raw-exp = literal idea) and by Σ cos (norm-removed). Report telnet's
    //  ranking; if it works, expand. Run `S21_ONLY=1 S68=1` (`S68_CASE`).
    if std::env::var("S68").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        let sq = (HEAD_DIM as f32).sqrt();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        eprintln!("  §68: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let i: usize = std::env::var("S68_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp: Vec<usize> = tool_ranges[i][3]
            .iter()
            .copied()
            .filter(|&t| t < tool_q_float[i].len())
            .collect();
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let target = def_ktok.iter().position(|(t, _)| t == &truth).unwrap_or(0);

        // per def: (sum exp, sum cos) over all call tokens × def tokens × heads.
        let scored: Vec<(f64, f64)> = (0..n_defs)
            .into_par_iter()
            .map(|di| {
                let kt = &def_ktok[di].1;
                let (mut sexp, mut scos) = (0f64, 0f64);
                for &tk in &resp {
                    let qf = &tool_q_float[i][tk];
                    for &hh in &heads {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        let qn = (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6);
                        for tok in kt {
                            let (mut dot, mut kn) = (0f32, 0f32);
                            for j in 0..HEAD_DIM {
                                let k = tok[base + j];
                                dot += qf[base + j] * k;
                                kn += k * k;
                            }
                            let logit = (dot / sq).clamp(-30.0, 30.0);
                            sexp += (logit as f64).exp();
                            scos += (dot / (qn * kn.sqrt().max(1e-6))) as f64;
                        }
                    }
                }
                (sexp, scos)
            })
            .collect();

        let report = |label: &str, key: &dyn Fn(usize) -> f64| {
            let mut ord: Vec<usize> = (0..n_defs).collect();
            ord.sort_by(|&a, &b| key(b).partial_cmp(&key(a)).unwrap());
            let trank = 1 + (0..n_defs).filter(|&d| key(d) > key(target)).count();
            println!("  ── {label} ──  target rank {}/{}", trank, n_defs);
            for (r, &d) in ord.iter().take(8).enumerate() {
                let mk = if d == target {
                    "★"
                } else if stem(&def_ktok[d].0) == tstem {
                    "·"
                } else {
                    " "
                };
                println!(
                    "     {} {:>2}. {:<28} {:.3}",
                    mk,
                    r + 1,
                    def_ktok[d].0,
                    key(d)
                );
            }
        };
        println!("\n══ §68 — postfix attention (case {i}, tool={truth}, {} call tokens, {n_defs} defs) ══", resp.len());
        report("raw-exp (Σ exp Q·K)", &|d| scored[d].0);
        report("cosine (Σ cos)", &|d| scored[d].1);
    }
    Ok(())
}

pub(super) fn s69(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §69 — WHICH decode token carries the routing query?
    //
    //  Sweep every call token: cos-max attention to each def (routing band, summed over
    //  heads), report the target's rank at that token. The routing decision lives at a
    //  specific token (where the model commits to the name), not the mid-call. Find it.
    //  Run `S21_ONLY=1 S69=1` (`S69_CASE`).
    if std::env::var("S69").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        eprintln!("  §69: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let stems: Vec<String> = def_ktok.iter().map(|(t, _)| stem(t)).collect();
        let i: usize = std::env::var("S69_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp: Vec<usize> = tool_ranges[i][3]
            .iter()
            .copied()
            .filter(|&t| t < tool_q_float[i].len())
            .collect();
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let target = def_ktok.iter().position(|(t, _)| t == &truth).unwrap_or(0);

        // per resp token: (target rank, family best rank, top-1 def name)
        let rows: Vec<(usize, usize, usize, String)> = resp
            .par_iter()
            .map(|&tk| {
                let qf = &tool_q_float[i][tk];
                let qn: Vec<f32> = heads
                    .iter()
                    .map(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect();
                let sc: Vec<f64> = (0..n_defs)
                    .map(|di| {
                        let kt = &def_ktok[di].1;
                        let mut s = 0f64;
                        for (hi2, &hh) in heads.iter().enumerate() {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            let mut cmax = f32::MIN;
                            for tok in kt {
                                let (mut dot, mut kn) = (0f32, 0f32);
                                for j in 0..HEAD_DIM {
                                    let k = tok[base + j];
                                    dot += qf[base + j] * k;
                                    kn += k * k;
                                }
                                let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                                if cos > cmax {
                                    cmax = cos;
                                }
                            }
                            s += cmax as f64;
                        }
                        s
                    })
                    .collect();
                let rank = 1 + sc.iter().filter(|&&x| x > sc[target]).count();
                let famr = (0..n_defs)
                    .filter(|&d| stems[d] == tstem)
                    .map(|fd| 1 + sc.iter().filter(|&&x| x > sc[fd]).count())
                    .min()
                    .unwrap_or(n_defs);
                let top1 = (0..n_defs)
                    .max_by(|&a, &b| sc[a].partial_cmp(&sc[b]).unwrap())
                    .unwrap();
                (tk, rank, famr, def_ktok[top1].0.clone())
            })
            .collect();

        println!(
            "\n══ §69 — routing query per decode token (case {i}, tool={truth}, {} tokens) ══",
            resp.len()
        );
        println!(
            "  {:>5} {:>8} {:>8}   {}",
            "tok", "tgtrank", "famrank", "top-1 def"
        );
        for (tk, rank, famr, top1) in &rows {
            let mk = if *rank == 1 {
                "★"
            } else if *famr == 1 {
                "·"
            } else {
                " "
            };
            println!("  {} {:>4} {:>8} {:>8}   {}", mk, tk, rank, famr, top1);
        }
        let best = rows.iter().min_by_key(|r| r.1).unwrap();
        println!(
            "  best token: tok {} → target rank {} (top-1 was '{}')",
            best.0, best.1, best.3
        );
    }
    Ok(())
}

pub(super) fn s70(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §70 — dump the cos-max score distribution at a routing token.
    //
    //  §69 found tokens 78–93 rank telnet #1. Dump the full sorted cos-max scores at
    //  one such token to see if telnet is genuinely separated or in a degenerate tie,
    //  and what sits with it. Run `S21_ONLY=1 S70=1` (`S70_CASE`, `S70_TOK`).
    if std::env::var("S70").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        eprintln!("  §70: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let i: usize = std::env::var("S70_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp: Vec<usize> = tool_ranges[i][3]
            .iter()
            .copied()
            .filter(|&t| t < tool_q_float[i].len())
            .collect();
        let tk: usize = std::env::var("S70_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get((resp.len() * 3) / 4).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let target = def_ktok.iter().position(|(t, _)| t == &truth).unwrap_or(0);

        let qf = &tool_q_float[i][tk];
        let qn: Vec<f32> = heads
            .iter()
            .map(|&hh| {
                let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                (0..HEAD_DIM)
                    .map(|j| qf[base + j] * qf[base + j])
                    .sum::<f32>()
                    .sqrt()
                    .max(1e-6)
            })
            .collect();
        let sc: Vec<f64> = (0..n_defs)
            .into_par_iter()
            .map(|di| {
                let kt = &def_ktok[di].1;
                let mut s = 0f64;
                for (hi2, &hh) in heads.iter().enumerate() {
                    let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                    let mut cmax = f32::MIN;
                    for tok in kt {
                        let (mut dot, mut kn) = (0f32, 0f32);
                        for j in 0..HEAD_DIM {
                            let k = tok[base + j];
                            dot += qf[base + j] * k;
                            kn += k * k;
                        }
                        let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                        if cos > cmax {
                            cmax = cos;
                        }
                    }
                    s += cmax as f64;
                }
                s
            })
            .collect();
        let mut ord: Vec<usize> = (0..n_defs).collect();
        ord.sort_by(|&a, &b| sc[b].partial_cmp(&sc[a]).unwrap());
        let trank = 1 + sc.iter().filter(|&&x| x > sc[target]).count();
        println!("\n══ §70 — cos-max score distribution at token {tk} (case {i}, tool={truth}) ══");
        println!(
            "  target rank {}/{}, score {:.4}.  top-20 (★=target ·=family):",
            trank, n_defs, sc[target]
        );
        for (r, &d) in ord.iter().take(20).enumerate() {
            let mk = if d == target {
                "★"
            } else if stem(&def_ktok[d].0) == tstem {
                "·"
            } else {
                " "
            };
            println!("  {} {:>2}. {:<28} {:.4}", mk, r + 1, def_ktok[d].0, sc[d]);
        }
    }
    Ok(())
}

pub(super) fn s71(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §71 — RoPE test: low-frequency dims should route, high-freq should be noise.
    //
    //  Cached Q/K are post-RoPE; the call→def relative position scrambles the HIGH-freq
    //  dim-pairs and spares the LOW-freq ones (small angle). candle `rope` splits a head
    //  into halves [0,64)/[64,128); pair i = (i, i+64), freq decreasing with i — so LOW
    //  freq = HIGH i. Cosine over dim subsets: full, low-freq (i≥48), high-freq (i<16).
    //  If low-freq ≫ full ≫ high-freq, RoPE is the culprit. Run `S21_ONLY=1 S71=1`.
    if std::env::var("S71").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        eprintln!("  §71: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        // dim subsets (within a head's 128): full, low-freq (i in 48..64), high-freq (i in 0..16).
        let subset_full: Vec<usize> = (0..HEAD_DIM).collect();
        let subset_lo: Vec<usize> = (48..64).chain(112..128).collect();
        let subset_hi: Vec<usize> = (0..16).chain(64..80).collect();
        let subsets = [
            ("full-128", &subset_full),
            ("low-freq", &subset_lo),
            ("high-freq", &subset_hi),
        ];

        let results: Vec<[usize; 3]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let target = def_ktok.iter().position(|(t, _)| t == truth)?;
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let qf = &tool_q_float[ci][tk];
                let mut r = [0usize; 3];
                for (si, (_, sub)) in subsets.iter().enumerate() {
                    let qn: Vec<f32> = heads
                        .iter()
                        .map(|&hh| {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            sub.iter()
                                .map(|&j| qf[base + j] * qf[base + j])
                                .sum::<f32>()
                                .sqrt()
                                .max(1e-6)
                        })
                        .collect();
                    let sc: Vec<f64> = (0..n_defs)
                        .map(|di| {
                            let kt = &def_ktok[di].1;
                            let mut s = 0f64;
                            for (hi2, &hh) in heads.iter().enumerate() {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                let mut cmax = f32::MIN;
                                for tok in kt {
                                    let (mut dot, mut kn) = (0f32, 0f32);
                                    for &j in sub.iter() {
                                        let k = tok[base + j];
                                        dot += qf[base + j] * k;
                                        kn += k * k;
                                    }
                                    let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                                    if cos > cmax {
                                        cmax = cos;
                                    }
                                }
                                s += cmax as f64;
                            }
                            s
                        })
                        .collect();
                    r[si] = 1 + sc.iter().filter(|&&x| x > sc[target]).count();
                }
                Some(r)
            })
            .collect();
        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!("\n══ §71 — RoPE dim-subset routing ({n} cases, chance T1 1.1%) ══");
        println!(
            "  {:<10} {:>8} {:>8} {:>9}",
            "dims", "Top-1%", "Top-5%", "med rank"
        );
        for (si, (name, _)) in subsets.iter().enumerate() {
            let mut rr: Vec<usize> = results.iter().map(|r| r[si]).collect();
            rr.sort_unstable();
            println!(
                "  {:<10} {:>8.1} {:>8.1} {:>9}",
                name,
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                rr[rr.len() / 2]
            );
        }
    }
    Ok(())
}

pub(super) fn s72(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        substrate,
        persistence,
        def_streams,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §72 — un-rotate RoPE, sweep the shared-prefix offset, recover content match.
    //
    //  Cached Q/K are post-RoPE. Invert it: def K token j → un-rotate by j; call Q token
    //  tk → un-rotate by (tk+QOFF). A common offset cancels in Q·K, so sweeping the single
    //  integer QOFF absorbs the (unknown) shared-prefix length. candle half-split rope:
    //  pair k=(k,k+64), freq f[k]=theta^(-2k/128). If RoPE is the wall, one QOFF makes the
    //  target snap to rank 1. One case. Run `S21_ONLY=1 S72=1` (`S72_THETA`,`S72_QMAX`,`S72_CASE`).
    if std::env::var("S72").is_ok() {
        use rayon::prelude::*;
        let (lo, hi) = (24 - BAND_LO, 40 - BAND_LO);
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        let hd2 = HEAD_DIM / 2;
        let theta: f64 = std::env::var("S72_THETA")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1_000_000.0);
        let qmax: usize = std::env::var("S72_QMAX")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(1024);
        let freq: Vec<f64> = (0..hd2)
            .map(|k| theta.powf(-2.0 * k as f64 / HEAD_DIM as f64))
            .collect();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        // un-rotate a head's 128 dims at v[base..] by `pos`, into out[0..128] (content frame).
        let unrope = |v: &[f32], base: usize, pos: f64, freq: &[f64], out: &mut [f32]| {
            for k in 0..hd2 {
                let ang = pos * freq[k];
                let (cc, ss) = (ang.cos() as f32, ang.sin() as f32);
                let a = v[base + k];
                let b = v[base + k + hd2];
                out[k] = a * cc + b * ss;
                out[k + hd2] = b * cc - a * ss;
            }
        };
        eprintln!("  §72: re-reading per-token def K…");
        let mut def_ktok: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
        for (sid, name) in def_streams.iter() {
            let Some(tb) = persistence.read_tokens(substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let Some(kb) = read_token_bands(persistence, substrate, *sid, toks.len()) else {
                continue;
            };
            def_ktok.push((name.clone(), kb));
        }
        let n_defs = def_ktok.len();
        let i: usize = std::env::var("S72_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let target = def_ktok.iter().position(|(t, _)| t == &truth).unwrap_or(0);
        let dimn = tool_q_float[i][0].len();

        // Precompute content (un-rotated) def K per (def, token) — independent of QOFF.
        // S72_NOKROT: leave K untouched (pos 0 = identity) — for the "K is already content,
        // un-rope ONLY Q" hypothesis. Default un-rotates K by its token index j.
        let krot = std::env::var("S72_NOKROT").is_err();
        eprintln!("  §72: preparing def K (krot={krot})…");
        let def_content: Vec<Vec<Vec<f32>>> = def_ktok
            .par_iter()
            .map(|(_, kt)| {
                kt.iter()
                    .enumerate()
                    .map(|(j, tok)| {
                        let mut buf = vec![0f32; dimn];
                        let mut hb = vec![0f32; HEAD_DIM];
                        let kpos = if krot { j as f64 } else { 0.0 };
                        for &hh in &heads {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            unrope(tok, base, kpos, &freq, &mut hb);
                            buf[base..base + HEAD_DIM].copy_from_slice(&hb);
                        }
                        buf
                    })
                    .collect()
            })
            .collect();
        // content call tokens (non-zero Q).
        let calltoks: Vec<usize> = tool_ranges[i][3]
            .iter()
            .copied()
            .filter(|&tk| {
                tk < tool_q_float[i].len() && {
                    let qf = &tool_q_float[i][tk];
                    heads.iter().any(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM).map(|j| qf[base + j].abs()).sum::<f32>() > 1e-3
                    })
                }
            })
            .collect();
        eprintln!(
            "  §72: {} content call tokens, sweeping QOFF 0..{qmax}…",
            calltoks.len()
        );

        let sweep: Vec<(usize, usize, usize)> = (0..qmax)
            .into_par_iter()
            .map(|qoff| {
                let mut score = vec![0f64; n_defs];
                let mut qb = vec![0f32; HEAD_DIM];
                for &tk in &calltoks {
                    let qf = &tool_q_float[i][tk];
                    let mut qc = vec![0f32; dimn];
                    let mut qn = vec![0f32; heads.len()];
                    for (hi2, &hh) in heads.iter().enumerate() {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        unrope(qf, base, (tk + qoff) as f64, &freq, &mut qb);
                        qc[base..base + HEAD_DIM].copy_from_slice(&qb);
                        qn[hi2] = qb.iter().map(|x| x * x).sum::<f32>().sqrt().max(1e-6);
                    }
                    for di in 0..n_defs {
                        let mut s = 0f64;
                        for (hi2, &hh) in heads.iter().enumerate() {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            let mut cmax = f32::MIN;
                            for tok in &def_content[di] {
                                let (mut dot, mut kn) = (0f32, 0f32);
                                for j in 0..HEAD_DIM {
                                    let k = tok[base + j];
                                    dot += qc[base + j] * k;
                                    kn += k * k;
                                }
                                let cos = dot / (qn[hi2] * kn.sqrt().max(1e-6));
                                if cos > cmax {
                                    cmax = cos;
                                }
                            }
                            s += cmax as f64;
                        }
                        score[di] += s;
                    }
                }
                let rank = 1 + score.iter().filter(|&&x| x > score[target]).count();
                let famr = (0..n_defs)
                    .filter(|&d| stem(&def_ktok[d].0) == tstem)
                    .map(|fd| 1 + score.iter().filter(|&&x| x > score[fd]).count())
                    .min()
                    .unwrap_or(n_defs);
                (qoff, rank, famr)
            })
            .collect();

        let mut best = sweep.clone();
        best.sort_by_key(|r| r.1);
        println!("\n══ §72 — RoPE un-rotation QOFF sweep (case {i}, tool={truth}, theta={theta:.0}, {} call tokens) ══", calltoks.len());
        println!("  best 12 QOFF by target rank (of {n_defs} defs):");
        for (qoff, rank, famr) in best.iter().take(12) {
            println!(
                "    QOFF {:>5} → target rank {:>3}   family rank {:>3}",
                qoff, rank, famr
            );
        }
        let med = best[best.len() / 2];
        println!(
            "  worst QOFF rank {} ; median QOFF rank {} ; scrambled baseline was ~80-93",
            best.last().unwrap().1,
            med.1
        );
    }
    Ok(())
}
