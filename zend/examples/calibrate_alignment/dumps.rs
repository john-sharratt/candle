//! §55–§60, full per-layer, per-head and raw dumps.
//!
//! §55 and §56 dump every layer's and every head's statistics; §57 counts
//! each definition's head appearances; §58 matches the dimensions where
//! definitions differ from the crowd; §59 and §60 dump raw per-head popcount
//! and Q·K for the target and its family.

use super::*;

pub(super) fn s55(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §55 — FULL per-layer dump (find the blind marker of the winning layers).
    //
    //  One case, one token, every layer: the target's actual rank/z (the result) next
    //  to a wide battery of BLIND distribution properties — sorted by rank so the
    //  winning layers are at the top. Stare at it for what the rank-1 layers share.
    //  Run `S21_ONLY=1 S55=1` (`S55_CASE`, `S55_TOK`).
    if std::env::var("S55").is_ok() {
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
        let i: usize = std::env::var("S55_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S55_TOK")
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

        // per layer: (rank, dir, tz, std, kurt, skew, maxz, gap1, gap2, gap8, nout, tgt_pctile, head_std_cv)
        let mut rows: Vec<(
            usize,
            char,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            usize,
            f64,
            f64,
            usize,
        )> = Vec::new();
        for l in 0..n_layers {
            // per-head value for this layer (the 4 heads), to measure head agreement.
            let hv: Vec<f32> = (0..N_KV_HEAD)
                .map(|h| {
                    let mut col: Vec<f32> = (0..n_defs)
                        .map(|d| head_val[d][l * N_KV_HEAD + h])
                        .collect();
                    col.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    col[pidx(n_defs, 0.5)] // median over defs of this head — placeholder for scale
                })
                .collect();
            let _ = hv;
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
            let mut sz: Vec<f64> = zs.clone();
            sz.sort_by(|a, b| a.partial_cmp(b).unwrap()); // ascending
            let mut az: Vec<f64> = zs.iter().map(|z| z.abs()).collect();
            az.sort_by(|a, b| b.partial_cmp(a).unwrap()); // |z| descending
            let (maxz, gap1, gap2, gap8) = (az[0], az[0] - az[1], az[1] - az[2], az[7] - az[8]);
            let nout = zs.iter().filter(|&&z| z.abs() > 2.0).count();
            // target: rank (best dir), z, and percentile position (0=lowest score).
            let (mut rank, mut tz, mut dir, mut pct) = (n_defs, 0f64, 'h', 0.0f64);
            for &td in &truth_defs {
                let z = zs[td];
                let (r, d) = if z >= 0.0 {
                    (1 + zs.iter().filter(|&&v| v > z).count(), 'h')
                } else {
                    (1 + zs.iter().filter(|&&v| v < z).count(), 'l')
                };
                if r < rank {
                    rank = r;
                    tz = z;
                    dir = d;
                    pct = zs.iter().filter(|&&v| v < z).count() as f64 / nf;
                }
            }
            // head agreement: coefficient of variation of the 4 heads' target values.
            let th: Vec<f64> = (0..N_KV_HEAD)
                .map(|h| head_val[truth_defs[0]][l * N_KV_HEAD + h] as f64)
                .collect();
            let hm = th.iter().sum::<f64>() / 4.0;
            let hsd = (th.iter().map(|x| (x - hm).powi(2)).sum::<f64>() / 4.0).sqrt();
            let hcv = hsd / hm.abs().max(1e-6);
            rows.push((
                rank,
                dir,
                tz,
                s as f64,
                kurt,
                skew,
                maxz,
                gap1,
                gap2,
                gap8,
                nout,
                pct,
                hcv,
                BAND_LO + l,
            ));
        }
        rows.sort_by_key(|r| r.0);
        println!(
            "\n══ §55 — full per-layer dump (case {i}, tool={truth}, token {tk}, {n_defs} defs) ══"
        );
        println!("  sorted by target rank. cols: L rank dir tz | std kurt skew maxz gap1 gap2 gap8 nout tpct hcv");
        for (rank, dir, tz, std, kurt, skew, maxz, gap1, gap2, gap8, nout, pct, hcv, lab) in &rows {
            println!(
                "  L{:<2} r{:>3} {} tz{:>+5.2} | std{:>5.2} kur{:>+5.1} sk{:>+5.2} mx{:>4.1} g1{:>4.2} g2{:>4.2} g8{:>4.2} no{:>2} tp{:>4.2} hcv{:>5.2}",
                lab, rank, dir, tz, std, kurt, skew, maxz, gap1, gap2, gap8, nout, pct, hcv
            );
        }
    }
    Ok(())
}

pub(super) fn s56(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §56 — FULL per-HEAD dump (192 heads = 48 layers × 4). The Water of Life.
    //
    //  Drop below the layer roll-up to every individual head: its 93-def distribution,
    //  the target's per-head rank/z, and blind shape props. Sorted by rank. Plus a
    //  summary: how many heads rank the target well, and which head-position (0–3) and
    //  layer-band the good heads cluster in. Run `S21_ONLY=1 S56=1` (`S56_CASE/TOK`).
    if std::env::var("S56").is_ok() {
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
        let i: usize = std::env::var("S56_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk: usize = std::env::var("S56_TOK")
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

        // head_val[def][head] = p25 over the def's tokens of the mismatch.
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

        // per head: (rank, dir, tz, std, kurt, skew, maxz, gap1, nout, tp, layer, head_in_layer)
        let mut rows: Vec<(
            usize,
            char,
            f64,
            f64,
            f64,
            f64,
            f64,
            f64,
            usize,
            f64,
            usize,
            usize,
        )> = Vec::new();
        for hh in 0..n_heads {
            let scores: Vec<f32> = (0..n_defs).map(|d| head_val[d][hh]).collect();
            let (m, s) = mean_std(&scores);
            let zs: Vec<f64> = scores
                .iter()
                .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                .collect();
            let nf = n_defs as f64;
            let kurt = zs.iter().map(|z| z.powi(4)).sum::<f64>() / nf - 3.0;
            let skew = zs.iter().map(|z| z.powi(3)).sum::<f64>() / nf;
            let mut az: Vec<f64> = zs.iter().map(|z| z.abs()).collect();
            az.sort_by(|a, b| b.partial_cmp(a).unwrap());
            let (maxz, gap1) = (az[0], az[0] - az[1]);
            let nout = zs.iter().filter(|&&z| z.abs() > 2.0).count();
            let (mut rank, mut tz, mut dir, mut tp) = (n_defs, 0f64, 'h', 0.0f64);
            for &td in &truth_defs {
                let z = zs[td];
                let (r, d) = if z >= 0.0 {
                    (1 + zs.iter().filter(|&&v| v > z).count(), 'h')
                } else {
                    (1 + zs.iter().filter(|&&v| v < z).count(), 'l')
                };
                if r < rank {
                    rank = r;
                    tz = z;
                    dir = d;
                    tp = zs.iter().filter(|&&v| v < z).count() as f64 / nf;
                }
            }
            rows.push((
                rank,
                dir,
                tz,
                s as f64,
                kurt,
                skew,
                maxz,
                gap1,
                nout,
                tp,
                BAND_LO + hh / N_KV_HEAD,
                hh % N_KV_HEAD,
            ));
        }
        rows.sort_by_key(|r| r.0);
        println!(
            "\n══ §56 — full per-HEAD dump ({} heads · case {i}, tool={truth}, token {tk}) ══",
            n_heads
        );
        println!("  cols: L{{lyr}}h{{head}} rank dir tz | std kurt skew maxz gap1 nout tp");
        for (rank, dir, tz, std, kurt, skew, maxz, gap1, nout, tp, lyr, hd) in &rows {
            println!(
                "  L{:<2}h{} r{:>3} {} tz{:>+5.2} | std{:>5.2} kur{:>+5.1} sk{:>+5.2} mx{:>4.1} g1{:>4.2} no{:>2} tp{:>4.2}",
                lyr, hd, rank, dir, tz, std, kurt, skew, maxz, gap1, nout, tp
            );
        }
        // summary: good-head counts + head-position / band distribution.
        let good: Vec<&_> = rows.iter().filter(|r| r.0 <= 5).collect();
        let mut by_pos = [0usize; N_KV_HEAD];
        let mut by_band = [0usize; 6];
        for r in &good {
            by_pos[r.11] += 1;
            by_band[((r.10) * 6 / 48).min(5)] += 1;
        }
        println!("  ── {} heads rank target ≤5 (of {n_heads}) ──", good.len());
        println!("  by head-position 0..3: {:?}", by_pos);
        println!("  by layer-band (L0-7,8-15,..): {:?}", by_band);
    }
    Ok(())
}

pub(super) fn s57(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §57 — per-def HEAD-APPEARANCE count (cash in the §56 abundance).
    //
    //  §56: the target is a skew-directed extreme at ~92/192 heads (4.4× the average
    //  def). So don't select a head — COUNT. Per head, take its skew-directed top-K
    //  defs; each gets +1. Rank defs by total head-votes across all 192 heads. The
    //  target's abundance should beat the field if it beats its siblings. Cross-case,
    //  K ∈ {1,3,5}. Run `S21_ONLY=1 S57=1`.
    if std::env::var("S57").is_ok() {
        use rayon::prelude::*;
        const LW: usize = PER_LAYER_DIM / 64;
        const HW: usize = HEAD_DIM / 64;
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        let kset = [1usize, 3, 5];
        fn pidx(n: usize, p: f32) -> usize {
            ((((n.max(1) - 1) as f32) * p).round() as usize).min(n.saturating_sub(1))
        }
        const HEAD_P: f32 = 0.25;
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());

        let results: Vec<[usize; 3]> = (0..n_cases)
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
                // votes[K_idx][def]
                let mut votes = [vec![0u32; n_defs], vec![0u32; n_defs], vec![0u32; n_defs]];
                for hh in 0..n_heads {
                    let scores: Vec<f32> = (0..n_defs).map(|d| head_val[d][hh]).collect();
                    let (m, s) = mean_std(&scores);
                    let zs: Vec<f64> = scores
                        .iter()
                        .map(|&v| (v - m) as f64 / s.max(1e-6) as f64)
                        .collect();
                    let skew = zs.iter().map(|z| z.powi(3)).sum::<f64>() / n_defs as f64;
                    // order defs in the skew direction (skew<0 ⇒ lowest first).
                    let mut ord: Vec<usize> = (0..n_defs).collect();
                    if skew >= 0.0 {
                        ord.sort_by(|&a, &b| zs[b].partial_cmp(&zs[a]).unwrap());
                    // high first
                    } else {
                        ord.sort_by(|&a, &b| zs[a].partial_cmp(&zs[b]).unwrap());
                        // low first
                    }
                    for (ki, &k) in kset.iter().enumerate() {
                        for &d in &ord[..k.min(n_defs)] {
                            votes[ki][d] += 1;
                        }
                    }
                }
                let mut r = [n_defs; 3];
                for ki in 0..3 {
                    for &td in &truth_defs {
                        r[ki] =
                            r[ki].min(1 + votes[ki].iter().filter(|&&v| v > votes[ki][td]).count());
                    }
                }
                Some(r)
            })
            .collect();

        let n = results.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        println!(
            "\n══ §57 — per-def head-appearance count: {} cases (chance T1/T5 1.1/5.4%) ══",
            n
        );
        println!(
            "  {:<10} {:>8} {:>8} {:>9}",
            "vote top-K", "Top-1%", "Top-5%", "med rank"
        );
        for (ki, &k) in kset.iter().enumerate() {
            let mut rr: Vec<usize> = results.iter().map(|r| r[ki]).collect();
            rr.sort_unstable();
            println!(
                "  top-{:<6} {:>8.1} {:>8.1} {:>9}",
                k,
                pct(rr.iter().filter(|&&x| x == 1).count()),
                pct(rr.iter().filter(|&&x| x <= 5).count()),
                rr[rr.len() / 2]
            );
        }
    }
    Ok(())
}

pub(super) fn s58(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §58 — DISTINCTIVE-DIM agreement (match the bit where defs differ from the crowd).
    //
    //  Every readout so far pooled tokens / compared whole defs, averaging away the one
    //  token that separates siblings. §58 instead works dim-by-dim on the def CONTENT
    //  sign: per dim, the consensus sign over all 93 defs; a def's DISTINCTIVE dims are
    //  where it bucks consensus (its identity). Score(def) = net agreement of the probe
    //  with the def AT ONLY its distinctive dims. The def whose identity the probe
    //  agrees with wins. Diagnostic dump for the target's family + cross-case Top-1/5.
    //  Run `S21_ONLY=1 S58=1` (`S58_CASE`).
    if std::env::var("S58").is_ok() {
        use rayon::prelude::*;
        let n_defs = def_sign.len();
        let dim = def_content[0].1.len();
        // def content sign per dim.
        let dsign: Vec<Vec<bool>> = def_content
            .iter()
            .map(|(_, v)| v.iter().map(|&x| x >= 0.0).collect())
            .collect();
        // consensus sign per dim + how strong (fraction agreeing).
        let consensus: Vec<bool> = (0..dim)
            .map(|d| dsign.iter().filter(|s| s[d]).count() * 2 > n_defs)
            .collect();
        // per def: distinctive dims (where it bucks consensus) and its sign there.
        let distinctive: Vec<Vec<(usize, bool)>> = (0..n_defs)
            .map(|di| {
                (0..dim)
                    .filter(|&d| dsign[di][d] != consensus[d])
                    .map(|d| (d, dsign[di][d]))
                    .collect()
            })
            .collect();

        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        // score one probe (per-dim float Q) against all defs on their distinctive dims.
        let score_all = |qf: &[f32]| -> Vec<f64> {
            (0..n_defs)
                .map(|di| {
                    let dd = &distinctive[di];
                    if dd.is_empty() {
                        return 0.0;
                    }
                    let net: i64 = dd
                        .iter()
                        .map(|&(d, sg)| if (qf[d] >= 0.0) == sg { 1 } else { -1 })
                        .sum();
                    net as f64 / dd.len() as f64 // normalise: net agreement fraction over the def's distinctive dims
                })
                .collect()
        };

        // ── Diagnostic: the target's family roster on one case ─────────────────
        let i: usize = std::env::var("S58_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk = resp.get(resp.len() / 2).copied().unwrap_or(0);
        let truth = tool_phase_tool[i].clone();
        let tstem = stem(&truth);
        let scores = score_all(&tool_q_float[i][tk]);
        let mut order: Vec<usize> = (0..n_defs).collect();
        order.sort_by(|&a, &b| scores[b].partial_cmp(&scores[a]).unwrap());
        let target = def_sign.iter().position(|(t, _)| t == &truth).unwrap_or(0);
        let trank = 1 + scores.iter().filter(|&&v| v > scores[target]).count();
        println!("\n══ §58 — distinctive-dim agreement (case {i}, tool={truth}, {n_defs} defs) ══");
        println!(
            "  target '{truth}': score {:+.3}, #distinctive-dims {}, rank {}/{}",
            scores[target],
            distinctive[target].len(),
            trank,
            n_defs
        );
        println!("  top-10 defs by distinctive-agreement (★=target ·=family):");
        for (r, &d) in order.iter().take(10).enumerate() {
            let mk = if d == target {
                "★"
            } else if stem(&def_sign[d].0) == tstem {
                "·"
            } else {
                " "
            };
            println!(
                "  {} {:>2}. {:<28} score{:+.3}  ndist {}",
                mk,
                r + 1,
                def_sign[d].0,
                scores[d],
                distinctive[d].len()
            );
        }

        // ── Cross-case readout ─────────────────────────────────────────────────
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let ranks: Vec<usize> = (0..n_cases)
            .into_par_iter()
            .filter_map(|ci| {
                let truth = tool_phase_tool[ci].as_str();
                let td = def_sign.iter().position(|(t, _)| t == truth)?;
                let resp = &tool_ranges[ci][3];
                if resp.is_empty() {
                    return None;
                }
                let tk = resp[resp.len() / 2];
                if tk >= tool_q_float[ci].len() {
                    return None;
                }
                let sc = score_all(&tool_q_float[ci][tk]);
                Some(1 + sc.iter().filter(|&&v| v > sc[td]).count())
            })
            .collect();
        let n = ranks.len().max(1);
        let pct = |c: usize| 100.0 * c as f64 / n as f64;
        let mut rr = ranks.clone();
        rr.sort_unstable();
        println!("  ── cross-case ({n} cases, chance T1/T5 1.1/5.4%) ──");
        println!(
            "  Top-1 {:.1}%  Top-5 {:.1}%  Top-10 {:.1}%  med rank {}",
            pct(rr.iter().filter(|&&x| x == 1).count()),
            pct(rr.iter().filter(|&&x| x <= 5).count()),
            pct(rr.iter().filter(|&&x| x <= 10).count()),
            rr[rr.len() / 2]
        );
    }
    Ok(())
}

pub(super) fn s59(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §59 — RAW per-head popcount dump, target + family, every head.
    //
    //  No stats. The actual head_val (p25-over-def-tokens XOR-sign popcount) for the
    //  target and each `session_list` sibling, at all 192 heads, grouped by layer
    //  (best layer first) and by head within a layer (best head first). Read it all.
    //  Run `S21_ONLY=1 S59=1` (`S59_CASE`, `S59_TOK`).
    if std::env::var("S59").is_ok() {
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
        let i: usize = std::env::var("S59_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk = std::env::var("S59_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let q_sign = sign_pack(&tool_q_float[i][tk]);
        let tstem = stem(&truth);
        let target = def_sign.iter().position(|(t, _)| t == &truth).unwrap_or(0);
        // family (stem match), target first; short labels.
        let mut fam: Vec<usize> = vec![target];
        for (d, (t, _)) in def_sign.iter().enumerate() {
            if d != target && stem(t) == tstem {
                fam.push(d);
            }
        }
        let short =
            |n: &str| -> String { n.split('_').next().unwrap_or(n).chars().take(4).collect() };
        let fam_lbl: Vec<String> = fam.iter().map(|&d| short(&def_sign[d].0)).collect();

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

        // layer scores (p75 over heads) + target layer-rank, to order layers.
        let layer_rank = |l: usize| -> usize {
            let ls: Vec<f32> = (0..n_defs)
                .map(|d| {
                    let mut hs: Vec<f32> = (0..N_KV_HEAD)
                        .map(|h| head_val[d][l * N_KV_HEAD + h])
                        .collect();
                    hs.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    hs[pidx(N_KV_HEAD, LAYER_P)]
                })
                .collect();
            let (m, s) = mean_std(&ls);
            let z = (ls[target] - m) / s.max(1e-6);
            if z >= 0.0 {
                1 + ls.iter().filter(|&&v| v > ls[target]).count()
            } else {
                1 + ls.iter().filter(|&&v| v < ls[target]).count()
            }
        };
        let head_rank = |hh: usize| -> usize {
            let col: Vec<f32> = (0..n_defs).map(|d| head_val[d][hh]).collect();
            let (m, s) = mean_std(&col);
            let z = (col[target] - m) / s.max(1e-6);
            if z >= 0.0 {
                1 + col.iter().filter(|&&v| v > col[target]).count()
            } else {
                1 + col.iter().filter(|&&v| v < col[target]).count()
            }
        };
        let mut layers: Vec<(usize, usize)> = (0..n_layers).map(|l| (layer_rank(l), l)).collect();
        layers.sort_by_key(|x| x.0);

        println!("\n══ §59 — raw per-head popcounts: target + family (case {i}, tool={truth}, tok {tk}) ══");
        println!("  family (target first): {}", fam_lbl.join(" "));
        println!(
            "  per head: rank | {} | field min/med/max   (lower popcount = better match)",
            fam_lbl.join(" ")
        );
        for (lrank, l) in &layers {
            println!("─ L{} (layer rank {}) ─", BAND_LO + l, lrank);
            let mut heads: Vec<(usize, usize)> = (0..N_KV_HEAD)
                .map(|h| (head_rank(l * N_KV_HEAD + h), h))
                .collect();
            heads.sort_by_key(|x| x.0);
            for (hrank, h) in &heads {
                let hh = l * N_KV_HEAD + h;
                let vals: Vec<String> = fam
                    .iter()
                    .map(|&d| {
                        let v = head_val[d][hh] as i32;
                        if d == target {
                            format!("[{v:>3}]")
                        } else {
                            format!("{v:>3}")
                        }
                    })
                    .collect();
                let col: Vec<f32> = (0..n_defs).map(|d| head_val[d][hh]).collect();
                let mut sc = col.clone();
                sc.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!(
                    "  h{} r{:>2} | {} | {:.0}/{:.0}/{:.0}",
                    h,
                    hrank,
                    vals.join(" "),
                    sc[0],
                    sc[n_defs / 2],
                    sc[n_defs - 1]
                );
            }
        }
    }
    Ok(())
}

pub(super) fn s60(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_sign,
        def_content,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §60 — RAW per-head Q·K dump (real attention), target + family, every head.
    //
    //  Like §59 but the per-head value is the actual float attention score:
    //  Q_probe · K_def (per head, √128-scaled), K = the def's content-mean float K.
    //  HIGHER = stronger attention = better match. Grouped by layer (best first) and
    //  head within layer (best first). Read it all. Run `S21_ONLY=1 S60=1`.
    if std::env::var("S60").is_ok() {
        let n_layers = BAND_HI - BAND_LO;
        let n_heads = n_layers * N_KV_HEAD;
        let n_defs = def_sign.len();
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let i: usize = std::env::var("S60_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let resp = &tool_ranges[i][3];
        let tk = std::env::var("S60_TOK")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or_else(|| resp.get(resp.len() / 2).copied().unwrap_or(0));
        let truth = tool_phase_tool[i].clone();
        let qf = &tool_q_float[i][tk];
        let tstem = stem(&truth);
        let target = def_sign.iter().position(|(t, _)| t == &truth).unwrap_or(0);
        let mut fam: Vec<usize> = vec![target];
        for (d, (t, _)) in def_sign.iter().enumerate() {
            if d != target && stem(t) == tstem {
                fam.push(d);
            }
        }
        let short =
            |n: &str| -> String { n.split('_').next().unwrap_or(n).chars().take(4).collect() };
        let fam_lbl: Vec<String> = fam.iter().map(|&d| short(&def_sign[d].0)).collect();
        let scale = (HEAD_DIM as f32).sqrt();

        // head_qk[def][hh] = Σ_{d in head} Q[d]·K_def[d] / √HEAD_DIM.
        let head_qk: Vec<Vec<f32>> = def_content
            .iter()
            .map(|(_, k)| {
                (0..n_heads)
                    .map(|hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * k[base + j])
                            .sum::<f32>()
                            / scale
                    })
                    .collect()
            })
            .collect();

        let layer_rank = |l: usize| -> usize {
            // layer Q·K = mean over its 4 heads (a simple layer attention readout).
            let ls: Vec<f32> = (0..n_defs)
                .map(|d| {
                    (0..N_KV_HEAD)
                        .map(|h| head_qk[d][l * N_KV_HEAD + h])
                        .sum::<f32>()
                        / N_KV_HEAD as f32
                })
                .collect();
            let (m, s) = mean_std(&ls);
            let z = (ls[target] - m) / s.max(1e-6);
            if z >= 0.0 {
                1 + ls.iter().filter(|&&v| v > ls[target]).count()
            } else {
                1 + ls.iter().filter(|&&v| v < ls[target]).count()
            }
        };
        let head_rank = |hh: usize| -> usize {
            let col: Vec<f32> = (0..n_defs).map(|d| head_qk[d][hh]).collect();
            let (m, s) = mean_std(&col);
            let z = (col[target] - m) / s.max(1e-6);
            if z >= 0.0 {
                1 + col.iter().filter(|&&v| v > col[target]).count()
            } else {
                1 + col.iter().filter(|&&v| v < col[target]).count()
            }
        };
        let mut layers: Vec<(usize, usize)> = (0..n_layers).map(|l| (layer_rank(l), l)).collect();
        layers.sort_by_key(|x| x.0);

        println!("\n══ §60 — raw per-head Q·K (real attention): target + family (case {i}, tool={truth}, tok {tk}) ══");
        println!("  family (target first): {}", fam_lbl.join(" "));
        println!(
            "  per head: rank | {} | field min/med/max   (HIGHER Q·K = better match)",
            fam_lbl.join(" ")
        );
        for (lrank, l) in &layers {
            println!("─ L{} (layer rank {}) ─", BAND_LO + l, lrank);
            let mut heads: Vec<(usize, usize)> = (0..N_KV_HEAD)
                .map(|h| (head_rank(l * N_KV_HEAD + h), h))
                .collect();
            heads.sort_by_key(|x| x.0);
            for (hrank, h) in &heads {
                let hh = l * N_KV_HEAD + h;
                let vals: Vec<String> = fam
                    .iter()
                    .map(|&d| {
                        let v = head_qk[d][hh];
                        if d == target {
                            format!("[{v:>+5.1}]")
                        } else {
                            format!("{v:>+5.1}")
                        }
                    })
                    .collect();
                let col: Vec<f32> = (0..n_defs).map(|d| head_qk[d][hh]).collect();
                let mut sc = col.clone();
                sc.sort_by(|a, b| a.partial_cmp(b).unwrap());
                println!(
                    "  h{} r{:>2} | {} | {:+.1}/{:+.1}/{:+.1}",
                    h,
                    hrank,
                    vals.join(" "),
                    sc[0],
                    sc[n_defs / 2],
                    sc[n_defs - 1]
                );
            }
        }
    }
    Ok(())
}
