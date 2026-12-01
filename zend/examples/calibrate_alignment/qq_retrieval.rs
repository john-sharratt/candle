//! §73–§78, decode-to-decode Q·Q retrieval and its votes.
//!
//! §73–§76 retrieve same-tool decodes by Q·Q, pooled and per token, with
//! blind layer weighting and family cross-scoring; §77 and §78 vote from the
//! persisted wide-Q signatures, leave-one-out and k-fold disjoint.

use super::*;

pub(super) fn s73(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §73 — holdout Q·Q retrieval: does a decode's query find same-tool decodes?
    //
    //  The real product signal (decode→decode, same-domain — NOT the call→def wall of
    //  §21–§72). Pool each case's content decode-token Q (per head), hold each out, rank
    //  all others by per-head cosine. Does a same-tool / same-family decode land in
    //  Top-1/Top-5? Knobs: mean-subtraction (remove the common query component), layer
    //  band, raw-vs-sign (BDP). Run `S21_ONLY=1 S73=1`.
    if std::env::var("S73").is_ok() {
        use rayon::prelude::*;
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let dimn = (0..n_cases)
            .find_map(|c| tool_q_float[c].first().map(|v| v.len()))
            .unwrap_or(0);
        // per-case pooled query over content decode tokens (non-zero Q).
        let mut case_q: Vec<Vec<f32>> = Vec::new();
        let mut case_tool: Vec<String> = Vec::new();
        for ci in 0..n_cases {
            let content: Vec<usize> = tool_ranges[ci][3]
                .iter()
                .copied()
                .filter(|&tk| {
                    tk < tool_q_float[ci].len()
                        && tool_q_float[ci][tk].iter().map(|x| x.abs()).sum::<f32>() > 1e-3
                })
                .collect();
            if content.is_empty() {
                continue;
            }
            let mut v = vec![0f32; dimn];
            for &tk in &content {
                let qf = &tool_q_float[ci][tk];
                for d in 0..dimn {
                    v[d] += qf[d];
                }
            }
            let inv = 1.0 / content.len() as f32;
            for d in 0..dimn {
                v[d] *= inv;
            }
            case_q.push(v);
            case_tool.push(tool_phase_tool[ci].clone());
        }
        let nc = case_q.len();
        // global mean query (the "common component").
        let mut gmean = vec![0f32; dimn];
        for v in &case_q {
            for d in 0..dimn {
                gmean[d] += v[d];
            }
        }
        for d in 0..dimn {
            gmean[d] /= nc as f32;
        }
        let adj_sub: Vec<Vec<f32>> = case_q
            .iter()
            .map(|v| v.iter().zip(&gmean).map(|(a, m)| a - m).collect())
            .collect();

        let n_with_sib = (0..nc)
            .filter(|&a| (0..nc).any(|b| b != a && case_tool[b] == case_tool[a]))
            .count();
        println!("\n══ §73 — holdout Q·Q same-tool retrieval ({nc} decodes, {n_with_sib} with a same-tool sibling) ══");
        println!(
            "  {:<24} {:>7} {:>7} {:>7} {:>7}",
            "config", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );

        let run = |label: &str, adj: &Vec<Vec<f32>>, lo: usize, hi: usize, sign: bool| {
            let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
            let norms: Vec<Vec<f32>> = adj
                .par_iter()
                .map(|v| {
                    heads
                        .iter()
                        .map(|&hh| {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            (0..HEAD_DIM)
                                .map(|j| v[base + j] * v[base + j])
                                .sum::<f32>()
                                .sqrt()
                                .max(1e-6)
                        })
                        .collect()
                })
                .collect();
            let res: Vec<[bool; 4]> = (0..nc)
                .into_par_iter()
                .filter_map(|a| {
                    if !(0..nc).any(|b| b != a && case_tool[b] == case_tool[a]) {
                        return None;
                    }
                    let mut sims: Vec<(usize, f64)> = (0..nc)
                        .filter(|&b| b != a)
                        .map(|b| {
                            let mut s = 0f64;
                            for (hi2, &hh) in heads.iter().enumerate() {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                if sign {
                                    let mut ag = 0i32;
                                    for j in 0..HEAD_DIM {
                                        ag += if (adj[a][base + j] >= 0.0)
                                            == (adj[b][base + j] >= 0.0)
                                        {
                                            1
                                        } else {
                                            -1
                                        };
                                    }
                                    s += ag as f64 / HEAD_DIM as f64;
                                } else {
                                    let mut dot = 0f32;
                                    for j in 0..HEAD_DIM {
                                        dot += adj[a][base + j] * adj[b][base + j];
                                    }
                                    s += (dot / (norms[a][hi2] * norms[b][hi2])) as f64;
                                }
                            }
                            (b, s / heads.len() as f64)
                        })
                        .collect();
                    sims.sort_by(|x, y| y.1.partial_cmp(&x.1).unwrap());
                    let same_t = |b: usize| case_tool[b] == case_tool[a];
                    let same_f = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                    Some([
                        same_t(sims[0].0),
                        sims.iter().take(5).any(|&(b, _)| same_t(b)),
                        same_f(sims[0].0),
                        sims.iter().take(5).any(|&(b, _)| same_f(b)),
                    ])
                })
                .collect();
            let n = res.len().max(1);
            let pc = |k: usize| 100.0 * res.iter().filter(|r| r[k]).count() as f64 / n as f64;
            println!(
                "  {:<24} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                label,
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
        };

        run("raw cosine all-band", &case_q, 0, 48, false);
        run("mean-sub all-band", &adj_sub, 0, 48, false);
        run("mean-sub mid-band", &adj_sub, 24, 40, false);
        run("mean-sub late-band", &adj_sub, 36, 48, false);
        run("raw mid-band", &case_q, 24, 40, false);
        run("mean-sub SIGN all-band", &adj_sub, 0, 48, true);
        run("mean-sub SIGN mid-band", &adj_sub, 24, 40, true);
    }
    Ok(())
}

pub(super) fn s74(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §74 — per-token Q·Q retrieval with cross-token aggregation algorithms.
    //
    //  §73 pooled each decode to one mean query (blurs the distinctive name token).
    //  Here every probe (draft) decode token is scored against every stored decode token,
    //  then aggregated to a per-case score by several algorithms: maxpair (max signal),
    //  meanpair, bestprobe (Σ per-probe best), vote (consensus argmax), consec (longest
    //  consecutive run). Same-tool/family Top-1/5. Run `S21_ONLY=1 S74=1` (`S74_BAND=all`,`S74_SIGN`).
    if std::env::var("S74").is_ok() {
        use rayon::prelude::*;
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        // S74_BAND: "all" | "lo-hi" (e.g. "24-40") | default mid 24-40.
        let band = std::env::var("S74_BAND").unwrap_or_default();
        let (lo, hi) = if band == "all" {
            (0usize, 48usize)
        } else if let Some((a, b)) = band.split_once('-') {
            (a.parse().unwrap_or(24), b.parse().unwrap_or(40))
        } else {
            (24, 40)
        };
        let heads: Vec<usize> = (lo * N_KV_HEAD..hi * N_KV_HEAD).collect();
        let sign = std::env::var("S74_SIGN").is_ok();
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let case_tool: Vec<String> = (0..n_cases).map(|c| tool_phase_tool[c].clone()).collect();
        // flatten non-zero decode tokens.
        let mut toks: Vec<(usize, usize)> = Vec::new();
        for ci in 0..n_cases {
            for &tk in &tool_ranges[ci][3] {
                if tk < tool_q_float[ci].len()
                    && tool_q_float[ci][tk].iter().map(|x| x.abs()).sum::<f32>() > 1e-3
                {
                    toks.push((ci, tk));
                }
            }
        }
        let tnorm: Vec<Vec<f32>> = toks
            .par_iter()
            .map(|&(ci, tk)| {
                let qf = &tool_q_float[ci][tk];
                heads
                    .iter()
                    .map(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect()
            })
            .collect();
        let mut case_toks: Vec<Vec<usize>> = vec![Vec::new(); n_cases];
        for (i, &(ci, _)) in toks.iter().enumerate() {
            case_toks[ci].push(i);
        }

        let res: Vec<[[bool; 4]; 5]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|a| {
                if case_toks[a].is_empty()
                    || !(0..n_cases).any(|b| b != a && case_tool[b] == case_tool[a])
                {
                    return None;
                }
                let mut maxpair = vec![f64::MIN; n_cases];
                let mut sumpair = vec![0f64; n_cases];
                let mut cntpair = vec![0u32; n_cases];
                let mut bestprobe = vec![0f64; n_cases];
                let mut votes = vec![0u32; n_cases];
                let mut pbc: Vec<usize> = Vec::new();
                for &pi in &case_toks[a] {
                    let (ca, ta) = toks[pi];
                    let qa = &tool_q_float[ca][ta];
                    let mut perb = vec![f64::MIN; n_cases];
                    let (mut gb, mut gc) = (f64::MIN, usize::MAX);
                    for b in 0..n_cases {
                        if b == a {
                            continue;
                        }
                        for &s in &case_toks[b] {
                            let (cb, tb2) = toks[s];
                            let qb = &tool_q_float[cb][tb2];
                            let mut sm = 0f64;
                            for (hi2, &hh) in heads.iter().enumerate() {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                if sign {
                                    let mut ag = 0i32;
                                    for j in 0..HEAD_DIM {
                                        ag += if (qa[base + j] >= 0.0) == (qb[base + j] >= 0.0) {
                                            1
                                        } else {
                                            -1
                                        };
                                    }
                                    sm += ag as f64 / HEAD_DIM as f64;
                                } else {
                                    let mut dot = 0f32;
                                    for j in 0..HEAD_DIM {
                                        dot += qa[base + j] * qb[base + j];
                                    }
                                    sm += (dot / (tnorm[pi][hi2] * tnorm[s][hi2])) as f64;
                                }
                            }
                            sm /= heads.len() as f64;
                            if sm > maxpair[b] {
                                maxpair[b] = sm;
                            }
                            sumpair[b] += sm;
                            cntpair[b] += 1;
                            if sm > perb[b] {
                                perb[b] = sm;
                            }
                            if sm > gb {
                                gb = sm;
                                gc = b;
                            }
                        }
                    }
                    for b in 0..n_cases {
                        if perb[b] > f64::MIN {
                            bestprobe[b] += perb[b];
                        }
                    }
                    if gc != usize::MAX {
                        votes[gc] += 1;
                        pbc.push(gc);
                    }
                }
                let mut consec = vec![0u32; n_cases];
                let mut run = 0u32;
                for w in 0..pbc.len() {
                    if w > 0 && pbc[w] == pbc[w - 1] {
                        run += 1;
                    } else {
                        run = 1;
                    }
                    if run > consec[pbc[w]] {
                        consec[pbc[w]] = run;
                    }
                }
                let meanpair: Vec<f64> = (0..n_cases)
                    .map(|b| {
                        if cntpair[b] > 0 {
                            sumpair[b] / cntpair[b] as f64
                        } else {
                            f64::MIN
                        }
                    })
                    .collect();
                let scores = [
                    maxpair,
                    meanpair,
                    bestprobe,
                    votes.iter().map(|&v| v as f64).collect(),
                    consec.iter().map(|&v| v as f64).collect(),
                ];
                let mut out = [[false; 4]; 5];
                for (ai, sc) in scores.iter().enumerate() {
                    let mut order: Vec<usize> = (0..n_cases).filter(|&b| b != a).collect();
                    order.sort_by(|&x, &y| sc[y].partial_cmp(&sc[x]).unwrap());
                    let st = |b: usize| case_tool[b] == case_tool[a];
                    let sf = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                    out[ai] = [
                        st(order[0]),
                        order.iter().take(5).any(|&b| st(b)),
                        sf(order[0]),
                        order.iter().take(5).any(|&b| sf(b)),
                    ];
                }
                Some(out)
            })
            .collect();

        let n = res.len().max(1);
        let algos = ["maxpair", "meanpair", "bestprobe", "vote", "consec"];
        println!(
            "\n══ §74 — per-token Q·Q aggregation ({n} holdouts, band={}, {}) ══",
            if band == "all" { "all" } else { "mid" },
            if sign { "SIGN" } else { "cosine" }
        );
        println!(
            "  {:<11} {:>7} {:>7} {:>7} {:>7}",
            "algo", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );
        for (ai, name) in algos.iter().enumerate() {
            let pc = |k: usize| 100.0 * res.iter().filter(|r| r[ai][k]).count() as f64 / n as f64;
            println!(
                "  {:<11} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                name,
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
        }
    }
    Ok(())
}

pub(super) fn s75(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §75 — per-token Q·Q vote with BLIND per-layer weighting.
    //
    //  §74 summed all 48 layers uniformly. Here each draft token weights each layer by how
    //  decisively that layer separates the candidates — measured blind from the layer's own
    //  similarity distribution over all stored tokens (no label). Formulas: uniform, std,
    //  zmax=(max−mean)/std, maxmean, topgap=max−2nd. Combine = Σ_L w_L·cos_L, argmax→vote.
    //  Run `S21_ONLY=1 S75=1`.
    if std::env::var("S75").is_ok() {
        use rayon::prelude::*;
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let nl = N_LAYERS; // 48
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let case_tool: Vec<String> = (0..n_cases).map(|c| tool_phase_tool[c].clone()).collect();
        let mut toks: Vec<(usize, usize)> = Vec::new();
        for ci in 0..n_cases {
            for &tk in &tool_ranges[ci][3] {
                if tk < tool_q_float[ci].len()
                    && tool_q_float[ci][tk].iter().map(|x| x.abs()).sum::<f32>() > 1e-3
                {
                    toks.push((ci, tk));
                }
            }
        }
        let n_heads = nl * N_KV_HEAD;
        let tnorm: Vec<Vec<f32>> = toks
            .par_iter()
            .map(|&(ci, tk)| {
                let qf = &tool_q_float[ci][tk];
                (0..n_heads)
                    .map(|hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect()
            })
            .collect();
        let mut case_toks: Vec<Vec<usize>> = vec![Vec::new(); n_cases];
        for (i, &(ci, _)) in toks.iter().enumerate() {
            case_toks[ci].push(i);
        }
        let sign = std::env::var("S75_SIGN").is_ok();
        let wnames = ["uniform", "std", "zmax", "maxmean", "topgap"];

        let res: Vec<[[bool; 4]; 5]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|a| {
                if case_toks[a].is_empty()
                    || !(0..n_cases).any(|b| b != a && case_tool[b] == case_tool[a])
                {
                    return None;
                }
                let stored: Vec<usize> = (0..n_cases)
                    .filter(|&b| b != a)
                    .flat_map(|b| case_toks[b].iter().copied())
                    .collect();
                let nst = stored.len();
                let mut votes = vec![[0u32; 5]; n_cases];
                for &pi in &case_toks[a] {
                    let (ca, ta) = toks[pi];
                    let qa = &tool_q_float[ca][ta];
                    // per-stored, per-layer cosine.
                    let mut mat = vec![[0f32; 64]; nst]; // 64 ≥ nl
                    for (r, &s) in stored.iter().enumerate() {
                        let (cb, tb2) = toks[s];
                        let qb = &tool_q_float[cb][tb2];
                        for layer in 0..nl {
                            let mut c = 0f32;
                            for kvh in 0..N_KV_HEAD {
                                let hh = layer * N_KV_HEAD + kvh;
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                if sign {
                                    let mut ag = 0i32;
                                    for j in 0..HEAD_DIM {
                                        ag += if (qa[base + j] >= 0.0) == (qb[base + j] >= 0.0) {
                                            1
                                        } else {
                                            -1
                                        };
                                    }
                                    c += ag as f32 / HEAD_DIM as f32;
                                } else {
                                    let mut dot = 0f32;
                                    for j in 0..HEAD_DIM {
                                        dot += qa[base + j] * qb[base + j];
                                    }
                                    c += dot / (tnorm[pi][hh] * tnorm[s][hh]);
                                }
                            }
                            mat[r][layer] = c / N_KV_HEAD as f32;
                        }
                    }
                    // per-layer stats over candidates.
                    let mut w = [[0f32; 64]; 5];
                    for layer in 0..nl {
                        let (mut sum, mut sq, mut mx, mut m2) = (0f32, 0f32, f32::MIN, f32::MIN);
                        for r in 0..nst {
                            let v = mat[r][layer];
                            sum += v;
                            sq += v * v;
                            if v > mx {
                                m2 = mx;
                                mx = v;
                            } else if v > m2 {
                                m2 = v;
                            }
                        }
                        let mean = sum / nst as f32;
                        let std = (sq / nst as f32 - mean * mean).max(0.0).sqrt().max(1e-4);
                        w[0][layer] = 1.0;
                        w[1][layer] = std;
                        w[2][layer] = ((mx - mean) / std).max(0.0);
                        w[3][layer] = (mx - mean).max(0.0);
                        w[4][layer] = (mx - m2).max(0.0);
                    }
                    for f in 0..5 {
                        let (mut best, mut bc) = (f32::MIN, usize::MAX);
                        for r in 0..nst {
                            let mut sc = 0f32;
                            for layer in 0..nl {
                                sc += w[f][layer] * mat[r][layer];
                            }
                            if sc > best {
                                best = sc;
                                bc = toks[stored[r]].0;
                            }
                        }
                        if bc != usize::MAX {
                            votes[bc][f] += 1;
                        }
                    }
                }
                let mut out = [[false; 4]; 5];
                for f in 0..5 {
                    let mut order: Vec<usize> = (0..n_cases).filter(|&b| b != a).collect();
                    order.sort_by(|&x, &y| votes[y][f].cmp(&votes[x][f]));
                    let st = |b: usize| case_tool[b] == case_tool[a];
                    let sf = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                    out[f] = [
                        st(order[0]),
                        order.iter().take(5).any(|&b| st(b)),
                        sf(order[0]),
                        order.iter().take(5).any(|&b| sf(b)),
                    ];
                }
                Some(out)
            })
            .collect();

        let n = res.len().max(1);
        println!(
            "\n══ §75 — per-token vote, blind per-layer weighting ({n} holdouts, all-48, {}) ══",
            if sign { "SIGN" } else { "cosine" }
        );
        println!(
            "  {:<10} {:>7} {:>7} {:>7} {:>7}",
            "weight", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );
        for (f, name) in wnames.iter().enumerate() {
            let pc = |k: usize| 100.0 * res.iter().filter(|r| r[f][k]).count() as f64 / n as f64;
            println!(
                "  {:<10} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                name,
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
        }
    }
    Ok(())
}

pub(super) fn s76(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §76 — family / common-hit cross-scoring on the per-token vote (§47–§50 idea).
    //
    //  The family wall: a draft token whose best match is a family-shared hit votes for an
    //  arbitrary sibling. Two BLIND cross-scoring levers on each token's per-case score:
    //   null   — subtract candidate promiscuity (mean blind case-case sim to everything),
    //   famres — subtract candidate's blind-family mean (top-m most-similar cases),
    //            equalising the shared bulk so only the distinctive residual votes.
    //  Families are detected by pooled-query cosine (NOT the stem label). Run `S21_ONLY=1 S76=1`.
    if std::env::var("S76").is_ok() {
        use rayon::prelude::*;
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }
        let heads: Vec<usize> = (0..N_LAYERS * N_KV_HEAD).collect();
        let m: usize = std::env::var("S76_M")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(6);
        let n_cases = tool_phase_tool
            .len()
            .min(tool_q_float.len())
            .min(tool_ranges.len());
        let case_tool: Vec<String> = (0..n_cases).map(|c| tool_phase_tool[c].clone()).collect();
        let dimn = (0..n_cases)
            .find_map(|c| tool_q_float[c].first().map(|v| v.len()))
            .unwrap_or(0);
        let mut toks: Vec<(usize, usize)> = Vec::new();
        for ci in 0..n_cases {
            for &tk in &tool_ranges[ci][3] {
                if tk < tool_q_float[ci].len()
                    && tool_q_float[ci][tk].iter().map(|x| x.abs()).sum::<f32>() > 1e-3
                {
                    toks.push((ci, tk));
                }
            }
        }
        let tnorm: Vec<Vec<f32>> = toks
            .par_iter()
            .map(|&(ci, tk)| {
                let qf = &tool_q_float[ci][tk];
                heads
                    .iter()
                    .map(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| qf[base + j] * qf[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect()
            })
            .collect();
        let mut case_toks: Vec<Vec<usize>> = vec![Vec::new(); n_cases];
        for (i, &(ci, _)) in toks.iter().enumerate() {
            case_toks[ci].push(i);
        }

        // pooled case query → blind case-case similarity → promiscuity + families.
        let cq: Vec<Vec<f32>> = (0..n_cases)
            .map(|ci| {
                let content: Vec<usize> = tool_ranges[ci][3]
                    .iter()
                    .copied()
                    .filter(|&tk| {
                        tk < tool_q_float[ci].len()
                            && tool_q_float[ci][tk].iter().map(|x| x.abs()).sum::<f32>() > 1e-3
                    })
                    .collect();
                let mut v = vec![0f32; dimn];
                if !content.is_empty() {
                    for &tk in &content {
                        for d in 0..dimn {
                            v[d] += tool_q_float[ci][tk][d];
                        }
                    }
                    let inv = 1.0 / content.len() as f32;
                    for d in 0..dimn {
                        v[d] *= inv;
                    }
                }
                v
            })
            .collect();
        let cqn: Vec<Vec<f32>> = cq
            .par_iter()
            .map(|v| {
                heads
                    .iter()
                    .map(|&hh| {
                        let base = (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                        (0..HEAD_DIM)
                            .map(|j| v[base + j] * v[base + j])
                            .sum::<f32>()
                            .sqrt()
                            .max(1e-6)
                    })
                    .collect()
            })
            .collect();
        let casesim: Vec<Vec<f32>> = (0..n_cases)
            .into_par_iter()
            .map(|b| {
                (0..n_cases)
                    .map(|c| {
                        if b == c {
                            return 0f32;
                        }
                        let mut s = 0f32;
                        for (hi, &hh) in heads.iter().enumerate() {
                            let base =
                                (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                            let mut dot = 0f32;
                            for j in 0..HEAD_DIM {
                                dot += cq[b][base + j] * cq[c][base + j];
                            }
                            s += dot / (cqn[b][hi] * cqn[c][hi]);
                        }
                        s / heads.len() as f32
                    })
                    .collect()
            })
            .collect();
        let promisc: Vec<f32> = (0..n_cases)
            .map(|b| {
                let v: f32 = (0..n_cases)
                    .filter(|&c| c != b)
                    .map(|c| casesim[b][c])
                    .sum();
                v / (n_cases - 1).max(1) as f32
            })
            .collect();
        let (pmean, pstd) = {
            let mu = promisc.iter().sum::<f32>() / n_cases as f32;
            let sd = (promisc.iter().map(|x| (x - mu) * (x - mu)).sum::<f32>() / n_cases as f32)
                .sqrt()
                .max(1e-6);
            (mu, sd)
        };
        let promz: Vec<f32> = promisc.iter().map(|p| (p - pmean) / pstd).collect();
        let fam: Vec<Vec<usize>> = (0..n_cases)
            .map(|b| {
                let mut idx: Vec<usize> = (0..n_cases).filter(|&c| c != b).collect();
                idx.sort_by(|&x, &y| casesim[b][y].partial_cmp(&casesim[b][x]).unwrap());
                idx.truncate(m);
                idx
            })
            .collect();

        let variants = ["vote", "null", "famres", "both"];
        let res: Vec<[[bool; 4]; 4]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|a| {
                if case_toks[a].is_empty()
                    || !(0..n_cases).any(|b| b != a && case_tool[b] == case_tool[a])
                {
                    return None;
                }
                let mut votes = vec![[0u32; 4]; n_cases];
                for &pi in &case_toks[a] {
                    let (ca, ta) = toks[pi];
                    let qa = &tool_q_float[ca][ta];
                    let mut cs = vec![f32::MIN; n_cases];
                    for b in 0..n_cases {
                        if b == a {
                            continue;
                        }
                        for &s in &case_toks[b] {
                            let (cb, tb2) = toks[s];
                            let qb = &tool_q_float[cb][tb2];
                            let mut c = 0f32;
                            for (hi, &hh) in heads.iter().enumerate() {
                                let base =
                                    (hh / N_KV_HEAD) * PER_LAYER_DIM + (hh % N_KV_HEAD) * HEAD_DIM;
                                let mut dot = 0f32;
                                for j in 0..HEAD_DIM {
                                    dot += qa[base + j] * qb[base + j];
                                }
                                c += dot / (tnorm[pi][hi] * tnorm[s][hi]);
                            }
                            c /= heads.len() as f32;
                            if c > cs[b] {
                                cs[b] = c;
                            }
                        }
                    }
                    // z-score cs over valid candidates (for the null term's scale).
                    let valid: Vec<usize> = (0..n_cases).filter(|&b| cs[b] > f32::MIN).collect();
                    let mu = valid.iter().map(|&b| cs[b]).sum::<f32>() / valid.len().max(1) as f32;
                    let sd = (valid
                        .iter()
                        .map(|&b| (cs[b] - mu) * (cs[b] - mu))
                        .sum::<f32>()
                        / valid.len().max(1) as f32)
                        .sqrt()
                        .max(1e-6);
                    let fammean = |sc: &[f32], b: usize| {
                        let f: Vec<f32> = fam[b]
                            .iter()
                            .filter(|&&c| c != a && sc[c] > f32::MIN)
                            .map(|&c| sc[c])
                            .collect();
                        if f.is_empty() {
                            0.0
                        } else {
                            f.iter().sum::<f32>() / f.len() as f32
                        }
                    };
                    // build the four adjusted score vectors.
                    let s_vote = cs.clone();
                    let s_null: Vec<f32> = (0..n_cases)
                        .map(|b| {
                            if cs[b] > f32::MIN {
                                (cs[b] - mu) / sd - promz[b]
                            } else {
                                f32::MIN
                            }
                        })
                        .collect();
                    let s_famres: Vec<f32> = (0..n_cases)
                        .map(|b| {
                            if cs[b] > f32::MIN {
                                cs[b] - fammean(&cs, b)
                            } else {
                                f32::MIN
                            }
                        })
                        .collect();
                    let s_both: Vec<f32> = (0..n_cases)
                        .map(|b| {
                            if s_null[b] > f32::MIN {
                                s_null[b] - fammean(&s_null, b)
                            } else {
                                f32::MIN
                            }
                        })
                        .collect();
                    for (vi, sc) in [&s_vote, &s_null, &s_famres, &s_both].iter().enumerate() {
                        let bc = (0..n_cases)
                            .filter(|&b| b != a)
                            .max_by(|&x, &y| sc[x].partial_cmp(&sc[y]).unwrap())
                            .unwrap();
                        votes[bc][vi] += 1;
                    }
                }
                let mut out = [[false; 4]; 4];
                for vi in 0..4 {
                    let mut order: Vec<usize> = (0..n_cases).filter(|&b| b != a).collect();
                    order.sort_by(|&x, &y| votes[y][vi].cmp(&votes[x][vi]));
                    let st = |b: usize| case_tool[b] == case_tool[a];
                    let sf = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                    out[vi] = [
                        st(order[0]),
                        order.iter().take(5).any(|&b| st(b)),
                        sf(order[0]),
                        order.iter().take(5).any(|&b| sf(b)),
                    ];
                }
                Some(out)
            })
            .collect();

        let n = res.len().max(1);
        println!("\n══ §76 — family/common-hit cross-scoring on the vote ({n} holdouts, all-48 cosine, m={m}) ══");
        println!(
            "  {:<9} {:>7} {:>7} {:>7} {:>7}",
            "variant", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );
        for (vi, name) in variants.iter().enumerate() {
            let pc = |k: usize| 100.0 * res.iter().filter(|r| r[vi][k]).count() as f64 / n as f64;
            println!(
                "  {:<9} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                name,
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
        }
    }
    Ok(())
}

pub(super) fn s77(d: &mut Data) -> anyhow::Result<()> {
    let Data { substrate, .. } = d;
    //  §77 — Q·Q consensus vote from the PERSISTED wide-Q signatures (the
    //  substrate-native product path).
    //
    //  §73–§76 reconstruct per-token float Q from the turns' R16 chunks. But under
    //  production KV compression only ~36% of chunks stay R16, so that reconstruction
    //  now samples a third of the tokens. The substrate persists `wide_q_sigs`: the
    //  complete per-token `sign(Q)` history (every head of every layer), captured
    //  live at seal *before* compression. §77 now scores the PRODUCTION UNIT — one
    //  probe per PROJECTION EVENT: its lookup signature is the rolling-`ROLLING_BACK`
    //  wide-Q window ending at the projection point (exactly what a production
    //  reprojection keys on), and its tool label is the `tools` section that
    //  projection locked. It runs the §74 winning recipe — uniform per-token
    //  consensus vote, SIGN/BDP — over those windows, leaving the probe's whole
    //  CONVERSATION out of the gallery. This proves the product path works from
    //  exactly what the substrate stores, and validates the projection→section links
    //  end to end. Run `S21_ONLY=1 S77=1`.
    if std::env::var("S77").is_ok() {
        use candle_conversation::provenance::WideQSig;
        use rayon::prelude::*;
        use std::collections::HashSet;

        // Family stem: `telnet_session_list` → `session_list` (same as §74–§76).
        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }

        // Each probe is one projection event: its lookup signature is the rolling
        // wide-Q window ending at the projection point, its tool label is the
        // `tools` section that projection locked (the substrate-native ground
        // truth), and its conversation is the turn it fired in. Leave-one-conver-
        // sation-out below holds out every projection of the probe's own turn so a
        // turn's other (near-adjacent) reprojection windows can't leak.
        let cases = projection_probe_cases(substrate);
        let case_tool: Vec<String> = cases.iter().map(|c| c.tool.clone()).collect();
        let case_conv: Vec<u64> = cases.iter().map(|c| c.conv).collect();
        let case_win: Vec<Vec<WideQSig>> = cases.iter().map(|c| c.window.clone()).collect();
        let n_cases = case_tool.len();
        let n_convs = case_conv.iter().collect::<HashSet<_>>().len();

        // Flatten every case's window tokens into one array for the pairwise scan.
        let mut flat_case: Vec<usize> = Vec::new();
        let mut flat_words: Vec<Vec<u64>> = Vec::new();
        for (ci, win) in case_win.iter().enumerate() {
            for tok in win {
                flat_case.push(ci);
                flat_words.push(tok.words.clone());
            }
        }
        let words_per_tok = flat_words.first().map(|w| w.len()).unwrap_or(0);
        eprintln!(
            "§77: {} projection probes over {} conversations; rolling-{} lookback; {} window tokens, {} words/token",
            n_cases, n_convs, ROLLING_BACK, flat_words.len(), words_per_tok
        );

        // §74 winning recipe: each draft token votes for the stored token it best
        // matches (per-token sign agreement = XOR+popcount over all head words — a raw
        // popcount argmax is identical to §74's ±1/head sum since the bit total is
        // constant). Tally votes per case, fold to tool, leave-one-case-out ranked.
        let res: Vec<[bool; 4]> = (0..n_cases)
            .into_par_iter()
            .filter_map(|a| {
                if !(0..n_cases)
                    .any(|b| case_conv[b] != case_conv[a] && case_tool[b] == case_tool[a])
                {
                    return None; // no same-tool sibling in another conversation — unscorable
                }
                let mine: Vec<usize> = (0..flat_words.len())
                    .filter(|&j| flat_case[j] == a)
                    .collect();
                if mine.is_empty() {
                    return None;
                }
                let mut votes = vec![0u32; n_cases];
                for &qi in &mine {
                    let wa = &flat_words[qi];
                    let (mut best_ag, mut bc) = (0u32, usize::MAX);
                    for j in 0..flat_words.len() {
                        if case_conv[flat_case[j]] == case_conv[a] {
                            continue; // hold the whole query conversation out
                        }
                        let wb = &flat_words[j];
                        if wb.len() != wa.len() {
                            continue;
                        }
                        let mut ag = 0u32;
                        for w in 0..wa.len() {
                            ag += (!(wa[w] ^ wb[w])).count_ones();
                        }
                        if ag > best_ag {
                            best_ag = ag;
                            bc = flat_case[j];
                        }
                    }
                    if bc != usize::MAX {
                        votes[bc] += 1;
                    }
                }
                let mut order: Vec<usize> = (0..n_cases)
                    .filter(|&b| case_conv[b] != case_conv[a])
                    .collect();
                order.sort_by(|&x, &y| votes[y].cmp(&votes[x]));
                let st = |b: usize| case_tool[b] == case_tool[a];
                let sf = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                Some([
                    st(order[0]),
                    order.iter().take(5).any(|&b| st(b)),
                    sf(order[0]),
                    order.iter().take(5).any(|&b| sf(b)),
                ])
            })
            .collect();

        let n = res.len().max(1);
        println!(
            "\n══ §77 — Q·Q vote from PERSISTED wide-Q sigs ({n} scorable holdouts of {n_cases} cases, all-48 SIGN) ══"
        );
        println!(
            "  {:<22} {:>7} {:>7} {:>7} {:>7}",
            "source", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );
        let pc = |k: usize| 100.0 * res.iter().filter(|r| r[k]).count() as f64 / n as f64;
        println!(
            "  {:<22} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
            "persisted wide-Q",
            pc(0),
            pc(1),
            pc(2),
            pc(3)
        );
        println!(
            "  {:<22} {:>7} {:>7} {:>7} {:>7}   (doc §22, R16 reconstruction)",
            "§74 SIGN all-48 (ref)", "50.3", "68.1", "65.9", "80.0"
        );
    }
    Ok(())
}

pub(super) fn s78(d: &mut Data) -> anyhow::Result<()> {
    let Data { substrate, .. } = d;
    //  §78 — k-fold Q·Q vote from the persisted wide-Q signatures.
    //
    //  §77 was leave-one-conversation-out: a probe's corpus still held all 3 other
    //  calls of its own tool. §78 makes probe and gallery DISJOINT by fold — each
    //  tool's CONVERSATIONS are round-robin'd across k folds; a probe projection is
    //  scored only against conversations in OTHER folds, so its fold-mates (including
    //  same-tool ones) are held out of the gallery. Sweeping k shrinks the per-tool
    //  gallery (k=4 → 3 stored siblings, k=2 → 2), showing how retrieval degrades as
    //  fewer past calls are stored. Same probe unit and recipe as §77 (per-projection
    //  rolling wide-Q window, uniform per-token vote, SIGN); tool label = the
    //  projection event's selected section. Run `S21_ONLY=1 S78=1`.
    if std::env::var("S78").is_ok() {
        use candle_conversation::provenance::WideQSig;
        use rayon::prelude::*;
        use std::collections::HashSet;

        fn stem(n: &str) -> String {
            let p: Vec<&str> = n.rsplitn(3, '_').collect();
            if p.len() >= 2 {
                format!("{}_{}", p[1], p[0])
            } else {
                n.to_string()
            }
        }

        // Per-projection probe cases — same source as §77 (rolling wide-Q window
        // ending at each projection point, tool label from that projection's
        // selection). Folds are assigned per CONVERSATION, not per projection, so
        // every reprojection of a turn shares one fold and probe/gallery stay
        // disjoint by conversation.
        let cases = projection_probe_cases(substrate);
        let case_tool: Vec<String> = cases.iter().map(|c| c.tool.clone()).collect();
        let case_conv: Vec<u64> = cases.iter().map(|c| c.conv).collect();
        let case_win: Vec<Vec<WideQSig>> = cases.iter().map(|c| c.window.clone()).collect();
        let n_cases = case_tool.len();

        // Settled tool per conversation (last projection wins), then round-robin
        // each tool's conversations across folds so folds stay tool-balanced.
        let mut conv_tool: HashMap<u64, String> = HashMap::new();
        for c in &cases {
            conv_tool.insert(c.conv, c.tool.clone());
        }
        let mut convs_by_tool: HashMap<&str, Vec<u64>> = HashMap::new();
        for (cv, t) in &conv_tool {
            convs_by_tool.entry(t.as_str()).or_default().push(*cv);
        }
        let mut conv_pos: HashMap<u64, usize> = HashMap::new();
        for cvs in convs_by_tool.values_mut() {
            cvs.sort_unstable();
            for (p, cv) in cvs.iter().enumerate() {
                conv_pos.insert(*cv, p);
            }
        }

        // Flatten window tokens for the pairwise scan.
        let mut flat_case: Vec<usize> = Vec::new();
        let mut flat_words: Vec<Vec<u64>> = Vec::new();
        for (ci, win) in case_win.iter().enumerate() {
            for tok in win {
                flat_case.push(ci);
                flat_words.push(tok.words.clone());
            }
        }
        let n_tools = case_tool.iter().collect::<HashSet<_>>().len();
        eprintln!(
            "§78: {} projection probes over {} conversations, {} window tokens, {} tools; rolling-{} lookback",
            n_cases,
            conv_tool.len(),
            flat_words.len(),
            n_tools,
            ROLLING_BACK
        );

        let ks: Vec<usize> = std::env::var("S78_K")
            .ok()
            .and_then(|s| s.parse().ok())
            .map(|k| vec![k])
            .unwrap_or_else(|| vec![4usize, 3, 2]);

        println!(
            "\n══ §78 — k-fold Q·Q vote from persisted wide-Q sigs (probe/gallery disjoint by fold) ══"
        );
        println!(
            "  {:<20} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7}",
            "config", "n", "gsib", "Tool-1", "Tool-5", "Fam-1", "Fam-5"
        );

        for &k in &ks {
            // fold[ci] = its conversation's round-robin position within tool, mod k.
            let fold: Vec<usize> = (0..n_cases)
                .map(|ci| conv_pos[&case_conv[ci]] % k)
                .collect();

            // Per-probe result + its same-tool gallery-sibling count (for reporting).
            let out: Vec<([bool; 4], usize)> = (0..n_cases)
                .into_par_iter()
                .filter_map(|a| {
                    let fa = fold[a];
                    let gsib = (0..n_cases)
                        .filter(|&b| b != a && fold[b] != fa && case_tool[b] == case_tool[a])
                        .count();
                    if gsib == 0 {
                        return None; // no same-tool call in the gallery — unscorable
                    }
                    let mine: Vec<usize> = (0..flat_words.len())
                        .filter(|&j| flat_case[j] == a)
                        .collect();
                    if mine.is_empty() {
                        return None;
                    }
                    let mut votes = vec![0u32; n_cases];
                    for &qi in &mine {
                        let wa = &flat_words[qi];
                        let (mut best_ag, mut bc) = (0u32, usize::MAX);
                        for j in 0..flat_words.len() {
                            let cj = flat_case[j];
                            if fold[cj] == fa {
                                continue; // gallery = other folds only (excludes self + fold-mates)
                            }
                            let wb = &flat_words[j];
                            if wb.len() != wa.len() {
                                continue;
                            }
                            let mut ag = 0u32;
                            for w in 0..wa.len() {
                                ag += (!(wa[w] ^ wb[w])).count_ones();
                            }
                            if ag > best_ag {
                                best_ag = ag;
                                bc = cj;
                            }
                        }
                        if bc != usize::MAX {
                            votes[bc] += 1;
                        }
                    }
                    let mut order: Vec<usize> = (0..n_cases).filter(|&b| fold[b] != fa).collect();
                    order.sort_by(|&x, &y| votes[y].cmp(&votes[x]));
                    let st = |b: usize| case_tool[b] == case_tool[a];
                    let sf = |b: usize| stem(&case_tool[b]) == stem(&case_tool[a]);
                    let row = [
                        st(order[0]),
                        order.iter().take(5).any(|&b| st(b)),
                        sf(order[0]),
                        order.iter().take(5).any(|&b| sf(b)),
                    ];
                    Some((row, gsib))
                })
                .collect();

            let n = out.len().max(1);
            let gsib_avg = out.iter().map(|(_, g)| *g as f64).sum::<f64>() / n as f64;
            let pc =
                |kk: usize| 100.0 * out.iter().filter(|(r, _)| r[kk]).count() as f64 / n as f64;
            println!(
                "  {:<20} {:>6} {:>6.1} {:>7.1} {:>7.1} {:>7.1} {:>7.1}",
                format!("k={k}"),
                n,
                gsib_avg,
                pc(0),
                pc(1),
                pc(2),
                pc(3)
            );
        }
        println!(
            "  {:<20} {:>6} {:>6} {:>7} {:>7} {:>7} {:>7}   (prior whole-turn-window §77 LOO)",
            "whole-turn (ref)", "372", "3.0", "55.9", "89.0", "65.1", "93.0"
        );
    }

    Ok(())
}
