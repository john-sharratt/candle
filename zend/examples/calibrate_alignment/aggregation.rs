//! §26–§30, aggregation formulas and full-precision attention baselines.
//!
//! §26 scans head → layer → across-layer reductions of the sign match; §27–§29
//! route by real Q·K / K·K dot products, pooled, per token and peak on both
//! sides; §30 reports raw dot-product statistics for one case and one token.

use super::*;

pub(super) fn s26(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_set,
        tool_phase_tool,
        tool_k_sigs,
        tool_q_sigs,
        tool_ranges,
        ..
    } = d;
    //  §26 — three-level aggregation formula scan (head → layer → across-layers).
    //
    //  §22's score is sum/sum/sum: sum the 128 per-dim sign matches into a head,
    //  sum a layer's 4 heads, sum the 16 layers. §26 scans alternative reductions at
    //  each of the three levels independently and reports the best combination per
    //  phase + the overall top combos. Per-dim match counts (summed over the phase's
    //  tokens) feed the HEAD formula; head values feed the LAYER formula; layer
    //  values feed the ACROSS formula; the result is z-normed per def, fused
    //  (0.4·Q·K + 0.6·K·K), folded per tool (max over copies), ranked. Run `S26=1`.
    if std::env::var("S26").is_ok() {
        #[derive(Clone, Copy)]
        enum Red {
            Sum,
            Max,
            Min,
            PowMean(f32),
            TopK(usize),
        }
        impl Red {
            fn apply(&self, xs: &[f32]) -> f32 {
                match self {
                    Red::Sum => xs.iter().sum(),
                    Red::Max => xs.iter().cloned().fold(f32::MIN, f32::max),
                    Red::Min => xs.iter().cloned().fold(f32::MAX, f32::min),
                    Red::PowMean(p) => {
                        let n = xs.len().max(1) as f32;
                        (xs.iter().map(|&x| x.max(0.0).powf(*p)).sum::<f32>() / n).powf(1.0 / p)
                    }
                    Red::TopK(k) => {
                        let mut v = xs.to_vec();
                        v.sort_by(|a, b| b.partial_cmp(a).unwrap());
                        v.iter().take(*k).sum()
                    }
                }
            }
            fn label(&self) -> String {
                match self {
                    Red::Sum => "sum".to_string(),
                    Red::Max => "max".to_string(),
                    Red::Min => "min".to_string(),
                    Red::PowMean(p) => format!("pmean{:.0}", p),
                    Red::TopK(k) => format!("top{k}"),
                }
            }
        }

        let head_formulas = [
            Red::Sum,
            Red::Max,
            Red::Min,
            Red::PowMean(2.0),
            Red::PowMean(4.0),
            Red::TopK(16),
            Red::TopK(32),
            Red::TopK(64),
        ];
        let layer_formulas = [
            Red::Sum,
            Red::Max,
            Red::Min,
            Red::PowMean(2.0),
            Red::TopK(2),
        ];
        let across_formulas = [
            Red::Sum,
            Red::Max,
            Red::Min,
            Red::PowMean(2.0),
            Red::TopK(4),
            Red::TopK(8),
        ];

        let def_packs: Vec<(&str, Vec<u64>)> = def_mw
            .iter()
            .map(|(t, b)| (t.as_str(), sign_pack(b)))
            .collect();
        let dims = def_mw.first().map(|(_, b)| b.len()).unwrap_or(0);
        let n_defs = def_packs.len();
        let n_probes = tool_k_sigs.len();
        let n_layers = BAND_HI - BAND_LO; // 16
        let n_heads = n_layers * N_KV_HEAD; // 64
        let words = dims.div_ceil(64);
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        let n_combos = head_formulas.len() * layer_formulas.len() * across_formulas.len();

        println!("\n══ §26 — head→layer→across aggregation formula scan ══");
        println!(
            "  {} cases × 4 phases · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5) · {} combos/phase",
            n_probes,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
            n_combos,
        );
        println!(
            "  head ∈ {:?}",
            head_formulas.iter().map(|r| r.label()).collect::<Vec<_>>()
        );
        println!(
            "  layer ∈ {:?}",
            layer_formulas.iter().map(|r| r.label()).collect::<Vec<_>>()
        );
        println!(
            "  across ∈ {:?}",
            across_formulas
                .iter()
                .map(|r| r.label())
                .collect::<Vec<_>>()
        );
        const K: usize = 5;
        println!(
            "  chance {:.1}/{:.1} (Top-1/Top-5)  ·  honest = {K}-fold CV: best combo on train probes → score held-out",
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );

        for p in 0..4 {
            // Precompute per-head reductions for every head formula, per (probe,def).
            let mut head_kk: Vec<Vec<f32>> =
                vec![vec![0f32; n_probes * n_defs * n_heads]; head_formulas.len()];
            let mut head_qk: Vec<Vec<f32>> =
                vec![vec![0f32; n_probes * n_defs * n_heads]; head_formulas.len()];
            for i in 0..n_probes {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    continue;
                }
                for (di, (_t, dp)) in def_packs.iter().enumerate() {
                    // Per-dim match count, summed over the phase's tokens.
                    let mut mkk = vec![0f32; dims];
                    let mut mqk = vec![0f32; dims];
                    for &tk in range {
                        let pk = &tool_k_sigs[i][tk];
                        let pq = &tool_q_sigs[i][tk];
                        for w in 0..words {
                            let mk = !(pk[w] ^ dp[w]);
                            let mq = !(pq[w] ^ dp[w]);
                            let base = w * 64;
                            let bits = (dims - base).min(64);
                            for b in 0..bits {
                                let d = base + b;
                                mkk[d] += ((mk >> b) & 1) as f32;
                                mqk[d] += ((mq >> b) & 1) as f32;
                            }
                        }
                    }
                    let pd = (i * n_defs + di) * n_heads;
                    for hh in 0..n_heads {
                        let l = hh / N_KV_HEAD;
                        let h = hh % N_KV_HEAD;
                        let base = l * PER_LAYER_DIM + h * HEAD_DIM;
                        let hk = &mkk[base..base + HEAD_DIM];
                        let hq = &mqk[base..base + HEAD_DIM];
                        for (hi, hf) in head_formulas.iter().enumerate() {
                            head_kk[hi][pd + hh] = hf.apply(hk);
                            head_qk[hi][pd + hh] = hf.apply(hq);
                        }
                    }
                }
            }

            // Per-combo, per-(valid) probe Top-1/Top-5 hit, so the fold split can
            // select on one slice of probes and score on a disjoint slice. `valid` =
            // probes with tokens this phase.
            let valid: Vec<usize> = (0..n_probes)
                .filter(|&i| !tool_ranges[i][p].is_empty())
                .collect();
            let nv = valid.len().max(1) as f64;
            let mut hits1: Vec<Vec<bool>> = Vec::with_capacity(n_combos);
            let mut hits5: Vec<Vec<bool>> = Vec::with_capacity(n_combos);
            let mut labels: Vec<String> = Vec::with_capacity(n_combos);
            for (hi, hf) in head_formulas.iter().enumerate() {
                for lf in layer_formulas.iter() {
                    for af in across_formulas.iter() {
                        let mut h1 = vec![false; valid.len()];
                        let mut h5 = vec![false; valid.len()];
                        let mut lvk = vec![0f32; n_layers];
                        let mut lvq = vec![0f32; n_layers];
                        let mut hk4 = [0f32; N_KV_HEAD];
                        let mut hq4 = [0f32; N_KV_HEAD];
                        for (vi, &i) in valid.iter().enumerate() {
                            let mut kk = vec![0f32; n_defs];
                            let mut qk = vec![0f32; n_defs];
                            for di in 0..n_defs {
                                let pd = (i * n_defs + di) * n_heads;
                                for l in 0..n_layers {
                                    for h in 0..N_KV_HEAD {
                                        hk4[h] = head_kk[hi][pd + l * N_KV_HEAD + h];
                                        hq4[h] = head_qk[hi][pd + l * N_KV_HEAD + h];
                                    }
                                    lvk[l] = lf.apply(&hk4);
                                    lvq[l] = lf.apply(&hq4);
                                }
                                kk[di] = af.apply(&lvk);
                                qk[di] = af.apply(&lvq);
                            }
                            let zkk = znorm(&kk);
                            let zqk = znorm(&qk);
                            let mut per: HashMap<&str, f32> = HashMap::new();
                            for di in 0..n_defs {
                                let s = 0.4 * zqk[di] + 0.6 * zkk[di];
                                let e = per.entry(def_packs[di].0).or_insert(f32::MIN);
                                *e = e.max(s);
                            }
                            let r = rank_tool(&per, tool_phase_tool[i].as_str());
                            h1[vi] = r == Some(0);
                            h5[vi] = matches!(r, Some(x) if x < 5);
                        }
                        hits1.push(h1);
                        hits5.push(h5);
                        labels.push(format!(
                            "head={:<7} layer={:<7} across={}",
                            hf.label(),
                            lf.label(),
                            af.label()
                        ));
                    }
                }
            }
            let c5 = |c: usize| hits5[c].iter().filter(|&&b| b).count();
            let c1 = |c: usize| hits1[c].iter().filter(|&&b| b).count();
            // Baseline sum/sum/sum is a single fixed combo, so its full-set score is
            // already honest (nothing was selected).
            let base = labels
                .iter()
                .position(|l| {
                    l.starts_with("head=sum") && l.contains("layer=sum") && l.contains("across=sum")
                })
                .unwrap_or(0);
            let (base_t1, base_t5) = (100.0 * c1(base) as f64 / nv, 100.0 * c5(base) as f64 / nv);
            // In-sample max — the inflated best over all combos on the SAME probes.
            let is_t5 = 100.0 * (0..n_combos).map(c5).max().unwrap_or(0) as f64 / nv;
            // Honest: K-fold — pick the best combo on the train probes, score the
            // held-out probes. Selection sees only train; scoring only the held-out.
            let (mut cv1, mut cv5, mut cvn) = (0usize, 0usize, 0usize);
            let mut sel: HashMap<&str, usize> = HashMap::new();
            for f in 0..K {
                let mut best_c = 0usize;
                let mut best_tr = -1.0f64;
                for c in 0..n_combos {
                    let (mut h, mut n) = (0usize, 0usize);
                    for vi in 0..valid.len() {
                        if vi % K != f {
                            n += 1;
                            if hits5[c][vi] {
                                h += 1;
                            }
                        }
                    }
                    let tr = h as f64 / n.max(1) as f64;
                    if tr > best_tr {
                        best_tr = tr;
                        best_c = c;
                    }
                }
                for vi in 0..valid.len() {
                    if vi % K == f {
                        cvn += 1;
                        if hits5[best_c][vi] {
                            cv5 += 1;
                        }
                        if hits1[best_c][vi] {
                            cv1 += 1;
                        }
                    }
                }
                *sel.entry(labels[best_c].as_str()).or_insert(0) += 1;
            }
            let (cv_t1, cv_t5) = (
                100.0 * cv1 as f64 / cvn.max(1) as f64,
                100.0 * cv5 as f64 / cvn.max(1) as f64,
            );
            let mut selv: Vec<(&str, usize)> = sel.into_iter().collect();
            selv.sort_by(|a, b| b.1.cmp(&a.1));
            let top_sel = selv
                .first()
                .map(|(l, c)| format!("{l} ×{c}/{K}"))
                .unwrap_or_default();
            println!(
                "  {:<11} base {:>4.1}/{:>4.1}   in-sample-max T5 {:>4.1}   CV-selected {:>4.1}/{:>4.1}   [{}]",
                phase_names[p], base_t1, base_t5, is_t5, cv_t1, cv_t5, top_sel,
            );
        }
    }
    Ok(())
}

pub(super) fn s27(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_set,
        tool_phase_tool,
        tool_ranges,
        tool_q_phase,
        tool_k_phase,
        ..
    } = d;
    //  §27 — BASICS: full-precision attention routing (real Q·K / K·K dot products).
    //
    //  The irrefutable check. Instead of the sign-XOR proxy (§21.2/§22), score each
    //  def with the ACTUAL attention dot product: Σ over the phase's tokens of
    //  (probe Q · def K) = (Σ probe Q) · def K, and likewise K·K. Z-norm per def;
    //  rank by Q·K alone, K·K alone, and the 0.4/0.6 fusion. A single fixed formula
    //  (no selection) so the full-set Top-1/Top-5 is already honest. Run `S27=1`.
    //
    //  If real Q·K ranks the correct def well above chance → the signal is present
    //  and the sign proxy was discarding it. If it's at chance too → the raw call→def
    //  comparison carries no signal without the rotation (§16 CCA), or the captured
    //  probe Q / def K are not what we think.
    if std::env::var("S27").is_ok() {
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }
        println!("\n══ §27 — full-precision attention routing (real Q·K and K·K dot products) ══");
        let n_probes = tool_q_phase.len();
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        println!(
            "  {} cases × 4 phases · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5)",
            n_probes,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );
        println!(
            "  {:<14} {:>13} {:>13} {:>13}",
            "phase", "Q·K T1/T5", "K·K T1/T5", "fused T1/T5"
        );
        for p in 0..4 {
            let mut a_qk = Acc::default();
            let mut a_kk = Acc::default();
            let mut a_f = Acc::default();
            for i in 0..n_probes {
                if tool_ranges[i][p].is_empty() {
                    a_qk.add(None);
                    a_kk.add(None);
                    a_f.add(None);
                    continue;
                }
                let qsum = &tool_q_phase[i][p];
                let ksum = &tool_k_phase[i][p];
                let mut qk = vec![0f32; def_mw.len()];
                let mut kk = vec![0f32; def_mw.len()];
                for (d, (_t, db)) in def_mw.iter().enumerate() {
                    qk[d] = dot(qsum, db);
                    kk[d] = dot(ksum, db);
                }
                let zqk = znorm(&qk);
                let zkk = znorm(&kk);
                let rank = |scores: &[f32]| {
                    let mut per: HashMap<&str, f32> = HashMap::new();
                    for (d, (t, _)) in def_mw.iter().enumerate() {
                        let e = per.entry(t.as_str()).or_insert(f32::MIN);
                        *e = e.max(scores[d]);
                    }
                    rank_tool(&per, tool_phase_tool[i].as_str())
                };
                a_qk.add(rank(&zqk));
                a_kk.add(rank(&zkk));
                let fused: Vec<f32> = (0..def_mw.len())
                    .map(|d| 0.4 * zqk[d] + 0.6 * zkk[d])
                    .collect();
                a_f.add(rank(&fused));
            }
            let pct = |a: &Acc| {
                (
                    100.0 * a.t1 as f64 / a.n.max(1) as f64,
                    100.0 * a.t5 as f64 / a.n.max(1) as f64,
                )
            };
            let (q1, q5) = pct(&a_qk);
            let (k1, k5) = pct(&a_kk);
            let (f1, f5) = pct(&a_f);
            println!(
                "  {:<14} {:>5.1}/{:>5.1} {:>5.1}/{:>5.1} {:>5.1}/{:>5.1}",
                phase_names[p], q1, q5, k1, k5, f1, f5
            );
        }
    }
    Ok(())
}

pub(super) fn s28(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_set,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §28 — BASICS: real per-token attention, peak vs summed.
    //
    //  For each call token, the full-precision Q·K against each def (mean-pooled).
    //  `max-tok` = the PEAK match over the call's tokens (the single token that most
    //  attends to the def) — the sanity check that the call's Q lights up on the def
    //  it used. `sum-tok` = Σ over call tokens, which equals §27's (Σ Q)·K — a
    //  built-in check that the two agree. Raw dot, folded per tool (max over copies),
    //  ranked. Run `S28=1`.
    if std::env::var("S28").is_ok() {
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }
        println!("\n══ §28 — real per-token attention: call-token · def (peak vs summed) ══");
        let n_probes = tool_q_float.len();
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        println!(
            "  {} cases × 4 phases · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5)",
            n_probes,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );
        println!(
            "  {:<14} {:>14} {:>14}",
            "phase", "max-tok T1/T5", "sum-tok T1/T5"
        );
        for p in 0..4 {
            let mut a_max = Acc::default();
            let mut a_sum = Acc::default();
            for i in 0..n_probes {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    a_max.add(None);
                    a_sum.add(None);
                    continue;
                }
                let mut per_max: HashMap<&str, f32> = HashMap::new();
                let mut per_sum: HashMap<&str, f32> = HashMap::new();
                for (t, db) in def_mw.iter() {
                    let mut best = f32::MIN;
                    let mut sum = 0f32;
                    for &tk in range {
                        let s = dot(&tool_q_float[i][tk], db);
                        if s > best {
                            best = s;
                        }
                        sum += s;
                    }
                    let em = per_max.entry(t.as_str()).or_insert(f32::MIN);
                    *em = em.max(best);
                    let es = per_sum.entry(t.as_str()).or_insert(f32::MIN);
                    *es = es.max(sum);
                }
                a_max.add(rank_tool(&per_max, tool_phase_tool[i].as_str()));
                a_sum.add(rank_tool(&per_sum, tool_phase_tool[i].as_str()));
            }
            let pct = |a: &Acc| {
                (
                    100.0 * a.t1 as f64 / a.n.max(1) as f64,
                    100.0 * a.t5 as f64 / a.n.max(1) as f64,
                )
            };
            let (m1, m5) = pct(&a_max);
            let (s1, s5) = pct(&a_sum);
            println!(
                "  {:<14} {:>7.1}/{:>5.1} {:>7.1}/{:>5.1}",
                phase_names[p], m1, m5, s1, s5
            );
        }
    }
    Ok(())
}

pub(super) fn s29(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_tok,
        tool_set,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §29 — BASICS: true peak attention, per-token on BOTH sides.
    //
    //  score(def) = MAX over (call token, def token) of Q·K — the single strongest
    //  query→key link, the thing real attention actually maxes on. Def tokens are the
    //  first SWIN of the definition (tool name + signature). If even this peak doesn't
    //  rank the used def, no pooling is hiding a signal — the raw call→def link is
    //  genuinely absent and the rotation is required. Run `S29=1`.
    if std::env::var("S29").is_ok() {
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }
        println!("\n══ §29 — true peak attention: MAX over (call token × def token) of Q·K ══");
        let n_probes = tool_q_float.len();
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        println!(
            "  {} cases × 4 phases · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5)",
            n_probes,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );
        println!("  {:<14} {:>12}", "phase", "peak T1/T5");
        for p in 0..4 {
            let mut acc = Acc::default();
            for i in 0..n_probes {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    acc.add(None);
                    continue;
                }
                let mut per: HashMap<&str, f32> = HashMap::new();
                for (t, dtoks) in def_tok.iter() {
                    let mut best = f32::MIN;
                    for &tk in range {
                        let q = &tool_q_float[i][tk];
                        for dk in dtoks.iter() {
                            let s = dot(q, dk);
                            if s > best {
                                best = s;
                            }
                        }
                    }
                    let e = per.entry(t.as_str()).or_insert(f32::MIN);
                    *e = e.max(best);
                }
                acc.add(rank_tool(&per, tool_phase_tool[i].as_str()));
            }
            println!(
                "  {:<14} {:>6.1}/{:>5.1}",
                phase_names[p],
                100.0 * acc.t1 as f64 / acc.n.max(1) as f64,
                100.0 * acc.t5 as f64 / acc.n.max(1) as f64,
            );
        }
    }
    Ok(())
}

pub(super) fn s30(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        def_tok,
        tool_phase_tool,
        tool_ranges,
        tool_q_float,
        ..
    } = d;
    //  §30 — BASICS: single case, single token, raw dot-product statistics.
    //
    //  Pick one tool-call case. For every token in the tool-use (resp) span, take
    //  that one token's Q and dot it against every definition (mean-pooled, and the
    //  per-token PEAK). Report where the CORRECT def lands: its z-score and rank.
    //
    //  THIS IS THE DIAGNOSTIC THAT EXPOSED WHY §21–§29 READ AT CHANCE: the def
    //  candidate list (`def_mw` / `def_sign`) was contaminated with the system-prompt
    //  sections that the projection injects alongside the tool def (frame,
    //  reasoning_stance, grounding, …). `frame` is the attention SINK (positions 0–3,
    //  the largest-magnitude block in the whole context) and outscored every real tool
    //  ~8700 vs ~1600 — so the "winner" was the system frame on essentially every
    //  probe. We were dot-producting the call against the system scaffold, not the
    //  definitions. Fixed at the def-enumeration filter (~L688): exclude the named
    //  system sections so only real tool defs are candidates. `S30=1` (`S30_CASE`
    //  picks the case index, default 0). See docs §21.2.
    if std::env::var("S30").is_ok() {
        fn dot(a: &[f32], b: &[f32]) -> f32 {
            a.iter().zip(b).map(|(x, y)| x * y).sum()
        }
        let i: usize = std::env::var("S30_CASE")
            .ok()
            .and_then(|s| s.parse().ok())
            .unwrap_or(0);
        let i = i.min(tool_q_float.len().saturating_sub(1));
        let tool = tool_phase_tool[i].clone();
        let resp = &tool_ranges[i][3];
        println!(
            "\n══ §30 — case {i} · tool={tool} · {} tool-use tokens · {} defs ══",
            resp.len(),
            def_mw.len()
        );
        println!("  for each tool-use token: where the CORRECT def's Q·K lands vs the other defs");
        println!(
            "  {:>5}  {:>7} {:>7}   {:>7} {:>7}",
            "tok", "mean-z", "mean-rk", "peak-z", "peak-rk"
        );
        for &tk in resp.iter() {
            let q = &tool_q_float[i][tk];
            let mvals: Vec<f32> = def_mw.iter().map(|(_, db)| dot(q, db)).collect();
            let pvals: Vec<f32> = def_tok
                .iter()
                .map(|(_, dt)| dt.iter().map(|dk| dot(q, dk)).fold(f32::MIN, f32::max))
                .collect();
            let cm = def_mw
                .iter()
                .zip(&mvals)
                .filter(|((t, _), _)| *t == tool)
                .map(|(_, &v)| v)
                .fold(f32::MIN, f32::max);
            let cp = def_tok
                .iter()
                .zip(&pvals)
                .filter(|((t, _), _)| *t == tool)
                .map(|(_, &v)| v)
                .fold(f32::MIN, f32::max);
            let (mm, ms) = mean_std(&mvals);
            let (pm, ps) = mean_std(&pvals);
            let mz = (cm - mm) / ms.max(1e-6);
            let pz = (cp - pm) / ps.max(1e-6);
            let mr = 1 + mvals.iter().filter(|&&v| v > cm).count();
            let pr = 1 + pvals.iter().filter(|&&v| v > cp).count();
            println!("  {tk:>5}  {mz:>7.2} {mr:>7}   {pz:>7.2} {pr:>7}");
        }
        // Full picture for the middle tool-use token: top-10 defs by peak dot.
        if !resp.is_empty() {
            let tk = resp[resp.len() / 2];
            let q = &tool_q_float[i][tk];
            let mut rows: Vec<(&str, f32)> = def_tok
                .iter()
                .map(|(t, dt)| {
                    (
                        t.as_str(),
                        dt.iter().map(|dk| dot(q, dk)).fold(f32::MIN, f32::max),
                    )
                })
                .collect();
            rows.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());
            println!("  ── middle token {tk}: top-10 defs by peak Q·K ──");
            for (t, v) in rows.iter().take(10) {
                println!(
                    "    {v:>8.2}  {t}{}",
                    if *t == tool { "   ← CORRECT" } else { "" }
                );
            }
        }
    }
    Ok(())
}
