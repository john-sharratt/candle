//! §21–§23, the positive set and four-phase raw-sign routing.
//!
//! §21.1 matches every reconstructed tool case to its definition section (the
//! positive set); §21.2 and §22 route each case's four query phases by raw
//! sign agreement, per-token MAX and SUM readouts with Q·K + K·K fusion; §23
//! breaks the K·K match down per head, correct against incorrect definitions.

use super::*;

pub(super) fn s21_1(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_streams,
        tool_phase_tool,
        ..
    } = d;
    //  §21 — RESTORED HOLDOUT TEST (three-phase) over the tool cases.
    //
    //  This block is corpus-independent — it trains and tests purely on the tool
    //  conversations already in the substrate. Set `S21_ONLY=1` to stop here and
    //  skip the corpus load + §16–§20 transfer experiments.
    //
    //  Step 1 — the POSITIVE SET. Match every reconstructed test case to its tool
    //  definition section in the substrate. Each case's in-flight `tool_call` names
    //  a tool; that tool's definition is a pinned `def_streams` section — the
    //  routing target. A case is a routable POSITIVE iff its tool's definition is
    //  present. This is the ground truth the three-phase routing scores against.
    println!("\n══ §21.1 — holdout test-case → tool-definition matching (the positive set) ══");
    {
        // tool name → its definition-section stream id(s) in the substrate.
        let mut def_ids: HashMap<&str, Vec<StreamId>> = HashMap::new();
        for (sid, name) in def_streams.iter() {
            def_ids.entry(name.as_str()).or_default().push(*sid);
        }
        // tool name → number of reconstructed test cases that call it.
        let mut cases_per_tool: HashMap<&str, usize> = HashMap::new();
        for t in tool_phase_tool.iter() {
            *cases_per_tool.entry(t.as_str()).or_default() += 1;
        }
        let mut rows: Vec<(&str, usize, Vec<StreamId>)> = cases_per_tool
            .iter()
            .map(|(&t, &n)| (t, n, def_ids.get(t).cloned().unwrap_or_default()))
            .collect();
        // most-exercised tools first, then alphabetical for a stable read.
        rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(b.0)));

        println!(
            "  {} reconstructed cases · {} distinct tools called · matched against {} def sections",
            tool_phase_tool.len(),
            rows.len(),
            def_streams.len(),
        );
        println!(
            "  {:<30} {:>5} {:>4}  {:<8}  {}",
            "tool", "cases", "defs", "status", "def section stream id(s)"
        );
        let (mut pos_cases, mut neg_cases, mut pos_tools) = (0usize, 0usize, 0usize);
        for (t, n, ids) in &rows {
            let ok = !ids.is_empty();
            if ok {
                pos_cases += n;
                pos_tools += 1;
            } else {
                neg_cases += n;
            }
            let idstr = if ids.is_empty() {
                "— (NO DEFINITION IN SUBSTRATE)".to_string()
            } else {
                let head = ids
                    .iter()
                    .take(3)
                    .map(|s| format!("0x{:016x}", s.0))
                    .collect::<Vec<_>>()
                    .join(" ");
                if ids.len() > 3 {
                    format!("{head} (+{})", ids.len() - 3)
                } else {
                    head
                }
            };
            println!(
                "  {:<30} {:>5} {:>4}  {:<8}  {}",
                t,
                n,
                ids.len(),
                if ok { "POSITIVE" } else { "MISSING!" },
                idstr
            );
        }
        println!("  ───────────────────────────────────────────────────────────────");
        println!(
            "  POSITIVE SET: {}/{} cases routable · {} tools with a def · {} cases with NO def",
            pos_cases,
            tool_phase_tool.len(),
            pos_tools,
            neg_cases
        );
    }
    Ok(())
}

pub(super) fn s21_2(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_set,
        tool_phase_tool,
        tool_k_sigs,
        tool_q_sigs,
        tool_ranges,
        ..
    } = d;
    //  §21.2 — four-phase raw-sign routing, with (A) per-token MAX readout and
    //  (C) Q·K + K·K fusion.  [STABLE baseline — §22 iterates the SUM variant; if that
    //  doesn't beat this, we stay here.]
    //
    //  For each case × 4 query phases, every probe token contributes sign(K_t) and
    //  sign(Q_t) (raw — no rotation). Each token is XOR-popcount scored vs every tool
    //  definition's sign(K), and a def's score is the **MAX of those per-token pop
    //  values over the phase's tokens** (soft-attention readout). The K·K and Q·K
    //  channels are each z-normalised across defs, blended **0.4·Q·K + 0.6·K·K**
    //  (§7's fusion recipe), folded by tool (max over copies), ranked. A probe is
    //  POSITIVE if its correct def lands Top-1 (and Top-5), reported per phase.
    //  Layers are fixed per phase (full routing band).
    //
    //  RESULT: ~chance (best Top-5 7.5%, chance 5.2%). This is the start of the
    //  raw-sign "back to basics" arc — without the §16–§20 CCA rotation, call→def is
    //  the §4 domain gap. §22/§25/§26/§27–§29 confirm chance under every readout; §30
    //  finds the real culprit (system sections in the def list); §31 rebuilds it on
    //  clean defs with a weighted atom. See docs §21.1.
    println!("\n══ §21.2 — four-phase raw-sign routing: per-token MAX readout + (0.4·Q·K + 0.6·K·K) fusion ══");
    {
        let phase_sel: [Option<Sel>; 4] = [None, None, None, None];
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        let layer_list = |sel: Option<Sel>| -> String {
            let layers: Vec<usize> = match sel {
                None | Some(Sel::Head(_)) => (BAND_LO..BAND_HI).collect(),
                Some(Sel::Layer(l)) => vec![BAND_LO + l],
            };
            layers
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        // Sign-pack each def's mean K once (the routing targets); fold by tool below.
        let def_packs: Vec<(&str, Vec<u64>)> = def_mw
            .iter()
            .map(|(t, b)| (t.as_str(), sign_pack(b)))
            .collect();
        let dims = def_mw.first().map(|(_, b)| b.len()).unwrap_or(0);
        let n_probes = tool_k_sigs.len();
        println!(
            "  {} cases × 4 phases = {} probes · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5)",
            n_probes,
            n_probes * 4,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );
        println!(
            "  {:<14} {:>8} {:>8}   {}",
            "phase", "Top-1%", "Top-5%", "layers"
        );
        for p in 0..4 {
            let mut acc = Acc::default();
            for i in 0..n_probes {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    acc.add(None);
                    continue;
                }
                // Score each def = MAX over the phase's tokens of the per-token
                // XOR-popcount match (each token's whole-band sign(K) vs the def's
                // sign(K)) — the soft-attention readout.
                let mut kk = vec![f32::MIN; def_packs.len()];
                let mut qk = vec![f32::MIN; def_packs.len()];
                for (d, (_t, dp)) in def_packs.iter().enumerate() {
                    for &tk in range {
                        kk[d] = kk[d].max(sign_match(&tool_k_sigs[i][tk], dp, dims));
                        qk[d] = qk[d].max(sign_match(&tool_q_sigs[i][tk], dp, dims));
                    }
                }
                // z-normalise each channel across defs, blend, fold copies by tool.
                let zkk = znorm(&kk);
                let zqk = znorm(&qk);
                let mut per: HashMap<&str, f32> = HashMap::new();
                for (d, (t, _)) in def_packs.iter().enumerate() {
                    let s = 0.4 * zqk[d] + 0.6 * zkk[d];
                    let e = per.entry(*t).or_insert(f32::MIN);
                    *e = e.max(s);
                }
                acc.add(rank_tool(&per, tool_phase_tool[i].as_str()));
            }
            println!(
                "  {:<14} {:>7.1}% {:>7.1}%   {}",
                phase_names[p],
                100.0 * acc.t1 as f64 / acc.n.max(1) as f64,
                100.0 * acc.t5 as f64 / acc.n.max(1) as f64,
                layer_list(phase_sel[p]),
            );
        }
    }
    Ok(())
}

pub(super) fn s22(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_set,
        tool_phase_tool,
        tool_k_sigs,
        tool_q_sigs,
        tool_ranges,
        ..
    } = d;
    //  §22 — ITERATION on §21.2: per-token SUM readout (instead of MAX).
    //
    //  Identical to §21.2 except a def's score SUMS the per-token XOR-popcount
    //  matches over the phase's tokens rather than taking their max — the "sum of the
    //  pop values" combine. Kept as its own section to iterate on (next: rotation on
    //  top); if it does not beat §21.2's MAX, we drop back to §21.
    println!("\n══ §22 — four-phase raw-sign routing: per-token SUM readout + (0.4·Q·K + 0.6·K·K) fusion ══");
    {
        let phase_sel: [Option<Sel>; 4] = [None, None, None, None];
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        let layer_list = |sel: Option<Sel>| -> String {
            let layers: Vec<usize> = match sel {
                None | Some(Sel::Head(_)) => (BAND_LO..BAND_HI).collect(),
                Some(Sel::Layer(l)) => vec![BAND_LO + l],
            };
            layers
                .iter()
                .map(|l| l.to_string())
                .collect::<Vec<_>>()
                .join(",")
        };
        let def_packs: Vec<(&str, Vec<u64>)> = def_mw
            .iter()
            .map(|(t, b)| (t.as_str(), sign_pack(b)))
            .collect();
        let dims = def_mw.first().map(|(_, b)| b.len()).unwrap_or(0);
        let n_probes = tool_k_sigs.len();
        println!(
            "  {} cases × 4 phases = {} probes · rank vs {} tool defs · chance {:.1}% / {:.1}% (Top-1/Top-5)",
            n_probes,
            n_probes * 4,
            tool_set.len(),
            100.0 / tool_set.len() as f64,
            500.0 / tool_set.len() as f64,
        );
        println!(
            "  {:<14} {:>8} {:>8}   {}",
            "phase", "Top-1%", "Top-5%", "layers"
        );
        for p in 0..4 {
            let mut acc = Acc::default();
            for i in 0..n_probes {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    acc.add(None);
                    continue;
                }
                // SUM over the phase's tokens of the per-token XOR-popcount match.
                let mut kk = vec![0.0f32; def_packs.len()];
                let mut qk = vec![0.0f32; def_packs.len()];
                for (d, (_t, dp)) in def_packs.iter().enumerate() {
                    for &tk in range {
                        kk[d] += sign_match(&tool_k_sigs[i][tk], dp, dims);
                        qk[d] += sign_match(&tool_q_sigs[i][tk], dp, dims);
                    }
                }
                let zkk = znorm(&kk);
                let zqk = znorm(&qk);
                let mut per: HashMap<&str, f32> = HashMap::new();
                for (d, (t, _)) in def_packs.iter().enumerate() {
                    let s = 0.4 * zqk[d] + 0.6 * zkk[d];
                    let e = per.entry(*t).or_insert(f32::MIN);
                    *e = e.max(s);
                }
                acc.add(rank_tool(&per, tool_phase_tool[i].as_str()));
            }
            println!(
                "  {:<14} {:>7.1}% {:>7.1}%   {}",
                phase_names[p],
                100.0 * acc.t1 as f64 / acc.n.max(1) as f64,
                100.0 * acc.t5 as f64 / acc.n.max(1) as f64,
                layer_list(phase_sel[p]),
            );
        }
    }
    Ok(())
}

pub(super) fn s23(d: &mut Data) -> anyhow::Result<()> {
    let Data {
        def_mw,
        tool_phase_tool,
        tool_k_sigs,
        tool_ranges,
        ..
    } = d;
    //  §23 — DISTRIBUTION of per-head match (SUM approach): correct vs incorrect.
    //
    //  Break the §22 K·K SUM score down PER HEAD. For each (probe-phase, def, head)
    //  the per-head match fraction = mean over the phase's tokens of
    //  (head_dims − XOR-popcount)/head_dims ∈ [0,1] (0.5 = chance, higher ⇒ closer).
    //  Split by whether the def's tool matches the probe's tool, and compare the
    //  correct vs incorrect distributions per head — does a correct def's head value
    //  sit apart from an incorrect one? Cohen's d quantifies the separation per
    //  (phase, head). (K·K channel; Q·K is symmetric and available the same way.)
    println!(
        "\n══ §23 — per-head K·K match distribution: correct vs incorrect defs (SUM approach) ══"
    );
    {
        let def_packs: Vec<(&str, Vec<u64>)> = def_mw
            .iter()
            .map(|(t, b)| (t.as_str(), sign_pack(b)))
            .collect();
        let head_dims = (BAND_HI - BAND_LO) * HEAD_DIM; // 2048
        let phase_names = ["user", "user+think", "think+asst", "assistant"];
        let mut correct: [Vec<f32>; N_KV_HEAD] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut incorrect: [Vec<f32>; N_KV_HEAD] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
        let mut d_table = [[0f32; N_KV_HEAD]; 4];
        for p in 0..4 {
            let mut pc: [Vec<f32>; N_KV_HEAD] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            let mut pi: [Vec<f32>; N_KV_HEAD] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
            for i in 0..tool_k_sigs.len() {
                let range = &tool_ranges[i][p];
                if range.is_empty() {
                    continue;
                }
                let t = range.len() as f32;
                let truth = tool_phase_tool[i].as_str();
                for (dt, dp) in &def_packs {
                    for h in 0..N_KV_HEAD {
                        let mut s = 0f32;
                        for &tk in range {
                            s += (head_dims as u32 - xor_pop_head(&tool_k_sigs[i][tk], dp, h))
                                as f32;
                        }
                        let frac = s / (t * head_dims as f32);
                        if *dt == truth {
                            pc[h].push(frac);
                            correct[h].push(frac);
                        } else {
                            pi[h].push(frac);
                            incorrect[h].push(frac);
                        }
                    }
                }
            }
            for h in 0..N_KV_HEAD {
                d_table[p][h] = cohens_d(&pc[h], &pi[h]);
            }
        }
        println!(
            "  metric: per-head match fraction = mean_token (matching bits / {head_dims}); 0.5 = chance, higher ⇒ closer"
        );
        println!("\n  cohen's d (correct − incorrect, in pooled std) by phase × head:");
        println!(
            "  {:<14} {:>8} {:>8} {:>8} {:>8}",
            "phase", "head0", "head1", "head2", "head3"
        );
        for p in 0..4 {
            println!(
                "  {:<14} {:>+8.3} {:>+8.3} {:>+8.3} {:>+8.3}",
                phase_names[p], d_table[p][0], d_table[p][1], d_table[p][2], d_table[p][3]
            );
        }
        println!("\n  pooled over all phases — per-head distribution (percentiles of the match fraction):");
        for h in 0..N_KV_HEAD {
            let mut c = correct[h].clone();
            let mut inc = incorrect[h].clone();
            c.sort_by(|a, b| a.partial_cmp(b).unwrap());
            inc.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let (cm, cs) = mean_std(&c);
            let (im, is) = mean_std(&inc);
            println!("  head {h}   d={:+.3}", cohens_d(&c, &inc));
            println!(
                "    correct   n={:<6} mean={:.4}±{:.4}  p10={:.4} p50={:.4} p90={:.4}",
                c.len(),
                cm,
                cs,
                pct_of(&c, 0.10),
                pct_of(&c, 0.50),
                pct_of(&c, 0.90)
            );
            println!(
                "    incorrect n={:<6} mean={:.4}±{:.4}  p10={:.4} p50={:.4} p90={:.4}",
                inc.len(),
                im,
                is,
                pct_of(&inc, 0.10),
                pct_of(&inc, 0.50),
                pct_of(&inc, 0.90)
            );
        }
    }
    Ok(())
}
