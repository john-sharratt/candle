//! the adaptive probe window, the threshold sweep and per-fold dissection.
//!
//! `belief_decay` walks the probe window backward with conditional decay;
//! `belief_sweep` caches the leave-one-out score matrix and sweeps the
//! selection thresholds over it; `belief_dissect` breaks one probe's scoring
//! down per fold.

use super::*;

/// §82 — conditional-decay adaptive probe window. Walk `window` backward in
/// `chunk`-token steps (most recent first); accumulate a weighted belief; after
/// each chunk decay the next chunk's weight by the accumulated confidence
/// `(top1−top2)/top1`; abort when the weight falls below the threshold. Sweeps
/// α × abort and reports retained hit rate vs mean tokens actually consumed.
pub(super) fn belief_decay(
    substrate: &Substrate,
    tag: &str,
    window: usize,
    chunk: usize,
) -> Result<()> {
    use candle_conversation::provenance::wide_sig::PROV_HEADS_PER_LAYER;
    use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
    use rayon::prelude::*;

    let mut slot_names: Vec<String> = Vec::new();
    let mut corpus: Vec<(usize, Vec<WideQSig>)> = Vec::new();
    for (_sid, e) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &e.decl else {
            continue;
        };
        if !t.tags.iter().any(|x| x == tag) {
            continue;
        }
        let Some(name) = t.tags.iter().find(|x| x.as_str() != tag) else {
            continue;
        };
        let Some(win) = sig_bytes(substrate, e).and_then(|b| decode_wide_sigs(&b)) else {
            continue;
        };
        if win.is_empty() {
            continue;
        }
        let slot = slot_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| {
                slot_names.push(name.clone());
                slot_names.len() - 1
            });
        corpus.push((slot, win));
    }
    let n_slots = slot_names.len();
    if corpus.len() < 2 {
        println!("corpus too small");
        return Ok(());
    }
    let shape = &corpus[0].1[0];
    let gw = PROV_HEADS_PER_LAYER * shape.words_per_head();
    let n_groups = shape.n_heads as usize / PROV_HEADS_PER_LAYER;
    let groups: Vec<usize> = (0..n_groups).collect();

    // Phase 1 (expensive, once): per probe, the per-token votes over the last
    // `window` tokens, leave-one-out.
    let cached: Vec<(usize, Vec<Vec<(usize, f32)>>)> = (0..corpus.len())
        .into_par_iter()
        .map(|pi| {
            let (gt, full) = &corpus[pi];
            let probe: &[WideQSig] = if full.len() > window {
                &full[full.len() - window..]
            } else {
                full.as_slice()
            };
            let mut gwin: Vec<&[WideQSig]> = Vec::new();
            let mut gslot: Vec<usize> = Vec::new();
            for (j, (s, w)) in corpus.iter().enumerate() {
                if j != pi {
                    gwin.push(w.as_slice());
                    gslot.push(*s);
                }
            }
            (
                *gt,
                per_token_hybrid_votes(probe, &gwin, &gslot, n_slots, gw, &groups),
            )
        })
        .collect();

    let n = cached.len();
    let pct = |k: usize| 100.0 * k as f64 / n as f64;

    // Phase 2 (cheap): apply the adaptive window for a given (α, abort).
    let run = |alpha: f32, abort: f32| -> (usize, usize, usize, f64, f64) {
        // returns (tool1, tool3, tool5, mean_tokens, mean_chunks)
        let (mut t1, mut t3, mut t5, mut tok_sum, mut chunk_sum) =
            (0usize, 0usize, 0usize, 0usize, 0usize);
        for (gt, toks) in &cached {
            let tlen = toks.len();
            let mut acc = vec![0f32; n_slots];
            let mut w = 1.0f32;
            let n_chunks = tlen.div_ceil(chunk);
            let mut used_tokens = 0usize;
            let mut used_chunks = 0usize;
            for k in 0..n_chunks {
                if w < abort {
                    break;
                }
                let hi = tlen.saturating_sub(k * chunk);
                let lo = tlen.saturating_sub((k + 1) * chunk);
                for t in lo..hi {
                    for &(slot, v) in &toks[t] {
                        acc[slot] += w * v;
                    }
                }
                used_tokens += hi - lo;
                used_chunks += 1;
                // Accumulated confidence → decay the next chunk's weight.
                let (mut top1, mut top2) = (0f32, 0f32);
                for &s in &acc {
                    if s > top1 {
                        top2 = top1;
                        top1 = s;
                    } else if s > top2 {
                        top2 = s;
                    }
                }
                let conf = if top1 > 0.0 {
                    (top1 - top2) / top1
                } else {
                    0.0
                };
                w *= 1.0 - alpha * conf;
            }
            let rank = 1 + acc.iter().filter(|&&s| s > acc[*gt]).count();
            let hit = acc[*gt] > 0.0;
            if hit && rank == 1 {
                t1 += 1;
            }
            if hit && rank <= 3 {
                t3 += 1;
            }
            if hit && rank <= 5 {
                t5 += 1;
            }
            tok_sum += used_tokens;
            chunk_sum += used_chunks;
        }
        (
            t1,
            t3,
            t5,
            tok_sum as f64 / n as f64,
            chunk_sum as f64 / n as f64,
        )
    };

    println!("\n══ §82 conditional-decay probe window  (window {window}, chunk {chunk}) ══\n");
    println!("corpus: {n} tagged turns over {n_slots} tools\n");
    println!(
        "  {:>6} {:>6}  {:>7} {:>7} {:>7}  {:>9} {:>8}",
        "alpha", "abort", "Tool-1", "Tool-3", "Tool-5", "mean_tok", "chunks"
    );
    // Baseline: no decay (full window).
    let (b1, b3, b5, bt, bc) = run(0.0, 0.0);
    println!(
        "  {:>6} {:>6}  {:>6.1}% {:>6.1}% {:>6.1}%  {:>9.1} {:>8.2}   ← baseline (full window)",
        "0.00",
        "—",
        pct(b1),
        pct(b3),
        pct(b5),
        bt,
        bc
    );
    for &alpha in &[0.5f32, 0.7, 0.9, 1.0] {
        for &abort in &[0.10f32, 0.25, 0.40] {
            let (a1, a3, a5, at, ac) = run(alpha, abort);
            let flag = if a3 == b3 { "" } else { "  ← Tool-3 dropped" };
            println!(
                "  {alpha:>6.2} {abort:>6.2}  {:>6.1}% {:>6.1}% {:>6.1}%  {:>9.1} {:>8.2}{flag}",
                pct(a1),
                pct(a3),
                pct(a5),
                at,
                ac
            );
        }
    }
    println!("\n(Tool-3 = recall at budget 3; mean_tok = tokens actually consumed before abort.)");

    // Position-independent alternative: weight each chunk by its OWN confidence
    // `(top1−top2)/top1` raised to γ, then sum. A sharp chunk (a needle, near or
    // far) keeps full weight; a diffuse chunk (generic/stale, near or far) is
    // muted. γ=0 ⇒ uniform (baseline); higher γ ⇒ sharper focus.
    let run_quality = |gamma: f32| -> (usize, usize, usize) {
        let (mut t1, mut t3, mut t5) = (0usize, 0usize, 0usize);
        for (gt, toks) in &cached {
            let tlen = toks.len();
            let n_chunks = tlen.div_ceil(chunk);
            let mut belief = vec![0f32; n_slots];
            for k in 0..n_chunks {
                let hi = tlen.saturating_sub(k * chunk);
                let lo = tlen.saturating_sub((k + 1) * chunk);
                let mut cs = vec![0f32; n_slots];
                for t in lo..hi {
                    for &(slot, v) in &toks[t] {
                        cs[slot] += v;
                    }
                }
                let (mut top1, mut top2) = (0f32, 0f32);
                for &s in &cs {
                    if s > top1 {
                        top2 = top1;
                        top1 = s;
                    } else if s > top2 {
                        top2 = s;
                    }
                }
                let conf = if top1 > 0.0 {
                    (top1 - top2) / top1
                } else {
                    0.0
                };
                let wt = conf.powf(gamma);
                for (b, c) in belief.iter_mut().zip(&cs) {
                    *b += wt * c;
                }
            }
            let rank = 1 + belief.iter().filter(|&&s| s > belief[*gt]).count();
            let hit = belief[*gt] > 0.0;
            if hit && rank == 1 {
                t1 += 1;
            }
            if hit && rank <= 3 {
                t3 += 1;
            }
            if hit && rank <= 5 {
                t5 += 1;
            }
        }
        (t1, t3, t5)
    };

    println!("\n── per-chunk quality weighting (position-independent, no abort) ──");
    println!(
        "  {:>6}  {:>7} {:>7} {:>7}",
        "gamma", "Tool-1", "Tool-3", "Tool-5"
    );
    for &g in &[0.0f32, 0.5, 1.0, 2.0, 3.0] {
        let (q1, q3, q5) = run_quality(g);
        let tag = if (g - 0.0).abs() < 1e-9 {
            "  ← uniform baseline"
        } else {
            ""
        };
        println!(
            "  {g:>6.2}  {:>6.1}% {:>6.1}% {:>6.1}%{tag}",
            pct(q1),
            pct(q3),
            pct(q5)
        );
    }

    // Per-token needle gate: keep only the top fraction of tokens by vote
    // magnitude (the needles), drop the rest (the haystack), position-independent.
    // If recall holds while keeping few tokens, the signal is sparse and the bulk
    // of the window is droppable — the true defensive lever.
    let run_gate = |frac: f32| -> (usize, usize, usize, f64) {
        let (mut t1, mut t3, mut t5, mut kept_sum) = (0usize, 0usize, 0usize, 0usize);
        for (gt, toks) in &cached {
            let tlen = toks.len();
            let mag: Vec<f32> = toks
                .iter()
                .map(|vs| vs.iter().map(|(_, v)| *v).sum())
                .collect();
            let mut sorted = mag.clone();
            sorted.sort_by(|a, b| b.total_cmp(a));
            let keep_n = ((frac * tlen as f32).ceil() as usize).clamp(1, tlen);
            let thresh = sorted[keep_n - 1];
            let mut belief = vec![0f32; n_slots];
            let mut kept = 0usize;
            for (t, vs) in toks.iter().enumerate() {
                if mag[t] >= thresh {
                    for &(slot, v) in vs {
                        belief[slot] += v;
                    }
                    kept += 1;
                }
            }
            let rank = 1 + belief.iter().filter(|&&s| s > belief[*gt]).count();
            let hit = belief[*gt] > 0.0;
            if hit && rank == 1 {
                t1 += 1;
            }
            if hit && rank <= 3 {
                t3 += 1;
            }
            if hit && rank <= 5 {
                t5 += 1;
            }
            kept_sum += kept;
        }
        (t1, t3, t5, kept_sum as f64 / n as f64)
    };

    println!(
        "\n── per-token needle gate (keep top-frac by vote magnitude, position-independent) ──"
    );
    println!(
        "  {:>6}  {:>7} {:>7} {:>7}  {:>9}",
        "frac", "Tool-1", "Tool-3", "Tool-5", "mean_kept"
    );
    for &f in &[1.0f32, 0.5, 0.25, 0.1, 0.05, 0.02] {
        let (g1, g3, g5, mk) = run_gate(f);
        let tag = if (f - 1.0).abs() < 1e-9 {
            "  ← keep all (baseline)"
        } else {
            ""
        };
        println!(
            "  {f:>6.2}  {:>6.1}% {:>6.1}% {:>6.1}%  {:>9.1}{tag}",
            pct(g1),
            pct(g3),
            pct(g5),
            mk
        );
    }
    Ok(())
}

/// §80.2 threshold sweep: cache the leave-one-out score matrix, then sweep
/// `min_score` × `budget.max` to chart the recall / false-positive frontier and
/// pick the tightest gate that still holds 100% recall.
pub(super) fn belief_sweep(
    substrate: &Substrate,
    tag: &str,
    scorer: &str,
    probe_tokens: usize,
    normalize: bool,
) -> Result<()> {
    use candle_conversation::normalization::{ChildKey, NormConfig, NormalizationCache, ScopeKey};
    use candle_conversation::provenance::wide_sig::PROV_HEADS_PER_LAYER;
    use candle_conversation::provenance::{decode_wide_sigs, score_slots, WideQSig};
    use rayon::prelude::*;

    let mut slot_names: Vec<String> = Vec::new();
    let mut corpus: Vec<(usize, Vec<WideQSig>)> = Vec::new();
    for (_sid, e) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &e.decl else {
            continue;
        };
        if !t.tags.iter().any(|x| x == tag) {
            continue;
        }
        let Some(name) = t.tags.iter().find(|x| x.as_str() != tag) else {
            continue;
        };
        let Some(window) = sig_bytes(substrate, e).and_then(|b| decode_wide_sigs(&b)) else {
            continue;
        };
        if window.is_empty() {
            continue;
        }
        let slot = slot_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| {
                slot_names.push(name.clone());
                slot_names.len() - 1
            });
        corpus.push((slot, window));
    }
    let n_slots = slot_names.len();
    if corpus.len() < 2 {
        println!("corpus too small");
        return Ok(());
    }

    let shape = &corpus[0].1[0];
    let gw = PROV_HEADS_PER_LAYER * shape.words_per_head();
    let n_groups = shape.n_heads as usize / PROV_HEADS_PER_LAYER;
    let groups: Vec<usize> = match scorer {
        "margin" | "hybrid" => (0..n_groups).collect(),
        "margin-id" => (1..n_groups).collect(),
        _ => Vec::new(),
    };

    // Leave-one-out score matrix (probes × tools) + each probe's true slot and
    // the LENGTH of the probe that produced the row. The length has to travel
    // with the scores: a raw score is a sum over probe tokens, so the normalizer
    // below needs it to put the row on the band (see `NormConfig::probe_t_ref`),
    // and rows differ in length whenever a window is shorter than the cap.
    let matrix: Vec<(usize, Vec<f32>, usize)> = (0..corpus.len())
        .into_par_iter()
        .map(|pi| {
            let (gt_slot, full) = &corpus[pi];
            // Match the live reproject window: the last `probe_tokens` tokens.
            let probe: &[WideQSig] = if probe_tokens > 0 && full.len() > probe_tokens {
                &full[full.len() - probe_tokens..]
            } else {
                full.as_slice()
            };
            let mut gwin: Vec<&[WideQSig]> = Vec::with_capacity(corpus.len() - 1);
            let mut gslot: Vec<usize> = Vec::with_capacity(corpus.len() - 1);
            for (j, (s, w)) in corpus.iter().enumerate() {
                if j != pi {
                    gwin.push(w.as_slice());
                    gslot.push(*s);
                }
            }
            let fresh = match scorer {
                "margin" | "margin-id" => {
                    score_slots_margin(probe, &gwin, &gslot, n_slots, gw, &groups)
                }
                "hybrid" => score_slots_hybrid(probe, &gwin, &gslot, n_slots, gw, &groups),
                _ => score_slots(probe, &gwin, &gslot, n_slots),
            };
            (*gt_slot, fresh, probe.len())
        })
        .collect();

    // Under --normalize the sweep runs on the production background band: the
    // same causal corpus-order pass as `belief-eval` — each row normalized
    // against backgrounds earlier rows taught, then observed with its own tool
    // as the answer.
    let matrix: Vec<(usize, Vec<f32>, usize)> = if normalize {
        let scope = ScopeKey::collection(0, tag);
        let cache = NormalizationCache::new(NormConfig::default());
        let mut out = Vec::with_capacity(matrix.len());
        for (row, (gt, fresh, t_probe)) in matrix.iter().enumerate() {
            let raw: Vec<(ChildKey, f32)> = (0..n_slots)
                .map(|s| (ChildKey::named(slot_names[s].clone()), fresh[s]))
                .collect();
            let normed: Vec<f32> = cache
                .normalize(&scope, &raw, *t_probe)
                .into_iter()
                .map(|(_, v)| v)
                .collect();
            let own = ChildKey::named(slot_names[*gt].clone());
            cache.observe(&scope, row as u64, &raw, Some(&own), *t_probe);
            out.push((*gt, normed, *t_probe));
        }
        out
    } else {
        matrix
    };

    let n = matrix.len();
    let pct = |k: usize| 100.0 * k as f64 / n as f64;

    // Ranking: how deep the budget must reach (Tool-k).
    let ranks: Vec<usize> = matrix
        .iter()
        .map(|(gt, s, _)| 1 + s.iter().filter(|&&x| x > s[*gt]).count())
        .collect();
    let tool_k = |k: usize| ranks.iter().filter(|&&r| r <= k).count();

    // Ground-truth score distribution — the 100%-recall floor.
    let mut gt_scores: Vec<f32> = matrix.iter().map(|(gt, s, _)| s[*gt]).collect();
    gt_scores.sort_by(f32::total_cmp);
    let q = |frac: f64| gt_scores[((frac * (n - 1) as f64).round() as usize).min(n - 1)];

    let probe_desc = if probe_tokens == 0 {
        "full turn".to_string()
    } else {
        format!("last {probe_tokens} tokens (live reproject window)")
    };
    println!("\n══ §80.2 threshold sweep  (scorer {scorer}, leave-one-out) ══\n");
    println!("matrix: {n} probes × {n_slots} tools   probe: {probe_desc}\n");
    println!("Recall ceiling by budget (min_score 0 ⇒ recall = Tool-k):");
    for k in 1..=8 {
        println!("  budget {k}: {:.1}%", pct(tool_k(k)));
    }
    println!("\nTrue-tool score distribution (min = 100%-recall ceiling):");
    println!(
        "  min {:.0}   p1 {:.0}   p5 {:.0}   p10 {:.0}   p25 {:.0}   p50 {:.0}   max {:.0}",
        gt_scores[0],
        q(0.01),
        q(0.05),
        q(0.10),
        q(0.25),
        q(0.50),
        gt_scores[n - 1],
    );

    // Threshold grid: 0, then the sorted true-tool scores at a spread of ranks
    // (each is where one more probe's true tool drops below the gate), plus p50.
    let idxs = [0usize, 1, 2, 3, 4, 6, 9, 14, 24, 49, (n / 4).max(1), n / 2];
    let mut grid: Vec<f32> = vec![0.0];
    for &k in &idxs {
        if k < n {
            grid.push(gt_scores[k]);
        }
    }
    grid.dedup();

    for budget in [3usize, 4, 5, 6] {
        println!("\n── budget max = {budget} ──");
        println!(
            "  {:>10}  {:>7}  {:>9}  {:>8}  {:>7}  {:>8}",
            "min_score", "recall", "mean_sz", "mean_fp", "max_fp", "exact-1"
        );
        for &ms in &grid {
            let mut hits = 0usize;
            let (mut sz_sum, mut fp_sum, mut max_fp, mut exact1) = (0usize, 0usize, 0usize, 0usize);
            for (gt, s, _) in &matrix {
                let (hit, size, fp) = evaluate_selection(s, *gt, ms, budget);
                if hit {
                    hits += 1;
                    if size == 1 {
                        exact1 += 1;
                    }
                }
                sz_sum += size;
                fp_sum += fp;
                max_fp = max_fp.max(fp);
            }
            let recall = pct(hits);
            let flag = if (recall - 100.0).abs() < 1e-9 {
                ""
            } else {
                "  ← <100%"
            };
            println!(
                "  {ms:>10.0}  {recall:>6.1}%  {:>9.2}  {:>8.2}  {max_fp:>7}  {:>7.1}%{flag}",
                sz_sum as f64 / n as f64,
                fp_sum as f64 / n as f64,
                pct(exact1),
            );
        }
    }

    // Recommendation: smallest budget whose Tool-k = 100% (min-fill can't rescue
    // a rank-3 truth), then fine-scan for the highest min_score still at 100%
    // recall — min-fill rescues rank-1 probes, so this ceiling sits above the raw
    // true-tool floor.
    let budget_floor = (1..=5).find(|&k| tool_k(k) == n).unwrap_or(5);
    let recall_at = |ms: f32, b: usize| -> bool {
        matrix
            .iter()
            .all(|(gt, s, _)| evaluate_selection(s, *gt, ms, b).0)
    };
    let hi = q(0.15);
    let steps = 300usize;
    let mut ceiling = 0.0f32;
    for i in 0..=steps {
        let ms = hi * i as f32 / steps as f32;
        if recall_at(ms, budget_floor) {
            ceiling = ms;
        }
    }
    let stats_at = |ms: f32, b: usize| -> (f64, f64, f64) {
        let (mut sz, mut fp, mut ex) = (0usize, 0usize, 0usize);
        for (gt, s, _) in &matrix {
            let (hit, size, f) = evaluate_selection(s, *gt, ms, b);
            sz += size;
            fp += f;
            if hit && size == 1 {
                ex += 1;
            }
        }
        (
            sz as f64 / n as f64,
            fp as f64 / n as f64,
            100.0 * ex as f64 / n as f64,
        )
    };
    // Ship a hair below the ceiling (10% margin) so a slightly weaker future
    // probe doesn't tip recall under 100%.
    let robust = ceiling * 0.90;
    let (c_sz, c_fp, c_ex) = stats_at(ceiling, budget_floor);
    let (r_sz, r_fp, r_ex) = stats_at(robust, budget_floor);
    let evict = gt_scores[0] * 0.75; // below the weakest true-tool score → never evict a correct tool

    println!("\n── recommended for 100% recall, minimal FP ──");
    println!("  budget 1..{budget_floor}   (Tool-{budget_floor} = 100%, so the truth is always reachable)");
    println!(
        "  ceiling  min_score {ceiling:.0}  → recall 100%, mean set {c_sz:.2}, mean FP {c_fp:.2}, exact-1 {c_ex:.1}%"
    );
    println!(
        "  robust   min_score {robust:.0}  (10% margin) → recall 100%, mean set {r_sz:.2}, mean FP {r_fp:.2}, exact-1 {r_ex:.1}%"
    );
    println!("  evict_score ≈ {evict:.0}  (below the weakest true-tool score {:.0} so a correct pick is never evicted)", gt_scores[0]);
    Ok(())
}

/// §81 — dissect a probe's scoring against the tag-scoped gallery, per fold
/// layer-group and per token, to locate (or rule out) a tool-identity signal
/// that the full-signature late-fusion loses.
pub(super) fn belief_dissect(
    substrate: &Substrate,
    probe_id: StreamId,
    tag: &str,
    n_tokens: usize,
) -> Result<()> {
    use candle_conversation::provenance::wide_sig::{PROV_FOLD_SIZES, PROV_HEADS_PER_LAYER};
    use candle_conversation::provenance::{decode_wide_sigs, WideQSig};

    let probe: Vec<WideQSig> = substrate
        .stream_wide_q_sigs(probe_id)
        .ok()
        .flatten()
        .and_then(|b| decode_wide_sigs(&b))
        .with_context(|| format!("probe stream {} has no wide-Q signature", probe_id.0))?;
    let gt_name = substrate
        .stream_of(probe_id)
        .and_then(|e| match &e.decl {
            Some(StreamDecl::Turn(t)) => t.tags.iter().find(|x| x.as_str() != tag).cloned(),
            _ => None,
        })
        .with_context(|| "probe is not a tagged turn")?;

    // Gallery flattened to tokens, each carrying its tool slot (case). Excludes
    // the probe's own turn.
    let mut slot_names: Vec<String> = Vec::new();
    let mut gtoks: Vec<WideQSig> = Vec::new();
    let mut gcase: Vec<usize> = Vec::new();
    for (sid, e) in substrate.all_streams() {
        if sid == probe_id {
            continue;
        }
        let Some(StreamDecl::Turn(t)) = &e.decl else {
            continue;
        };
        if !t.tags.iter().any(|x| x == tag) {
            continue;
        }
        let Some(name) = t.tags.iter().find(|x| x.as_str() != tag) else {
            continue;
        };
        let Some(win) = sig_bytes(substrate, e).and_then(|b| decode_wide_sigs(&b)) else {
            continue;
        };
        let slot = slot_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| {
                slot_names.push(name.clone());
                slot_names.len() - 1
            });
        for tokn in win {
            gtoks.push(tokn);
            gcase.push(slot);
        }
    }
    let n_slots = slot_names.len();
    let gt_slot = slot_names.iter().position(|n| n == &gt_name).unwrap();

    let shape = probe.first().or(gtoks.first()).context("no signatures")?;
    let wph = shape.words_per_head();
    let gw = PROV_HEADS_PER_LAYER * wph; // words per layer-group
    let n_groups = shape.n_heads as usize / PROV_HEADS_PER_LAYER;

    // Human labels for the fold groups from PROV_FOLD_SIZES ([46,1,1] → L0–45 / L46 / L47).
    let group_label = |g: usize| -> String {
        let mut lo = 0usize;
        for (i, &sz) in PROV_FOLD_SIZES.iter().enumerate() {
            if i == g {
                return if sz == 1 {
                    format!("L{lo}")
                } else {
                    format!("L{lo}\u{2013}{}", lo + sz - 1)
                };
            }
            lo += sz;
        }
        format!("g{g}")
    };

    // z-score late-fusion restricted to one group → per-tool votes.
    let group_scores = |g: usize| -> Vec<f32> {
        let base = g * gw;
        let n = gtoks.len() as f32;
        let mut votes = vec![0f32; n_slots];
        for q in &probe {
            if q.words.len() < base + gw {
                continue;
            }
            let qg = &q.words[base..base + gw];
            let (mut best_ag, mut best_case) = (0u32, usize::MAX);
            let (mut sum, mut sumsq) = (0u64, 0u64);
            for (j, cand) in gtoks.iter().enumerate() {
                if cand.words.len() < base + gw {
                    continue;
                }
                let ag = word_agreement(qg, &cand.words[base..base + gw]);
                if ag > best_ag {
                    best_ag = ag;
                    best_case = gcase[j];
                }
                sum += ag as u64;
                sumsq += (ag as u64) * (ag as u64);
            }
            if best_case != usize::MAX {
                let mean = sum as f32 / n;
                let var = (sumsq as f32 / n - mean * mean).max(1e-6);
                let z = ((best_ag as f32 - mean) / var.sqrt()).max(0.0);
                votes[best_case] += z;
            }
        }
        votes
    };

    let rank_of =
        |scores: &[f32], slot: usize| 1 + scores.iter().filter(|&&s| s > scores[slot]).count();
    let print_top = |scores: &[f32], k: usize| {
        let mut r: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1));
        for (rank, (slot, sc)) in r.iter().enumerate().take(k) {
            let mark = if *slot == gt_slot {
                "  ← ground truth"
            } else {
                ""
            };
            println!("      #{rank:<2} {:<24} {sc:>8.2}{mark}", slot_names[*slot]);
        }
    };

    println!(
        "\n══ §81 dissect — probe {:#018x}  tool {gt_name:?}  ({} tokens) ══",
        probe_id.0,
        probe.len()
    );
    println!(
        "gallery: {} tokens over {n_slots} tools ({} groups × {PROV_HEADS_PER_LAYER} heads)\n",
        gtoks.len(),
        n_groups
    );

    // Fused (all groups) — the shipped scorer — for the baseline rank.
    let fused: Vec<f32> =
        (0..n_groups)
            .map(group_scores)
            .fold(vec![0f32; n_slots], |mut acc, g| {
                for (a, v) in acc.iter_mut().zip(&g) {
                    *a += v;
                }
                acc
            });
    println!(
        "FUSED (all layer-groups)  —  ground truth at #{}",
        rank_of(&fused, gt_slot)
    );
    print_top(&fused, 8);

    // Per-group rankings: does any single layer-group rank the true tool higher?
    for g in 0..n_groups {
        let s = group_scores(g);
        println!(
            "\ngroup {g} ({})  —  ground truth at #{}",
            group_label(g),
            rank_of(&s, gt_slot)
        );
        print_top(&s, 8);
    }

    // Token-level: the top rival that beats the truth in the fused score. For
    // each probe token, per group, the best agreement against the truth's tokens
    // vs the rival's tokens — tokens where truth wins in some group are the
    // discriminative signal we'd want to amplify.
    let rival_slot = {
        let mut r: Vec<(usize, f32)> = fused.iter().copied().enumerate().collect();
        r.sort_by(|a, b| b.1.total_cmp(&a.1));
        r.iter().map(|(s, _)| *s).find(|&s| s != gt_slot).unwrap()
    };
    println!(
        "\nPer-token discrimination — truth {gt_name:?} vs top rival {:?}:",
        slot_names[rival_slot]
    );
    println!(
        "  (agreement out of {} bits per group; ‘*’ = truth wins that group)",
        gw * 64
    );

    // Pre-split gallery tokens by the two tools of interest.
    let truth_toks: Vec<&WideQSig> = gtoks
        .iter()
        .zip(&gcase)
        .filter(|(_, c)| **c == gt_slot)
        .map(|(t, _)| t)
        .collect();
    let rival_toks: Vec<&WideQSig> = gtoks
        .iter()
        .zip(&gcase)
        .filter(|(_, c)| **c == rival_slot)
        .map(|(t, _)| t)
        .collect();
    let best_ag = |qg: &[u64], set: &[&WideQSig], base: usize| -> u32 {
        set.iter()
            .filter(|c| c.words.len() >= base + gw)
            .map(|c| word_agreement(qg, &c.words[base..base + gw]))
            .max()
            .unwrap_or(0)
    };

    // Rank probe tokens by how strongly the truth beats the rival in the identity
    // groups (1 + 2), surfacing the most discriminative first.
    let mut scored: Vec<(usize, [(u32, u32); 8])> = Vec::new(); // (token, per-group (truth, rival))
    for (ti, q) in probe.iter().enumerate() {
        let mut per_g = [(0u32, 0u32); 8];
        for g in 0..n_groups.min(8) {
            let base = g * gw;
            if q.words.len() < base + gw {
                continue;
            }
            let qg = &q.words[base..base + gw];
            per_g[g] = (
                best_ag(qg, &truth_toks, base),
                best_ag(qg, &rival_toks, base),
            );
        }
        scored.push((ti, per_g));
    }
    // Sort by summed truth-minus-rival margin over the identity groups (1..n).
    scored.sort_by(|a, b| {
        let m = |x: &[(u32, u32); 8]| -> i64 {
            (1..n_groups).map(|g| x[g].0 as i64 - x[g].1 as i64).sum()
        };
        m(&b.1).cmp(&m(&a.1))
    });

    print!("  {:>5}", "tok");
    for g in 0..n_groups {
        print!("   {:>14}", format!("{} (t/r)", group_label(g)));
    }
    println!();
    for (ti, per_g) in scored.iter().take(n_tokens) {
        print!("  {ti:>5}");
        for g in 0..n_groups {
            let (t, r) = per_g[g];
            let win = if t > r { "*" } else { " " };
            print!("   {t:>3}/{r:<3}{win:>7}");
        }
        println!();
    }
    Ok(())
}
