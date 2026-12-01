//! tool-selection accuracy over the tagged corpus and the reprojection replay.
//!
//! `belief_eval` measures tool-selection accuracy over every tagged turn of
//! the corpus; `belief_replay` replays each tagged turn's recorded
//! reprojection sequence through the scorer.

use super::*;

/// §80 tool-selection accuracy over the whole tagged corpus. For every tagged
/// turn, score its stored signature against the gallery of *all the others*
/// (leave-one-out) and record where its true tool ranked; then apply the
/// selection policy (`min_score` gate + `max_budget`, min-fill 1) to measure the
/// projected set. Ranking metrics are policy-independent; selection metrics show
/// what the shipped `committed_tool_scope` actually admits.
pub(super) fn belief_eval(
    substrate: &Substrate,
    tag: &str,
    min_score: f32,
    max_budget: usize,
    scorer: &str,
    probe_tokens: usize,
    normalize: bool,
    limit: usize,
    gallery_phase: &str,
    probe_phase: &str,
    probe_requires: Option<&str>,
) -> Result<()> {
    use candle_conversation::normalization::{
        ChildKey, NormConfig, NormalizationCache, Phase, ScopeKey,
    };
    use candle_conversation::provenance::wide_sig::PROV_HEADS_PER_LAYER;
    use candle_conversation::provenance::{
        decode_wide_sigs, score_slots, score_slots_weighted, WideQSig,
    };
    use candle_conversation::turn_layout::phase_span_of;
    use rayon::prelude::*;
    use std::ops::Range;

    // Corpus: every tagged turn with a wide-Q window → (stream id, tool slot,
    // window). Candidates are sorted by stream id BEFORE `--limit` applies, so
    // a bounded sample is deterministic across runs (the stream map iterates in
    // hash order) and raw-vs-normalized pairs measure the same probes.
    // `None` = whole window (the shipped scan). The two lenses are independent:
    // the probe side models what a live query looks like, the gallery side what
    // the corpus is read over.
    let parse_lens = |s: &str, what: &str| -> Result<Option<Phase>> {
        Ok(match s {
            "whole" => None,
            "user" => Some(Phase::User),
            "thinking" => Some(Phase::Thinking),
            "response" => Some(Phase::Response),
            other => anyhow::bail!("--{what} must be whole|user|thinking|response, got {other:?}"),
        })
    };
    // One gallery lens per comma-separated name; their normalized scores are
    // max-fused below, as production fuses its lenses.
    let lenses: Vec<Option<Phase>> = gallery_phase
        .split(',')
        .map(|s| parse_lens(s.trim(), "gallery-phase"))
        .collect::<Result<_>>()?;
    let probe_lens = parse_lens(probe_phase, "probe-phase")?;
    let require_lens = probe_requires
        .map(|s| parse_lens(s, "probe-requires"))
        .transpose()?
        .flatten();

    let mut tagged: Vec<(StreamId, &str, Arc<[u8]>, &[TurnSegment])> = substrate
        .all_streams()
        .filter_map(|(sid, e)| {
            let Some(StreamDecl::Turn(t)) = &e.decl else {
                return None;
            };
            if !t.tags.iter().any(|x| x == tag) {
                return None;
            }
            let name = t.tags.iter().find(|x| x.as_str() != tag)?;
            Some((
                sid,
                name.as_str(),
                sig_bytes(substrate, e)?,
                t.segments.as_slice(),
            ))
        })
        .collect();
    tagged.sort_by_key(|(sid, _, _, _)| sid.0);

    let mut slot_names: Vec<String> = Vec::new();
    // Per turn: the whole window, the range the GALLERY reads, and the range a
    // PROBE reads. Under `whole` both are the full window, so the phase-narrowed
    // path and the baseline are one code path with one slicing rule and cannot
    // diverge.
    #[allow(clippy::type_complexity)]
    let mut corpus: Vec<(
        StreamId,
        usize,
        Vec<WideQSig>,
        Vec<Range<usize>>,
        Range<usize>,
    )> = Vec::new();
    let mut eligible: Vec<bool> = Vec::new();
    let mut no_span = 0usize;
    for (sid, name, blob, segments) in tagged {
        if limit > 0 && corpus.len() >= limit {
            break;
        }
        let Some(window) = decode_wide_sigs(&blob) else {
            continue;
        };
        if window.is_empty() {
            continue;
        }
        // Clamped to the signature: a distilled turn keeps its sig while its
        // segments still describe the grid it was sealed against.
        let span_for = |lens: Option<Phase>| -> Option<Range<usize>> {
            match lens {
                None => Some(0..window.len()),
                Some(p) => {
                    let r = phase_span_of(segments, p)?;
                    let r = r.start.min(window.len())..r.end.min(window.len());
                    (!r.is_empty()).then_some(r)
                }
            }
        };
        // Every lens must have a span, so all of them read the same turns and
        // the fusion is not silently a different corpus per lens.
        let gspans: Option<Vec<Range<usize>>> = lenses.iter().map(|l| span_for(*l)).collect();
        let (Some(gspans), Some(pspan)) = (gspans, span_for(probe_lens)) else {
            no_span += 1;
            continue;
        };
        let slot = slot_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| {
                slot_names.push(name.to_string());
                slot_names.len() - 1
            });
        // Eligible as a PROBE (always a gallery member either way).
        eligible.push(require_lens.is_none_or(|p| span_for(Some(p)).is_some()));
        corpus.push((sid, slot, window, gspans, pspan));
    }
    if no_span > 0 {
        println!(
            "dropped {no_span} turn(s) missing a gallery-{gallery_phase} or probe-{probe_phase} \
             span — absent from BOTH the gallery and the probe set, so this run measures a \
             smaller corpus than the all-whole baseline"
        );
    }
    {
        let whole: usize = corpus.iter().map(|(_, _, w, _, _)| w.len()).sum();
        let pc = |k: usize| 100.0 * k as f64 / whole.max(1) as f64;
        let p: usize = corpus.iter().map(|(_, _, _, _, r)| r.len()).sum();
        for (li, name) in gallery_phase.split(',').enumerate() {
            let g: usize = corpus.iter().map(|(_, _, _, r, _)| r[li].len()).sum();
            println!(
                "gallery lens {}: {g} tokens ({:.1}% of the corpus)",
                name.trim(),
                pc(g)
            );
        }
        println!(
            "probe lens {probe_phase}: {p} tokens ({:.1}%), over {} turns",
            pc(p),
            corpus.len()
        );
    }

    let n_slots = slot_names.len();
    if corpus.len() < 2 {
        println!(
            "corpus has {} tagged turn(s) — need at least 2 for leave-one-out.",
            corpus.len()
        );
        return Ok(());
    }

    // Leave-one-out removes the probe's own window, so a probe whose slot has
    // no OTHER window in the corpus is unanswerable — its ground truth cannot
    // appear in its gallery. Counting those as misses measures the sampling
    // (single-turn files under `--limit`), not the scorer. Such turns stay in
    // the corpus as gallery distractors; they are only excluded as PROBES.
    let mut slot_counts = vec![0usize; n_slots];
    for (_, slot, _, _, _) in &corpus {
        slot_counts[*slot] += 1;
    }
    let probes: Vec<usize> = (0..corpus.len())
        .filter(|i| slot_counts[corpus[*i].1] >= 2 && eligible[*i])
        .collect();
    // Report the two exclusion reasons separately: lumping them together
    // attributed a `--probe-requires` hold-out to unanswerability, which reads
    // as a corpus problem rather than the deliberate control it is.
    let unanswerable = (0..corpus.len())
        .filter(|i| slot_counts[corpus[*i].1] < 2 && eligible[*i])
        .count();
    if unanswerable > 0 {
        println!(
            "skipping {unanswerable}/{} probes whose slot has no other corpus window \
             (unanswerable under leave-one-out; kept as gallery distractors)",
            corpus.len()
        );
    }
    if let Some(p) = probe_requires {
        println!(
            "probe set held to the {} turn(s) carrying a {p:?} span; the other {} stay in \
             the gallery as distractors — so gallery growth is measured against an \
             UNCHANGED probe set",
            probes.len(),
            eligible.iter().filter(|e| !**e).count()
        );
    }
    if probes.is_empty() {
        println!("no answerable probes remain.");
        return Ok(());
    }

    // Fold geometry for the margin scorers.
    let shape = &corpus[0].2[corpus[0].3[0].start];
    let gw = PROV_HEADS_PER_LAYER * shape.words_per_head();
    let n_groups = shape.n_heads as usize / PROV_HEADS_PER_LAYER;
    let groups: Vec<usize> = match scorer {
        "margin" | "hybrid" => (0..n_groups).collect(),
        "margin-id" => (1..n_groups).collect(), // skip the noise group L0–45
        _ => Vec::new(),
    };

    struct Trial {
        sid: StreamId,
        gt_slot: usize,
        rank: usize,
        hit: bool, // ground truth scored > 0 (a real match, not an all-zero tie)
        gt_score: f32,
        best_slot: usize,
        best_score: f32,
        selected: Vec<usize>,
    }

    // Leave-one-out, parallel over the answerable probes. Each rebuilds its
    // gallery from all corpus windows except its own — the probe never matches
    // itself. Compute the raw per-slot scores for every probe FIRST, so the
    // (order-dependent) normalization learning pass and the ranking pass share
    // one scan instead of recomputing it. Run once per gallery lens; the result
    // row `k` belongs to corpus index `probes[k]`.
    // Returns `(scores, probe_tokens)` per probe. The length travels with the
    // scores because a raw score is a SUM over probe tokens and each lens reads
    // a different region — which is the same fact the per-lens scopes below were
    // introduced to work around. The normalizer takes the length directly (see
    // `NormConfig::probe_t_ref`), so the lenses land on one band by construction
    // rather than by being kept apart.
    let scan_lens = |li: usize| -> Vec<(Vec<f32>, usize)> {
        probes
            .par_iter()
            .map(|&pi| {
                let (_, _, window, _, pspan) = &corpus[pi];
                let full = &window[pspan.clone()];
                // Match the live reproject window when requested: the last N tokens
                // OF THE LENS — truncating the whole turn would hand the phase lens
                // a window that is mostly outside it.
                let probe: &[WideQSig] = if probe_tokens > 0 && full.len() > probe_tokens {
                    &full[full.len() - probe_tokens..]
                } else {
                    full
                };
                let mut gwin: Vec<&[WideQSig]> = Vec::with_capacity(corpus.len() - 1);
                let mut gslot: Vec<usize> = Vec::with_capacity(corpus.len() - 1);
                for (j, (_, s, w, gspans, _)) in corpus.iter().enumerate() {
                    if j != pi {
                        gwin.push(&w[gspans[li].clone()]);
                        gslot.push(*s);
                    }
                }
                let scores: Vec<f32> = match scorer {
                    "margin" | "margin-id" => {
                        score_slots_margin(probe, &gwin, &gslot, n_slots, gw, &groups)
                    }
                    "hybrid" => score_slots_hybrid(probe, &gwin, &gslot, n_slots, gw, &groups),
                    // Concept G content-gated fusion (design doc §9): per-group
                    // scans; identity-group votes count only when the gate (content)
                    // group agrees at all.
                    "gated" => {
                        let g0 =
                            score_slots_weighted(probe, &gwin, &gslot, n_slots, &[1.0, 0.0, 0.0]);
                        let g1 =
                            score_slots_weighted(probe, &gwin, &gslot, n_slots, &[0.0, 1.0, 0.0]);
                        let g2 =
                            score_slots_weighted(probe, &gwin, &gslot, n_slots, &[0.0, 0.0, 1.0]);
                        (0..n_slots)
                            .map(|s| {
                                if g0[s] > 0.0 {
                                    g0[s] + g1[s] + g2[s]
                                } else {
                                    0.0
                                }
                            })
                            .collect()
                    }
                    _ => score_slots(probe, &gwin, &gslot, n_slots),
                };
                (scores, probe.len())
            })
            .collect()
    };
    // `per_lens[li][k]` is lens `li`'s `(per-slot scores, probe_tokens)` for
    // corpus index `probes[k]`.
    let per_lens: Vec<Vec<(Vec<f32>, usize)>> = (0..lenses.len()).map(scan_lens).collect();

    // Rank one probe's per-slot scores into a Trial (shared by the raw and
    // normalized paths). `fresh[s]` is slot `s`'s score on whatever scale the
    // caller passes (raw or normalized 0–1000).
    let build_trial = |pi: usize, fresh: &[f32]| -> Trial {
        let (sid, gt_slot, _, _, _) = &corpus[pi];
        let gt_score = fresh[*gt_slot];
        let rank = 1 + fresh.iter().filter(|&&s| s > gt_score).count();
        let mut ranked: Vec<(usize, f32)> = fresh.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
        let (best_slot, best_score) = ranked[0];
        let mut selected: Vec<usize> = ranked
            .iter()
            .filter(|(_, s)| *s >= min_score)
            .take(max_budget)
            .map(|(i, _)| *i)
            .collect();
        if selected.is_empty() {
            selected.push(ranked[0].0); // budget min = 1: force-fill the top
        }
        Trial {
            sid: *sid,
            gt_slot: *gt_slot,
            rank,
            hit: gt_score > 0.0,
            gt_score,
            best_slot,
            best_score,
            selected,
        }
    };

    let trials: Vec<Trial> = if normalize {
        // Production per-scope background normalization
        // (docs/provenance_score_normalization.md), measured CAUSALLY so a probe
        // never informs its own reading. Walk the corpus in order; each probe is
        // normalized against ONLY the backgrounds earlier turns taught, then folds
        // its scores in — every slot's but its own tool's, the warm-up's rule for
        // an exemplar — the ordering of the live path (`normalize` reads past
        // seals; the turn then `observe`s at its own seal). The whole gallery is
        // one stable scope offline, keyed by name. Cold-start: the first turns
        // read against the pool, then the probe itself, until backgrounds accrue
        // (as in production before a scope warms).
        //
        // One scope PER GALLERY LENS: a lens reading 6% of each exemplar does not
        // put its scores on the same scale as one reading all of it, so each
        // learns its own backgrounds. The lenses are then max-fused on the common
        // band, as production fuses them.
        let scopes: Vec<ScopeKey> = gallery_phase
            .split(',')
            .map(|p| ScopeKey::collection(0, format!("{tag}/{}", p.trim())))
            .collect();
        let cache = NormalizationCache::new(NormConfig::default());
        let mut out = Vec::with_capacity(probes.len());
        for (k, &pi) in probes.iter().enumerate() {
            let mut fused = vec![f32::MIN; n_slots];
            for (li, scope) in scopes.iter().enumerate() {
                let (scores, t_probe) = &per_lens[li][k];
                let raw: Vec<(ChildKey, f32)> = (0..n_slots)
                    .map(|s| (ChildKey::named(slot_names[s].clone()), scores[s]))
                    .collect();
                // `normalize` preserves input order ⇒ index `s` is still slot `s`.
                for (s, (_, v)) in cache
                    .normalize(scope, &raw, *t_probe)
                    .into_iter()
                    .enumerate()
                {
                    fused[s] = fused[s].max(v);
                }
            }
            out.push(build_trial(pi, &fused));
            let own = ChildKey::named(slot_names[corpus[pi].1].clone());
            for (li, scope) in scopes.iter().enumerate() {
                let (scores, t_probe) = &per_lens[li][k];
                let raw: Vec<(ChildKey, f32)> = (0..n_slots)
                    .map(|s| (ChildKey::named(slot_names[s].clone()), scores[s]))
                    .collect();
                cache.observe(scope, pi as u64, &raw, Some(&own), *t_probe);
            }
        }
        out
    } else {
        // Raw (un-normalized) scores from different lenses are on different
        // scales, so fusing them would be meaningless arithmetic; the raw lower
        // bound reads the FIRST lens only.
        probes
            .par_iter()
            .enumerate()
            .map(|(k, &pi)| build_trial(pi, &per_lens[0][k].0))
            .collect()
    };

    let n = trials.len();
    let pct = |k: usize| 100.0 * k as f64 / n as f64;
    let top1 = trials.iter().filter(|t| t.rank == 1 && t.hit).count();
    let top3 = trials.iter().filter(|t| t.rank <= 3 && t.hit).count();
    let top5 = trials.iter().filter(|t| t.rank <= 5 && t.hit).count();
    let misses = trials.iter().filter(|t| !t.hit).count();
    let mrr: f64 = trials
        .iter()
        .map(|t| if t.hit { 1.0 / t.rank as f64 } else { 0.0 })
        .sum::<f64>()
        / n as f64;

    let recall = trials
        .iter()
        .filter(|t| t.selected.contains(&t.gt_slot))
        .count();
    let mean_sz: f64 = trials.iter().map(|t| t.selected.len()).sum::<usize>() as f64 / n as f64;
    let exact1 = trials
        .iter()
        .filter(|t| t.selected.len() == 1 && t.selected[0] == t.gt_slot)
        .count();

    println!("\n══ §80 tool-selection eval (leave-one-out over current substrate) ══\n");
    println!("scorer:  {scorer}");
    println!(
        "normalize: {}   (min_score {min_score} is on the {} scale)",
        if normalize {
            "ON — per-file hit-level 0–1000 band"
        } else {
            "off — raw score_slots (lower bound)"
        },
        if normalize { "0–1000 band" } else { "raw" },
    );
    // `n` is the number of PROBES, which is not the corpus size once probes are
    // filtered (`--probe-requires`, or a slot with no second window). Printing
    // it as the corpus made a grown-gallery run's header identical to the
    // smaller run it was being compared against — the two experiments read as
    // the same one, which is exactly the confusion the flag exists to avoid.
    println!(
        "corpus:  {} tagged turns over {n_slots} tools   (tag scope {tag:?})",
        corpus.len()
    );
    println!(
        "probes:  {n} of them{}",
        if n == corpus.len() {
            String::new()
        } else {
            format!(
                " ({} held out as gallery-only distractors)",
                corpus.len() - n
            )
        }
    );
    println!(
        "gallery: leave-one-out — each probe scored against the other {} turns\n",
        corpus.len() - 1
    );

    println!("Ranking accuracy (belief argmax, policy-independent):");
    println!("  Tool-1 : {:>5.1}%   ({top1}/{n})", pct(top1));
    println!("  Tool-3 : {:>5.1}%   ({top3}/{n})", pct(top3));
    println!("  Tool-5 : {:>5.1}%   ({top5}/{n})", pct(top5));
    println!("  MRR    : {mrr:>6.3}");
    if misses > 0 {
        println!(
            "  misses : {:>5.1}%   ({misses}/{n} scored 0 for their own tool)",
            pct(misses)
        );
    }

    println!("\nSelection policy (min_score {min_score} / budget 1..{max_budget}, min-fill 1):");
    println!(
        "  recall (true tool in set) : {:>5.1}%   ({recall}/{n})",
        pct(recall)
    );
    println!(
        "  exact-1 (only the right tool) : {:>5.1}%   ({exact1}/{n})",
        pct(exact1)
    );
    println!("  mean selected-set size    : {mean_sz:>5.2}");

    // The genuinely hard probes: those whose true tool fell outside Top-3 (the
    // shipped `budget.max`). Listed so a Tool-3 regression names its offenders,
    // not just its count. A `‖T5` marker flags the ones also outside Top-5.
    let mut hardest: Vec<&Trial> = trials.iter().filter(|t| t.rank > 3 || !t.hit).collect();
    hardest.sort_by(|a, b| b.rank.cmp(&a.rank));
    println!(
        "\nHardest probes (true tool outside Top-3): {}",
        hardest.len()
    );
    for t in &hardest {
        let t5 = if t.rank > 5 || !t.hit { " ‖T5" } else { "" };
        println!(
            "  stream {:#018x}  tool {:<22} rank #{:<3} score {:>7.3}   beaten by {} ({:.3}){t5}",
            t.sid.0,
            slot_names[t.gt_slot],
            t.rank,
            t.gt_score,
            slot_names[t.best_slot],
            t.best_score,
        );
    }

    // Per-tool Tool-1, worst first — surfaces which tools are confusable.
    let mut per_tool: Vec<(usize, usize)> = vec![(0, 0); n_slots]; // (correct, total)
    for t in &trials {
        per_tool[t.gt_slot].1 += 1;
        if t.rank == 1 && t.hit {
            per_tool[t.gt_slot].0 += 1;
        }
    }
    let mut rows: Vec<(String, usize, usize)> = per_tool
        .iter()
        .enumerate()
        .filter(|(_, (_, total))| *total > 0)
        .map(|(i, (c, total))| (slot_names[i].clone(), *c, *total))
        .collect();
    rows.sort_by(|a, b| {
        let ra = a.1 as f64 / a.2 as f64;
        let rb = b.1 as f64 / b.2 as f64;
        ra.total_cmp(&rb).then(b.2.cmp(&a.2))
    });
    println!("\nPer-tool Tool-1 (worst first, showing up to 15):");
    for (name, correct, total) in rows.iter().take(15) {
        println!(
            "  {name:<30} {:>5.1}%   ({correct}/{total})",
            100.0 * *correct as f64 / *total as f64
        );
    }
    Ok(())
}

/// §80.3 — replay each tagged turn's recorded reprojection sequence through the
/// online belief exactly as production does, leave-one-out. See
/// [`Cmd::BeliefReplay`].
pub(super) fn belief_replay(
    substrate: &Substrate,
    tag: &str,
    probe_tokens: usize,
    cadence: usize,
    trace_ids: &[StreamId],
) -> Result<()> {
    use candle_conversation::projection::PolicyPreset;
    use candle_conversation::provenance::{belief_step, decode_wide_sigs, score_slots, WideQSig};
    use rayon::prelude::*;

    // Corpus: every tagged turn with a wide-Q window, its tool slot, and its full
    // per-token signature. The prefill-built calibration turns carry only a single
    // degenerate projection event, so we cannot replay a *recorded* reprojection
    // sequence — instead we synthesise production's cadence (a reprojection every
    // `cadence` generated tokens) over the full signature, which is exactly what a
    // live decode of the same trajectory would fire.
    struct Turn {
        sid: StreamId,
        slot: usize,
        sigs: Vec<WideQSig>,
    }
    let mut slot_names: Vec<String> = Vec::new();
    let mut corpus: Vec<Turn> = Vec::new();
    for (sid, e) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &e.decl else {
            continue;
        };
        if !t.tags.iter().any(|x| x == tag) {
            continue;
        }
        let Some(name) = t.tags.iter().find(|x| x.as_str() != tag) else {
            continue;
        };
        let Some(sigs) = sig_bytes(substrate, e).and_then(|b| decode_wide_sigs(&b)) else {
            continue;
        };
        if sigs.is_empty() {
            continue;
        }
        let slot = slot_names
            .iter()
            .position(|n| n == name)
            .unwrap_or_else(|| {
                slot_names.push(name.clone());
                slot_names.len() - 1
            });
        corpus.push(Turn { sid, slot, sigs });
    }

    let n_slots = slot_names.len();
    let n = corpus.len();
    if n < 2 {
        println!("corpus has {n} tagged turn(s) — need at least 2 for leave-one-out.");
        return Ok(());
    }

    // The shipped `tools` collection policy — `CommittedToolScope` (policy.rs),
    // including its early-decode grace window (lowered band + carried-belief
    // floor for the first 64 tokens), so the replay matches live selection.
    let cfg = PolicyPreset::CommittedToolScope.config();
    let trace_set: std::collections::HashSet<u64> = trace_ids.iter().map(|s| s.0).collect();

    struct Outcome {
        sid: StreamId,
        slot: usize,
        committed: bool,         // true tool in the final (at-tool_call) selected set
        ever: bool,              // true tool selected at any reprojection
        first_pt: Option<usize>, // first generated-token point where it was selected
        final_rank: usize,       // rank of the true tool by accumulated belief at the end
        n_points: usize,
        trace: Vec<String>,
    }

    let outcomes: Vec<Outcome> = (0..n)
        .into_par_iter()
        .map(|pi| {
            let owner = &corpus[pi];
            let mut gwin: Vec<&[WideQSig]> = Vec::with_capacity(n - 1);
            let mut gslot: Vec<usize> = Vec::with_capacity(n - 1);
            for (j, tj) in corpus.iter().enumerate() {
                if j != pi {
                    gwin.push(tj.sigs.as_slice());
                    gslot.push(tj.slot);
                }
            }
            // Synthesised production cadence: a reprojection every `cadence`
            // generated tokens (the live decode's `reproject_every_n_tokens`),
            // plus a final one at the tool_call. Each fires on the tokens generated
            // *so far* — so early points see the discriminative head, late ones the
            // faded tail, exactly as a real decode would.
            let len = owner.sigs.len();
            let step = cadence.max(1);
            let mut points: Vec<usize> = (step..len).step_by(step).collect();
            points.push(len);
            let do_trace = trace_set.contains(&owner.sid.0);
            let mut trace: Vec<String> = Vec::new();

            let mut prior_scores: Vec<f32> = Vec::new();
            let mut prior_selected: Vec<bool> = Vec::new();
            let mut prior_qualified: Vec<bool> = Vec::new();
            let mut ever = false;
            let mut first_pt = None;
            for &p in &points {
                let end_idx = p.min(owner.sigs.len());
                let lo = end_idx.saturating_sub(probe_tokens);
                let probe = &owner.sigs[lo..end_idx];
                if probe.is_empty() {
                    continue;
                }
                let fresh = score_slots(probe, &gwin, &gslot, n_slots);
                // `p` is the token position into the owner turn → the decode grace
                // window applies to its first `early_window_tokens` tokens.
                let (wcfg, floor) = cfg.windowed(Some(p));
                let beliefs = belief_step(
                    &fresh,
                    &prior_scores,
                    &prior_selected,
                    &prior_qualified,
                    wcfg.section_policy(0),
                    wcfg.budget(),
                    floor,
                );
                prior_scores = beliefs.iter().map(|b| b.score).collect();
                prior_selected = beliefs.iter().map(|b| b.selected).collect();
                prior_qualified = beliefs.iter().map(|b| b.qualified).collect();
                let sel = prior_selected.get(owner.slot).copied().unwrap_or(false);
                if sel {
                    ever = true;
                    if first_pt.is_none() {
                        first_pt = Some(p);
                    }
                }
                if do_trace {
                    let (bi, bs) = prior_scores.iter().enumerate().fold(
                        (0usize, f32::MIN),
                        |(ai, as_), (i, &s)| if s > as_ { (i, s) } else { (ai, as_) },
                    );
                    trace.push(format!(
                        "  tok@{p:<4} win[{lo}..{end_idx}] len {:>3}  true={:>9.1}{}  top={} ({bs:.1})  selected={:?}",
                        probe.len(),
                        prior_scores.get(owner.slot).copied().unwrap_or(0.0),
                        if sel { " *SELECTED*" } else { "" },
                        slot_names[bi],
                        prior_selected
                            .iter()
                            .enumerate()
                            .filter(|(_, &s)| s)
                            .map(|(i, _)| slot_names[i].as_str())
                            .collect::<Vec<_>>(),
                    ));
                }
            }
            let gt = prior_scores.get(owner.slot).copied().unwrap_or(0.0);
            let final_rank = 1 + prior_scores.iter().filter(|&&s| s > gt).count();
            let committed = prior_selected.get(owner.slot).copied().unwrap_or(false);
            Outcome {
                sid: owner.sid,
                slot: owner.slot,
                committed,
                ever,
                first_pt,
                final_rank,
                n_points: points.len(),
                trace,
            }
        })
        .collect();

    let pct = |k: usize| 100.0 * k as f64 / n as f64;
    let committed = outcomes.iter().filter(|o| o.committed).count();
    let ever = outcomes.iter().filter(|o| o.ever).count();
    let top1 = outcomes.iter().filter(|o| o.final_rank == 1).count();
    let top3 = outcomes.iter().filter(|o| o.final_rank <= 3).count();
    let mean_pts: f64 = outcomes.iter().map(|o| o.n_points).sum::<usize>() as f64 / n as f64;

    println!("\n══ §80.3 production-faithful reprojection replay (leave-one-out) ══\n");
    println!("corpus:  {n} tagged turns over {n_slots} tools   (tag scope {tag:?})");
    println!(
        "policy:  CommittedToolScope — β{:.2}, min {} / evict {}, budget {}..{}  (early window ≤{}: {}/{})",
        cfg.beta,
        cfg.min_score,
        cfg.evict_score,
        cfg.budget_min,
        cfg.budget_max,
        cfg.early_window_tokens,
        cfg.early_min_score,
        cfg.early_evict_score
    );
    println!(
        "probe:   sliding {probe_tokens}-token window, reprojecting every {cadence} tokens (synthesised cadence)"
    );
    println!(
        "gallery: leave-one-out — each turn scored against the other {}\n",
        n - 1
    );

    println!("mean reprojections per turn : {mean_pts:>5.2}");
    let first_pts: Vec<usize> = outcomes.iter().filter_map(|o| o.first_pt).collect();
    if !first_pts.is_empty() {
        let mean_first = first_pts.iter().sum::<usize>() as f64 / first_pts.len() as f64;
        println!(
            "mean tokens to first lock-on: {mean_first:>5.1}   (when the true tool is first selected + pinned)"
        );
    }
    println!("\nProduction outcome (what the model actually gets offered):");
    println!(
        "  committed (true tool in the selected set at tool_call) : {:>5.1}%   ({committed}/{n})",
        pct(committed)
    );
    println!(
        "  ever selected during the turn                          : {:>5.1}%   ({ever}/{n})",
        pct(ever)
    );
    println!("\nFor reference — ranking by *accumulated* belief at turn end:");
    println!("  Tool-1 : {:>5.1}%   ({top1}/{n})", pct(top1));
    println!("  Tool-3 : {:>5.1}%   ({top3}/{n})", pct(top3));

    let mut missed: Vec<&Outcome> = outcomes.iter().filter(|o| !o.committed).collect();
    missed.sort_by(|a, b| b.final_rank.cmp(&a.final_rank));
    println!(
        "\nProduction misses (true tool NOT committed at tool_call): {}",
        missed.len()
    );
    for o in &missed {
        println!(
            "  stream {:#018x}  tool {:<22} final-rank #{:<3} ever-selected={}",
            o.sid.0, slot_names[o.slot], o.final_rank, o.ever,
        );
    }

    // Detailed per-reprojection traces for the requested streams.
    for o in &outcomes {
        if o.trace.is_empty() {
            continue;
        }
        println!(
            "\n── trace {}  tool {} (slot {})  committed={} ever={} ──",
            stream_hex(o.sid.0),
            slot_names[o.slot],
            o.slot,
            o.committed,
            o.ever,
        );
        for line in &o.trace {
            println!("{line}");
        }
    }

    Ok(())
}
