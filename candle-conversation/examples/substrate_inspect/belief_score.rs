//! scoring a probe's wide-Q signature against the gallery, and the selection replay.
//!
//! How a turn's stored wide-Q signature scores against the tag-scoped gallery:
//! `belief_probe` for one turn; `score_slots_margin` and `score_slots_hybrid`
//! as per-token scorers over `word_agreement`; `per_token_hybrid_votes` and
//! `evaluate_selection` for one probe's votes and outcome; and
//! `selection_replay`, which replays the production content-axis scoring chain.

use super::*;

/// Score one turn's stored wide-Q signature against the tag-scoped gallery,
/// offline. Mirrors `Conversation::belief_gallery` + `score_slots`: the gallery
/// is every turn whose tags intersect `tag`, each mapped to a slot keyed by its
/// non-`tag` tag (the tool name); the probe is the given turn's own signature.
pub(super) fn belief_probe(substrate: &Substrate, probe_id: StreamId, tag: &str) -> Result<()> {
    use candle_conversation::provenance::{decode_wide_sigs, score_slots, WideQSig};

    let probe_window = substrate
        .stream_wide_q_sigs(probe_id)
        .ok()
        .flatten()
        .and_then(|b| decode_wide_sigs(&b))
        .with_context(|| format!("probe stream {} has no wide-Q signature", probe_id.0))?;
    let probe_tags: Vec<String> = substrate
        .stream_of(probe_id)
        .and_then(|e| match &e.decl {
            Some(StreamDecl::Turn(t)) => Some(t.tags.clone()),
            _ => None,
        })
        .unwrap_or_default();

    // Slot table: distinct tool names (the non-scope tag) in first-seen order.
    let mut slot_names: Vec<String> = Vec::new();
    let mut windows: Vec<Vec<WideQSig>> = Vec::new();
    let mut slots: Vec<usize> = Vec::new();
    for (sid, e) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &e.decl else {
            continue;
        };
        if sid == probe_id {
            continue; // never let the probe match itself
        }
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
        windows.push(window);
        slots.push(slot);
    }

    if windows.is_empty() {
        println!("gallery is EMPTY for tag {tag:?} — no tagged turns carry wide-Q. This alone forces degenerate selection.");
        return Ok(());
    }

    let wref: Vec<&[WideQSig]> = windows.iter().map(|w| w.as_slice()).collect();
    let fresh = score_slots(&probe_window, &wref, &slots, slot_names.len());

    println!(
        "probe stream {}  tags={:?}  ({} probe tokens)",
        probe_id.0,
        probe_tags,
        probe_window.len()
    );
    println!(
        "gallery: {} windows over {} slots (tag scope {:?})\n",
        windows.len(),
        slot_names.len(),
        tag
    );

    let mut ranked: Vec<(usize, f32)> = fresh.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let ground_truth = probe_tags.iter().find(|x| x.as_str() != tag);
    for (rank, (slot, score)) in ranked.iter().enumerate().take(15) {
        let name = &slot_names[*slot];
        let mark = if Some(name) == ground_truth {
            " ← ground truth"
        } else {
            ""
        };
        println!("  #{rank:<2} {name:<28} {score:>9.3}{mark}");
    }
    Ok(())
}

/// Margin-weighted per-token scorer. For each probe token and each requested
/// fold group, find the best agreement **per tool** and vote the top tool's
/// lead over the runner-up (`best − second_best`). A token where one tool
/// sharply wins (an identity token) dominates; a token where the family ties
/// (a generic "list sessions" token) contributes ~nothing. Complements the
/// shipped z-fusion, which self-mutes non-discriminative *groups* but not
/// non-discriminative *tokens*.
pub(super) fn score_slots_margin(
    probe: &[candle_conversation::provenance::WideQSig],
    gallery_windows: &[&[candle_conversation::provenance::WideQSig]],
    gallery_slot: &[usize],
    n_slots: usize,
    gw: usize,
    groups: &[usize],
) -> Vec<f32> {
    let mut votes = vec![0f32; n_slots];
    let mut case_max = vec![0u32; n_slots];
    for q in probe {
        for &g in groups {
            let base = g * gw;
            if q.words.len() < base + gw {
                continue;
            }
            let qg = &q.words[base..base + gw];
            for m in case_max.iter_mut() {
                *m = 0;
            }
            for (wi, w) in gallery_windows.iter().enumerate() {
                let c = gallery_slot[wi];
                for cand in w.iter() {
                    if cand.words.len() >= base + gw {
                        let ag = word_agreement(qg, &cand.words[base..base + gw]);
                        if ag > case_max[c] {
                            case_max[c] = ag;
                        }
                    }
                }
            }
            // Top-1 and top-2 tool agreements → margin vote for the leader.
            let (mut top1, mut top1c, mut top2) = (0u32, usize::MAX, 0u32);
            for (c, &m) in case_max.iter().enumerate() {
                if m > top1 {
                    top2 = top1;
                    top1 = m;
                    top1c = c;
                } else if m > top2 {
                    top2 = m;
                }
            }
            if top1c != usize::MAX {
                votes[top1c] += top1.saturating_sub(top2) as f32;
            }
        }
    }
    votes
}

/// Hybrid scorer: per token and group, vote `z × margin` for the leading tool —
/// combining the shipped z-fusion's group self-muting (an outlier vs the group's
/// whole agreement distribution) with the margin's token self-muting (the
/// leader's lead over the runner-up tool). Stays on the z-scale (margin is a
/// unitless multiplier only where a token is discriminative). The noise group
/// L0–45 is auto-muted by the near-zero margin, so all groups can be passed.
pub(super) fn score_slots_hybrid(
    probe: &[candle_conversation::provenance::WideQSig],
    gallery_windows: &[&[candle_conversation::provenance::WideQSig]],
    gallery_slot: &[usize],
    n_slots: usize,
    gw: usize,
    groups: &[usize],
) -> Vec<f32> {
    let mut votes = vec![0f32; n_slots];
    let mut case_max = vec![0u32; n_slots];
    for q in probe {
        for &g in groups {
            let base = g * gw;
            if q.words.len() < base + gw {
                continue;
            }
            let qg = &q.words[base..base + gw];
            for m in case_max.iter_mut() {
                *m = 0;
            }
            let (mut sum, mut sumsq, mut count) = (0u64, 0u64, 0u64);
            for (wi, w) in gallery_windows.iter().enumerate() {
                let c = gallery_slot[wi];
                for cand in w.iter() {
                    if cand.words.len() >= base + gw {
                        let ag = word_agreement(qg, &cand.words[base..base + gw]);
                        if ag > case_max[c] {
                            case_max[c] = ag;
                        }
                        sum += ag as u64;
                        sumsq += (ag as u64) * (ag as u64);
                        count += 1;
                    }
                }
            }
            if count == 0 {
                continue;
            }
            let (mut top1, mut top1c, mut top2) = (0u32, usize::MAX, 0u32);
            for (c, &m) in case_max.iter().enumerate() {
                if m > top1 {
                    top2 = top1;
                    top1 = m;
                    top1c = c;
                } else if m > top2 {
                    top2 = m;
                }
            }
            if top1c != usize::MAX {
                let n = count as f32;
                let mean = sum as f32 / n;
                let var = (sumsq as f32 / n - mean * mean).max(1e-6);
                let z = ((top1 as f32 - mean) / var.sqrt()).max(0.0);
                let margin = top1.saturating_sub(top2) as f32;
                votes[top1c] += z * margin;
            }
        }
    }
    votes
}

/// §11.1 selection-replay — replay the production content-axis scoring chain
/// offline against the real substrate galleries. See [`Cmd::SelectionReplay`].
pub(super) fn selection_replay(
    substrate: &Substrate,
    conversation: &str,
    code_tag: &str,
    structure_tag: &str,
    gate_group: usize,
    top: usize,
    limit: usize,
) -> Result<()> {
    use candle_conversation::normalization::{ChildKey, NormConfig, NormalizationCache, ScopeKey};
    use candle_conversation::projection::attention_mass;
    use candle_conversation::provenance::{
        decode_wide_sigs, score_slots_grouped, FusionMode, WideQSig,
    };

    const PROBE: usize = 256; // reproject_max_probe_tokens
    const HEAD: usize = 64; // question-window approximation (F11)

    // Resolve the target dialogue conversation. Match on raw timeline id, then
    // conv-id / label substring. Dialogue turns are the empty-tagged turns on it.
    let want_tl: Option<u64> = conversation.parse().ok();
    let mut target: Option<(u64, String)> = None;
    for (_, s) in substrate.all_streams() {
        let Some(StreamDecl::Turn(d)) = &s.decl else {
            continue;
        };
        if !is_dialogue(&d.tags) {
            continue; // gallery turn, not dialogue
        }
        let tl = d.timeline_id;
        let hit = want_tl == Some(tl)
            || TimelineId::from_raw(tl)
                .and_then(|t| substrate.conv_id_of(t).map(|c| c.contains(conversation)))
                .unwrap_or(false)
            || TimelineId::from_raw(tl)
                .and_then(|t| substrate.label_of(t).map(|l| l.contains(conversation)))
                .unwrap_or(false);
        if hit {
            let label = TimelineId::from_raw(tl)
                .and_then(|t| substrate.label_of(t).map(str::to_string))
                .unwrap_or_default();
            target = Some((tl, label));
            break;
        }
    }
    let (dialogue_tl, dialogue_label) =
        target.with_context(|| format!("no dialogue conversation matching {conversation:?}"))?;

    // Dialogue probes: each empty-tagged turn on the timeline, in index order.
    let mut probes: Vec<(u32, Vec<WideQSig>)> = Vec::new();
    for (_, s) in substrate.all_streams() {
        let Some(StreamDecl::Turn(d)) = &s.decl else {
            continue;
        };
        if d.timeline_id != dialogue_tl || !is_dialogue(&d.tags) {
            continue;
        }
        if let Some(sig) = sig_bytes(substrate, s).and_then(|b| decode_wide_sigs(&b)) {
            if !sig.is_empty() {
                probes.push((d.turn_index, sig));
            }
        }
    }
    probes.sort_by_key(|(idx, _)| *idx);

    // A content-axis gallery: turns tagged `tag`, grouped into slots keyed by the
    // member's non-`tag` tag (the file path / cluster path). Each slot carries
    // its turns' sig windows.
    struct Gallery {
        names: Vec<String>,
        windows: Vec<Vec<WideQSig>>, // per member turn
        slot_of: Vec<usize>,         // window i → slot
    }
    let build_gallery = |tag: &str| -> Gallery {
        let mut names: Vec<String> = Vec::new();
        let mut windows: Vec<Vec<WideQSig>> = Vec::new();
        let mut slot_of = Vec::new();
        for (_, s) in substrate.all_streams() {
            if limit > 0 && windows.len() >= limit {
                break;
            }
            let Some(StreamDecl::Turn(d)) = &s.decl else {
                continue;
            };
            if !d.tags.iter().any(|t| t == tag) {
                continue;
            }
            let name = d
                .tags
                .iter()
                .find(|t| t.as_str() != tag)
                .cloned()
                .unwrap_or_else(|| format!("tl{}#{}", d.timeline_id, d.turn_index));
            let Some(win) = sig_bytes(substrate, s).and_then(|b| decode_wide_sigs(&b)) else {
                continue;
            };
            if win.is_empty() {
                continue;
            }
            let slot = names.iter().position(|n| *n == name).unwrap_or_else(|| {
                names.push(name.clone());
                names.len() - 1
            });
            windows.push(win);
            slot_of.push(slot);
        }
        Gallery {
            names,
            windows,
            slot_of,
        }
    };

    // Content-gated grouped scan → fuse, over a gallery.
    let gate = FusionMode::ContentGated { gate_group };
    let scan = |probe: &[WideQSig], g: &Gallery| -> (Vec<f32>, Vec<f32>) {
        let wref: Vec<&[WideQSig]> = g.windows.iter().map(|w| w.as_slice()).collect();
        let grouped = score_slots_grouped(probe, &wref, &g.slot_of, g.names.len(), &[]);
        if grouped.is_empty() {
            return (vec![0.0; g.names.len()], vec![0.0; g.names.len()]);
        }
        (gate.fuse(&grouped), FusionMode::Additive.fuse(&grouped))
    };

    // Self-match warm the backgrounds (the `warm_ingest_normalization` analog):
    // each slot's own best turn as the probe, every slot's raw gated score
    // observed, the slot itself as the probe's answer — so each slot's
    // background is what the other slots' probes score on it.
    let warm = |g: &Gallery, cache: &mut NormalizationCache, scope: &ScopeKey| {
        for slot in 0..g.names.len() {
            // The slot's longest own window is the strongest self-probe.
            let mut best: Option<&[WideQSig]> = None;
            for (wi, w) in g.windows.iter().enumerate() {
                if g.slot_of[wi] == slot && best.map(|b| w.len() > b.len()).unwrap_or(true) {
                    best = Some(w.as_slice());
                }
            }
            if let Some(w) = best {
                let probe = &w[w.len().saturating_sub(PROBE)..];
                let (fused, _) = scan(probe, g);
                let pairs: Vec<(ChildKey, f32)> = g
                    .names
                    .iter()
                    .zip(&fused)
                    .map(|(n, &v)| (ChildKey::named(n.clone()), v))
                    .collect();
                let own = ChildKey::named(g.names[slot].clone());
                cache.observe(scope, slot as u64, &pairs, Some(&own), probe.len());
            }
        }
    };

    let code = build_gallery(code_tag);
    let structure = build_gallery(structure_tag);
    let code_scope = ScopeKey::turn_group(1, 1);
    let structure_scope = ScopeKey::turn_group(2, 2);
    let mut cache = NormalizationCache::new(NormConfig::default());
    warm(&code, &mut cache, &code_scope);
    warm(&structure, &mut cache, &structure_scope);

    println!("\n══ §11.1 selection-replay — production content-axis pipeline ══\n");
    println!(
        "conversation: {dialogue_label:?} (tl {dialogue_tl}), {} dialogue turns",
        probes.len()
    );
    println!(
        "galleries: {} code slots / {} structure slots (fusion=content_gated gate={gate_group})\n",
        code.names.len(),
        structure.names.len()
    );

    for (idx, sig) in &probes {
        let tail = &sig[sig.len().saturating_sub(PROBE)..];
        let head = &sig[..HEAD.min(sig.len())];
        let axis = |g: &Gallery, scope: &ScopeKey| -> (Vec<(String, f32)>, f32) {
            let normalize = |raw: Vec<f32>, probe_tokens: usize| -> Vec<f32> {
                let pairs: Vec<(ChildKey, f32)> = g
                    .names
                    .iter()
                    .zip(&raw)
                    .map(|(n, &v)| (ChildKey::named(n.clone()), v))
                    .collect();
                cache
                    .normalize(scope, &pairs, probe_tokens)
                    .into_iter()
                    .map(|(_, v)| v)
                    .collect()
            };
            let (tf, mass_base) = scan(tail, g);
            let (qf, _) = scan(head, g);
            // Tail and head are different probe lengths; each normalizes on its
            // own so the max-fusion below compares evidence, not window size.
            let tn = normalize(tf, tail.len());
            let qn = normalize(qf, head.len());
            let fused: Vec<f32> = tn.iter().zip(&qn).map(|(t, q)| t.max(*q)).collect();
            let mut ranked: Vec<(String, f32)> =
                g.names.iter().cloned().zip(fused.iter().copied()).collect();
            ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
            (ranked, attention_mass(&mass_base, 0.0, f32::MAX, 1, 2.0))
        };
        let (code_rank, code_mass) = axis(&code, &code_scope);
        let (struct_rank, struct_mass) = axis(&structure, &structure_scope);
        let winner = if struct_mass > code_mass {
            "structure"
        } else {
            "code"
        };
        println!(
            "── turn #{idx}  ({} sig tokens)  mass: code {:.1} / structure {:.1} → {winner} ──",
            sig.len(),
            code_mass,
            struct_mass
        );
        println!("   code:");
        for (name, score) in code_rank.iter().take(top) {
            println!("     {score:>8.1}  {name}");
        }
        println!("   structure:");
        for (name, score) in struct_rank.iter().take(top) {
            println!("     {score:>8.1}  {name}");
        }
        println!();
    }
    Ok(())
}

/// One probe's selection outcome under a `(min_score, budget)` policy: whether
/// the true tool made the set, and the set's size / false-positive count.
pub(super) fn evaluate_selection(
    scores: &[f32],
    gt_slot: usize,
    min_score: f32,
    budget: usize,
) -> (bool, usize, usize) {
    let mut ranked: Vec<(usize, f32)> = scores.iter().copied().enumerate().collect();
    ranked.sort_by(|a, b| b.1.total_cmp(&a.1));
    let mut selected: Vec<usize> = ranked
        .iter()
        .filter(|(_, s)| *s >= min_score)
        .take(budget)
        .map(|(i, _)| *i)
        .collect();
    if selected.is_empty() {
        selected.push(ranked[0].0); // budget min = 1: force-fill the top
    }
    let hit = selected.contains(&gt_slot);
    let size = selected.len();
    let fp = size - usize::from(hit);
    (hit, size, fp)
}

/// Per-token hybrid votes: for each probe token, the list of `(tool, z×margin)`
/// contributions (one per fold group). Summing all tokens reproduces
/// `score_slots_hybrid`; keeping them per-token lets the adaptive window
/// re-weight and truncate by position without re-scanning the gallery.
pub(super) fn per_token_hybrid_votes(
    probe: &[candle_conversation::provenance::WideQSig],
    gallery_windows: &[&[candle_conversation::provenance::WideQSig]],
    gallery_slot: &[usize],
    n_slots: usize,
    gw: usize,
    groups: &[usize],
) -> Vec<Vec<(usize, f32)>> {
    let mut out = Vec::with_capacity(probe.len());
    let mut case_max = vec![0u32; n_slots];
    for q in probe {
        let mut votes: Vec<(usize, f32)> = Vec::new();
        for &g in groups {
            let base = g * gw;
            if q.words.len() < base + gw {
                continue;
            }
            let qg = &q.words[base..base + gw];
            for m in case_max.iter_mut() {
                *m = 0;
            }
            let (mut sum, mut sumsq, mut count) = (0u64, 0u64, 0u64);
            for (wi, w) in gallery_windows.iter().enumerate() {
                let c = gallery_slot[wi];
                for cand in w.iter() {
                    if cand.words.len() >= base + gw {
                        let ag = word_agreement(qg, &cand.words[base..base + gw]);
                        if ag > case_max[c] {
                            case_max[c] = ag;
                        }
                        sum += ag as u64;
                        sumsq += (ag as u64) * (ag as u64);
                        count += 1;
                    }
                }
            }
            if count == 0 {
                continue;
            }
            let (mut t1, mut t1c, mut t2) = (0u32, usize::MAX, 0u32);
            for (c, &m) in case_max.iter().enumerate() {
                if m > t1 {
                    t2 = t1;
                    t1 = m;
                    t1c = c;
                } else if m > t2 {
                    t2 = m;
                }
            }
            if t1c != usize::MAX {
                let mean = sum as f32 / count as f32;
                let var = (sumsq as f32 / count as f32 - mean * mean).max(1e-6);
                let z = ((t1 as f32 - mean) / var.sqrt()).max(0.0);
                votes.push((t1c, z * t1.saturating_sub(t2) as f32));
            }
        }
        out.push(votes);
    }
    out
}

/// Popcount of XNOR agreement between two equal-length word slices.
pub(super) fn word_agreement(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (!(x ^ y)).count_ones()).sum()
}
