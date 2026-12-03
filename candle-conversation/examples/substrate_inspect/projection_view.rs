//! the per-decode projection composition, as text or JSON.
//!
//! `projections` renders each decoded turn's projection events — what was
//! selected at each point of the decode — as `print_projection_event` text or
//! one JSON object a line (`print_projection_event_json`), the GUI panel's data.

use super::*;

/// Render the per-decode projection composition for one or all decoded turns —
/// the same materialized-context account the GUI's projection panel shows. For
/// each turn we print every `ProjectionEvent` (one per reprojection span): the
/// decode throughput, the token buckets, the system-prompt sections provenance
/// selected vs skipped, and the conversation turns it pulled into the window.
pub(super) fn projections(log: &mut LogFile, only: Option<StreamId>, jsonl: bool) -> Result<()> {
    let substrate = build_substrate(log)?;
    let first_seen = first_seen_offsets(log)?;
    let mut turns: Vec<(StreamId, u64, u32)> = substrate
        .all_streams()
        .filter_map(|(id, e)| match &e.decl {
            Some(StreamDecl::Turn(t)) => Some((id, t.timeline_id, t.turn_index)),
            _ => None,
        })
        .filter(|(id, _, _)| only.map_or(true, |o| *id == o))
        .collect();
    turns.sort_by_key(|(id, _, _)| first_seen.get(id).copied().unwrap_or(u64::MAX));

    if turns.is_empty() {
        // In JSONL mode every line must parse, so a prose note would corrupt the
        // stream — an empty result is zero lines.
        if !jsonl {
            println!(
                "(no turn streams{})",
                if only.is_some() {
                    " matching that id"
                } else {
                    ""
                }
            );
        }
        return Ok(());
    }

    let mut any = false;
    for (id, timeline, idx) in turns {
        let Some(tl) = TimelineId::from_raw(timeline) else {
            continue;
        };
        let Some(blob) = substrate
            .projection_events_blob(tl, TurnIndex(idx))
            .ok()
            .flatten()
        else {
            continue;
        };
        let events = decode_events(&blob);
        if events.is_empty() {
            continue;
        }
        any = true;
        if jsonl {
            for (i, ev) in events.iter().enumerate() {
                print_projection_event_json(timeline, idx, id, i, ev);
            }
            continue;
        }
        println!(
            "\n══ turn {timeline}#{idx}  (stream {})  — {} projection event(s)",
            stream_hex(id.0),
            events.len()
        );
        for (i, ev) in events.iter().enumerate() {
            print_projection_event(i, ev);
        }
    }
    if !any && !jsonl {
        println!(
            "(no projection events recorded — these are written per decoded dialogue turn; \
             section / utility ingests don't emit them)"
        );
    }
    Ok(())
}

/// One `ProjectionEvent` as a single JSON object on a single line.
///
/// The indented human view above spans many lines per event and carries no
/// delimiter a text tool can key on, so pipelines over it have to INFER record
/// boundaries. That inference is where the analysis goes wrong: two independent
/// passes over one dump disagreed 5.8x on the same field, and one section
/// signature was counted under both "has a tools collection" and "has none" —
/// mutually exclusive buckets — because state leaked across records. Emitting
/// the record structure directly removes the guess: each line carries its own
/// timeline, turn, event index, buckets, and per-collection selection, so
/// counting events is `wc -l` and grouping them is a field lookup.
///
/// Scores are the RAW belief, unbounded — a projection tile's 5,000 display cap
/// (zend's `ProjectTile::SCORE_CAP`) is a reporting bound and is deliberately
/// not applied here, because this view is where a lock-on's real margin is read.
pub(super) fn print_projection_event_json(
    timeline: u64,
    turn: u32,
    stream: StreamId,
    i: usize,
    ev: &ProjectionEvent,
) {
    let buckets: serde_json::Map<String, serde_json::Value> = ev
        .buckets
        .iter()
        .map(|b| (b.label.clone(), json!(b.tokens)))
        .collect();

    let mut glue = Vec::new();
    let mut sections = Vec::new();
    let mut collections = Vec::new();
    for item in &ev.selection.system {
        match item {
            SystemItem::Glue { name, tokens, .. } => {
                glue.push(json!({ "name": name, "tokens": tokens }))
            }
            SystemItem::Section { name, tokens } => {
                sections.push(json!({ "name": name, "tokens": tokens }))
            }
            SystemItem::Collection {
                name,
                sections: members,
                ..
            } => {
                let rows: Vec<serde_json::Value> = members
                    .iter()
                    .map(|s| {
                        json!({
                            "name": s.name,
                            "score": s.score,
                            "selected": s.selected,
                            "qualified": s.qualified,
                            "tokens": s.tokens,
                        })
                    })
                    .collect();
                collections.push(json!({
                    "name": name,
                    "selected": members.iter().filter(|s| s.selected).count(),
                    "total": members.len(),
                    "sections": rows,
                }));
            }
        }
    }

    let turns: Vec<serde_json::Value> = ev
        .selection
        .turns
        .iter()
        .map(|t| {
            json!({
                "layer": t.layer,
                "group": t.group,
                "index": t.index,
                "role": t.role.to_string(),
                "kind": match t.kind {
                    TurnKind::Normal => "turn",
                    TurnKind::SummaryOfTurns => "summary_of_turns",
                    TurnKind::SummaryOfSummaries => "summary_of_summaries",
                },
                "tokens": t.tokens,
                "score": t.score,
                "selected": t.selected,
                "reason": t.reason.map(|r| format!("{r:?}")),
                // The turn's source conversation: `(timeline, index)` is its
                // identity, and a group holds many conversations, so `index`
                // alone cannot say which file or thread a turn came from. A
                // string, like the event's own `timeline` below.
                "timeline": t.timeline.map(|tl| tl.to_string()),
            })
        })
        .collect();

    // `timeline` as a STRING: it is a u64 id, and a JSON number loses precision
    // past 2^53 in any consumer that parses to a double (jq, JavaScript).
    println!(
        "{}",
        json!({
            "timeline": timeline.to_string(),
            "turn": turn,
            "stream": stream_hex(stream.0),
            "event": i,
            "start_token": ev.start_token,
            "seconds": ev.seconds,
            "materialized_tokens": ev.materialized_tokens,
            "substrate_tokens": ev.substrate_tokens,
            "buckets": buckets,
            "glue": glue,
            "sections": sections,
            "collections": collections,
            "turns": turns,
        })
    );
}

/// One `ProjectionEvent` — a projection selected at a POINT in the decode
/// (`start_token` is the generated-token position; it governs everything forward
/// until the next event). Prints the point, its token buckets, and the
/// per-section selected/skipped breakdown.
pub(super) fn print_projection_event(i: usize, ev: &ProjectionEvent) {
    println!(
        "  proj #{i}: @token {} (t={:.2}s)   materialized {} / substrate {} tokens",
        ev.start_token, ev.seconds, ev.materialized_tokens, ev.substrate_tokens,
    );
    if !ev.buckets.is_empty() {
        let parts: Vec<String> = ev
            .buckets
            .iter()
            .map(|b| format!("{}={}", b.label, b.tokens))
            .collect();
        println!("      buckets: {}", parts.join("  "));
    }
    for item in &ev.selection.system {
        match item {
            SystemItem::Glue { name, tokens, .. } => {
                println!("      [glue]    {name} ({tokens} tok)")
            }
            SystemItem::Section { name, tokens } => {
                println!("      [section] {name} ({tokens} tok)")
            }
            SystemItem::Collection { name, sections, .. } => {
                let sel = sections.iter().filter(|s| s.selected).count();
                println!(
                    "      [collect] {name}: {sel}/{} sections selected",
                    sections.len()
                );
                // Rank by belief score so the scoring's shape is visible: if the
                // top scores are all ~equal (or all zero), selection is degenerate.
                let mut ranked: Vec<&SelectedSection> = sections.iter().collect();
                ranked.sort_by(|a, b| b.score.total_cmp(&a.score));
                for s in ranked {
                    println!(
                        "          {} {:<28} score {:>8.3}  ({} tok)",
                        if s.selected { "[x]" } else { "[ ]" },
                        s.name,
                        s.score,
                        s.tokens
                    );
                }
            }
        }
    }
    if !ev.selection.turns.is_empty() {
        println!("      turns selected:  (src = raw turn vs SUMMARY node; why = selection origin)");
        for t in &ev.selection.turns {
            // The decisive column: was this slot filled with a real turn, or a
            // summary node standing in for the turns beneath it?
            let src = match t.kind {
                TurnKind::Normal => "turn",
                TurnKind::SummaryOfTurns => "SUMMARY(SoT)",
                TurnKind::SummaryOfSummaries => "SUMMARY(SoS)",
            };
            let why = t
                .reason
                .map(|r| format!("{r:?}"))
                .unwrap_or_else(|| "-".to_string());
            println!(
                "          {}/{} #{} {} {:<12} ({} tok)  score={:>8.2}  why={}",
                t.layer, t.group, t.index, t.role, src, t.tokens, t.score, why
            );
        }
    }
}
