//! the per-timeline summary tree.
//!
//! `tree` renders the summary forest reconstructed from `TreeMetadata`
//! records, each node's turns decoded by `decode_turn` and cut by `trunc`.

use super::*;

/// Render the per-timeline summary tree reconstructed from `TreeMetadata`
/// records. With `with_text`, decode each summary node (and a SoT's source
/// turn) using the embedded tokenizer so faithfulness is visible.
pub(super) fn tree(log: &mut LogFile, only_timeline: Option<u64>, with_text: bool) -> Result<()> {
    let substrate = build_substrate(log)?;
    let tok = if with_text {
        load_log_tokenizer(log)?
    } else {
        None
    };

    // A raw walker pass populates `streams` + the tree metadata (via
    // `set_tree_meta`), but NOT the per-timeline turn registry (that needs
    // `register_timeline`, whose layer/group map isn't in the log). So enumerate
    // turns from the turn streams, query the tree meta off the substrate, and
    // grab each turn's Tokens-record location for on-demand decode.
    struct NodeInfo {
        idx: u32,
        kind: TurnKind,
        children: Vec<u32>,
        height: u8,
    }
    let mut by_tl: std::collections::BTreeMap<u64, Vec<NodeInfo>> =
        std::collections::BTreeMap::new();
    // Peak set (orphan summary nodes = window entry points) per timeline.
    let mut peaks: std::collections::BTreeMap<u64, std::collections::BTreeSet<u32>> =
        std::collections::BTreeMap::new();
    let mut tokens_loc: std::collections::HashMap<(u64, u32), (u64, u64)> =
        std::collections::HashMap::new();

    for (_sid, entry) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &entry.decl else {
            continue;
        };
        let Some(tl) = TimelineId::from_raw(t.timeline_id) else {
            continue;
        };
        let (kind, children, height) = match substrate.tree_meta_of(tl, TurnIndex(t.turn_index)) {
            Some(m) => (
                m.kind,
                m.children.iter().map(|c| c.0).collect(),
                m.tree_height,
            ),
            None => (TurnKind::Normal, Vec::new(), 0),
        };
        by_tl.entry(t.timeline_id).or_default().push(NodeInfo {
            idx: t.turn_index,
            kind,
            children,
            height,
        });
        peaks.entry(t.timeline_id).or_insert_with(|| {
            substrate
                .peaks_of(tl)
                .into_iter()
                .map(|(idx, _)| idx.0)
                .collect()
        });
        if let Some(l) = entry.tokens {
            tokens_loc.insert((t.timeline_id, t.turn_index), (l.offset, l.record_size));
        }
    }
    drop(substrate);

    if by_tl.is_empty() {
        println!("(no turn streams in substrate)");
        return Ok(());
    }

    for (tl_raw, mut nodes) in by_tl {
        if let Some(want) = only_timeline {
            if tl_raw != want {
                continue;
            }
        }
        nodes.sort_by_key(|n| n.idx);
        let n_normal = nodes
            .iter()
            .filter(|n| matches!(n.kind, TurnKind::Normal))
            .count();
        let n_sot = nodes
            .iter()
            .filter(|n| matches!(n.kind, TurnKind::SummaryOfTurns))
            .count();
        let n_sos = nodes
            .iter()
            .filter(|n| matches!(n.kind, TurnKind::SummaryOfSummaries))
            .count();
        let tl_peaks = peaks.get(&tl_raw).cloned().unwrap_or_default();
        println!(
            "\n══ timeline {tl_raw} ── {} turns: {n_normal} normal, {n_sot} SoT, {n_sos} SoS  peaks={}",
            nodes.len(),
            tl_peaks.len(),
        );

        for n in &nodes {
            if matches!(n.kind, TurnKind::Normal) {
                continue;
            }
            let kind = match n.kind {
                TurnKind::SummaryOfTurns => "SoT",
                TurnKind::SummaryOfSummaries => "SoS",
                TurnKind::Normal => "?",
            };
            let mark = if tl_peaks.contains(&n.idx) {
                "  [PEAK]"
            } else {
                ""
            };
            println!(
                "  #{:<4} {kind}  h={}  children={:?}{mark}",
                n.idx, n.height, n.children
            );
            if let Some(t) = &tok {
                if let Some(text) = decode_turn(log, &tokens_loc, tl_raw, n.idx, t)? {
                    println!("        summary: {}", trunc(&text, 320));
                }
                if matches!(n.kind, TurnKind::SummaryOfTurns) {
                    for &c in &n.children {
                        if let Some(ctext) = decode_turn(log, &tokens_loc, tl_raw, c, t)? {
                            println!("        source #{c}: {}", trunc(&ctext, 320));
                        }
                    }
                }
            }
        }
    }
    Ok(())
}

/// Decode a turn's text from its Tokens record (looked up by `(timeline, idx)`).
pub(super) fn decode_turn(
    log: &mut LogFile,
    tokens_loc: &std::collections::HashMap<(u64, u32), (u64, u64)>,
    timeline: u64,
    idx: u32,
    tok: &Tokenizer,
) -> Result<Option<String>> {
    let Some(&(off, size)) = tokens_loc.get(&(timeline, idx)) else {
        return Ok(None);
    };
    let rec = read_record_at(log, off, size)?;
    let ids = decode_token_ids(&rec.payload)?;
    // Every token, as it is stored: an inspector shows the tags too.
    let text = tok
        .decode(&ids, false)
        .map_err(|e| anyhow::anyhow!("detokenize: {e}"))?;
    Ok(Some(text))
}

/// Trim + truncate to `max` chars with an ellipsis.
pub(super) fn trunc(s: &str, max: usize) -> String {
    let s = s.trim();
    if s.chars().count() <= max {
        s.to_string()
    } else {
        format!("{}…", s.chars().take(max).collect::<String>())
    }
}
