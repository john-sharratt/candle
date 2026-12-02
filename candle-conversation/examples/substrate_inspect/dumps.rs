//! the per-turn audit and the linear dump of a conversation, one segment or all.
//!
//! `turn_audit` checks each turn's structure; `dump` writes a conversation as
//! one linear listing; `dump_merged` does it across every segment, exempting
//! the timelines marked transient by design (`TRANSIENT_BY_DESIGN_KEYS`).

use super::*;

/// Per-turn structural audit (see [`Cmd::TurnAudit`]).  The decisive column is
/// `kv_tok` (summed chunk `token_count` = the real sealed-KV length) vs `n_tok`
/// (the persisted token_ids length).  When `kv_tok < n_tok` the arena is missing
/// the leading tokens; when `kv_tok ≈ n_tok − assistant_content_start` those
/// missing tokens are exactly the USER half — the turn was sealed assistant-only,
/// so reprojection re-injects a turn the model reads as having no user message.
pub(super) fn turn_audit(
    log: &mut LogFile,
    only_timeline: Option<u64>,
    with_text: bool,
) -> Result<()> {
    let substrate = build_substrate(log)?;
    let first_seen = first_seen_offsets(log)?;
    let tok = load_log_tokenizer(log)?;

    struct TurnRec {
        id: StreamId,
        decl: TurnDecl,
        chunk_locs: Vec<(u64, u64)>, // (record offset, record size), chunk-index order
        tokens_loc: Option<(u64, u64)>,
    }
    let mut turns: Vec<TurnRec> = Vec::new();
    for (id, entry) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &entry.decl else {
            continue;
        };
        if only_timeline.is_some_and(|o| t.timeline_id != o) {
            continue;
        }
        turns.push(TurnRec {
            id,
            decl: t.clone(),
            chunk_locs: entry
                .chunks
                .values()
                .map(|l| (l.offset, l.record_size))
                .collect(),
            tokens_loc: entry.tokens.map(|l| (l.offset, l.record_size)),
        });
    }
    drop(substrate);
    turns.sort_by_key(|t| first_seen.get(&t.id).copied().unwrap_or(u64::MAX));

    if turns.is_empty() {
        println!("(no turn streams matching that filter)");
        return Ok(());
    }

    let role_name = |r: u8| match r {
        0 => "sys",
        1 => "user",
        2 => "asst",
        _ => "?",
    };
    println!(
        "{:<22} {:>4} {:>6} {:>6} {:>5} {:>5} {:>14} {:>10}   flags",
        "timeline#idx", "role", "n_tok", "kv_tok", "chnk", "blks", "uc[start..end)", "asst@"
    );
    for t in &turns {
        let d = &t.decl;
        let layout = d.layout();
        let n_tok = match t.tokens_loc {
            Some((off, sz)) => decode_token_ids(&read_record_at(log, off, sz)?.payload)?.len(),
            None => 0,
        } as u64;
        let mut kv_tok = 0u64;
        for &(off, sz) in &t.chunk_locs {
            kv_tok += read_record_at(log, off, sz)?.header.token_count;
        }
        let blks = d.block_end.saturating_sub(d.block_start);
        // Chunks are stored per (block × layer); `kv_tok` sums all layers, so the
        // real KV length is per-layer.  `n_layers = chunks / blks`.
        let n_chunks = t.chunk_locs.len() as u64;
        let n_layers = if blks > 0 { n_chunks / blks } else { 0 };
        let kv_per_layer = if n_layers > 0 {
            kv_tok / n_layers
        } else {
            kv_tok
        };
        let asst = layout.assistant_content_start() as u64;
        let assistant_body = n_tok.saturating_sub(asst);

        let mut flags: Vec<String> = Vec::new();
        if kv_per_layer + 1 < n_tok {
            flags.push(format!("KV<token_ids by {}", n_tok - kv_per_layer));
        }
        // The smoking-gun check: per-layer sealed KV equals the assistant body
        // length, i.e. the user half ([0..assistant_content_start)) was NOT sealed.
        if asst > 0 && kv_per_layer + 1 < n_tok && kv_per_layer.abs_diff(assistant_body) <= 1 {
            flags.push("** ASSISTANT-ONLY: user half not sealed **".to_string());
        }
        if asst == 0 {
            flags.push("user-region-empty(asst@0)".to_string());
        }
        if n_layers > 0 && n_chunks % blks != 0 {
            flags.push(format!("chunks {n_chunks} not /blks {blks}"));
        }
        if flags.is_empty() {
            flags.push("ok".to_string());
        }

        println!(
            "{:<22} {:>4} {:>6} {:>7} {:>5} {:>5} {:>4} {:>13} {:>6}   {}",
            format!("{}#{}", d.timeline_id, d.turn_index),
            role_name(d.role),
            n_tok,
            kv_per_layer,
            t.chunk_locs.len(),
            blks,
            n_layers,
            format!(
                "[{}..{})",
                layout.user_content_start(),
                layout.user_content_end()
            ),
            asst,
            flags.join("; "),
        );
        if with_text {
            println!(
                "    view (selected context turns): {:?}   anchored_prefix={}",
                d.view,
                d.anchored_prefix.len()
            );
            let user_text = layout.user_text();
            let assistant_text = layout.assistant_text().unwrap_or_default();
            let utxt = trunc(user_text, 200);
            let atxt = trunc(&assistant_text, 500);
            println!("    user_text({:>3}): {utxt}", user_text.chars().count());
            println!(
                "    asst_text({:>3}): {atxt}",
                assistant_text.chars().count()
            );
            // Decode the leading `kv_tok` tokens to show what the SEALED K/V
            // actually starts with (does it open with the user message or the
            // assistant body?).
            if let (Some(t0), Some((off, sz))) = (tok.as_ref(), t.tokens_loc) {
                let ids = decode_token_ids(&read_record_at(log, off, sz)?.payload)?;
                let head: Vec<u32> = ids.iter().take(24).copied().collect();
                let head_txt = t0.decode(&head, false).unwrap_or_default();
                println!("    token_ids head: {}", trunc(&head_txt, 110));
            }
        }
    }
    Ok(())
}

/// Combined linear dump of a conversation — see [`Cmd::Dump`]. One metadata
/// scan builds the substrate; then each turn is printed in append order with its
/// forest kind, `no_think`, token/KV counts, decoded text, and projection
/// events. Replaces stitching `streams` + `tree` + `turn-audit` + `tokens` +
/// `projections` together across several slow full-log passes.
pub(super) fn dump(log: &mut LogFile, only_timeline: Option<u64>, full: bool) -> Result<()> {
    let substrate = build_substrate(log)?;
    let first_seen = first_seen_offsets(log)?;

    struct TurnRec {
        id: StreamId,
        decl: TurnDecl,
        chunk_locs: Vec<(u64, u64)>,
        tokens_loc: Option<(u64, u64)>,
        kind: TurnKind,
        children: Vec<u32>,
        proj: Option<Vec<u8>>,
    }
    let mut turns: Vec<TurnRec> = Vec::new();
    for (id, entry) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &entry.decl else {
            continue;
        };
        if only_timeline.is_some_and(|o| t.timeline_id != o) {
            continue;
        }
        let tl = TimelineId::from_raw(t.timeline_id);
        let (kind, children) =
            match tl.and_then(|tl| substrate.tree_meta_of(tl, TurnIndex(t.turn_index))) {
                Some(m) => (m.kind, m.children.iter().map(|c| c.0).collect()),
                None => (TurnKind::Normal, Vec::new()),
            };
        let proj = tl
            .and_then(|tl| {
                substrate
                    .projection_events_blob(tl, TurnIndex(t.turn_index))
                    .ok()
                    .flatten()
            })
            .map(|b| b.to_vec());
        turns.push(TurnRec {
            id,
            decl: t.clone(),
            chunk_locs: entry
                .chunks
                .values()
                .map(|l| (l.offset, l.record_size))
                .collect(),
            tokens_loc: entry.tokens.map(|l| (l.offset, l.record_size)),
            kind,
            children,
            proj,
        });
    }
    drop(substrate);
    turns.sort_by_key(|t| first_seen.get(&t.id).copied().unwrap_or(u64::MAX));

    if turns.is_empty() {
        println!("(no turn streams matching that filter)");
        return Ok(());
    }

    let role_name = |r: u8| match r {
        0 => "sys",
        1 => "user",
        2 => "asst",
        _ => "?",
    };
    let kind_str = |k: TurnKind, ch: &[u32]| match k {
        TurnKind::Normal => "NORMAL".to_string(),
        TurnKind::SummaryOfTurns => format!("SoT ←{ch:?}"),
        TurnKind::SummaryOfSummaries => format!("SoS ←{ch:?}"),
    };

    let mut cur_tl: Option<u64> = None;
    for t in &turns {
        let d = &t.decl;
        if cur_tl != Some(d.timeline_id) {
            cur_tl = Some(d.timeline_id);
            let n = turns
                .iter()
                .filter(|x| x.decl.timeline_id == d.timeline_id)
                .count();
            println!(
                "\n════════ conversation timeline {}  ({} turns) ════════",
                d.timeline_id, n
            );
        }
        let layout = d.layout();
        let ids = match t.tokens_loc {
            Some((off, sz)) => decode_token_ids(&read_record_at(log, off, sz)?.payload)?,
            None => Vec::new(),
        };
        let n_tok = ids.len();
        let mut kv_tok = 0u64;
        for &(off, sz) in &t.chunk_locs {
            kv_tok += read_record_at(log, off, sz)?.header.token_count;
        }
        let blks = d.block_end.saturating_sub(d.block_start);
        let n_chunks = t.chunk_locs.len() as u64;
        let n_layers = if blks > 0 { n_chunks / blks } else { 0 };
        let kv_per_layer = if n_layers > 0 {
            kv_tok / n_layers
        } else {
            kv_tok
        };
        let events = t.proj.as_deref().map(decode_events).unwrap_or_default();

        println!(
            "\n── #{:<3} {:<12} {}  no_think={}  n_tok={} kv/layer={} chunks={}({}blk×{}L) proj={}",
            d.turn_index,
            kind_str(t.kind, &t.children),
            role_name(d.role),
            layout.no_think(),
            n_tok,
            kv_per_layer,
            n_chunks,
            blks,
            n_layers,
            events.len(),
        );
        let user_text = layout.user_text();
        let asst_text = layout.assistant_text().unwrap_or_default();
        let (umax, amax) = if full {
            (usize::MAX, usize::MAX)
        } else {
            (240, 500)
        };
        println!(
            "   user({:>3}): {}",
            user_text.chars().count(),
            trunc(user_text, umax)
        );
        println!(
            "   asst({:>3}): {}",
            asst_text.chars().count(),
            trunc(&asst_text, amax)
        );
        if full {
            for (i, ev) in events.iter().enumerate() {
                print_projection_event(i, ev);
            }
        } else {
            for (i, ev) in events.iter().enumerate() {
                let sel: Vec<String> = ev
                    .selection
                    .turns
                    .iter()
                    .map(|st| {
                        let tag = match st.kind {
                            TurnKind::Normal => "",
                            TurnKind::SummaryOfTurns => "(SoT)",
                            TurnKind::SummaryOfSummaries => "(SoS)",
                        };
                        format!("#{}{tag}", st.index)
                    })
                    .collect();
                println!(
                    "   proj #{i} @tok{} t={:.2}s  mat={}/sub={}  sel=[{}]",
                    ev.start_token,
                    ev.seconds,
                    ev.materialized_tokens,
                    ev.substrate_tokens,
                    sel.join(", ")
                );
            }
        }
    }
    Ok(())
}

/// Combined linear dump of a conversation across every segment. Opens all
/// segments read-only and HOLDS the handles for the whole call, so even as
/// the daemon renames / reclaims them, this reads a stable, complete view of a
/// conversation even while the daemon rotates records between segments underneath
/// us. Crucially each record is walked with its OWN segment id (not
/// `FIRST_SEGMENT`, which the belief-only merge uses), so `entry.tokens` /
/// `entry.chunks` carry the real segment and the on-demand byte reads hit the
/// right file — the fix for "the inspector can't follow mid-file rotations".
///
/// Also VALIDATES every turn's completeness — decl present, KV grid consistent
/// (`n_chunks` a whole multiple of the turn's block span), Tokens present and
/// decodable — and prints a per-turn verdict plus a summary of any problems, so a
/// conversation can be hand-checked end to end.
/// Conversation-metadata keys whose presence means "this timeline's K/V was
/// never going to be on disk".
///
/// **Nothing else on disk can answer this.** A timeline marked
/// `mark_timeline_transient` carries `SequenceResidence::no_cold_persist`, which
/// is in-memory state with no record of its own — so a turn of one lands in the
/// log with a decl, its tokens and a block range, and no `Chunk` records at all.
/// On disk that is byte-for-byte what a turn looks like after a hard kill lost
/// its K/V, and the two have opposite meanings. The marker its creator writes at
/// creation (zend's calibration phase tags each exemplar so a half-finished case
/// is findable on the next load) is the only durable thing that separates them.
///
/// Measured on a live 1,465-conversation store: 3,098 turns reported
/// `MISSING KV`, across 883 timelines, 781 of them a single-turn tool
/// calibration exemplar holding `n_tok=692` and zero chunks — every one of them
/// intentional. The count is the problem, not the noise: real damage is a
/// handful of turns, and it was invisible in a list of three thousand.
///
/// This names zend's key from candle-conversation's own inspector, which is a
/// coupling worth stating: the substrate does not know what a calibration
/// exemplar is, and until the transient mark is itself durable this is where the
/// knowledge has to live. Listed rather than singular so a second producer of
/// deliberately K/V-free conversations can be added beside it.
pub(super) const TRANSIENT_BY_DESIGN_KEYS: [&str; 1] = ["calib"];

/// Whether `timeline` carries any [`TRANSIENT_BY_DESIGN_KEYS`] marker.
pub(super) fn is_transient_by_design(substrate: &Substrate, timeline: TimelineId) -> bool {
    substrate.custom_of(timeline).is_some_and(|custom| {
        TRANSIENT_BY_DESIGN_KEYS
            .iter()
            .any(|key| custom.contains_key(*key))
    })
}

pub(super) fn dump_merged(
    segs: &[(u64, PathBuf, bool)],
    only_timeline: Option<u64>,
    full: bool,
) -> Result<()> {
    // Open every segment read-only (held for the call) and build the merged index
    // via the fast HeaderIndex-anchored recovery — the same path the daemon uses.
    let (mut logs, substrate) = build_merged_substrate(segs);

    struct T {
        decl: TurnDecl,
        tokens_loc: Option<(u64, u64, u64)>,
        n_chunks: u64,
        kv_tok: u64,
        distill: Option<DistillMode>,
        /// Timeline tombstoned — logically deleted, so the compactor reclaims
        /// its content whatever its distill mode. See `dead`, below.
        tombstoned: bool,
        /// Timeline whose K/V was never meant to reach the log, identified by the
        /// durable marker its creator writes. See [`TRANSIENT_BY_DESIGN_KEYS`].
        transient_by_design: bool,
        kind: TurnKind,
        children: Vec<u32>,
        proj: Option<Vec<u8>>,
    }
    let mut turns: Vec<T> = Vec::new();
    for (_id, entry) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &entry.decl else {
            continue;
        };
        if only_timeline.is_some_and(|o| t.timeline_id != o) {
            continue;
        }
        let tl = TimelineId::from_raw(t.timeline_id);
        let (kind, children) =
            match tl.and_then(|tl| substrate.tree_meta_of(tl, TurnIndex(t.turn_index))) {
                Some(m) => (m.kind, m.children.iter().map(|c| c.0).collect()),
                None => (TurnKind::Normal, Vec::new()),
            };
        let proj = tl
            .and_then(|tl| {
                substrate
                    .projection_events_blob(tl, TurnIndex(t.turn_index))
                    .ok()
                    .flatten()
            })
            .map(|b| b.to_vec());
        turns.push(T {
            decl: t.clone(),
            tokens_loc: entry.tokens.map(|l| (l.segment.0, l.offset, l.record_size)),
            // Chunk COUNT and token total come straight from the index — `ChunkLoc`
            // already carries `token_count`, so we never read the chunk records
            // themselves (they are the KV bytes the fast HeaderIndex walk exists to
            // skip; reading them back would re-scan the whole conversation's KV).
            n_chunks: entry.chunks.len() as u64,
            kv_tok: entry.chunks.values().map(|l| l.token_count).sum(),
            // Distill mode: a distilled turn intentionally sheds tokens
            // (ProvenanceOnly) or KV (TextOnly), so it must be EXEMPT from the
            // missing-record checks (mirrors `integrity::classify_turn`).
            distill: tl.and_then(|tl| substrate.distill_mode(tl)),
            tombstoned: tl.is_some_and(|tl| substrate.tombstoned_timelines().contains(&tl)),
            transient_by_design: tl.is_some_and(|tl| is_transient_by_design(&substrate, tl)),
            kind,
            children,
            proj,
        });
    }
    drop(substrate);
    turns.sort_by_key(|t| (t.decl.timeline_id, t.decl.turn_index));
    if turns.is_empty() {
        println!("(no turn streams matching that filter)");
        return Ok(());
    }

    let role_name = |r: u8| match r {
        0 => "sys",
        1 => "user",
        2 => "asst",
        _ => "?",
    };
    let kind_str = |k: TurnKind, ch: &[u32]| match k {
        TurnKind::Normal => "NORMAL".to_string(),
        TurnKind::SummaryOfTurns => format!("SoT ←{ch:?}"),
        TurnKind::SummaryOfSummaries => format!("SoS ←{ch:?}"),
    };
    // Expected per-turn KV layer count: every turn of a conversation seals the
    // same L layers, so the MAX observed `n_chunks / blks` across the turns IS the
    // model's layer count — a turn short of it dropped a whole layer's chunks
    // (which `n_chunks % blks == 0` alone would miss).
    let blks_of = |t: &T| t.decl.block_end.saturating_sub(t.decl.block_start);
    let expected_layers = turns
        .iter()
        .filter(|t| blks_of(t) > 0)
        .map(|t| t.n_chunks / blks_of(t))
        .max()
        .unwrap_or(0);
    let mut n_ok = 0usize;
    let mut problems: Vec<String> = Vec::new();
    let mut cur_tl: Option<u64> = None;
    for t in &turns {
        let d = &t.decl;
        if cur_tl != Some(d.timeline_id) {
            cur_tl = Some(d.timeline_id);
            let n = turns
                .iter()
                .filter(|x| x.decl.timeline_id == d.timeline_id)
                .count();
            println!(
                "\n════════ conversation timeline {}  ({} turns) ════════",
                d.timeline_id, n
            );
        }
        let layout = d.layout();
        // Tokens: read from the held segment handle. A read error is a PER-TURN
        // problem, never a fatal abort of the whole validation (so one torn record
        // can't hide the state of every other turn).
        let (ids, tokens_unreadable) = match t.tokens_loc {
            Some((seg, off, sz)) => {
                match logs.get_mut(&seg).map(|log| read_record_at(log, off, sz)) {
                    Some(Ok(rec)) => (
                        Some(decode_token_ids(&rec.payload).unwrap_or_default()),
                        false,
                    ),
                    Some(Err(_)) | None => (None, true),
                }
            }
            None => (None, false),
        };
        let n_tok = ids.as_ref().map(|v| v.len()).unwrap_or(0);
        let blks = d.block_end.saturating_sub(d.block_start);
        let n_chunks = t.n_chunks;
        let n_layers = if blks > 0 { n_chunks / blks } else { 0 };
        let distilled = t.distill.is_some();
        // **Content the compactor was entitled to reclaim is not missing — it is
        // gone on purpose.** This mirrors the retention rule in
        // `persistence::compaction`, which is the authority on what a turn is
        // still supposed to hold:
        //
        // ```
        // let keep_chunks = !turn_dead && distill.is_none();
        // let keep_tokens = !turn_dead && distill != Some(DistillMode::ProvenanceOnly);
        // ```
        //
        // Both halves matter, and only the distill half was checked here. The
        // provenance corpus is archived, distilled `ProvenanceOnly` **and then
        // tombstoned** so it leaves the live gather while its `WideQSig`s keep
        // answering the belief scan — and a timeline can reach the same
        // content-free end state through the tombstone alone. Measured on a
        // healthy 35 GB store: 3,009 of 3,586 turns reported `MISSING KV` while
        // `validate` said CLEAN and the daemon's own reload said
        // `skipped_corrupt=0 repaired_integrity=0`. Every one was a calibration
        // exemplar whose content had been legitimately reclaimed.
        //
        // That volume is not merely noise — it is what hides the real thing. The
        // same store held SIX `repo_map` turns that genuinely lost their K/V to
        // a hard kill mid-ingest, and they were indistinguishable in a list of
        // three thousand.
        let dead = t.tombstoned;
        let mut issues: Vec<String> = Vec::new();
        if tokens_unreadable {
            issues.push("TOKENS UNREADABLE".into());
        }
        if blks > 0 && !distilled && !dead {
            if t.tokens_loc.is_none() {
                issues.push("MISSING TOKENS".into());
            } else if !tokens_unreadable && n_tok == 0 {
                issues.push("EMPTY TOKENS".into());
            }
            if n_chunks == 0 {
                // **The exemption covers the K/V only, not the tokens above.** A
                // transient timeline sheds its K/V by design and keeps its text;
                // a turn of one that has lost its tokens as well is real damage
                // and is still reported.
                if !t.transient_by_design {
                    issues.push("MISSING KV".into());
                }
            } else if n_chunks % blks != 0 {
                issues.push(format!(
                    "KV GRID INCONSISTENT ({n_chunks} chunks / {blks} blocks)"
                ));
            } else if expected_layers > 0 && n_layers != expected_layers {
                issues.push(format!(
                    "KV INCOMPLETE ({n_layers}/{expected_layers} layers)"
                ));
            }
        }
        let verdict = if issues.is_empty() {
            n_ok += 1;
            // Name the exemption rather than printing a bare OK: a turn holding
            // no content because it was reclaimed reads identically to one that
            // never lost anything, and the difference is the whole question when
            // hunting for damage.
            match (t.distill, dead, t.transient_by_design && n_chunks == 0) {
                (Some(m), true, _) => format!("OK (distilled {m:?}, tombstoned)"),
                (Some(m), false, _) => format!("OK (distilled {m:?})"),
                (None, true, _) => "OK (tombstoned)".to_string(),
                (None, false, true) => "OK (transient: no K/V by design)".to_string(),
                (None, false, false) => "OK".to_string(),
            }
        } else {
            problems.push(format!(
                "timeline {} turn {}: {}",
                d.timeline_id,
                d.turn_index,
                issues.join(", ")
            ));
            format!("PROBLEM → {}", issues.join(", "))
        };
        let kv_tok = t.kv_tok;
        let kv_per_layer = if n_layers > 0 {
            kv_tok / n_layers
        } else {
            kv_tok
        };
        let events = t.proj.as_deref().map(decode_events).unwrap_or_default();
        println!(
            "\n── #{:<3} {:<12} {}  n_tok={} kv/layer={} chunks={}({}blk×{}L) proj={} → {}",
            d.turn_index,
            kind_str(t.kind, &t.children),
            role_name(d.role),
            n_tok,
            kv_per_layer,
            n_chunks,
            blks,
            n_layers,
            events.len(),
            verdict,
        );
        let user_text = layout.user_text();
        let asst_text = layout.assistant_text().unwrap_or_default();
        let (umax, amax) = if full {
            (usize::MAX, usize::MAX)
        } else {
            (240, 500)
        };
        println!(
            "   user({:>3}): {}",
            user_text.chars().count(),
            trunc(user_text, umax)
        );
        println!(
            "   asst({:>3}): {}",
            asst_text.chars().count(),
            trunc(&asst_text, amax)
        );
    }
    println!("\n════════ VALIDATION SUMMARY ════════");
    println!(
        "turns={}  OK={}  problems={}",
        turns.len(),
        n_ok,
        problems.len()
    );
    for p in &problems {
        println!("  ✗ {p}");
    }
    Ok(())
}
