//! views across every segment: chunk couplings and orphan streams.
//!
//! Views that open every segment of a directory store at once
//! (`build_merged_substrate`): `couplings` follows each turn's chunk records,
//! and `orphans` reports chunk streams no turn owns.

use super::*;

/// Open every segment read-only — HELD open for the returned handles' lifetime
/// (append-only + a held handle = a stable read even as the daemon renames /
/// reclaims segments underneath us) — and build the merged substrate index via the
/// FAST index-anchored recovery (`recover_with_sink`: each segment's `HeaderIndex`
/// chain backward + the tail forward, the same path the daemon reconstructs with;
/// it validates the chain and falls back to a full walk on a torn one). Each record
/// is walked under its OWN segment id, so `entry.tokens` / `entry.chunks` carry the
/// real segment and later byte reads hit the right file. The returned `logs` map is
/// how callers resolve those bytes across rotations.
/// Decode every `TurnCoupling` across the store and group the links by
/// timeline. See [`Cmd::Couplings`].
pub(super) fn couplings(segs: &[(u64, PathBuf, bool)], tag: Option<&str>, all: bool) -> Result<()> {
    // Links first, from a raw walk: a coupling's timeline is in its payload and
    // its `stream_id` is zero, so the substrate index cannot find them.
    let mut links: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
    let mut total = 0u64;
    let mut undecodable = 0u64;
    for (id, path, _) in segs {
        let mut log = match LogFile::open_read_only(path) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("warn: segment {id} open failed (skipping): {e}");
                continue;
            }
        };
        walker::walk(&mut log, SegmentId(*id), SUPERBLOCK_SIZE, |e| {
            if e.record.header.record_type != RecordType::TurnCoupling {
                return;
            }
            total += 1;
            match TurnCouplingPayload::decode(&e.record.payload) {
                Ok(p) => {
                    links.entry(p.timeline_id).or_default().insert(p.from_turn);
                }
                Err(_) => undecodable += 1,
            }
        })?;
    }

    // Then the turns, so each timeline's links can be read against the turns
    // that exist and the tags that say what kind of timeline it is.
    let (_logs, substrate) = build_merged_substrate(segs);
    let mut tags_of: BTreeMap<u64, Vec<String>> = BTreeMap::new();
    let mut turns_of: BTreeMap<u64, BTreeSet<u32>> = BTreeMap::new();
    for (_sid, entry) in substrate.all_streams() {
        let Some(StreamDecl::Turn(t)) = &entry.decl else {
            continue;
        };
        turns_of
            .entry(t.timeline_id)
            .or_default()
            .insert(t.turn_index);
        let e = tags_of.entry(t.timeline_id).or_default();
        if e.is_empty() {
            *e = t.tags.clone();
        }
    }

    println!("TurnCoupling records : {total}");
    println!("  timelines linked   : {}", links.len());
    if undecodable > 0 {
        println!("  UNDECODABLE        : {undecodable}");
    }

    let mut shown = 0usize;
    let mut uncoupled_tail = 0usize;
    let mut rows = 0usize;
    for (tl, from) in &links {
        let tags = tags_of.get(tl).cloned().unwrap_or_default();
        if let Some(t) = tag {
            if !tags.iter().any(|x| x.contains(t)) {
                continue;
            }
        }
        rows += 1;
        let turns = turns_of.get(tl).cloned().unwrap_or_default();
        let last = turns.iter().next_back().copied();
        // A chain couples every turn but its last, so the last turn should be
        // the one NOT named as a `from_turn`.
        let tail_ok = last.is_some_and(|l| !from.contains(&l));
        if !tail_ok {
            uncoupled_tail += 1;
        }
        if all || shown < 12 {
            shown += 1;
            println!(
                "  tl={tl}  turns={:?}  from_turn={:?}{}  tags={:?}",
                turns.iter().copied().collect::<Vec<_>>(),
                from.iter().copied().collect::<Vec<_>>(),
                if tail_ok {
                    ""
                } else {
                    "  ← LAST TURN IS COUPLED"
                },
                tags
            );
        }
    }
    if !all && rows > shown {
        println!("  … {} more timeline(s) — pass --all", rows - shown);
    }
    println!("  timelines shown    : {rows}");
    if uncoupled_tail > 0 {
        println!(
            "  timelines whose LAST turn is itself coupled: {uncoupled_tail} \
             (a chain couples every turn but its last)"
        );
    }

    // Timelines with turns and tags but no links at all — an ingest chain must
    // have them, so their absence is the interesting case.
    let mut unlinked: Vec<u64> = turns_of
        .keys()
        .filter(|tl| !links.contains_key(tl))
        .filter(|tl| {
            tag.is_none_or(|t| {
                tags_of
                    .get(tl)
                    .is_some_and(|tags| tags.iter().any(|x| x.contains(t)))
            })
        })
        .copied()
        .collect();
    unlinked.sort_unstable();
    println!("  timelines with turns but NO coupling: {}", unlinked.len());
    for tl in unlinked.iter().take(if all { unlinked.len() } else { 8 }) {
        println!(
            "      tl={tl}  turns={:?}  tags={:?}",
            turns_of
                .get(tl)
                .map(|s| s.iter().copied().collect::<Vec<_>>())
                .unwrap_or_default(),
            tags_of.get(tl).cloned().unwrap_or_default()
        );
    }
    Ok(())
}

pub(super) fn build_merged_substrate(
    segs: &[(u64, PathBuf, bool)],
) -> (std::collections::HashMap<u64, LogFile>, Substrate) {
    let mut logs: std::collections::HashMap<u64, LogFile> = std::collections::HashMap::new();
    for (id, path, _) in segs {
        match LogFile::open_read_only(path) {
            Ok(l) => {
                logs.insert(*id, l);
            }
            Err(e) => eprintln!("warn: segment {id} open failed (skipping): {e}"),
        }
    }
    let mut substrate = Substrate::new();
    for (id, _, _) in segs {
        let Some(log) = logs.get_mut(id) else {
            continue;
        };
        let hint = log.superblock().last_index;
        if let Err(e) = recovery::recover_with_sink(log, SegmentId(*id), hint, |ent| {
            substrate.apply_walker_entry(ent);
        }) {
            eprintln!("warn: segment {id} recovery failed (skipping): {e}");
        }
    }
    (logs, substrate)
}

/// Report the substrate's **orphan chunk streams** — streams carrying KV `Chunk`
/// records but NO `StreamDecl` (the daemon's `orphan_chunk_streams`, unreconstructable
/// on reload). For each: whether it still carries `Tokens` / `WideQSig` /
/// `ProjectionEvents` (a real turn that lost only its decl) or none (bare scratch —
/// a tombstoned code_read scope fork). And the safety check: whether any orphan chunk
/// record shares its on-disk `(segment, offset)` with a LIVE (decl-bearing) turn —
/// **zero overlap proves reclaiming orphans frees only dead KV, never live data.**
pub(super) fn orphans(segs: &[(u64, PathBuf, bool)]) -> Result<()> {
    let (_logs, substrate) = build_merged_substrate(segs);

    // Locations any live (decl-bearing) turn's chunks reference.
    let mut live_locs: std::collections::HashSet<(u64, u64)> = std::collections::HashSet::new();
    for (_sid, entry) in substrate.all_streams() {
        if entry.decl.is_some() {
            for loc in entry.chunks.values() {
                live_locs.insert((loc.segment.0, loc.offset));
            }
        }
    }

    let mut streams = 0usize;
    let mut chunk_records = 0u64;
    let mut shared_with_live = 0u64;
    let mut sample: Vec<(u64, usize, u64, bool, bool, bool)> = Vec::new();
    for (sid, entry) in substrate.all_streams() {
        if entry.decl.is_some() || entry.chunks.is_empty() {
            continue;
        }
        streams += 1;
        chunk_records += entry.chunks.len() as u64;
        for loc in entry.chunks.values() {
            if live_locs.contains(&(loc.segment.0, loc.offset)) {
                shared_with_live += 1;
            }
        }
        if sample.len() < 16 {
            let toks: u64 = entry.chunks.values().map(|l| l.token_count).sum();
            sample.push((
                sid.0,
                entry.chunks.len(),
                toks,
                entry.tokens.is_some(),
                entry.wide_q_sigs.is_some(),
                entry.projection_events.is_some(),
            ));
        }
    }

    println!("orphan chunk streams: {streams}  chunk records: {chunk_records}");
    println!(
        "safety: orphan chunk records sharing a location with a LIVE turn: {shared_with_live} \
         (0 ⇒ reclaiming orphans frees only dead KV, never live data)"
    );
    for (sid, nch, toks, has_tok, has_sig, has_proj) in &sample {
        println!(
            "  stream=0x{sid:016x} chunks={nch} tokens={toks} \
             tokens_rec={has_tok} sig={has_sig} proj={has_proj}"
        );
    }
    Ok(())
}
