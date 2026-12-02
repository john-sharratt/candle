//! building the metadata substrate from a log and the small helpers every view shares.
//!
//! What every view starts from: `build_substrate` and `build_substrate_merged`
//! rebuild the metadata substrate from one log or every segment, reading only
//! the payloads the walk needs; `load_log_tokenizer` loads the log's own
//! tokenizer; and the shared helpers — record type indexes, the manifest,
//! signature and event bytes, payload rendering and stream ids.

use super::*;

/// Load the tokenizer embedded in the log's `Tokenizer` record. Returns
/// `Ok(None)` when the log has no such record — the substrate is then
/// opaque to text decoding and the caller should fall back to `--ids`.
/// The segmented store's directory, set in `main` when the target is a `substrate`
/// dir. Lets [`load_log_tokenizer`] fall back to sibling segments: the `Tokenizer`
/// record is a singleton written ONCE at engine init (deduped by SHA), so on a
/// segmented store it lives in an early sealed segment — NOT the active segment a
/// single-segment view opens. Without this, `tokens`/`turns`/`tree` couldn't
/// decode text against a multi-segment store even though the tokenizer is present.
pub(super) static TOKENIZER_DIR: std::sync::OnceLock<PathBuf> = std::sync::OnceLock::new();

pub(super) fn load_log_tokenizer(log: &mut LogFile) -> Result<Option<Tokenizer>> {
    let manifest = build_manifest(log)?;
    if let Some(loc) = manifest.tokenizer {
        let rec = read_record_at(log, loc.offset, loc.record_size)?;
        let tok = Tokenizer::from_bytes(&rec.payload)
            .map_err(|e| anyhow::anyhow!("load tokenizer from Tokenizer record: {e}"))?;
        return Ok(Some(tok));
    }
    // The active segment carries no Tokenizer record — scan sibling segments
    // (earliest first: the singleton lives in the earliest live segment, so this
    // finds it on the first hit and doesn't walk the whole store).
    if let Some(dir) = TOKENIZER_DIR.get() {
        for (_, path, _) in enumerate_segments(dir)? {
            let mut seg = LogFile::open_read_only(&path)?;
            let m = build_manifest(&mut seg)?;
            if let Some(loc) = m.tokenizer {
                let rec = read_record_at(&mut seg, loc.offset, loc.record_size)?;
                let tok = Tokenizer::from_bytes(&rec.payload)
                    .map_err(|e| anyhow::anyhow!("load tokenizer from Tokenizer record: {e}"))?;
                return Ok(Some(tok));
            }
        }
    }
    Ok(None)
}

pub(super) fn meta(log: &mut LogFile) -> Result<()> {
    let manifest = build_manifest(log)?;
    print_singleton(
        log,
        "model key",
        manifest.model_key.map(|l| (l.offset, l.record_size)),
    )?;
    print_singleton(
        log,
        "template",
        manifest.template.map(|l| (l.offset, l.record_size)),
    )?;
    // Tokenizer bytes are embedded as the record payload — the log is
    // self-contained.
    match manifest.tokenizer {
        None => println!("tokenizer   (none)"),
        Some(l) => println!("tokenizer   record {} bytes (embedded)", l.payload_len),
    }
    Ok(())
}

pub(super) fn recover_view(log: &mut LogFile) -> Result<()> {
    // The same chain-first recovery the production open path runs —
    // the header-index chain when the superblock hint validates, the
    // filtered forward walk otherwise.
    let hint = log.superblock().last_index;
    let mut substrate = Substrate::new();
    let recovered = recovery::recover_with_sink(log, FIRST_SEGMENT, hint, |e| {
        substrate.apply_walker_entry(e)
    })?;
    let (turns, sections) = stream_kind_counts(&substrate);
    println!(
        "recovers to: {} streams ({turns} turn, {sections} section), tail offset {}, torn-tail={}",
        substrate.all_streams().count(),
        recovered.tail_offset,
        recovered.torn,
    );
    println!(
        "path: {}  (un-indexed tail digests: {})",
        match recovered.last_index {
            Some((off, size)) => format!("header-index chain (hint offset {off}, size {size})"),
            None => "full forward walk (no usable index chain)".to_string(),
        },
        recovered.tail_digests.len(),
    );
    Ok(())
}

// ── Helpers ───────────────────────────────────────────────────────────────────

/// Every record type, in discriminant order. A type missing here is counted but
/// never printed, so a segment's histogram then sums to less than the segment.
pub(super) const ALL_TYPES: [RecordType; 30] = [
    RecordType::ModelKey,
    RecordType::Template,
    RecordType::StreamDecl,
    RecordType::Chunk,
    RecordType::Tokens,
    RecordType::Commit,
    RecordType::Tokenizer,
    RecordType::Label,
    RecordType::ConvState,
    RecordType::TreeMetadata,
    RecordType::DebugId,
    RecordType::Tombstone,
    RecordType::ProjectionEvents,
    RecordType::Distilled,
    RecordType::WideQSig,
    RecordType::HeaderIndex,
    RecordType::TurnCoupling,
    RecordType::Snapshot,
    RecordType::BranchCheckpoint,
    RecordType::Npc,
    RecordType::TurnIndexPage,
    RecordType::SectionTombstone,
    RecordType::VfsEvent,
    RecordType::VfsTombstone,
    RecordType::CustomObject,
    RecordType::Replica,
    RecordType::Blob,
    RecordType::Rebase,
    RecordType::Deleted,
    RecordType::Unknown,
];

pub(super) fn type_index(rt: RecordType) -> usize {
    rt as usize - 1
}

pub(super) fn build_manifest(log: &mut LogFile) -> Result<Manifest> {
    Ok(Manifest::build_from_walk(log, SUPERBLOCK_SIZE)?.0)
}

/// Rebuild the in-RAM substrate from the log — the authoritative per-stream
/// index. The manifest only carries singleton offsets (model spec, template,
/// tokenizer); streams, chunks, tokens, and signatures live in the
/// substrate, populated by the same walker pass `open_in_with_substrate`
/// uses.
/// `e`'s wide-Q signature window bytes, read back through `substrate`.
pub(super) fn sig_bytes(substrate: &Substrate, e: &StreamRuntime) -> Option<Arc<[u8]>> {
    let value = e.wide_q_sigs.as_ref()?;
    substrate.located_bytes(value, e.ids.wide_q_sigs).ok()
}

/// `e`'s projection-events bytes, read back through `substrate`.
pub(super) fn events_bytes(substrate: &Substrate, e: &StreamRuntime) -> Option<Arc<[u8]>> {
    let value = e.projection_events.as_ref()?;
    substrate.located_bytes(value, e.ids.projection_events).ok()
}

/// The single-file log the inspector was pointed at — where
/// [`build_substrate`]'s substrate reads stored bytes back from.
pub(super) static INSPECT_LOG: OnceLock<PathBuf> = OnceLock::new();

/// Whether the metadata walk reads a record's payload: not for anything the
/// substrate keeps by location — KV chunks, token blobs, snapshots, index
/// pages, signature windows and projection events — nor for header indexes.
/// The inspector reads those payloads on demand.
pub(super) fn walk_reads_payload(rt: RecordType) -> bool {
    !matches!(
        rt,
        RecordType::Chunk
            | RecordType::Tokens
            | RecordType::Snapshot
            | RecordType::HeaderIndex
            | RecordType::TurnIndexPage
            | RecordType::WideQSig
            | RecordType::ProjectionEvents
    )
}

/// Merged metadata substrate across every segment of a directory store, in
/// ascending id order so cross-segment last-writer-wins resolves exactly as the
/// daemon's reload does. Each segment is walked under its own id, so every
/// location names the file that holds it, and stored bytes are read back from
/// the store's segment directory.
pub(super) fn build_substrate_merged(segs: &[(u64, PathBuf, bool)]) -> Result<Substrate> {
    let mut substrate = Substrate::new();
    if let Some(dir) = segs.first().and_then(|(_, p, _)| p.parent()) {
        substrate
            .payloads()
            .set_reader(Arc::new(SealedReader::offline(dir.to_path_buf())));
    }
    for (id, path, _) in segs {
        let mut log = LogFile::open_read_only(path)?;
        let (entries, _) = walker::collect_filtered(
            &mut log,
            SegmentId(*id),
            SUPERBLOCK_SIZE,
            walk_reads_payload,
        )?;
        for e in &entries {
            substrate.apply_walker_entry(e);
        }
        eprintln!("walked seg {id} ({} records)", entries.len());
    }
    Ok(substrate)
}

/// The metadata substrate of one single-file log. Fast: payloads the
/// substrate keeps by location are not read ([`walk_reads_payload`]) — reading
/// them would scan the whole multi-GB log for nothing, the single biggest cost
/// in every command — and are read back from the same file on demand.
pub(super) fn build_substrate(log: &mut LogFile) -> Result<Substrate> {
    let mut substrate = Substrate::new();
    if let Some(path) = INSPECT_LOG.get() {
        let reader = LogFile::open_read_only(path)?;
        substrate
            .payloads()
            .set_reader(Arc::new(LogFileReader::new(reader)));
    }
    let (entries, _) =
        walker::collect_filtered(log, FIRST_SEGMENT, SUPERBLOCK_SIZE, walk_reads_payload)?;
    for e in &entries {
        substrate.apply_walker_entry(e);
    }
    Ok(substrate)
}

pub(super) fn stream_kind_counts(substrate: &Substrate) -> (usize, usize) {
    let mut turns = 0;
    let mut sections = 0;
    for (_, s) in substrate.all_streams() {
        match &s.decl {
            Some(StreamDecl::Turn(_)) => turns += 1,
            Some(StreamDecl::PromptSection(_)) => sections += 1,
            None => {}
        }
    }
    (turns, sections)
}

pub(super) fn print_singleton(
    log: &mut LogFile,
    label: &str,
    loc: Option<(u64, u64)>,
) -> Result<()> {
    match loc {
        None => println!("{label:<11} (none)"),
        Some((off, size)) => {
            let rec = read_record_at(log, off, size)?;
            println!("{label:<11} {} bytes", rec.payload.len());
            println!("            {}", payload_render(&rec));
        }
    }
    Ok(())
}

/// Render a payload as UTF-8 when it is printable, otherwise as a hex preview.
pub(super) fn payload_render(rec: &Record) -> String {
    match std::str::from_utf8(&rec.payload) {
        Ok(s) if s.chars().all(|c| !c.is_control() || c == '\n' || c == '\t') => s.to_string(),
        _ => hex_preview(&rec.payload, 48),
    }
}

pub(super) fn hex_preview(bytes: &[u8], max: usize) -> String {
    let shown: Vec<String> = bytes.iter().take(max).map(|b| format!("{b:02x}")).collect();
    let mut s = shown.join(" ");
    if bytes.len() > max {
        s.push_str(&format!(" … (+{} more)", bytes.len() - max));
    }
    s
}

pub(super) fn stream_hex(id: u64) -> String {
    if id == 0 {
        "0".to_string()
    } else {
        format!("0x{id:016x}")
    }
}

pub(super) fn parse_stream_id(s: &str) -> Result<StreamId> {
    let raw = if let Some(hex) = s.strip_prefix("0x").or_else(|| s.strip_prefix("0X")) {
        u64::from_str_radix(hex, 16)
    } else {
        s.parse::<u64>()
    }
    .with_context(|| format!("invalid stream id '{s}' (use decimal or 0x-hex)"))?;
    Ok(StreamId(raw))
}

pub(super) fn present(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "no"
    }
}

pub(super) fn compaction_hint(ratio: f32) -> &'static str {
    if ratio >= 0.5 {
        "(compaction would reclaim significant space)"
    } else {
        ""
    }
}
