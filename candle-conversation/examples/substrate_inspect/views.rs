//! the summary, headers, streams, chunks, sections and tokens views.
//!
//! The inspector's plain views of a log: `summary`, `headers` with each
//! record's identity, `streams` with each stream's first offset and wide-Q
//! summary, `chunks` with their format distribution, `sections` grouped by name
//! with content address and KV fingerprint, and `tokens` decoded.

use super::*;
use candle_conversation::provenance::sig_v2::record::SIGNS_AT;
use candle_conversation::provenance::sig_v2::{decode_records, SIG_BYTES};

// ── Views ───────────────────────────────────────────────────────────────────

pub(super) fn summary(path: &std::path::Path, log: &mut LogFile) -> Result<()> {
    let file_len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let sb = log.superblock();
    // Header-only walk — the histogram and the dead-byte accounting need
    // no payload bytes.
    let (entries, _) = walker::collect_filtered(log, FIRST_SEGMENT, SUPERBLOCK_SIZE, |_| false)?;

    // Record-type histogram. `type_index` maps each discriminant to
    // `rt as usize - 1`, so `Unknown` (the highest discriminant) maps to the
    // largest index; sizing off it keeps the array in step as record types are
    // added without re-counting by hand.
    let mut counts = [0usize; RecordType::Unknown as usize];
    // Each type's bytes beside its count: a segment's size is a few large
    // types (Chunk, Snapshot), and a count alone cannot say which.
    let mut type_bytes = [0u64; RecordType::Unknown as usize];
    let mut payload_bytes = 0u64;
    let mut record_bytes = 0u64;
    let mut acc = RecordAccounting::new();
    for e in &entries {
        counts[type_index(e.record.header.record_type)] += 1;
        type_bytes[type_index(e.record.header.record_type)] += e.size;
        payload_bytes += e.record.header.payload_len;
        record_bytes += e.size;
        acc.record(&e.record.header, &e.record.payload, e.size);
    }

    let manifest = build_manifest(log)?;
    let substrate = build_substrate(log)?;
    let (turns, sections) = stream_kind_counts(&substrate);
    let live_chunks: usize = substrate.all_streams().map(|(_, s)| s.chunks.len()).sum();
    // The same dead-byte measure the daemon's auto-compaction trigger
    // polls: superseded last-writer-wins records + tombstoned streams.
    let dead_bytes = acc.dead_bytes() + substrate.tombstoned_stream_bytes();
    let dead = if record_bytes == 0 {
        0.0
    } else {
        dead_bytes as f32 / record_bytes as f32
    };

    println!("file              {}", path.display());
    println!(
        "size              {file_len} bytes ({} KiB)",
        file_len / 1024
    );
    println!("format version    {}", sb.format_version);
    println!();
    println!(
        "records           {} ({} payload bytes)",
        entries.len(),
        payload_bytes
    );
    for rt in ALL_TYPES {
        let n = counts[type_index(rt)];
        if n > 0 {
            println!(
                "  {:<16} {n:>8}  {:>10.1} MiB",
                format!("{rt:?}"),
                type_bytes[type_index(rt)] as f64 / 1_048_576.0
            );
        }
    }
    println!();
    println!(
        "streams           {} ({turns} turn, {sections} prompt-section)",
        substrate.all_streams().count()
    );
    println!("live chunks       {live_chunks}");
    println!(
        "model key         {}",
        present(manifest.model_key.is_some())
    );
    println!("template          {}", present(manifest.template.is_some()));
    println!(
        "tokenizer         {}",
        match manifest.tokenizer {
            Some(l) => format!(
                "embedded ({:.1} MB record payload)",
                l.payload_len as f64 / 1_048_576.0
            ),
            None => "no".to_string(),
        }
    );
    println!(
        "dead-byte ratio   {:.1}% {}",
        dead * 100.0,
        compaction_hint(dead)
    );
    Ok(())
}

pub(super) fn headers(log: &mut LogFile) -> Result<()> {
    let (entries, outcome) = walker::collect(log, FIRST_SEGMENT, SUPERBLOCK_SIZE)?;
    println!(
        "{:>5}  {:>10}  {:<11}  {:>18}  {:>7}  {:>4}  {:>7}  {:>9}  identity",
        "#", "offset", "type", "stream_id", "chunk", "fmt", "tokens", "payload"
    );
    for (i, e) in entries.iter().enumerate() {
        let h = &e.record.header;
        println!(
            "{i:>5}  {:>10}  {:<11}  {:>18}  {:>7}  {:>4}  {:>7}  {:>9}  {}",
            e.offset,
            format!("{:?}", h.record_type),
            stream_hex(h.stream_id),
            h.chunk_index,
            h.format,
            h.token_count,
            h.payload_len,
            identity_text(&h.identity()),
        );
    }
    println!("\n{} records walked", outcome.records);
    Ok(())
}

/// A record's identity as `origin/oseq@gen.epoch.hlc` — the order two records
/// competing for one key are ranked by is `(gen, epoch, hlc, origin)` — with a
/// generation written while cut off shown as `detached`, since its raw value
/// ranks it above every generation the group can mint.
pub(super) fn identity_text(id: &RecordIdentity) -> String {
    if id.is_none() {
        return "-".into();
    }
    let gen = if id.gen == GEN_DETACHED {
        "detached".to_string()
    } else {
        id.gen.to_string()
    };
    format!("{:x}/{}@{gen}.{}.{}", id.origin, id.oseq, id.epoch, id.hlc)
}

/// Summarise a turn's stored signature history for the stream listing:
/// `wsig=<tokens>tok pop=<mean set sign bits>/<sign bits>`. The mean popcount
/// should sit near half the sign bits — that's the signal the signs are real.
pub(super) fn wide_sig_summary(bytes: Option<&[u8]>) -> String {
    match bytes {
        None => "wsig=n".to_string(),
        Some(b) => match decode_records(b) {
            Ok(w) if !w.is_empty() => {
                let toks = w.len();
                let total_bits = (SIG_BYTES - SIGNS_AT) * 8;
                let mean_pop = w
                    .iter()
                    .map(|s| {
                        s.0[SIGNS_AT..]
                            .iter()
                            .map(|b| b.count_ones() as f64)
                            .sum::<f64>()
                    })
                    .sum::<f64>()
                    / toks as f64;
                format!("wsig={toks}tok pop={mean_pop:.0}/{total_bits}")
            }
            _ => "wsig=bad".to_string(),
        },
    }
}

pub(super) fn streams(log: &mut LogFile) -> Result<()> {
    let substrate = build_substrate(log)?;
    let mut streams: Vec<(StreamId, &StreamRuntime)> = substrate.all_streams().collect();
    if streams.is_empty() {
        println!("(no streams)");
        return Ok(());
    }
    // The substrate's stream map is keyed by the stream-id hash, which is
    // unrelated to time. Order by append order instead — the offset of each
    // stream's first record in the log — so the listing reads oldest-first.
    let first_seen = first_seen_offsets(log)?;
    streams.sort_by_key(|(id, _)| first_seen.get(id).copied().unwrap_or(u64::MAX));

    for (n, (id, entry)) in streams.into_iter().enumerate() {
        let tok = if entry.tokens.is_some() { "y" } else { "n" };
        let wsig = wide_sig_summary(sig_bytes(&substrate, entry).as_deref());
        let detail = match &entry.decl {
            Some(StreamDecl::Turn(t)) => {
                let no_think = t.layout().no_think();
                format!(
                    "exchange  idx={} chunks={} tok={} {}  no_think={}  conv={}  tags={:?}",
                    t.turn_index,
                    entry.chunks.len(),
                    tok,
                    wsig,
                    no_think,
                    t.timeline_id,
                    t.tags,
                )
            }
            Some(StreamDecl::PromptSection(s)) => format!(
                "section \"{}\"  chunks={} tok={}",
                s.debug_name,
                entry.chunks.len(),
                tok,
            ),
            None => format!("(no decl)  chunks={}", entry.chunks.len()),
        };
        println!("[{n}] {}  {detail}", stream_hex(id.0));
    }
    Ok(())
}

/// The log offset where each stream's first record appears. Since the walker
/// returns records in ascending offset (append) order, the first occurrence
/// of a `stream_id` is its creation point — the chronological key.
pub(super) fn first_seen_offsets(
    log: &mut LogFile,
) -> Result<std::collections::HashMap<StreamId, u64>> {
    // Headers only — first_seen needs each record's `(stream_id, offset)`, never
    // its payload, so skip every payload read.
    let (entries, _) = walker::collect_filtered(log, FIRST_SEGMENT, SUPERBLOCK_SIZE, |_| false)?;
    let mut first = std::collections::HashMap::new();
    for e in &entries {
        let sid = e.record.header.stream_id;
        if sid != 0 {
            first.entry(StreamId(sid)).or_insert(e.offset);
        }
    }
    Ok(first)
}

pub(super) fn chunks(log: &mut LogFile, stream_id: StreamId, preview: usize) -> Result<()> {
    let substrate = build_substrate(log)?;
    let entry = substrate
        .stream_of(stream_id)
        .with_context(|| format!("no stream {} in the log", stream_hex(stream_id.0)))?;
    if entry.chunks.is_empty() {
        println!("stream {} has no chunk records", stream_hex(stream_id.0));
        return Ok(());
    }
    let locs: Vec<(u64, u64)> = entry
        .chunks
        .values()
        .map(|l| (l.offset, l.record_size))
        .collect();
    let n_chunks = locs.len();

    // Accumulate the per-sub-band format distribution across every chunk, plus
    // a few coarse totals — the compressed view of how the turn is quantized.
    let mut k_dist: std::collections::HashMap<u8, usize> = std::collections::HashMap::new();
    let mut v_dist: std::collections::HashMap<u8, usize> = std::collections::HashMap::new();
    let mut total_kv = 0usize;
    let mut sub_bands = 0usize;
    let (mut full, mut partial) = (0usize, 0usize);
    let mut first_kv: Option<Vec<u8>> = None;
    for (i, &(offset, record_size)) in locs.iter().enumerate() {
        let rec = read_record_at(log, offset, record_size)?;
        let p = ChunkPayload::decode(&rec.payload)?;
        if i == 0 {
            sub_bands = p.k_formats.len();
        }
        for &t in &p.k_formats {
            *k_dist.entry(t).or_default() += 1;
        }
        for &t in &p.v_formats {
            *v_dist.entry(t).or_default() += 1;
        }
        total_kv += p.kv_bytes.len();
        if rec.header.token_count >= candle_nn::CHUNK_SIZE as u64 {
            full += 1;
        } else {
            partial += 1;
        }
        if preview > 0 && i == 0 {
            first_kv = Some(p.kv_bytes);
        }
    }

    println!(
        "stream {}  ({n_chunks} chunks, {sub_bands} sub-bands/chunk, {:.1} MB KV)",
        stream_hex(stream_id.0),
        total_kv as f64 / 1_048_576.0,
    );
    println!("  full chunks: {full}   partial-tail chunks: {partial}\n");
    print_fmt_distribution("K format distribution", &k_dist);
    print_fmt_distribution("V format distribution", &v_dist);
    if let Some(kv) = first_kv {
        println!("\nchunk[0] kv: {}", hex_preview(&kv, preview));
    }
    Ok(())
}

/// Print a format-tag → count distribution, most common first, with percent.
pub(super) fn print_fmt_distribution(label: &str, dist: &std::collections::HashMap<u8, usize>) {
    let total: usize = dist.values().sum();
    println!("{label} ({total} sub-bands):");
    let mut rows: Vec<(u8, usize)> = dist.iter().map(|(&t, &c)| (t, c)).collect();
    rows.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
    for (tag, count) in rows {
        let name = KvFormat::from_tag(tag)
            .map(|f| format!("{f:?}"))
            .unwrap_or_else(|| format!("tag{tag}?"));
        let pct = if total > 0 {
            count as f64 / total as f64 * 100.0
        } else {
            0.0
        };
        println!("  {name:<22} {count:>9}  ({pct:>5.1}%)");
    }
}

/// Prompt sections grouped by name, each variant with its content address and a
/// KV fingerprint over its persisted chunks.
///
/// A section-tree's branch variants share a name and `section_hash` (identical
/// tokens) but were sealed under different prefixes, so they differ in
/// `prefix_hash` — and therefore in their actual K/V.  This view proves that
/// straight from the persisted bytes: it reads every variant's chunk records and
/// hashes the quantized `kv_bytes`, then flags whether the branches' content
/// matches while their prefix + KV diverge.
pub(super) fn sections(log: &mut LogFile) -> Result<()> {
    let substrate = build_substrate(log)?;
    // Decode a short content preview per group so each branched node is
    // identifiable (`frame`, `thinking_effort.deep`, …) — the persisted
    // debug_name is only `section_<id>`.
    let tok = load_log_tokenizer(log)?;

    // Collect every prompt-section stream with its content address. Section
    // NAMES are per-layer (titler, repo_map, dialogue all declare a `frame`), so
    // the robust key for "branch variants of one node" is the SECTION HASH: same
    // tokens sealed under different prefixes. Group by that.
    struct Sec {
        id: StreamId,
        name: String,
        addr: ContentAddress,
    }
    let mut all: Vec<Sec> = Vec::new();
    for (id, entry) in substrate.all_streams() {
        if let Some(StreamDecl::PromptSection(s)) = &entry.decl {
            all.push(Sec {
                id,
                name: s.debug_name.clone(),
                addr: s.address,
            });
        }
    }
    if all.is_empty() {
        println!("(no prompt-section streams)");
        return Ok(());
    }

    let mut by_content: BTreeMap<(u64, u64), Vec<usize>> = BTreeMap::new();
    for (i, s) in all.iter().enumerate() {
        by_content
            .entry((s.addr.section_hash.hi, s.addr.section_hash.lo))
            .or_default()
            .push(i);
    }
    let branched = by_content.values().filter(|v| v.len() > 1).count();
    println!(
        "{} prompt-section streams, {} distinct contents, {} branched \
         (same content sealed under multiple prefixes)\n",
        all.len(),
        by_content.len(),
        branched,
    );

    // Detail every branched section — these are the section-tree nodes.
    for idxs in by_content.values() {
        if idxs.len() < 2 {
            continue;
        }
        let preview = stream_preview(log, &substrate, all[idxs[0]].id, &tok);
        println!(
            "content {}  ({} branch variants)   {preview}",
            hash_hex(all[idxs[0]].addr.section_hash),
            idxs.len(),
        );
        let mut kv_hashes = Vec::new();
        let mut prefixes = Vec::new();
        for &i in idxs {
            let s = &all[i];
            let entry = substrate.stream_of(s.id).expect("listed stream is present");
            let (kv_hash, chunks, kv_bytes) = fingerprint_stream(log, entry)?;
            kv_hashes.push(kv_hash);
            prefixes.push(s.addr.prefix_hash);
            println!(
                "   {:<14} {}  prefix={}  chunks={chunks:>3}  kv={kv_bytes:>8}B  kvhash=0x{kv_hash:016x}",
                format!("\"{}\"", s.name),
                stream_hex(s.id.0),
                hash_hex(s.addr.prefix_hash),
            );
        }
        let distinct_prefix = all_distinct(&prefixes);
        let distinct_kv = all_distinct(&kv_hashes);
        let verdict = if distinct_prefix && distinct_kv {
            "✓ branches sealed independently (distinct prefix ⇒ distinct K/V)"
        } else {
            "✗ unexpected — branches may have collapsed"
        };
        println!(
            "   → distinct prefix: {}   distinct KV: {}   {verdict}\n",
            yn(distinct_prefix),
            yn(distinct_kv),
        );
    }
    if branched == 0 {
        println!("(no branched sections — every prompt section has a single prefix)");
    }
    Ok(())
}

/// Decode a stream's first non-blank content line (truncated) from its `Tokens`
/// record, for an at-a-glance "which section is this".  Falls back to a token
/// count when the log carries no tokenizer.
pub(super) fn stream_preview(
    log: &mut LogFile,
    substrate: &Substrate,
    sid: StreamId,
    tok: &Option<Tokenizer>,
) -> String {
    let Some(loc) = substrate.stream_of(sid).and_then(|s| s.tokens) else {
        return String::new();
    };
    let ids = match read_record_at(log, loc.offset, loc.record_size) {
        Ok(rec) => match decode_token_ids(&rec.payload) {
            Ok(ids) => ids,
            Err(_) => return String::new(),
        },
        Err(_) => return String::new(),
    };
    let Some(t) = tok else {
        return format!("({} tokens)", ids.len());
    };
    let text = t.decode(&ids, false).unwrap_or_default();
    let line = text
        .lines()
        .find(|l| !l.trim().is_empty())
        .unwrap_or("")
        .trim();
    let truncated: String = line.chars().take(64).collect();
    if line.chars().count() > 64 {
        format!("\"{truncated}…\"")
    } else {
        format!("\"{truncated}\"")
    }
}

/// FNV-1a over a stream's persisted chunk records — the quantized `kv_bytes`
/// plus palettes + scales, walked in chunk-index order.  Returns `(hash,
/// chunk_count, kv_byte_total)`.
pub(super) fn fingerprint_stream(
    log: &mut LogFile,
    entry: &StreamRuntime,
) -> Result<(u64, usize, usize)> {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325; // FNV-1a 64 offset basis
    let mut chunk_count = 0usize;
    let mut kv_total = 0usize;
    for loc in entry.chunks.values() {
        let rec = read_record_at(log, loc.offset, loc.record_size)?;
        let p = ChunkPayload::decode(&rec.payload)?;
        fnv_mix(&mut h, &p.kv_bytes);
        fnv_mix(&mut h, &p.k_pal);
        fnv_mix(&mut h, &p.v_pal);
        for s in &p.k_scale {
            fnv_mix(&mut h, &s.to_le_bytes());
        }
        for s in &p.v_scale {
            fnv_mix(&mut h, &s.to_le_bytes());
        }
        chunk_count += 1;
        kv_total += p.kv_bytes.len();
    }
    Ok((h, chunk_count, kv_total))
}

pub(super) fn fnv_mix(h: &mut u64, bytes: &[u8]) {
    for &b in bytes {
        *h ^= b as u64;
        *h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
}

/// 128-bit content hash as full `hi:lo` hex.
pub(super) fn hash_hex(h: ContentHash) -> String {
    format!("{:016x}{:016x}", h.hi, h.lo)
}

pub(super) fn all_distinct<T: Eq + std::hash::Hash + Clone>(xs: &[T]) -> bool {
    xs.iter()
        .cloned()
        .collect::<std::collections::HashSet<T>>()
        .len()
        == xs.len()
}

pub(super) fn yn(b: bool) -> &'static str {
    if b {
        "yes"
    } else {
        "NO"
    }
}

pub(super) fn tokens(log: &mut LogFile, stream_id: StreamId, as_ids: bool) -> Result<()> {
    let substrate = build_substrate(log)?;
    let entry = substrate
        .stream_of(stream_id)
        .with_context(|| format!("stream {} not found", stream_hex(stream_id.0)))?;
    let tokens_loc = entry.tokens;
    // A distilled turn's `Tokens` record is reclaimed, but its `StreamDecl` still
    // carries the verbatim user/assistant text — surface that instead of failing.
    let decl_text = match &entry.decl {
        Some(StreamDecl::Turn(t)) => {
            let layout = t.layout();
            Some((
                layout.user_text().to_string(),
                layout.assistant_text().unwrap_or_default(),
            ))
        }
        _ => None,
    };
    let loc = match tokens_loc {
        Some(loc) => loc,
        None => match decl_text {
            Some((user, assistant)) => {
                println!(
                    "stream {}  (no Tokens record — distilled; decl text below)\n",
                    stream_hex(stream_id.0)
                );
                println!("── user ──\n{user}\n");
                println!("── assistant ──\n{assistant}");
                return Ok(());
            }
            None => anyhow::bail!(
                "stream {} has no Tokens record and no turn decl",
                stream_hex(stream_id.0)
            ),
        },
    };
    let rec = read_record_at(log, loc.offset, loc.record_size)?;
    let ids = decode_token_ids(&rec.payload)?;
    println!("stream {}  ({} tokens)", stream_hex(stream_id.0), ids.len());

    if as_ids {
        println!("{ids:?}");
        return Ok(());
    }

    // Default: decode to text using the tokenizer embedded in the log's
    // `Tokenizer` record. Special tokens are kept so chat-format markers
    // (`<|im_start|>` …) stay visible — useful for inspecting a turn.
    match load_log_tokenizer(log)? {
        Some(tok) => {
            let text = tok
                .decode(&ids, false)
                .map_err(|e| anyhow::anyhow!("detokenize: {e}"))?;
            println!("{text}");
        }
        None => {
            eprintln!(
                "note: the log carries no Tokenizer record — showing raw ids. \
                 Use --ids to silence this."
            );
            println!("{ids:?}");
        }
    }
    Ok(())
}
