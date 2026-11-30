//! the substrate integrity check, per log and across segments.
//!
//! `validate` checks a log's CRCs and each turn's chunk count; `validate_merged`
//! checks every segment's CRCs and then the chunk counts once across them,
//! both through `validate_turn_chunks`.

use super::*;

/// `validate` — substrate integrity check. Read-only, streaming (safe on a
/// multi-hundred-GB log).
///
/// Pass 1 streams every record and CRC-verifies the ones the walker loads by
/// value — the decls / labels / wide-Q signatures / projection events that
/// structure the corpus. The bulk `Chunk` / `Tokens` payloads are referenced by
/// `(offset, len)` and never read here (the walker hands them back EMPTY), so
/// they are skipped — verifying an empty payload would false-fail every KV
/// chunk. It also reports a torn tail (framing corruption). Pass 2 rebuilds the
/// full substrate and re-runs the reload's exact per-turn chunk-count check
/// (`layers × chunks_per_layer`), catching the partial / interrupted writes that
/// surface as skipped-corrupt turns on reload. Prints a verdict and exits
/// non-zero on any failure so it drops into a script / CI check.
///
/// The host CRC catches corruption AFTER the DtoH copy (disk, torn writes) but
/// not kernel-side value corruption baked in before persist. Per-chunk KV
/// verification against a golden checksum computed on-GPU (which does catch that)
/// is the follow-on work; this same command verifies it once the golden lands.
pub(super) fn validate(log: &mut LogFile, layers_override: Option<usize>) -> Result<()> {
    use candle_conversation::persistence::record::check_record_crc;

    // ── Pass 1: metadata-record CRC (streaming — no full-log RAM load) ────────
    let mut crc_ok = 0usize;
    let mut crc_bad = 0usize;
    let outcome = walker::walk(log, FIRST_SEGMENT, SUPERBLOCK_SIZE, |e| {
        // Chunk/Tokens payloads are not walked by value — they arrive empty.
        if e.record.payload.is_empty() {
            return;
        }
        match check_record_crc(&e.record.header, &e.record.payload) {
            Ok(()) => crc_ok += 1,
            Err(err) => {
                crc_bad += 1;
                if crc_bad <= 30 {
                    let h = &e.record.header;
                    println!(
                        "  CRC FAIL  off={} type={:?} stream={}: {err}",
                        e.offset,
                        h.record_type,
                        stream_hex(h.stream_id),
                    );
                }
            }
        }
    })?;
    println!("── metadata-record CRC ──");
    print!("   {crc_ok} verified · {crc_bad} FAILED");
    if outcome.torn {
        print!(
            " · WALK TORN at offset {} (framing corruption)",
            outcome.tail_offset
        );
    }
    println!();

    // ── Pass 2: per-turn chunk-count consistency ─────────────────────────────
    //
    // **Scoped to this one segment, which is why it can lie.** A turn's chunks
    // are rotated across segments like any other record, so a turn straddling a
    // boundary has only part of its chunks here and reads as a torn write.
    // Measured: two turns reported torn in BOTH seg-320 and seg-323 with
    // *different* partial counts (233 vs 295) — a real torn write exists once.
    // Point the tool at the `substrate` DIRECTORY for the answer that counts.
    println!(
        "note: single-segment scope — a turn whose chunks straddle a segment boundary \
         will read as a torn write here; run against the substrate directory for the \
         whole-substrate answer"
    );
    let substrate = build_substrate(log)?;
    let turns_bad = validate_turn_chunks(&substrate, layers_override)?;
    let clean = crc_bad == 0 && turns_bad == 0 && !outcome.torn;
    println!(
        "\nsubstrate validation: {}",
        if clean {
            "CLEAN"
        } else {
            "CORRUPTION DETECTED"
        }
    );
    if clean {
        Ok(())
    } else {
        std::process::exit(1)
    }
}

/// Whole-substrate validation: CRC over every segment, then ONE chunk-count
/// pass over the merged substrate.
///
/// The merge is the point. `validate`'s per-segment pass 2 sees only the chunks
/// that landed in one file, so every turn the daemon rotated across a boundary
/// looks truncated. Merging first is what turns "this segment holds part of the
/// turn" back into "the substrate holds the turn".
pub(super) fn validate_merged(
    segs: &[(u64, PathBuf, bool)],
    layers_override: Option<usize>,
) -> Result<()> {
    use candle_conversation::persistence::record::check_record_crc;

    let mut crc_ok = 0usize;
    let mut crc_bad = 0usize;
    let mut any_torn = false;
    for (id, path, _) in segs {
        let mut log = match LogFile::open_read_only(path) {
            Ok(l) => l,
            Err(e) => {
                eprintln!("warn: segment {id} open failed (skipping): {e}");
                continue;
            }
        };
        let outcome = walker::walk(&mut log, SegmentId(*id), SUPERBLOCK_SIZE, |e| {
            if e.record.payload.is_empty() {
                return;
            }
            match check_record_crc(&e.record.header, &e.record.payload) {
                Ok(()) => crc_ok += 1,
                Err(err) => {
                    crc_bad += 1;
                    if crc_bad <= 30 {
                        println!(
                            "  CRC FAIL  seg={id} off={} type={:?} stream={}: {err}",
                            e.offset,
                            e.record.header.record_type,
                            stream_hex(e.record.header.stream_id),
                        );
                    }
                }
            }
        })?;
        if outcome.torn {
            any_torn = true;
            println!("  WALK TORN seg={id} at offset {}", outcome.tail_offset);
        }
    }
    println!("── metadata-record CRC ({} segments) ──", segs.len());
    println!("   {crc_ok} verified · {crc_bad} FAILED");

    let (_logs, substrate) = build_merged_substrate(segs);
    let turns_bad = validate_turn_chunks(&substrate, layers_override)?;
    let clean = crc_bad == 0 && turns_bad == 0 && !any_torn;
    println!(
        "\nsubstrate validation: {}",
        if clean {
            "CLEAN"
        } else {
            "CORRUPTION DETECTED"
        }
    );
    if clean {
        Ok(())
    } else {
        std::process::exit(1)
    }
}

/// The chunk-count consistency pass, shared by both scopes. Returns the number
/// of bad turns; prints its own findings.
pub(super) fn validate_turn_chunks(
    substrate: &Substrate,
    layers_override: Option<usize>,
) -> Result<usize> {
    use candle_conversation::persistence::resume::{
        derive_layer_count, recover_turn_cold_refs, recovered_turn_decls,
    };
    let decls = recovered_turn_decls(substrate);

    // **Derived, not assumed.** The redo log never records `L`, so a checker
    // that hard-codes it reports its own wrong constant as thousands of corrupt
    // turns. See `derive_layer_count` for the measurement that established this.
    let derived = derive_layer_count(substrate, &decls);
    let n_layers = match (layers_override, derived) {
        (Some(n), Some(d)) if n != d => {
            println!(
                "── layer count ──\n   {n} (--layers) — OVERRIDING the {d} derived from the turns"
            );
            n
        }
        (Some(n), _) => {
            println!("── layer count ──\n   {n} (--layers)");
            n
        }
        (None, Some(d)) => {
            println!("── layer count ──\n   {d} (derived from this substrate's turns)");
            d
        }
        (None, None) => {
            // No verdict here — the caller owns it, and it also knows whether
            // the CRC pass failed. Printing one from inside this pass is how
            // this arm came to announce CLEAN and then exit non-zero on a
            // CRC-failing substrate.
            println!(
                "── layer count ──\n   no turn carries enough structure to derive one — \
                 the chunk-count check is SKIPPED (the verdict below covers CRC only)"
            );
            return Ok(0);
        }
    };

    let mut turns_ok = 0usize;
    let mut torn = 0usize;
    let mut wrong_shape = 0usize;
    for decl in &decls {
        let Err(err) = recover_turn_cold_refs(substrate, decl, n_layers) else {
            turns_ok += 1;
            continue;
        };
        // **Torn and mis-shaped are different diagnoses.** A chunk count that
        // is not a whole multiple of `chunks_per_layer` cannot describe any
        // layer count — it is a turn whose write was interrupted, and the fix
        // is to drop that turn. A count that IS a whole multiple but of the
        // wrong number is a shape disagreement, which points at the layer count
        // rather than at the disk. Printing both as "corrupt" is what made a
        // wrong constant read as thousands of damaged turns.
        let per_layer = (decl.block_end - decl.block_start) as usize;
        let stream_id = StreamDecl::Turn(decl.clone()).stream_id();
        let n = substrate
            .stream_of(stream_id)
            .map(|s| s.chunks.len())
            .unwrap_or(0);
        let ragged = per_layer == 0 || !n.is_multiple_of(per_layer);
        if ragged {
            torn += 1;
        } else {
            wrong_shape += 1;
        }
        if torn + wrong_shape <= 30 {
            let kind = if ragged {
                "TORN WRITE".to_string()
            } else {
                format!("WRONG SHAPE ({} layers)", n / per_layer)
            };
            println!(
                "  {kind} timeline={} turn={}: {err}",
                decl.timeline_id, decl.turn_index,
            );
        }
    }
    println!(
        "── turn chunk counts (×{n_layers} layers, {} turns) ──",
        decls.len()
    );
    println!("   {turns_ok} consistent · {torn} torn write(s) · {wrong_shape} wrong shape");
    if wrong_shape > 0 {
        println!(
            "   note: a WRONG SHAPE turn holds a whole number of layers that is not \
             {n_layers} — suspect the layer count before the disk"
        );
    }
    Ok(torn + wrong_shape)
}
