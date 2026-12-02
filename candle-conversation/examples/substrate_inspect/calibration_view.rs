//! checks and baselines of the calibration's tagged turns.
//!
//! `calib_check` decodes every tagged turn and flags any that never produced a
//! completed call; `calib_baseline` dumps a diffable per-turn baseline, keyed
//! and hashed with `fnv1a` so two runs compare line by line.

use super::*;

/// Decode every tagged turn and flag any that never produced a completed
/// `</tool_call>` — the calibration decode was supposed to force a tool call, so
/// a turn without one is a prompt that made the model deliberate or refuse, and
/// its stored signature is off-tool (poisons that tool's reference set and fails
/// as a probe). Groups the offenders by tool and shows the user prompt.
pub(super) fn calib_check(log: &mut LogFile, tag: &str) -> Result<()> {
    let tok = load_log_tokenizer(log)?
        .context("the log carries no Tokenizer record — cannot decode turns")?;
    let substrate = build_substrate(log)?;

    // Collect tagged turns with a Tokens record: (stream, tool, loc).
    let mut turns: Vec<(
        StreamId,
        String,
        candle_conversation::persistence::manifest::RecordLoc,
    )> = Vec::new();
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
        if let Some(loc) = e.tokens {
            turns.push((sid, name.clone(), loc));
        }
    }

    // Decode each and classify: no `<tool_call>` at all (a refusal/deliberation),
    // or an opening tag with no closing `</tool_call>` (truncated).
    let mut no_call: Vec<(String, StreamId, String, usize)> = Vec::new();
    let mut truncated: Vec<(String, StreamId, String, usize)> = Vec::new();
    for (sid, name, loc) in &turns {
        let rec = read_record_at(log, loc.offset, loc.record_size)?;
        let ids = decode_token_ids(&rec.payload)?;
        let text = tok.decode(&ids, false).unwrap_or_default();
        let prompt = text
            .split("<|im_end|>")
            .next()
            .unwrap_or("")
            .trim()
            .replace('\n', " ");
        if !text.contains("<tool_call>") {
            no_call.push((name.clone(), *sid, prompt, ids.len()));
        } else if !text.contains("</tool_call>") {
            truncated.push((name.clone(), *sid, prompt, ids.len()));
        }
    }
    no_call.sort();
    truncated.sort();

    println!("\n══ calibration tool-call audit  (tag {tag:?}) ══\n");
    println!("scanned {} tagged turns", turns.len());
    println!(
        "  {} with a completed tool call, {} missing any <tool_call>, {} truncated (no </tool_call>)\n",
        turns.len() - no_call.len() - truncated.len(),
        no_call.len(),
        truncated.len()
    );

    if !no_call.is_empty() {
        println!(
            "── NO tool call (model deliberated/refused) — these poison the tool's signature ──"
        );
        for (name, sid, prompt, ntok) in &no_call {
            println!("  {name:<26} {:#018x}  ({ntok} tok)  “{prompt}”", sid.0);
        }
    }
    if !truncated.is_empty() {
        println!("\n── truncated (opened <tool_call> but no close) — hit the decode cap ──");
        for (name, sid, prompt, ntok) in &truncated {
            println!("  {name:<26} {:#018x}  ({ntok} tok)  “{prompt}”", sid.0);
        }
    }
    if no_call.is_empty() && truncated.is_empty() {
        println!("All tagged turns produced a completed tool call. ✓");
    }
    Ok(())
}

/// FNV-1a over bytes — a small, stable (version-independent) hash so baseline
/// files diff identically across separate `substrate_inspect` builds.
pub(super) fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01b3);
    }
    h
}

pub(super) fn fnv1a_ids(ids: &[u32]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &id in ids {
        for b in id.to_le_bytes() {
            h ^= b as u64;
            h = h.wrapping_mul(0x0000_0100_0000_01b3);
        }
    }
    h
}

/// Dump a diffable per-turn calibration baseline keyed by `tool|prompt`.
pub(super) fn calib_baseline(log: &mut LogFile, tag: &str, out: Option<String>) -> Result<()> {
    use candle_conversation::provenance::sig_v2::decode_records;
    use candle_conversation::provenance::sig_v2::record::SIGNS_AT;

    let tok = load_log_tokenizer(log)?
        .context("the log carries no Tokenizer record — cannot decode turns")?;
    let substrate = build_substrate(log)?;

    // (stream, tool, tokens_loc, wide_q_blob) for every tagged turn.
    struct Src {
        tool: String,
        loc: candle_conversation::persistence::manifest::RecordLoc,
        wq: Option<Arc<[u8]>>,
    }
    let mut srcs: Vec<Src> = Vec::new();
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
        let Some(loc) = e.tokens else { continue };
        srcs.push(Src {
            tool: name.clone(),
            loc,
            wq: sig_bytes(&substrate, e),
        });
    }

    // Decode each and compute the stable per-turn fingerprint.
    let mut rows: Vec<(String, usize, u64, usize, u64, f64)> = Vec::new();
    let mut without_sig = 0usize;
    for s in &srcs {
        let rec = read_record_at(log, s.loc.offset, s.loc.record_size)?;
        let ids = decode_token_ids(&rec.payload)?;
        let text = tok.decode(&ids, false).unwrap_or_default();
        // The prompt prefix (before the first `<|im_end|>`) is the authored
        // example — stable across rebuilds, so it keys the row.
        let prompt = text
            .split("<|im_end|>")
            .next()
            .unwrap_or("")
            .trim()
            .replace('\n', " ");
        let key = format!("{}|{}", s.tool, prompt);
        let tok_hash = fnv1a_ids(&ids);
        let (n_sig, wq_hash, mean_pop) = match &s.wq {
            Some(b) => {
                let wq_hash = fnv1a(b);
                match decode_records(b) {
                    Ok(w) if !w.is_empty() => {
                        let pop = |r: &[u8]| -> f64 {
                            r[SIGNS_AT..].iter().map(|b| b.count_ones() as f64).sum()
                        };
                        let mp = w.iter().map(|x| pop(&x.0)).sum::<f64>() / w.len() as f64;
                        (w.len(), wq_hash, mp)
                    }
                    _ => (0, wq_hash, 0.0),
                }
            }
            None => {
                without_sig += 1;
                (0, 0, 0.0)
            }
        };
        rows.push((key, ids.len(), tok_hash, n_sig, wq_hash, mean_pop));
    }
    rows.sort_by(|a, b| a.0.cmp(&b.0));

    // Emit TSV: a header comment, then one row per turn. Hashes are the compare
    // keys; token/sig counts and mean popcount aid diagnosis when a hash moves.
    let mut buf = String::new();
    buf.push_str(&format!(
        "# calib-baseline  tag={tag}  turns={}  ({} without wide-Q)\n",
        rows.len(),
        without_sig
    ));
    buf.push_str("# key\tn_tok\ttok_hash\tn_sig\twq_hash\tmean_pop\n");
    for (key, n_tok, th, n_sig, wh, mp) in &rows {
        buf.push_str(&format!(
            "{key}\t{n_tok}\t{th:016x}\t{n_sig}\t{wh:016x}\t{mp:.1}\n"
        ));
    }

    match out {
        Some(path) => {
            std::fs::write(&path, &buf).with_context(|| format!("writing baseline to {path}"))?;
            println!(
                "wrote calibration baseline: {} turns → {path}  ({} without wide-Q)",
                rows.len(),
                without_sig
            );
        }
        None => print!("{buf}"),
    }
    Ok(())
}
