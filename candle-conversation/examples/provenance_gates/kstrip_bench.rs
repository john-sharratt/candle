//! What building a section's phase-3 K pages costs, step by step
//! (`docs/provenance_selection_v2.md` §9.11).
//!
//! Sections spread evenly over the knowledge base have their L43 records read
//! from the log, then decoded, gathered and quantized to Q2_K, each step timed
//! alone on one thread. The whole build after the read is timed again with a
//! section a thread, as the selection runs it.

use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle_conversation::persistence::manifest::RecordLoc;
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::sealed_reader::SealedReader;
use candle_conversation::persistence::{SubstratePersistence, SUBSTRATE_DIR};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::three_phase::formulas::FORWARD_LAYERS;
use candle_conversation::provenance::three_phase::forward::{
    chunks_per_layer, cold_view, layer_chunks,
};
use candle_conversation::provenance::three_phase::kstrip::{
    gather_keys, kstrip, kstrip_from_records,
};
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::decode_cold_keys;
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, N_KV_HEAD};
use crate::key_reads::{read_signed_records, section_streams};

pub fn run(workspace: &Path, sections: usize) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let all = section_streams(&sub, None);
    let step = (all.len() / sections.max(1)).max(1);
    let taken: Vec<_> = all.iter().step_by(step).take(sections).collect();
    let tokens: usize = taken.iter().map(|s| s.tokens).sum();

    let t = Instant::now();
    let mut buf = Vec::new();
    let records: Vec<Vec<(ChunkPayload, u64)>> = taken
        .iter()
        .map(|s| read_signed_records(&mut sp, &sub, s, &params, FORWARD_LAYERS[0], &mut buf))
        .collect::<anyhow::Result<_>>()?;
    let read_s = t.elapsed().as_secs_f64();
    let stored: usize = records
        .iter()
        .flatten()
        .map(|(p, _)| p.kv_bytes.len())
        .sum();
    println!(
        "{} of {} sections, {tokens} tokens, {} records, {:.0} MiB: read in {read_s:.2}s",
        taken.len(),
        all.len(),
        records.iter().map(Vec::len).sum::<usize>(),
        stored as f64 / (1 << 20) as f64
    );

    // The same records as the selection reads them: off the log's owner, a
    // section a thread, each section's together and then each record alone.
    let kv = params.capture[FORWARD_LAYERS[0]] as usize;
    let places: Vec<Vec<RecordLoc>> = taken
        .iter()
        .map(|s| {
            let chunks = &sub.stream_of(s.stream).context("a taken stream")?.chunks;
            let cpl = chunks_per_layer(chunks.values().map(|c| c.token_count), s.tokens)
                .context("chunks that cover the section")?;
            Ok(chunks
                .range(layer_chunks(kv, cpl))
                .map(|(_, c)| RecordLoc {
                    segment: c.segment,
                    offset: c.offset,
                    payload_len: c.payload_len,
                    record_size: c.record_size,
                })
                .collect())
        })
        .collect::<anyhow::Result<_>>()?;
    let reader = SealedReader::offline(workspace.join(SUBSTRATE_DIR));
    let t = Instant::now();
    let read: usize = places
        .par_iter()
        .map(|locs| Ok(reader.read_records(locs).context("sealed")??.len()))
        .sum::<anyhow::Result<usize>>()?;
    let together_s = t.elapsed().as_secs_f64();
    let t = Instant::now();
    places
        .par_iter()
        .flatten()
        .map(|loc| Ok(reader.read_record_payload(loc).context("sealed")??.len()))
        .sum::<anyhow::Result<usize>>()?;
    println!(
        "a section a thread, {read} records: read together {together_s:.2}s, each alone {:.2}s",
        t.elapsed().as_secs_f64()
    );

    let (mut decode_s, mut gather_s, mut quantize_s) = (0f64, 0f64, 0f64);
    let mut alone = Vec::with_capacity(taken.len());
    for (s, recs) in taken.iter().zip(&records) {
        let t = Instant::now();
        let decoded = recs
            .iter()
            .map(|(p, n)| decode_cold_keys(&cold_view(p, *n), N_KV_HEAD, HEAD_DIM))
            .collect::<candle::Result<Vec<_>>>()?;
        decode_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let keys = gather_keys(&decoded, N_KV_HEAD, HEAD_DIM, s.tokens)?;
        gather_s += t.elapsed().as_secs_f64();
        let t = Instant::now();
        alone.push(kstrip(&keys, s.tokens, N_KV_HEAD)?);
        quantize_s += t.elapsed().as_secs_f64();
    }
    let rows = (tokens * N_KV_HEAD) as f64;
    println!(
        "one thread: decode {decode_s:.2}s ({:.2} us a row), gather {gather_s:.2}s ({:.2}), quantize {quantize_s:.2}s ({:.2})",
        decode_s * 1e6 / rows,
        gather_s * 1e6 / rows,
        quantize_s * 1e6 / rows
    );

    let t = Instant::now();
    let together = taken
        .par_iter()
        .zip(&records)
        .map(|(s, recs)| kstrip_from_records(recs, N_KV_HEAD, s.tokens))
        .collect::<candle::Result<Vec<_>>>()?;
    println!(
        "a section a thread, {} threads: {:.2}s",
        rayon::current_num_threads(),
        t.elapsed().as_secs_f64()
    );
    anyhow::ensure!(together == alone, "the two builds differ");
    Ok(())
}
