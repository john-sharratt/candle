//! Forward attention's logits on the host two ways, timed on the same keys
//! (`docs/provenance_selection_v2.md` §6.6).
//!
//! Every section of the pool is read from the log once, at the layers phase 3
//! reads (L43 and L47, KV heads both), its chunk records held as stored. Then
//! every question token's raw Q is dotted with every key two ways:
//! - **decoded**: each chunk's keys decoded to floats (`decode_cold_keys`) and
//!   laid out a section at a time, then one float matmul a head;
//! - **direct**: `cold_key_logits`, the stored codes times the query with the
//!   block's scale folded in — nothing decoded.
//!
//! Each is timed over the whole pool, every section in parallel, for every
//! question's tokens and for one question's. The two logits are compared on a
//! sample, and the bands the direct path takes counted by format.

use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle::{Device, Tensor};
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::{cold_key_direct_bands, cold_key_logits, decode_cold_keys};
use rayon::prelude::*;

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};
use crate::battery::read_questions;
use crate::captured::read_captured;
use crate::key_reads::{cold_view, read_signed_records, section_streams};
use crate::lock_score::depth;
use crate::queries::raw_rows;

/// The signed layers phase 3 reads: L43 and L47.
const LAYERS: [usize; 2] = [1, 2];

/// Sections whose logits are compared.
const COMPARED: usize = 40;

/// One section's records at each of [`LAYERS`].
type Records = Vec<Vec<(ChunkPayload, u64)>>;

/// The queries at signed layer `l`, `[head][query][dim]`, from `rows`
/// (`[query][lh][dim]`).
fn layer_queries(rows: &[f32], n_q: usize, l: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(N_KV_HEAD * n_q * HEAD_DIM);
    for h in 0..N_KV_HEAD {
        for i in 0..n_q {
            let at = (i * LH + l * N_KV_HEAD + h) * HEAD_DIM;
            out.extend_from_slice(&rows[at..at + HEAD_DIM]);
        }
    }
    out
}

/// One section's logits at one layer, decoded: `[head][query][token]`.
fn decoded(records: &[(ChunkPayload, u64)], q: &[f32], n_q: usize) -> anyhow::Result<Vec<f32>> {
    let tokens: usize = records.iter().map(|(_, n)| *n as usize).sum();
    // `[head][token][dim]`, the section's chunks laid end to end.
    let mut keys = vec![0f32; N_KV_HEAD * tokens * HEAD_DIM];
    let mut at = 0usize;
    for (p, n) in records {
        let n = *n as usize;
        let k = decode_cold_keys(&cold_view(p, n as u64), N_KV_HEAD, HEAD_DIM)?;
        for h in 0..N_KV_HEAD {
            let dst = (h * tokens + at) * HEAD_DIM;
            keys[dst..dst + n * HEAD_DIM].copy_from_slice(&k[h * n * HEAD_DIM..][..n * HEAD_DIM]);
        }
        at += n;
    }
    let mut out = Vec::with_capacity(N_KV_HEAD * n_q * tokens);
    for h in 0..N_KV_HEAD {
        let qh = Tensor::from_slice(
            &q[h * n_q * HEAD_DIM..][..n_q * HEAD_DIM],
            (n_q, HEAD_DIM),
            &Device::Cpu,
        )?;
        let kh = Tensor::from_slice(
            &keys[h * tokens * HEAD_DIM..][..tokens * HEAD_DIM],
            (tokens, HEAD_DIM),
            &Device::Cpu,
        )?;
        out.extend(qh.matmul(&kh.t()?)?.flatten_all()?.to_vec1::<f32>()?);
    }
    Ok(out)
}

/// One section's logits at one layer, direct: `[head][query][token]`.
fn direct(records: &[(ChunkPayload, u64)], q: &[f32], n_q: usize) -> anyhow::Result<Vec<f32>> {
    let tokens: usize = records.iter().map(|(_, n)| *n as usize).sum();
    let mut out = vec![0f32; N_KV_HEAD * n_q * tokens];
    let mut at = 0usize;
    for (p, n) in records {
        let n = *n as usize;
        let x = cold_key_logits(&cold_view(p, n as u64), N_KV_HEAD, HEAD_DIM, q, n_q)?;
        for h in 0..N_KV_HEAD {
            for i in 0..n_q {
                let dst = (h * n_q + i) * tokens + at;
                out[dst..dst + n].copy_from_slice(&x[(h * n_q + i) * n..][..n]);
            }
        }
        at += n;
    }
    Ok(out)
}

/// Every section's logits at every layer by `f`, in parallel; the seconds it
/// took and the largest logit, so nothing is optimised away.
fn timed(
    pool: &[Records],
    queries: &[Vec<f32>],
    n_q: usize,
    f: fn(&[(ChunkPayload, u64)], &[f32], usize) -> anyhow::Result<Vec<f32>>,
) -> anyhow::Result<(f64, f32)> {
    let t = Instant::now();
    let top = pool
        .par_iter()
        .map(|layers| -> anyhow::Result<f32> {
            let mut m = f32::NEG_INFINITY;
            for (recs, q) in layers.iter().zip(queries) {
                m = f(recs, q, n_q)?.into_iter().fold(m, f32::max);
            }
            Ok(m)
        })
        .collect::<anyhow::Result<Vec<f32>>>()?
        .into_iter()
        .fold(f32::NEG_INFINITY, f32::max);
    Ok((t.elapsed().as_secs_f64(), top))
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    max_depth: Option<usize>,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    // Every captured question's raw Q, side by side, and the first's alone.
    let mut rows: Vec<f32> = Vec::new();
    let mut first_n = 0usize;
    for q in read_questions(&[questions_file], usize::MAX)? {
        let Some((band, n)) = read_captured(captured, &q.id)? else {
            continue;
        };
        if first_n == 0 {
            first_n = n;
        }
        rows.extend(raw_rows(&band, &params, 0..n)?);
    }
    let n_all = rows.len() / (LH * HEAD_DIM);
    anyhow::ensure!(n_all > 0, "no question is captured");

    let t = Instant::now();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let sections: Vec<_> = section_streams(&sub, None)
        .into_iter()
        .filter(|s| max_depth.is_none_or(|d| depth(&s.path) <= d))
        .collect();
    println!(
        "opened {} in {:.1}s",
        workspace.display(),
        t.elapsed().as_secs_f64()
    );

    let t = Instant::now();
    let mut buf = Vec::new();
    let mut pool: Vec<Records> = Vec::with_capacity(sections.len());
    for s in &sections {
        pool.push(
            LAYERS
                .iter()
                .map(|&l| read_signed_records(&mut sp, &sub, s, &params, l, &mut buf))
                .collect::<anyhow::Result<_>>()?,
        );
    }
    let tokens: usize = sections.iter().map(|s| s.tokens).sum();
    let (direct_bands, all_bands) = pool
        .iter()
        .flatten()
        .flatten()
        .map(|(p, n)| cold_key_direct_bands(&cold_view(p, *n)))
        .fold((0, 0), |a, b| (a.0 + b.0, a.1 + b.1));
    println!(
        "read {} sections, {tokens} tokens, at L43 and L47 in {:.1}s; {direct_bands} of {all_bands} K bands take the direct path",
        sections.len(),
        t.elapsed().as_secs_f64()
    );

    for (what, n_q) in [("one question", first_n), ("every question", n_all)] {
        let queries: Vec<Vec<f32>> = LAYERS
            .iter()
            .map(|&l| layer_queries(&rows[..n_q * LH * HEAD_DIM], n_q, l))
            .collect();
        let (dec_s, dec_top) = timed(&pool, &queries, n_q, decoded)?;
        let (dir_s, dir_top) = timed(&pool, &queries, n_q, direct)?;
        let keys = (tokens * LAYERS.len() * N_KV_HEAD) as f64;
        println!(
            "{what}, {n_q} query tokens against {tokens} keys × 2 layers × 2 heads:\n  \
             decoded {dec_s:.2}s ({:.1} M key-queries/s), direct {dir_s:.2}s ({:.1} M key-queries/s); \
             largest logit {dec_top} / {dir_top}",
            keys * n_q as f64 / dec_s / 1e6,
            keys * n_q as f64 / dir_s / 1e6
        );
    }

    // The two paths' logits, on a sample.
    let queries: Vec<Vec<f32>> = LAYERS
        .iter()
        .map(|&l| layer_queries(&rows[..first_n * LH * HEAD_DIM], first_n, l))
        .collect();
    let mut worst = 0f32;
    for layers in pool.iter().take(COMPARED) {
        for (recs, q) in layers.iter().zip(&queries) {
            let a = decoded(recs, q, first_n)?;
            let b = direct(recs, q, first_n)?;
            for (x, y) in a.iter().zip(&b) {
                worst = worst.max((x - y).abs() / x.abs().max(1.0));
            }
        }
    }
    println!(
        "the two paths' logits over {COMPARED} sections: worst relative difference {worst:.2e}"
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer's queries come out head by head, query by query**: two
    /// queries' rows `[query][lh][dim]`, layer 1 is lh 2 and 3.
    #[test]
    fn a_layers_queries_come_out_head_by_head() {
        let rows: Vec<f32> = (0..2 * LH * HEAD_DIM).map(|v| v as f32).collect();
        let q = layer_queries(&rows, 2, 1);
        assert_eq!(q.len(), N_KV_HEAD * 2 * HEAD_DIM);
        // Head 0, query 0: lh 2 of query 0.
        assert_eq!(q[0], (2 * HEAD_DIM) as f32);
        // Head 0, query 1: lh 2 of query 1.
        assert_eq!(q[HEAD_DIM], ((LH + 2) * HEAD_DIM) as f32);
        // Head 1, query 0: lh 3 of query 0.
        assert_eq!(q[2 * HEAD_DIM], (3 * HEAD_DIM) as f32);
    }
}
