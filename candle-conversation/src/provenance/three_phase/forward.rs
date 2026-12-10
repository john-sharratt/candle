//! Phase 3 (`docs/provenance_selection_v2.md` §6.6, §9.10): questions' raw Q
//! against a section's stored keys, on the host, from the stored codes.
//!
//! A section's chunk records are laid layer by layer: KV layer `k`'s records are
//! the `k`-th run of [`chunks_per_layer`] of them. Signed layer `l` reads KV
//! layer `params.capture[l]`. Every question that reads a section is attended
//! in one pass ([`attend_section`]): their queries stacked into one call a
//! chunk, so each chunk's codes are widened once for all of them
//! (`cold_key_logits_into`), and each chunk's logits folded into every
//! reader's online softmax while they are still in cache.

use std::ops::Range;

use candle::Result;
use candle_nn::kv_cache::{cold_key_logits_into, ColdChunk, ColdLogitScratch};

use super::attn::{Attn, AttnAcc};
use crate::persistence::record::ChunkPayload;
use crate::provenance::sig_v2::{SigParams, SIG_LAYERS};
use crate::provenance::ProbeBand;

/// Chunks per layer: the records, in index order, whose token counts first
/// sum to `tokens`. `None` when they never do — a section whose chunks were
/// never all written, which phase 3 cannot read.
pub fn chunks_per_layer(
    token_counts: impl IntoIterator<Item = u64>,
    tokens: usize,
) -> Option<usize> {
    let mut sum = 0u64;
    for (i, n) in token_counts.into_iter().enumerate() {
        sum += n;
        if sum as usize == tokens {
            return Some(i + 1);
        }
        if sum as usize > tokens {
            return None;
        }
    }
    None
}

/// The chunk indices of a section's KV layer `kv`, `cpl` records a layer.
pub fn layer_chunks(kv: usize, cpl: usize) -> Range<u64> {
    (kv * cpl) as u64..((kv + 1) * cpl) as u64
}

/// A stored chunk's record as the cold-key readers take it.
pub fn cold_view(p: &ChunkPayload, token_count: u64) -> ColdChunk<'_> {
    ColdChunk {
        offset: p.offset,
        token_count: token_count as u16,
        k_fmt: &p.k_formats,
        v_fmt: &p.v_formats,
        k_pal: &p.k_pal,
        v_pal: &p.v_pal,
        k_scale: &p.k_scale,
        v_scale: &p.v_scale,
        kv_bytes: &p.kv_bytes,
    }
}

/// The raw Q of `band`'s tokens `tokens` at the signed layers,
/// `[signed layer]` of `[head][query][dim]` — what `cold_key_logits_into`
/// takes. Signed layer `l` comes from capture layer `params.capture[l]`.
pub fn layer_queries(
    band: &ProbeBand,
    params: &SigParams,
    tokens: Range<usize>,
) -> Result<Vec<Vec<f32>>> {
    let (nh, hd) = (band.n_kv_head, band.head_dim);
    if tokens.end > band.tokens() {
        candle::bail!(
            "phase 3: the band holds {} tokens, not {}",
            band.tokens(),
            tokens.end
        );
    }
    let w = band.width();
    (0..SIG_LAYERS)
        .map(|l| {
            let at = params.capture[l] as usize * nh * hd;
            if at + nh * hd > w {
                candle::bail!(
                    "phase 3: the band has no capture layer {}",
                    params.capture[l]
                );
            }
            let mut out = Vec::with_capacity(nh * tokens.len() * hd);
            for h in 0..nh {
                for t in tokens.clone() {
                    let row = &band.values[t * w + at + h * hd..][..hd];
                    out.extend_from_slice(row);
                }
            }
            Ok(out)
        })
        .collect()
}

/// One reader of a section: its queries (`[signed layer]` of
/// `[head][query][dim]`) and their count.
pub struct Reader<'q> {
    pub queries: &'q [Vec<f32>],
    pub n: usize,
}

/// Every reader against one section's stored keys: `layers[l]` its chunk
/// records at signed layer `l`, each with its tokens, `tokens` the section's.
/// One summary a reader, at `n_kv_head` heads of `head_dim` dims a signed
/// layer and at the temperatures `temps`.
pub fn attend_section(
    readers: &[Reader<'_>],
    layers: &[Vec<(ChunkPayload, u64)>],
    tokens: usize,
    n_kv_head: usize,
    head_dim: usize,
    temps: &[usize],
) -> Result<Vec<Attn>> {
    let total: usize = readers.iter().map(|r| r.n).sum();
    let lh = SIG_LAYERS * n_kv_head;
    let mut accs: Vec<AttnAcc> = readers
        .iter()
        .map(|r| {
            let mut acc = AttnAcc::new(r.n, lh, head_dim, temps.to_vec());
            acc.keys(tokens);
            acc
        })
        .collect();
    let mut scratch = ColdLogitScratch::default();
    let mut logits = Vec::new();
    for (l, records) in layers.iter().enumerate() {
        // Every reader's queries at this layer, `[head][reader's query][dim]`.
        let mut stacked = Vec::with_capacity(n_kv_head * total * head_dim);
        for h in 0..n_kv_head {
            for r in readers {
                stacked.extend_from_slice(&r.queries[l][h * r.n * head_dim..][..r.n * head_dim]);
            }
        }
        for (p, count) in records {
            let c = *count as usize;
            logits.resize(n_kv_head * total * c, 0.0);
            cold_key_logits_into(
                &cold_view(p, *count),
                n_kv_head,
                head_dim,
                &stacked,
                total,
                &mut scratch,
                &mut logits,
            )?;
            let mut first = 0usize;
            for (acc, r) in accs.iter_mut().zip(readers) {
                for h in 0..n_kv_head {
                    for i in 0..r.n {
                        let row = (h * total + first + i) * c;
                        acc.add(l * n_kv_head + h, i, &logits[row..row + c]);
                    }
                }
                first += r.n;
            }
        }
    }
    Ok(accs.into_iter().map(AttnAcc::finish).collect())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A layer is the records that cover the section's tokens.** 70 tokens
    /// over 32 + 32 + 6 is three records; counts that step past it name no
    /// layer.
    #[test]
    fn a_layer_is_the_records_that_cover_the_tokens() {
        let counts = [32, 32, 6, 32, 32, 6];
        assert_eq!(chunks_per_layer(counts, 70), Some(3));
        assert_eq!(chunks_per_layer(counts, 60), None);
        assert_eq!(chunks_per_layer([], 70), None);
        assert_eq!(layer_chunks(2, 3), 6..9);
    }

    /// **A layer's queries come out head by head, query by query**, from the
    /// capture layer the signed layer names: a band whose every value encodes
    /// (token, capture layer, head, dim).
    #[test]
    fn a_layers_queries_come_out_head_by_head() {
        let params = crate::provenance::sig_v2::models::qwen4exp::params();
        let (layers, nh, hd) = (12usize, 2usize, 4usize);
        let w = layers * nh * hd;
        let values: Vec<f32> = (0..3 * w)
            .map(|i| {
                let (t, r) = (i / w, i % w);
                (t * 10_000 + r) as f32
            })
            .collect();
        let band = ProbeBand {
            layers,
            n_kv_head: nh,
            head_dim: hd,
            values,
        };
        let q = layer_queries(&band, &params, 1..3).unwrap();
        assert_eq!(q.len(), SIG_LAYERS);
        let cap = params.capture[1] as usize;
        // Signed layer 1, head 1, query 0 (token 1), dim 2: head 1's rows
        // start after head 0's two queries.
        let want = (10_000 + (cap * nh + 1) * hd + 2) as f32;
        assert_eq!(q[1][2 * hd + 2], want);
        assert!(layer_queries(&band, &params, 2..4).is_err());
    }
}
