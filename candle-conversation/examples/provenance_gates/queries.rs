//! A captured question's queries at the signed layers, two ways: its raw Q as
//! the R16 blocks held it, and its version-2 signature rebuilt from the
//! records — each place's sign and level bit times its head's scale, at the
//! kernel-order dim the place names (`SigRecord::reconstruct`,
//! `SigParams::order`). The second is what a stored signature can still say
//! of the Q it was taken from.

use candle_conversation::provenance::sig_v2::{SigParams, SigRecord, SIG_LAYERS};
use candle_conversation::provenance::ProbeBand;

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};

/// The raw Q of `band`'s tokens `tokens`, `[token][layer-head][dim]`: signed
/// layer `l` from capture layer `params.capture[l]`.
pub fn raw_rows(
    band: &ProbeBand,
    params: &SigParams,
    tokens: std::ops::Range<usize>,
) -> anyhow::Result<Vec<f32>> {
    anyhow::ensure!(
        band.n_kv_head == N_KV_HEAD && band.head_dim == HEAD_DIM,
        "a band of {} heads × {} dims",
        band.n_kv_head,
        band.head_dim
    );
    anyhow::ensure!(
        tokens.end <= band.tokens(),
        "the band holds {} tokens",
        band.tokens()
    );
    let w = band.width();
    let mut rows = Vec::with_capacity(tokens.len() * LH * HEAD_DIM);
    for t in tokens {
        let row = &band.values[t * w..(t + 1) * w];
        for l in 0..SIG_LAYERS {
            let at = params.capture[l] as usize * N_KV_HEAD * HEAD_DIM;
            anyhow::ensure!(
                at + N_KV_HEAD * HEAD_DIM <= w,
                "no capture layer {}",
                params.capture[l]
            );
            rows.extend_from_slice(&row[at..at + N_KV_HEAD * HEAD_DIM]);
        }
    }
    Ok(rows)
}

/// `records` rebuilt as Q, `[token][layer-head][dim]` in kernel order.
pub fn signature_rows(records: &[SigRecord], params: &SigParams) -> Vec<f32> {
    let mut rows = vec![0f32; records.len() * LH * HEAD_DIM];
    for (t, rec) in records.iter().enumerate() {
        for l in 0..SIG_LAYERS {
            for h in 0..N_KV_HEAD {
                let base = (t * LH + l * N_KV_HEAD + h) * HEAD_DIM;
                for (p, &d) in params.order[l].iter().enumerate() {
                    rows[base + d as usize] = rec.reconstruct(params, l, h, p);
                }
            }
        }
    }
    rows
}

/// Signed layer `l`'s queries, `[head][query][dim]`, from `rows`
/// (`[query][layer-head][dim]`): what `cold_key_logits` takes.
pub fn layer_queries(rows: &[f32], n_q: usize, l: usize) -> Vec<f32> {
    let mut out = Vec::with_capacity(N_KV_HEAD * n_q * HEAD_DIM);
    for h in 0..N_KV_HEAD {
        for i in 0..n_q {
            let at = (i * LH + l * N_KV_HEAD + h) * HEAD_DIM;
            out.extend_from_slice(&rows[at..at + HEAD_DIM]);
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::provenance::sig_v2::fixtures::{seeded_q, seeded_record};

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
    use candle_conversation::provenance::sig_v2::models::qwen4exp;

    /// **A rebuilt signature points where its Q does**: at every signed
    /// layer-head, the rebuilt row's sign agrees with the seeded Q's at every
    /// dim the Q is not zero on, so their dot product is positive.
    #[test]
    fn a_rebuilt_signature_points_where_its_q_does() {
        let params = qwen4exp::params();
        let q = seeded_q(0x77);
        let rows = signature_rows(&[seeded_record(0x77)], &params);
        for l in 0..SIG_LAYERS {
            for h in 0..N_KV_HEAD {
                let got = &rows[(l * N_KV_HEAD + h) * HEAD_DIM..][..HEAD_DIM];
                let want = &q[l][h * HEAD_DIM..(h + 1) * HEAD_DIM];
                let dot: f32 = got.iter().zip(want).map(|(a, b)| a * b).sum();
                assert!(dot > 0.0, "layer {l} head {h}: dot {dot}");
                for (d, (&g, &w)) in got.iter().zip(want).enumerate() {
                    if w != 0.0 {
                        assert_eq!(g > 0.0, w > 0.0, "layer {l} head {h} dim {d}");
                    }
                }
            }
        }
    }

    /// **The raw rows are the band's signed layers**, `[token][layer-head]`:
    /// a band whose every value is its capture layer's index reads back as
    /// the three signed layers' indices.
    #[test]
    fn the_raw_rows_are_the_signed_layers() {
        let params = qwen4exp::params();
        let layers = 12;
        let w = layers * N_KV_HEAD * HEAD_DIM;
        let values: Vec<f32> = (0..2 * w)
            .map(|i| ((i % w) / (N_KV_HEAD * HEAD_DIM)) as f32)
            .collect();
        let band = ProbeBand {
            layers,
            n_kv_head: N_KV_HEAD,
            head_dim: HEAD_DIM,
            values,
        };
        let rows = raw_rows(&band, &params, 1..2).unwrap();
        assert_eq!(rows.len(), LH * HEAD_DIM);
        for l in 0..SIG_LAYERS {
            let at = l * N_KV_HEAD * HEAD_DIM;
            assert!(rows[at..at + N_KV_HEAD * HEAD_DIM]
                .iter()
                .all(|&x| x == params.capture[l] as f32));
        }
    }
}
