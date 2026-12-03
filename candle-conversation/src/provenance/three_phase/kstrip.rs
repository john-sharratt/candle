//! Phase 3's keys as the card holds them (`docs/provenance_selection_v2.md`
//! §9.11): a section's L43 K in Q2_K, laid as fixed-size K pages beside its
//! signature pages.
//!
//! Each (token, head) row of 256 values is one Q2_K block (ggml's
//! `block_q2_K`, 84 B: 16 scale bytes, 64 code bytes, `d` and `dmin` as f16).
//! K page `i` holds the blocks of tokens `32 i .. 32 i + 32`, head by head,
//! `[head][token]`; a partial last page is zero past its tokens.

use candle::quantized::{GgmlDType, QTensor};
use candle::{Device, Result, Tensor};
use candle_nn::kv_cache::decode_cold_keys;
use half::f16;

use super::forward::cold_view;
use crate::persistence::record::ChunkPayload;

/// Values a block: one head's row.
pub const K_DIM: usize = 256;
/// Bytes a Q2_K block.
pub const K_BLOCK: usize = 84;
/// Tokens a K page, a signature page's.
pub const K_PAGE_TOKENS: usize = 32;

/// Bytes a K page of `n_kv_head` heads.
pub fn k_page_bytes(n_kv_head: usize) -> usize {
    n_kv_head * K_PAGE_TOKENS * K_BLOCK
}

/// The K pages of a section: `keys` is `[head][token][256]`, `tokens` a head.
pub fn kstrip(keys: &[f32], tokens: usize, n_kv_head: usize) -> Result<Vec<u8>> {
    if keys.len() != n_kv_head * tokens * K_DIM {
        candle::bail!(
            "kstrip: {} values for {n_kv_head} heads × {tokens} tokens × {K_DIM}",
            keys.len()
        );
    }
    let pages = tokens.div_ceil(K_PAGE_TOKENS);
    let mut out = vec![0u8; pages * k_page_bytes(n_kv_head)];
    if tokens == 0 {
        return Ok(out);
    }
    for h in 0..n_kv_head {
        let rows = Tensor::from_slice(
            &keys[h * tokens * K_DIM..(h + 1) * tokens * K_DIM],
            (tokens, K_DIM),
            &Device::Cpu,
        )?;
        let blocks = QTensor::quantize(&rows, GgmlDType::Q2_K)?
            .data()?
            .into_owned();
        for t in 0..tokens {
            let (p, s) = (t / K_PAGE_TOKENS, t % K_PAGE_TOKENS);
            let at = p * k_page_bytes(n_kv_head) + (h * K_PAGE_TOKENS + s) * K_BLOCK;
            out[at..at + K_BLOCK].copy_from_slice(&blocks[t * K_BLOCK..(t + 1) * K_BLOCK]);
        }
    }
    Ok(out)
}

/// A section's keys, `[head][token][dim]`, from its records' decoded keys in
/// token order: each `[head][token][dim]` over its own tokens.
pub fn gather_keys(
    records: &[Vec<f32>],
    n_kv_head: usize,
    head_dim: usize,
    tokens: usize,
) -> Result<Vec<f32>> {
    let mut keys = vec![0f32; n_kv_head * tokens * head_dim];
    let mut at = 0usize;
    for k in records {
        let n = k.len() / (n_kv_head * head_dim);
        if n * n_kv_head * head_dim != k.len() || at + n > tokens {
            candle::bail!(
                "kstrip: a record of {} values at token {at} of {tokens}",
                k.len()
            );
        }
        for h in 0..n_kv_head {
            let dst = (h * tokens + at) * head_dim;
            keys[dst..dst + n * head_dim].copy_from_slice(&k[h * n * head_dim..][..n * head_dim]);
        }
        at += n;
    }
    if at != tokens {
        candle::bail!("kstrip: the records hold {at} tokens of {tokens}");
    }
    Ok(keys)
}

/// The K pages of a section from its stored chunk records at one layer, each
/// with its tokens, in token order.
pub fn kstrip_from_records(
    records: &[(ChunkPayload, u64)],
    n_kv_head: usize,
    tokens: usize,
) -> Result<Vec<u8>> {
    let decoded = records
        .iter()
        .map(|(p, n)| decode_cold_keys(&cold_view(p, *n), n_kv_head, K_DIM))
        .collect::<Result<Vec<_>>>()?;
    kstrip(
        &gather_keys(&decoded, n_kv_head, K_DIM, tokens)?,
        tokens,
        n_kv_head,
    )
}

/// One Q2_K block's 256 values, as ggml's `dequantize_row_q2_K` reads them:
/// value `e` of half `n = e / 128` is sub-block `j = (e % 128) / 32`'s code at
/// byte `32 n + l` (`l = e % 16`, plus 16 for the second 16 of the 32), shifted
/// by `2 j`, times `d · (s & 15)` less `dmin · (s >> 4)`, `s` the scale byte
/// `8 n + 2 j` (plus 1 for the second 16).
pub fn dequant_block(b: &[u8]) -> [f32; K_DIM] {
    let d = f16::from_le_bytes([b[80], b[81]]).to_f32();
    let dmin = f16::from_le_bytes([b[82], b[83]]).to_f32();
    let mut out = [0f32; K_DIM];
    for (e, o) in out.iter_mut().enumerate() {
        let (n, r) = (e / 128, e % 128);
        let (j, w) = (r / 32, r % 32);
        let (second, l) = (w / 16, w % 16);
        let sc = b[n * 8 + j * 2 + second];
        let code = (b[16 + n * 32 + l + 16 * second] >> (2 * j)) & 3;
        *o = d * (sc & 15) as f32 * code as f32 - dmin * (sc >> 4) as f32;
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A deterministic spread of values in about ±4.
    fn value(seed: usize) -> f32 {
        let x = (seed as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15) >> 40;
        (x % 2001) as f32 / 250.0 - 4.0
    }

    /// **A block reads back as ggml reads it**: the host decoder of one block
    /// equals the quantized tensor's own dequantization, bit for bit, over
    /// three rows.
    #[test]
    fn a_block_reads_back_as_ggml_reads_it() {
        let v: Vec<f32> = (0..3 * K_DIM).map(value).collect();
        let t = Tensor::from_vec(v, (3, K_DIM), &Device::Cpu).unwrap();
        let q = QTensor::quantize(&t, GgmlDType::Q2_K).unwrap();
        let bytes = q.data().unwrap().into_owned();
        let want: Vec<f32> = q
            .dequantize(&Device::Cpu)
            .unwrap()
            .flatten_all()
            .unwrap()
            .to_vec1()
            .unwrap();
        assert_eq!(bytes.len(), 3 * K_BLOCK);
        for r in 0..3 {
            let got = dequant_block(&bytes[r * K_BLOCK..(r + 1) * K_BLOCK]);
            assert_eq!(
                got.iter().map(|x| x.to_bits()).collect::<Vec<_>>(),
                want[r * K_DIM..(r + 1) * K_DIM]
                    .iter()
                    .map(|x| x.to_bits())
                    .collect::<Vec<_>>(),
                "row {r}"
            );
        }
    }

    /// **K pages lay each token's blocks head by head, a partial page zero
    /// past its tokens**: 40 tokens of two heads are two pages of 5,376 B;
    /// token 33's head-1 block is page 1's second block of head 1, its bytes
    /// the row's own, and page 1 is zero past token 39.
    #[test]
    fn k_pages_lay_tokens_head_by_head() {
        let tokens = 40;
        let keys: Vec<f32> = (0..2 * tokens * K_DIM).map(|i| value(i + 7)).collect();
        let pages = kstrip(&keys, tokens, 2).unwrap();
        assert_eq!(k_page_bytes(2), 5_376);
        assert_eq!(pages.len(), 2 * 5_376);
        let row = Tensor::from_slice(
            &keys[(tokens + 33) * K_DIM..(tokens + 34) * K_DIM],
            (1, K_DIM),
            &Device::Cpu,
        )
        .unwrap();
        let want = QTensor::quantize(&row, GgmlDType::Q2_K)
            .unwrap()
            .data()
            .unwrap()
            .into_owned();
        let at = 5_376 + (K_PAGE_TOKENS + 1) * K_BLOCK;
        assert_eq!(&pages[at..at + K_BLOCK], &want[..]);
        for h in 0..2 {
            let past = 5_376 + (h * K_PAGE_TOKENS + 8) * K_BLOCK;
            let end = 5_376 + (h + 1) * K_PAGE_TOKENS * K_BLOCK;
            assert!(pages[past..end].iter().all(|&b| b == 0), "head {h}");
        }
        assert!(kstrip(&keys[1..], tokens, 2).is_err());
    }

    /// **Records gather head by head in token order**: two heads of 2 dims,
    /// records of 2 and 1 tokens, each `[head][token][dim]` over its own
    /// tokens, make the section's `[head][token][dim]`; records that fall
    /// short of or past the tokens are refused.
    #[test]
    fn records_gather_head_by_head() {
        // Value = head·100 + token·10 + dim.
        let a = vec![0.0, 1.0, 10.0, 11.0, 100.0, 101.0, 110.0, 111.0];
        let b = vec![20.0, 21.0, 120.0, 121.0];
        let both = [a, b];
        let keys = gather_keys(&both, 2, 2, 3).unwrap();
        assert_eq!(
            keys,
            vec![0.0, 1.0, 10.0, 11.0, 20.0, 21.0, 100.0, 101.0, 110.0, 111.0, 120.0, 121.0]
        );
        assert!(gather_keys(&both[..1], 2, 2, 3).is_err());
        assert!(gather_keys(&both, 2, 2, 2).is_err());
    }
}
