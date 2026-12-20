//! Reads the Q a sealed sequence's R16 chunks co-store, in logical dim order.
//!
//! The R16 K format keeps, beside each token's K, the Q of the first query head
//! of its KV group, F16 and un-rotated: per `(head, palette)` band, one 128-byte
//! block a sub-dim, the block's first 64 bytes the 32 tokens' K at that dim and
//! its last 64 their Q. The attention-space measure of the reading adapter
//! (`docs/kv_reading_adapter.md` §5.4) scores a reader's queries against placed
//! keys, so it reads a capture's reader rows back as Q, in the dim order and
//! frame the K reads give ([`super::values`]).

use super::values::logical_values;
use super::*;
#[cfg(feature = "cuda")]
use crate::kv_cache::SealedSequence;

/// Bytes an R16 block holds a sub-dim in: 32 F16 K, then 32 F16 Q.
const R16_BLOCK: usize = 128;

/// The Q of one R16 `(head, palette)` band, token-major — `CHUNK_SIZE` rows of
/// `sub` floats — from the band's raw bytes, dim-major in blocks of
/// [`R16_BLOCK`].
pub(super) fn r16_queries(bytes: &[u8], sub: usize) -> Result<Vec<f32>> {
    if bytes.len() < sub * R16_BLOCK {
        candle::bail!(
            "r16_queries: {} bytes, a band of {sub} sub-dims needs {}",
            bytes.len(),
            sub * R16_BLOCK
        );
    }
    let mut out = Vec::with_capacity(CHUNK_SIZE * sub);
    for t in 0..CHUNK_SIZE {
        for d in 0..sub {
            let at = d * R16_BLOCK + 64 + t * 2;
            out.push(half::f16::from_le_bytes([bytes[at], bytes[at + 1]]).to_f32());
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
impl ChunkedKvBacking {
    /// The Q each chunk of `seq` co-stores, in the sequence's order: a chunk
    /// whose every K band is R16 on the GPU gives `[head][token][dim]` over its
    /// window, any other `None` — its Q was never kept, or was dropped when the
    /// chunk converted.
    pub fn read_sealed_queries(&self, seq: &SealedSequence) -> Result<Vec<Option<ChunkValues>>> {
        let n_kv_head = self.inner.n_kv_head;
        let head_dim = self.inner.head_dim;
        let sub = head_dim / N_PALETTE;
        let mut out = Vec::with_capacity(seq.chunks.len());
        for chunk in &seq.chunks {
            let tokens = usize::from(chunk.token_count);
            let all_r16 = (0..n_kv_head * N_PALETTE).all(|b| {
                chunk
                    .k_fmt
                    .get(b)
                    .is_some_and(|&t| ArenaFormatTag::from_u8(t) == ArenaFormatTag::R16)
            });
            if !all_r16 {
                out.push(None);
                continue;
            }
            let bands = self.inner.storage.read(|s| {
                let arenas = s.arenas();
                (0..n_kv_head * N_PALETTE)
                    .map(|bidx| {
                        let (h, p) = (bidx / N_PALETTE, bidx % N_PALETTE);
                        let gid = chunk.gids.k_gid_pal(h, p);
                        let Some(arena) = arenas.get(&gid.arena_idx()) else {
                            return Ok(None);
                        };
                        let Ok(view) = arena.slot_bytes(gid.chunk_idx(), sub * R16_BLOCK) else {
                            return Ok(None);
                        };
                        Ok(Some(r16_queries(&view.to_vec1::<u8>()?, sub)?))
                    })
                    .collect::<Result<Option<Vec<Vec<f32>>>>>()
            })??;
            let Some(bands) = bands else {
                out.push(None);
                continue;
            };
            let values = logical_values(
                &bands,
                &chunk.k_pal,
                n_kv_head,
                head_dim,
                usize::from(chunk.offset),
                tokens,
            )?;
            out.push(Some(ChunkValues { tokens, values }));
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Q is the back half of each sub-dim's block**, token-major out: a band
    /// of two sub-dims whose K bytes are all 0xFF and whose Q at (token t, dim
    /// d) is the F16 of `t + 0.5·d`.
    #[test]
    fn q_is_the_back_half_of_each_block() {
        let sub = 2;
        let mut bytes = vec![0xFFu8; sub * R16_BLOCK];
        for d in 0..sub {
            for t in 0..CHUNK_SIZE {
                let q = half::f16::from_f32(t as f32 + 0.5 * d as f32).to_le_bytes();
                let at = d * R16_BLOCK + 64 + t * 2;
                bytes[at..at + 2].copy_from_slice(&q);
            }
        }
        // Token 3, dim 1: 3.5 is F16 0x4300.
        assert_eq!(
            &bytes[R16_BLOCK + 64 + 6..R16_BLOCK + 64 + 8],
            &[0x00, 0x43]
        );
        let q = r16_queries(&bytes, sub).unwrap();
        assert_eq!(q.len(), CHUNK_SIZE * sub);
        assert_eq!(&q[..4], &[0.0, 0.5, 1.0, 1.5]);
        assert_eq!(q[3 * sub + 1], 3.5);
        assert!(r16_queries(&bytes[..R16_BLOCK], sub).is_err());
    }
}
