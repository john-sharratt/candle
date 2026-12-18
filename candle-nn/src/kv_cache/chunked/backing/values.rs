//! Reads a sealed sequence's V back to host floats, in logical dim order.
//!
//! The reading adapter's fit compares the V a section's tokens carry sealed with
//! the V the same tokens carry fresh, per KV head. That needs V as the model
//! wrote it — `[head][token][dim]` over the tokens a chunk's window holds — not
//! as the arena stores it, which is quantized per `(head, palette)` band with
//! the head's dims scattered across palettes by its palette map.
//!
//! The read dequantizes the sequence's full chunks into temporary F16 bands
//! (`dequantize_sealed_in_place`, the corpus untouched), decodes each band on
//! the host, and gathers the palettes back into logical dim order.

use super::*;
#[cfg(feature = "cuda")]
use crate::kv_cache::SealedSequence;

/// One sealed chunk's V over the tokens its window holds.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkValues {
    /// Tokens the window holds.
    pub tokens: usize,
    /// `[head][token][dim]` — `n_kv_head * tokens * head_dim` floats.
    pub values: Vec<f32>,
}

/// The palette of logical dim `d` in one head's 2-bit-packed palette map.
fn palette_of(map: &[u8], d: usize) -> usize {
    ((map[d / 4] >> (2 * (d % 4))) & 0x3) as usize
}

/// Gather one chunk's V bands into logical `[head][token][dim]` order.
///
/// `bands` holds one decoded band per `(head, palette)` in `h * N_PALETTE + p`
/// order, each `CHUNK_SIZE` slot rows of `head_dim / N_PALETTE` floats. `pal`
/// is the chunk's V palette map, `head_dim / 4` bytes per head, or empty for the
/// identity layout. Logical dim `d` of head `h` lives in palette `pal(d)` at
/// the position counting the lower dims of the same palette — the rank the
/// kernels compute. The window's tokens are slot rows `offset..offset + tokens`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(super) fn logical_values(
    bands: &[Vec<f32>],
    pal: &[u8],
    n_kv_head: usize,
    head_dim: usize,
    offset: usize,
    tokens: usize,
) -> Result<Vec<f32>> {
    let sub = head_dim / N_PALETTE;
    let pal_bytes = head_dim / 4;
    if bands.len() != n_kv_head * N_PALETTE {
        candle::bail!(
            "logical_values: {} bands for {n_kv_head} heads × {N_PALETTE} palettes",
            bands.len()
        );
    }
    if let Some(short) = bands.iter().find(|b| b.len() < CHUNK_SIZE * sub) {
        candle::bail!(
            "logical_values: band of {} floats, a chunk needs {}",
            short.len(),
            CHUNK_SIZE * sub
        );
    }
    if offset + tokens > CHUNK_SIZE {
        candle::bail!("logical_values: window {offset}+{tokens} past the chunk's {CHUNK_SIZE}");
    }
    if !pal.is_empty() && pal.len() != n_kv_head * pal_bytes {
        candle::bail!(
            "logical_values: palette map of {} bytes for {n_kv_head} heads of {pal_bytes}",
            pal.len()
        );
    }

    let mut out = Vec::with_capacity(n_kv_head * tokens * head_dim);
    for h in 0..n_kv_head {
        // (palette, position within it) of each logical dim of this head.
        let mut place = Vec::with_capacity(head_dim);
        let mut filled = [0usize; N_PALETTE];
        for d in 0..head_dim {
            let p = if pal.is_empty() {
                d / sub
            } else {
                palette_of(&pal[h * pal_bytes..(h + 1) * pal_bytes], d)
            };
            if filled[p] == sub {
                candle::bail!(
                    "logical_values: head {h}'s palette map puts over {sub} dims in palette {p}"
                );
            }
            place.push((p, filled[p]));
            filled[p] += 1;
        }
        for t in offset..offset + tokens {
            for &(p, i) in &place {
                out.push(bands[h * N_PALETTE + p][t * sub + i]);
            }
        }
    }
    Ok(out)
}

#[cfg(feature = "cuda")]
impl ChunkedKvBacking {
    /// Every chunk of `seq`'s V, as [`ChunkValues`] in the sequence's order.
    ///
    /// Chunks holding a quantized band are dequantized over their windows into
    /// temporary F16 bands, which free when the read returns; float chunks are
    /// read as they stand. A chunk off the GPU in a quantized format is refused — the reader
    /// decodes floats only, and the sequences it is given live in a slot.
    pub fn read_sealed_values(&self, seq: &SealedSequence) -> Result<Vec<ChunkValues>> {
        use super::super::dequantize_sealed_in_place;
        use dump::read_float_band;

        let Device::Cuda(cuda_dev) = &self.inner.device else {
            candle::bail!("read_sealed_values: requires a CUDA device");
        };
        let n_kv_head = self.inner.n_kv_head;
        let head_dim = self.inner.head_dim;
        let elems = self.inner.elems_per_chunk();
        let stream = cuda_dev.cuda_stream();
        let floats =
            dequantize_sealed_in_place(self, &[seq], &self.inner.device, &stream, &mut None)?;
        let Some(floats) = floats.first() else {
            candle::bail!("read_sealed_values: dequantize returned no sequence");
        };

        let mut out = Vec::with_capacity(floats.chunks.len());
        for (c, chunk) in floats.chunks.iter().enumerate() {
            let tokens = usize::from(chunk.token_count);
            let bands = self.inner.storage.read(|s| {
                let arenas = s.arenas();
                (0..n_kv_head * N_PALETTE)
                    .map(|bidx| {
                        let gid = chunk.gids.v_gid_pal(bidx / N_PALETTE, bidx % N_PALETTE);
                        let tag = ArenaFormatTag::from_u8(*chunk.v_fmt.get(bidx)?);
                        read_float_band(arenas.get(&gid.arena_idx())?, gid.chunk_idx(), tag, elems)
                    })
                    .collect::<Option<Vec<Vec<f32>>>>()
            })?;
            let Some(bands) = bands else {
                candle::bail!(
                    "read_sealed_values: chunk {c} (window {}+{tokens}, V formats {:?}) has a V \
                     band that is not a float on the GPU",
                    chunk.offset,
                    chunk
                        .v_fmt
                        .iter()
                        .map(|t| ArenaFormatTag::from_u8(*t))
                        .collect::<Vec<_>>()
                );
            };
            let values = logical_values(
                &bands,
                &chunk.v_pal,
                n_kv_head,
                head_dim,
                usize::from(chunk.offset),
                tokens,
            )?;
            out.push(ChunkValues { tokens, values });
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Bands for `n_kv_head` heads of `head_dim`, each float naming where it
    /// sits: `h·10000 + p·1000 + slot·10 + i`.
    fn named_bands(n_kv_head: usize, head_dim: usize) -> Vec<Vec<f32>> {
        let sub = head_dim / N_PALETTE;
        (0..n_kv_head * N_PALETTE)
            .map(|bidx| {
                let (h, p) = (bidx / N_PALETTE, bidx % N_PALETTE);
                (0..CHUNK_SIZE * sub)
                    .map(|e| (h * 10000 + p * 1000 + (e / sub) * 10 + e % sub) as f32)
                    .collect()
            })
            .collect()
    }

    #[test]
    fn identity_map_reads_palettes_in_order() {
        // head_dim 8: two dims per palette.
        let bands = named_bands(1, 8);
        let got = logical_values(&bands, &[], 1, 8, 0, 2).unwrap();
        assert_eq!(
            got,
            vec![
                0.0, 1.0, 1000.0, 1001.0, 2000.0, 2001.0, 3000.0, 3001.0, // token 0
                10.0, 11.0, 1010.0, 1011.0, 2010.0, 2011.0, 3010.0, 3011.0, // token 1
            ]
        );
    }

    #[test]
    fn window_offset_selects_slot_rows() {
        let bands = named_bands(1, 8);
        let got = logical_values(&bands, &[], 1, 8, 5, 1).unwrap();
        assert_eq!(
            got,
            vec![50.0, 51.0, 1050.0, 1051.0, 2050.0, 2051.0, 3050.0, 3051.0]
        );
    }

    #[test]
    fn scattered_map_gathers_by_rank_per_head() {
        // head_dim 8 → 2 bytes per head, dim 0 in the low bits. Head 0 dims'
        // palettes 3,0,0,1,2,1,3,2; head 1 the identity 0,0,1,1,2,2,3,3.
        let pal = [0b01_00_00_11, 0b10_11_01_10, 0b01_01_00_00, 0b11_11_10_10];
        let bands = named_bands(2, 8);
        let got = logical_values(&bands, &pal, 2, 8, 0, 1).unwrap();
        assert_eq!(
            got,
            vec![
                3000.0, 0.0, 1.0, 1000.0, 2000.0, 1001.0, 3001.0, 2001.0, // head 0
                10000.0, 10001.0, 11000.0, 11001.0, 12000.0, 12001.0, 13000.0, 13001.0,
            ]
        );
    }

    #[test]
    fn overfull_palette_is_refused() {
        // Every dim in palette 0.
        let bands = named_bands(1, 8);
        assert!(logical_values(&bands, &[0, 0], 1, 8, 0, 1).is_err());
    }

    #[test]
    fn window_past_the_chunk_is_refused() {
        let bands = named_bands(1, 8);
        assert!(logical_values(&bands, &[], 1, 8, 30, 3).is_err());
    }
}
