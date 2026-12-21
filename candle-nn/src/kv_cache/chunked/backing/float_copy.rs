//! A float copy of a sealed sequence with chosen chunks' K or V written over
//! it: what the reading adapter's trial reads (`docs/kv_reading_adapter.md`
//! §9) — the stored K/V of the placed sections corrected on the host, laid
//! back where the attention reads it.
//!
//! The copy is the sequence dequantized into temporary F16 bands
//! (`dequantize_sealed_copying`), and the writes go into those. A chunk the
//! copy writes is converted into bands of its own even when its bands are float
//! already — a float chunk passed through would keep the bands every other
//! reader shares. A chunk the convert cannot read passes through, and a write
//! there is counted, never written.

#[cfg(feature = "cuda")]
use super::dump::read_float_band;
#[cfg(feature = "cuda")]
use super::values::write_logical;
use super::*;
use crate::kv_cache::chunked::types::KvSide;
#[cfg(feature = "cuda")]
use crate::kv_cache::SealedSequence;

/// One chunk's side, `[head][token][dim]` in logical order over the chunk's
/// window, to write over a copy.
#[derive(Debug, Clone, PartialEq)]
pub struct ChunkWrite {
    /// The chunk, by its index in the sequence.
    pub chunk: usize,
    pub side: KvSide,
    pub values: Vec<f32>,
}

/// A float band's bytes, little-endian, in the band's own `dtype`.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
fn band_bytes(values: &[f32], dtype: DType) -> Result<Vec<u8>> {
    Ok(match dtype {
        DType::F16 => values
            .iter()
            .flat_map(|v| half::f16::from_f32(*v).to_le_bytes())
            .collect(),
        DType::BF16 => values
            .iter()
            .flat_map(|v| half::bf16::from_f32(*v).to_le_bytes())
            .collect(),
        DType::F32 => values.iter().flat_map(|v| v.to_le_bytes()).collect(),
        other => candle::bail!("band_bytes: {other:?} is not a band this copy writes"),
    })
}

#[cfg(feature = "cuda")]
impl ChunkedKvBacking {
    /// `seq` dequantized into temporary float bands, every chunk `writes`
    /// names in bands of its own, with `writes` laid over them; and how many
    /// writes were refused because the convert could not read their chunk, so
    /// a band they touch is still one another reader holds. The copy's bands
    /// free when it is dropped.
    pub fn float_copy_with(
        &self,
        seq: &SealedSequence,
        writes: &[ChunkWrite],
    ) -> Result<(SealedSequence, usize)> {
        use super::super::dequantize_sealed_copying;

        let Device::Cuda(cuda_dev) = &self.inner.device else {
            candle::bail!("float_copy_with: requires a CUDA device");
        };
        let n_kv_head = self.inner.n_kv_head;
        let head_dim = self.inner.head_dim;
        let elems = self.inner.elems_per_chunk();
        let stream = cuda_dev.cuda_stream();
        let written: HashSet<usize> = writes.iter().map(|w| w.chunk).collect();
        let copy =
            dequantize_sealed_copying(self, &[seq], &self.inner.device, &stream, &|_, c| {
                written.contains(&c)
            })?
            .into_iter()
            .next()
            .ok_or_else(|| candle::Error::Msg("float_copy_with: no sequence back".into()))?;
        let mut refused = 0;
        for w in writes {
            let (Some(orig), Some(chunk)) = (seq.chunks.get(w.chunk), copy.chunks.get(w.chunk))
            else {
                candle::bail!(
                    "float_copy_with: chunk {} of {} chunks",
                    w.chunk,
                    seq.chunks.len()
                );
            };
            let gid = |c: &'_ SealedChunk, h: usize, p: usize| match w.side {
                KvSide::K => c.gids.k_gid_pal(h, p).raw(),
                KvSide::V => c.gids.v_gid_pal(h, p).raw(),
            };
            let bands_at: Vec<(usize, usize)> = (0..n_kv_head)
                .flat_map(|h| (0..N_PALETTE).map(move |p| (h, p)))
                .collect();
            if bands_at
                .iter()
                .any(|&(h, p)| gid(orig, h, p) == gid(chunk, h, p))
            {
                refused += 1;
                continue;
            }
            let (fmt, pal) = match w.side {
                KvSide::K => (&chunk.k_fmt, &chunk.k_pal),
                KvSide::V => (&chunk.v_fmt, &chunk.v_pal),
            };
            let tags: Vec<ArenaFormatTag> = (0..n_kv_head * N_PALETTE)
                .map(|b| {
                    fmt.get(b)
                        .map_or(ArenaFormatTag::Invalid, |t| ArenaFormatTag::from_u8(*t))
                })
                .collect();
            let mut bands = self.inner.storage.read(|s| {
                let arenas = s.arenas();
                bands_at
                    .iter()
                    .enumerate()
                    .map(|(b, &(h, p))| {
                        let g = match w.side {
                            KvSide::K => chunk.gids.k_gid_pal(h, p),
                            KvSide::V => chunk.gids.v_gid_pal(h, p),
                        };
                        read_float_band(arenas.get(&g.arena_idx())?, g.chunk_idx(), tags[b], elems)
                    })
                    .collect::<Option<Vec<Vec<f32>>>>()
            })?;
            let Some(bands) = bands.as_mut() else {
                candle::bail!(
                    "float_copy_with: chunk {}'s {:?} bands are not float",
                    w.chunk,
                    w.side
                );
            };
            write_logical(
                bands,
                &w.values,
                pal,
                n_kv_head,
                head_dim,
                usize::from(chunk.offset),
                usize::from(chunk.token_count),
            )?;
            for (b, &(h, p)) in bands_at.iter().enumerate() {
                let g = match w.side {
                    KvSide::K => chunk.gids.k_gid_pal(h, p),
                    KvSide::V => chunk.gids.v_gid_pal(h, p),
                };
                let dtype = tags[b].to_dtype().ok_or_else(|| {
                    candle::Error::Msg(format!("float_copy_with: band {b} has no float type"))
                })?;
                let bytes = band_bytes(&bands[b], dtype)?;
                self.inner.storage.try_write(|s| {
                    let arena = s.arenas_mut().get_mut(&g.arena_idx()).ok_or_else(|| {
                        candle::Error::Msg(format!("float_copy_with: arena {} gone", g.arena_idx()))
                    })?;
                    arena.write_slot_from_bytes(g.chunk_idx(), &bytes)
                })?;
            }
        }
        Ok((copy, refused))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A band's bytes are its values in its own type, little-endian.**
    #[test]
    fn a_bands_bytes_are_its_values_in_its_type() {
        assert_eq!(
            band_bytes(&[1.0, -2.0], DType::F16).unwrap(),
            vec![0x00, 0x3c, 0x00, 0xc0]
        );
        assert_eq!(band_bytes(&[1.0], DType::BF16).unwrap(), vec![0x80, 0x3f]);
        assert_eq!(
            band_bytes(&[1.0], DType::F32).unwrap(),
            vec![0, 0, 0x80, 0x3f]
        );
        assert!(band_bytes(&[1.0], DType::U8).is_err());
    }
}
