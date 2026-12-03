//! One cold chunk's keys as floats, on the host.
//!
//! A chunk image as the log holds it ([`ColdChunk`]) carries every band of every
//! head: for each `(head, palette)` a K band then a V band, each in its own
//! format, each as long as its tag says. This reads the K bands back to
//! `[head][token][dim]` floats exactly as the attention kernels see them:
//!
//! - each band decoded from its tag — a float tag read as its dtype, a
//!   quantized tag through the band codec, every format the arenas store;
//! - each band divided by its palette's outer scale, as the kernels divide at
//!   read time;
//! - the palettes laid back into head dims through the chunk's palette map.
//!
//! Only the window's tokens come back — `offset..offset + token_count` of the
//! chunk's `CHUNK_SIZE` — so a caller concatenating a stream's chunks gets
//! its tokens in order. The dims are in the order K was stored in, which is
//! the order the captured Q is stored in, so a dot product of the two is the
//! kernels' own contraction.

use std::ops::Range;

use candle::{DType, Device, Result, Tensor};

use super::band_codec::decode_band;
use super::palette_layout::palette_columns;
use super::size_class::{elems_per_chunk, payload_bytes_for_tag};
use super::ColdChunk;
use crate::kv_cache::arena_table::{ArenaFormatTag, N_PALETTE};
use crate::kv_cache::KvFormat;
use crate::CHUNK_SIZE;

/// One chunk's K bands, located: each band's dims, the window, and each
/// `(head, palette)` band's byte range in the image.
pub(super) struct KBands {
    pub(super) sub: usize,
    pub(super) start: usize,
    pub(super) count: usize,
    pub(super) ranges: Vec<Range<usize>>,
}

impl KBands {
    /// `chunk`'s K bands for `n_kv_head` heads of `head_dim`, the image
    /// checked against the lengths its tags give; `who` names the caller in a
    /// refusal.
    pub(super) fn of(
        chunk: &ColdChunk<'_>,
        n_kv_head: usize,
        head_dim: usize,
        who: &str,
    ) -> Result<Self> {
        let bands = n_kv_head * N_PALETTE;
        if chunk.k_fmt.len() != bands || chunk.v_fmt.len() != bands {
            candle::bail!(
                "{who}: {} K and {} V band formats for {n_kv_head} heads × {N_PALETTE} palettes",
                chunk.k_fmt.len(),
                chunk.v_fmt.len()
            );
        }
        if !head_dim.is_multiple_of(N_PALETTE) {
            candle::bail!("{who}: head_dim {head_dim} does not split into {N_PALETTE} palettes");
        }
        let sub = head_dim / N_PALETTE;
        let pal_bytes = head_dim / 4;
        if !chunk.k_pal.is_empty() && chunk.k_pal.len() != n_kv_head * pal_bytes {
            candle::bail!(
                "{who}: {} K palette-map bytes for {n_kv_head} heads of {pal_bytes}",
                chunk.k_pal.len()
            );
        }
        if !chunk.k_scale.is_empty() && chunk.k_scale.len() != bands {
            candle::bail!(
                "{who}: {} K outer scales for {bands} bands",
                chunk.k_scale.len()
            );
        }
        let start = chunk.offset as usize;
        let count = chunk.token_count as usize;
        if start + count > CHUNK_SIZE {
            candle::bail!("{who}: window {start}+{count} past a {CHUNK_SIZE}-token chunk");
        }
        // Every band's byte range, K and V interleaved as the image lays them.
        let elems = elems_per_chunk(sub);
        let mut ranges = Vec::with_capacity(bands);
        let mut off = 0usize;
        for b in 0..bands {
            for (tag, is_k) in [(chunk.k_fmt[b], true), (chunk.v_fmt[b], false)] {
                let len = payload_bytes_for_tag(ArenaFormatTag::from_u8(tag), elems).ok_or_else(
                    || candle::Error::Msg(format!("{who}: band tag {tag} has no payload length")),
                )?;
                if is_k {
                    ranges.push(off..off + len);
                }
                off += len;
            }
        }
        if off != chunk.kv_bytes.len() {
            candle::bail!(
                "{who}: the bands need {off} bytes, the image holds {}",
                chunk.kv_bytes.len()
            );
        }
        Ok(Self {
            sub,
            start,
            count,
            ranges,
        })
    }

    /// Head `h`'s column of each head dim in its palettes laid end to end.
    pub(super) fn columns(chunk: &ColdChunk<'_>, h: usize, head_dim: usize) -> Vec<u32> {
        let pal_bytes = head_dim / 4;
        if chunk.k_pal.is_empty() {
            (0..head_dim as u32).collect()
        } else {
            palette_columns(
                &chunk.k_pal[h * pal_bytes..(h + 1) * pal_bytes],
                head_dim,
                N_PALETTE,
            )
        }
    }
}

/// The K of one chunk's window: `[n_kv_head][token_count][head_dim]` floats.
pub fn decode_cold_keys(
    chunk: &ColdChunk<'_>,
    n_kv_head: usize,
    head_dim: usize,
) -> Result<Vec<f32>> {
    let KBands {
        sub,
        start,
        count,
        ranges: k_ranges,
    } = KBands::of(chunk, n_kv_head, head_dim, "decode_cold_keys")?;

    let mut out = vec![0f32; n_kv_head * count * head_dim];
    for h in 0..n_kv_head {
        let columns = KBands::columns(chunk, h, head_dim);
        // `[palette][token][rank]`, each band divided by its outer scale.
        let mut laid = Vec::with_capacity(N_PALETTE * CHUNK_SIZE * sub);
        for p in 0..N_PALETTE {
            let b = h * N_PALETTE + p;
            let mut band = stored_band(
                &chunk.kv_bytes[k_ranges[b].clone()],
                ArenaFormatTag::from_u8(chunk.k_fmt[b]),
                sub,
            )?;
            let scale = chunk.k_scale.get(b).copied().unwrap_or(1.0);
            if scale != 1.0 {
                band.iter_mut().for_each(|x| *x /= scale);
            }
            laid.extend_from_slice(&band);
        }
        for t in 0..count {
            let row = &mut out[(h * count + t) * head_dim..(h * count + t + 1) * head_dim];
            for (d, &c) in columns.iter().enumerate() {
                let (p, r) = (c as usize / sub, c as usize % sub);
                row[d] = laid[(p * CHUNK_SIZE + start + t) * sub + r];
            }
        }
    }
    Ok(out)
}

/// One band's stored values, token-major `[CHUNK_SIZE][sub]`.
pub(super) fn stored_band(bytes: &[u8], tag: ArenaFormatTag, sub: usize) -> Result<Vec<f32>> {
    match tag.to_kv_format() {
        Some(KvFormat::Float(DType::F32)) => Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect()),
        Some(KvFormat::Float(dtype)) => {
            Tensor::from_raw_buffer(bytes, dtype, &[CHUNK_SIZE * sub], &Device::Cpu)?
                .to_dtype(DType::F32)?
                .to_vec1::<f32>()
        }
        Some(KvFormat::Quantized(qf)) => decode_band(bytes, qf, true, sub),
        None => candle::bail!("band tag {tag:?} names no storage format, so it cannot be read"),
    }
}

#[cfg(test)]
mod tests {
    use half::f16;

    use super::super::band_codec::encode_band;
    use super::*;
    use crate::kv_cache::QuantFormat;

    const HEAD_DIM: usize = 8;
    const SUB: usize = HEAD_DIM / N_PALETTE;

    /// `value(t, d)` as one head's F16 bands, palette `p` holding the dims
    /// `columns` places in it, each times `scale[p]`.
    fn f16_bands(value: impl Fn(usize, usize) -> f32, columns: &[u32], scale: &[f32]) -> Vec<u8> {
        let mut out = Vec::new();
        for (p, &s) in scale.iter().enumerate().take(N_PALETTE) {
            let mut band = vec![0f32; CHUNK_SIZE * SUB];
            for (d, &c) in columns.iter().enumerate() {
                if c as usize / SUB == p {
                    for t in 0..CHUNK_SIZE {
                        band[t * SUB + c as usize % SUB] = value(t, d) * s;
                    }
                }
            }
            out.extend(band.iter().flat_map(|&x| f16::from_f32(x).to_le_bytes()));
            // The V band behind it, F16 zeros.
            out.extend(vec![0u8; CHUNK_SIZE * SUB * 2]);
        }
        out
    }

    fn tags(tag: ArenaFormatTag) -> Vec<u8> {
        vec![tag.as_u8(); N_PALETTE]
    }

    /// **A float chunk comes back in head dims, scaled back, windowed.** One
    /// head of F16 bands under a palette map that moves every dim pair to
    /// another palette, with an outer scale per palette: the window's tokens
    /// read back as the values written, exactly.
    #[test]
    fn a_float_chunk_comes_back_in_head_dims() {
        // 2 bits per dim: dims 0,1 → palette 3; dims 2,3 → 1; 4,5 → 2; 6,7 → 0.
        let map = [0b0101_1111u8, 0b0000_1010u8];
        let columns = palette_columns(&map, HEAD_DIM, N_PALETTE);
        assert_eq!(columns, vec![6, 7, 2, 3, 4, 5, 0, 1]);
        let value = |t: usize, d: usize| (t * HEAD_DIM + d) as f32;
        let scale = [1.0, 2.0, 4.0, 0.5];
        let kv = f16_bands(value, &columns, &scale);
        let fmt = tags(ArenaFormatTag::F16);
        let chunk = ColdChunk {
            offset: 3,
            token_count: 2,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &map,
            v_pal: &map,
            k_scale: &scale,
            v_scale: &scale,
            kv_bytes: &kv,
        };
        let k = decode_cold_keys(&chunk, 1, HEAD_DIM).unwrap();
        let want: Vec<f32> = (3..5)
            .flat_map(|t| (0..HEAD_DIM).map(move |d| value(t, d)))
            .collect();
        assert_eq!(k, want);
    }

    /// **A quantized band decodes through its codec and divides by its
    /// scale.** Q8_0 bands of a constant 127/16 under scale 4: the block's
    /// step is exactly 1/16, so every dim reads 127/64.
    #[test]
    fn a_quantized_band_decodes_and_divides_by_its_scale() {
        let sub = 32;
        let head_dim = sub * N_PALETTE;
        let band: Vec<f32> = vec![127.0 / 16.0; CHUNK_SIZE * sub];
        let q8 = encode_band(&band, QuantFormat::Q8_0, true, sub).unwrap();
        let mut kv = Vec::new();
        for _ in 0..N_PALETTE {
            kv.extend_from_slice(&q8);
            kv.extend_from_slice(&q8);
        }
        let fmt = tags(ArenaFormatTag::Q8_0);
        let scale = [4.0; N_PALETTE];
        let chunk = ColdChunk {
            offset: 0,
            token_count: CHUNK_SIZE as u16,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &[],
            v_pal: &[],
            k_scale: &scale,
            v_scale: &scale,
            kv_bytes: &kv,
        };
        let k = decode_cold_keys(&chunk, 1, head_dim).unwrap();
        assert_eq!(k.len(), CHUNK_SIZE * head_dim);
        assert!(k.iter().all(|&x| x == 127.0 / 64.0), "{:?}", &k[..4]);
    }

    /// **An image whose bands do not fill it is refused**, rather than read
    /// at the wrong offsets.
    #[test]
    fn an_image_of_the_wrong_length_is_refused() {
        let fmt = tags(ArenaFormatTag::F16);
        let kv = vec![0u8; 10];
        let chunk = ColdChunk {
            offset: 0,
            token_count: 1,
            k_fmt: &fmt,
            v_fmt: &fmt,
            k_pal: &[],
            v_pal: &[],
            k_scale: &[],
            v_scale: &[],
            kv_bytes: &kv,
        };
        assert!(decode_cold_keys(&chunk, 1, HEAD_DIM).is_err());
    }
}
