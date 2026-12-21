//! A fitted cascaded matmul as bytes (`docs/kv_placed_unmask.md` §12): what a
//! calibration stores and every member installs. The weights are kept as
//! `f16` — half the bytes the substrate replicates, rounding them by a part
//! in two thousand against a correction that leaves a third of the error —
//! and the context basis at `f64`.
//!
//! The layout, little-endian throughout:
//!
//! ```text
//! "CASMAP2\0"
//! u32 rank, u32 n, u64 × n         depth bounds
//! f32 decay, f32 intra
//! f64 ridge, u32 head dim, u32 n, u32 × n   the flat dims
//! u32 heads, u32 context width, per head:
//!   f64 × width                    the mean context
//!   f64 × rank·width               the directions
//! u32 maps, u32 width·flat, per head and band:
//!   f16 × width·flat               the weights
//! ```

use half::f16;

use super::cascade::{CascadeBasis, CascadeConfig, CascadeMap};

const MAGIC: &[u8; 8] = b"CASMAP2\0";

fn u32_le(out: &mut Vec<u8>, x: usize) {
    out.extend_from_slice(&(x as u32).to_le_bytes());
}

/// `map` encoded.
pub fn encode_map(map: &CascadeMap) -> Vec<u8> {
    let cfg = &map.cfg;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    u32_le(&mut out, cfg.rank);
    u32_le(&mut out, cfg.bounds.len());
    for &b in &cfg.bounds {
        out.extend_from_slice(&(b as u64).to_le_bytes());
    }
    out.extend_from_slice(&cfg.decay.to_le_bytes());
    out.extend_from_slice(&cfg.intra.to_le_bytes());
    out.extend_from_slice(&map.lambda.to_le_bytes());
    u32_le(&mut out, map.d);
    u32_le(&mut out, map.flat.len());
    for &f in &map.flat {
        u32_le(&mut out, f);
    }
    let basis = &map.basis;
    u32_le(&mut out, basis.mean.len());
    u32_le(&mut out, basis.mean.first().map_or(0, Vec::len));
    for (mean, dirs) in basis.mean.iter().zip(&basis.dirs) {
        for x in mean {
            out.extend_from_slice(&x.to_le_bytes());
        }
        for dir in dirs {
            for x in dir {
                out.extend_from_slice(&x.to_le_bytes());
            }
        }
    }
    u32_le(&mut out, map.w.len());
    u32_le(&mut out, map.w.first().map_or(0, Vec::len));
    for w in &map.w {
        for &x in w {
            out.extend_from_slice(&f16::from_f64(x).to_le_bytes());
        }
    }
    out
}

/// A reader over an encoding, refusing to read past its end.
struct Reader<'a> {
    bytes: &'a [u8],
    at: usize,
}

impl Reader<'_> {
    fn take(&mut self, n: usize) -> anyhow::Result<&[u8]> {
        let end = self
            .at
            .checked_add(n)
            .filter(|&e| e <= self.bytes.len())
            .ok_or_else(|| anyhow::anyhow!("the map ends at byte {}", self.bytes.len()))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> anyhow::Result<usize> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?) as usize)
    }

    fn u64(&mut self) -> anyhow::Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?) as usize)
    }

    fn f32(&mut self) -> anyhow::Result<f32> {
        Ok(f32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn f64s(&mut self, n: usize) -> anyhow::Result<Vec<f64>> {
        let bytes = self.take(
            n.checked_mul(8)
                .ok_or_else(|| anyhow::anyhow!("too many"))?,
        )?;
        Ok(bytes
            .chunks_exact(8)
            .map(|b| f64::from_le_bytes(b.try_into().unwrap_or([0; 8])))
            .collect())
    }

    fn f16s_wide(&mut self, n: usize) -> anyhow::Result<Vec<f64>> {
        let bytes = self.take(
            n.checked_mul(2)
                .ok_or_else(|| anyhow::anyhow!("too many"))?,
        )?;
        Ok(bytes
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f64())
            .collect())
    }
}

/// The map `bytes` encodes.
pub fn decode_map(bytes: &[u8]) -> anyhow::Result<CascadeMap> {
    let mut r = Reader { bytes, at: 0 };
    anyhow::ensure!(r.take(8)? == MAGIC, "not a cascaded matmul");
    let rank = r.u32()?;
    let n = r.u32()?;
    let bounds = (0..n).map(|_| r.u64()).collect::<anyhow::Result<_>>()?;
    let decay = r.f32()?;
    let intra = r.f32()?;
    let lambda = f64::from_le_bytes(r.take(8)?.try_into()?);
    let d = r.u32()?;
    let n = r.u32()?;
    let flat = (0..n).map(|_| r.u32()).collect::<anyhow::Result<_>>()?;
    let heads = r.u32()?;
    let width = r.u32()?;
    let mut mean = Vec::with_capacity(heads);
    let mut dirs = Vec::with_capacity(heads);
    for _ in 0..heads {
        mean.push(r.f64s(width)?);
        dirs.push(
            (0..rank)
                .map(|_| r.f64s(width))
                .collect::<anyhow::Result<_>>()?,
        );
    }
    let maps = r.u32()?;
    let len = r.u32()?;
    let w = (0..maps)
        .map(|_| r.f16s_wide(len))
        .collect::<anyhow::Result<_>>()?;
    anyhow::ensure!(
        r.at == bytes.len(),
        "{} bytes past the map",
        bytes.len() - r.at
    );
    Ok(CascadeMap {
        lambda,
        cfg: CascadeConfig {
            rank,
            bounds,
            decay,
            intra,
        },
        basis: CascadeBasis { rank, mean, dirs },
        d,
        flat,
        w,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn map() -> CascadeMap {
        CascadeMap {
            lambda: 0.5,
            cfg: CascadeConfig {
                rank: 1,
                bounds: vec![2],
                decay: 0.5,
                intra: 0.25,
            },
            basis: CascadeBasis {
                rank: 1,
                mean: vec![vec![1.0]],
                dirs: vec![vec![vec![-2.0]]],
            },
            d: 1,
            flat: vec![0],
            w: vec![vec![0.5, 1.5], vec![-1.0, 2.0]],
        }
    }

    /// **The encoding is the documented bytes**, and decodes to what it was.
    #[test]
    fn the_encoding_is_the_documented_bytes() {
        let bytes = encode_map(&map());
        let mut want: Vec<u8> = b"CASMAP2\0".to_vec();
        want.extend([1, 0, 0, 0, 1, 0, 0, 0]);
        want.extend([2, 0, 0, 0, 0, 0, 0, 0]);
        // Decay 0.5, intra 0.25, as f32.
        want.extend([0x00, 0x00, 0x00, 0x3f, 0x00, 0x00, 0x80, 0x3e]);
        // Ridge 0.5 as f64; head dim 1; one flat dim, 0.
        want.extend([0, 0, 0, 0, 0, 0, 0xe0, 0x3f]);
        want.extend([1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        // One head of context width 1: mean 1.0, direction −2.0, as f64.
        want.extend([1, 0, 0, 0, 1, 0, 0, 0]);
        want.extend([0, 0, 0, 0, 0, 0, 0xf0, 0x3f]);
        want.extend([0, 0, 0, 0, 0, 0, 0x00, 0xc0]);
        // Two maps of two weights, as f16: 0.5, 1.5, −1.0, 2.0.
        want.extend([2, 0, 0, 0, 2, 0, 0, 0]);
        want.extend([0x00, 0x38, 0x00, 0x3e, 0x00, 0xbc, 0x00, 0x40]);
        assert_eq!(bytes, want);
        assert_eq!(decode_map(&bytes).unwrap(), map());
    }

    /// **A weight is kept to f16**: 1/3 comes back as 0.333_251_953_125.
    #[test]
    fn a_weight_is_kept_to_f16() {
        let mut m = map();
        m.w[0][0] = 1.0 / 3.0;
        let back = decode_map(&encode_map(&m)).unwrap();
        assert_eq!(back.w[0][0], 0.333_251_953_125);
    }

    /// **A cut or foreign encoding is refused**, as is one with bytes past its
    /// end.
    #[test]
    fn a_cut_or_foreign_encoding_is_refused() {
        let bytes = encode_map(&map());
        assert!(decode_map(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(decode_map(&long).is_err());
        let mut foreign = bytes;
        foreign[0] = b'X';
        assert!(decode_map(&foreign).is_err());
    }
}
