//! A draw's rows kept on disk, so a run-off that has read a draw once fits
//! and scores it again without the model: every corrected section's stored
//! K, its reference, its context, its chunks on the sealed slot and the
//! reference pass's cost ([`SealedRows`]).
//!
//! The layout, little-endian throughout:
//!
//! ```text
//! "RUNOFF2\0"
//! u32 n_kv_head, u32 head_dim
//! u8 × head_dim          flat dims, 0 or 1
//! u64 n, u32 × n         the prompt's tokens
//! u64 sections, then per section:
//!   u64 start, u64 rows
//!   f32 × heads·rows·d   stored, head by head
//!   f32 × heads·rows·d   reference
//!   f32 × heads·d        previous section's tail mean
//!   f32 × heads·d        own mean
//! u64 n, (u64, u64) × n  the corrected sections' chunks on the sealed slot
//! u64 pass tokens, u64 pass ms
//! per section, in the same order:
//!   f32 × heads·rows·d   the first KV layer's stored V
//!   f32 × heads·rows·d   the second KV layer's stored K
//! ```

use super::collect::{SealedRows, SectionAux};
use super::draw_rows::{DrawRows, SectionRows};

const MAGIC: &[u8; 8] = b"RUNOFF2\0";

fn put_u64(out: &mut Vec<u8>, x: usize) {
    out.extend_from_slice(&(x as u64).to_le_bytes());
}

fn put_f32s(out: &mut Vec<u8>, xs: &[f32]) {
    for x in xs {
        out.extend_from_slice(&x.to_le_bytes());
    }
}

/// `rows` encoded.
pub fn encode(rows: &SealedRows) -> Vec<u8> {
    let draw = &rows.draw;
    let mut out = Vec::new();
    out.extend_from_slice(MAGIC);
    out.extend_from_slice(&(draw.n_kv_head as u32).to_le_bytes());
    out.extend_from_slice(&(draw.head_dim as u32).to_le_bytes());
    out.extend(draw.flat.iter().map(|&f| u8::from(f)));
    put_u64(&mut out, draw.prompt.len());
    for t in &draw.prompt {
        out.extend_from_slice(&t.to_le_bytes());
    }
    put_u64(&mut out, draw.sections.len());
    for s in &draw.sections {
        put_u64(&mut out, s.start);
        put_u64(&mut out, s.rows);
        for part in [&s.stored, &s.fresh, &s.prev_tail, &s.own] {
            for head in part {
                put_f32s(&mut out, head);
            }
        }
    }
    put_u64(&mut out, rows.ranges.len());
    for &(a, b) in &rows.ranges {
        put_u64(&mut out, a);
        put_u64(&mut out, b);
    }
    put_u64(&mut out, rows.pass_tokens);
    put_u64(&mut out, rows.pass_ms as usize);
    for a in &rows.aux {
        for part in [&a.v0, &a.k1] {
            for head in part {
                put_f32s(&mut out, head);
            }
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
            .ok_or_else(|| anyhow::anyhow!("the rows end at byte {}", self.bytes.len()))?;
        let s = &self.bytes[self.at..end];
        self.at = end;
        Ok(s)
    }

    fn u32(&mut self) -> anyhow::Result<u32> {
        Ok(u32::from_le_bytes(self.take(4)?.try_into()?))
    }

    fn u64(&mut self) -> anyhow::Result<usize> {
        Ok(u64::from_le_bytes(self.take(8)?.try_into()?) as usize)
    }

    fn f32s(&mut self, n: usize) -> anyhow::Result<Vec<f32>> {
        let bytes = self.take(
            n.checked_mul(4)
                .ok_or_else(|| anyhow::anyhow!("too many"))?,
        )?;
        Ok(bytes
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect())
    }

    fn heads(&mut self, heads: usize, n: usize) -> anyhow::Result<Vec<Vec<f32>>> {
        (0..heads).map(|_| self.f32s(n)).collect()
    }
}

/// The rows `bytes` encodes.
pub fn decode(bytes: &[u8]) -> anyhow::Result<SealedRows> {
    let mut r = Reader { bytes, at: 0 };
    anyhow::ensure!(r.take(8)? == MAGIC, "not a run-off's rows");
    let h = r.u32()? as usize;
    let d = r.u32()? as usize;
    let flat = r.take(d)?.iter().map(|&b| b != 0).collect();
    let n = r.u64()?;
    let prompt = (0..n).map(|_| r.u32()).collect::<anyhow::Result<_>>()?;
    let count = r.u64()?;
    let mut sections = Vec::with_capacity(count.min(1 << 16));
    for _ in 0..count {
        let start = r.u64()?;
        let rows = r.u64()?;
        let per = rows
            .checked_mul(d)
            .ok_or_else(|| anyhow::anyhow!("a section of {rows} rows"))?;
        sections.push(SectionRows {
            start,
            rows,
            stored: r.heads(h, per)?,
            fresh: r.heads(h, per)?,
            prev_tail: r.heads(h, d)?,
            own: r.heads(h, d)?,
        });
    }
    let ranges = (0..r.u64()?)
        .map(|_| Ok((r.u64()?, r.u64()?)))
        .collect::<anyhow::Result<_>>()?;
    let pass_tokens = r.u64()?;
    let pass_ms = r.u64()? as u64;
    let aux = sections
        .iter()
        .map(|s| {
            let per = s.rows * d;
            Ok(SectionAux {
                v0: r.heads(h, per)?,
                k1: r.heads(h, per)?,
            })
        })
        .collect::<anyhow::Result<_>>()?;
    anyhow::ensure!(
        r.at == bytes.len(),
        "{} bytes past the rows",
        bytes.len() - r.at
    );
    Ok(SealedRows {
        draw: DrawRows {
            n_kv_head: h,
            head_dim: d,
            flat,
            prompt,
            sections,
        },
        aux,
        ranges,
        pass_tokens,
        pass_ms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rows() -> SealedRows {
        SealedRows {
            draw: DrawRows {
                n_kv_head: 1,
                head_dim: 2,
                flat: vec![false, true],
                prompt: vec![7, 9],
                sections: vec![SectionRows {
                    start: 1,
                    rows: 1,
                    stored: vec![vec![1.0, 2.0]],
                    fresh: vec![vec![1.0, -2.0]],
                    prev_tail: vec![vec![0.5, 0.25]],
                    own: vec![vec![1.0, 2.0]],
                }],
            },
            aux: vec![SectionAux {
                v0: vec![vec![3.0, 4.0]],
                k1: vec![vec![5.0, 6.0]],
            }],
            ranges: vec![(3, 4)],
            pass_tokens: 2,
            pass_ms: 5,
        }
    }

    /// **The encoding is the documented bytes**, and decodes to what it was.
    #[test]
    fn the_encoding_is_the_documented_bytes() {
        let bytes = encode(&rows());
        let mut want: Vec<u8> = b"RUNOFF2\0".to_vec();
        want.extend([1, 0, 0, 0, 2, 0, 0, 0]);
        want.extend([0, 1]);
        want.extend([2, 0, 0, 0, 0, 0, 0, 0, 7, 0, 0, 0, 9, 0, 0, 0]);
        want.extend([1, 0, 0, 0, 0, 0, 0, 0]);
        want.extend([1, 0, 0, 0, 0, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0]);
        // 1.0, 2.0, 1.0, -2.0, 0.5, 0.25, 1.0, 2.0 as f32.
        for x in [
            [0x00, 0x00, 0x80, 0x3f],
            [0x00, 0x00, 0x00, 0x40],
            [0x00, 0x00, 0x80, 0x3f],
            [0x00, 0x00, 0x00, 0xc0],
            [0x00, 0x00, 0x00, 0x3f],
            [0x00, 0x00, 0x80, 0x3e],
            [0x00, 0x00, 0x80, 0x3f],
            [0x00, 0x00, 0x00, 0x40],
        ] {
            want.extend(x);
        }
        want.extend([1, 0, 0, 0, 0, 0, 0, 0]);
        want.extend([3, 0, 0, 0, 0, 0, 0, 0, 4, 0, 0, 0, 0, 0, 0, 0]);
        want.extend([2, 0, 0, 0, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, 0]);
        // The section's V 3.0, 4.0 and next-layer K 5.0, 6.0.
        want.extend([0x00, 0x00, 0x40, 0x40, 0x00, 0x00, 0x80, 0x40]);
        want.extend([0x00, 0x00, 0xa0, 0x40, 0x00, 0x00, 0xc0, 0x40]);
        assert_eq!(bytes, want);
        assert_eq!(decode(&bytes).unwrap(), rows());
    }

    /// **A cut or foreign encoding is refused**, as is one with bytes past its
    /// end.
    #[test]
    fn a_cut_or_foreign_encoding_is_refused() {
        let bytes = encode(&rows());
        assert!(decode(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(decode(&long).is_err());
        let mut foreign = bytes;
        foreign[0] = b'X';
        assert!(decode(&foreign).is_err());
    }
}
