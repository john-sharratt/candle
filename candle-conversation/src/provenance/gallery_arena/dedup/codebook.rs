//! A two-level binary codebook over gallery signatures.
//!
//! A token's signs — every head's at every signed layer — are a bit vector, and
//! the measure of two tokens voting alike is their Hamming agreement. Binary k-means under Hamming
//! distance — each code the per-bit majority of its members — names every token
//! by its nearest code. Two levels: `coarse` codes, each split into up to
//! `fine` codes over the points nearest it, so naming a token takes `coarse +
//! fine` comparisons for `coarse × fine` codes.
//!
//! Signatures are already bits: nothing is hashed. Points and codes are held
//! flat, `width` words apiece.

use std::cmp::Reverse;
use std::collections::HashSet;

use rayon::prelude::*;

use crate::persistence::content_hash::hash_bytes;

/// Hamming distance between two slices of one width.
#[inline]
fn distance(a: &[u64], b: &[u64]) -> u32 {
    a.iter().zip(b).map(|(x, y)| (x ^ y).count_ones()).sum()
}

/// The index of the code in `codes` (flat, `width` words each) nearest
/// `point`, the first on a tie.
fn nearest(point: &[u64], codes: &[u64], width: usize) -> u32 {
    let mut best = (u32::MAX, 0u32);
    for (i, c) in codes.chunks_exact(width).enumerate() {
        let d = distance(point, c);
        if d < best.0 {
            best = (d, i as u32);
        }
    }
    best.1
}

/// A deterministic stream of indices below `n`, from `seed`.
fn picks(seed: u64, n: usize) -> impl Iterator<Item = usize> {
    let mut x = seed | 1;
    std::iter::repeat_with(move || {
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        (x % n as u64) as usize
    })
}

/// Points a level's starting codes are chosen among, per code.
const START_CANDIDATES: usize = 4;

/// A level's starting codes: from a seeded sample of `c ×` [`START_CANDIDATES`]
/// distinct points, the first, then repeatedly the sampled point farthest from
/// every code chosen so far — so clusters far apart each start with a code of
/// their own, which a random start does not promise. Fewer than `c` when the
/// points hold fewer distinct values.
fn starts(points: &[u64], width: usize, c: usize, seed: u64) -> Vec<u64> {
    let n = points.len() / width;
    let point = |i: usize| &points[i * width..(i + 1) * width];
    let mut seen: HashSet<&[u64]> = HashSet::new();
    let pool: Vec<&[u64]> = picks(seed, n)
        .take(n.saturating_mul(4))
        .map(point)
        .filter(|p| seen.insert(*p))
        .take(c.saturating_mul(START_CANDIDATES))
        .collect();
    let Some(&first) = pool.first() else {
        return Vec::new();
    };
    let mut codes: Vec<u64> = first.to_vec();
    let mut nearest_code: Vec<u32> = pool.iter().map(|p| distance(p, first)).collect();
    while codes.len() / width < c.min(pool.len()) {
        let (far, _) = nearest_code
            .iter()
            .enumerate()
            .max_by_key(|&(i, &d)| (d, Reverse(i)))
            .expect("the pool is not empty");
        if nearest_code[far] == 0 {
            break;
        }
        let code = pool[far];
        for (d, p) in nearest_code.iter_mut().zip(&pool) {
            *d = (*d).min(distance(p, code));
        }
        codes.extend_from_slice(code);
    }
    codes
}

/// One level: up to `c` codes over `points` — [`starts`], then `iterations`
/// rounds of assigning every point its nearest code and replacing each code
/// with the per-bit majority of its members. A code no point chose keeps its
/// bits; a bit its members split evenly keeps the code's.
fn train_level(points: &[u64], width: usize, c: usize, iterations: usize, seed: u64) -> Vec<u64> {
    if points.is_empty() {
        return Vec::new();
    }
    let mut codes = starts(points, width, c, seed);
    let k = codes.len() / width;
    for _ in 0..iterations {
        let of: Vec<u32> = points
            .par_chunks_exact(width)
            .map(|p| nearest(p, &codes, width))
            .collect();
        let mut ones = vec![0u32; k * width * 64];
        let mut members = vec![0u32; k];
        for (p, &code) in points.chunks_exact(width).zip(&of) {
            let code = code as usize;
            members[code] += 1;
            let ones = &mut ones[code * width * 64..(code + 1) * width * 64];
            for (w, &word) in p.iter().enumerate() {
                for b in 0..64 {
                    ones[w * 64 + b] += ((word >> b) & 1) as u32;
                }
            }
        }
        for (code, words) in codes.chunks_exact_mut(width).enumerate() {
            let n = members[code];
            if n == 0 {
                continue;
            }
            let ones = &ones[code * width * 64..(code + 1) * width * 64];
            for (w, word) in words.iter_mut().enumerate() {
                for b in 0..64 {
                    let set = 2 * ones[w * 64 + b];
                    if set > n {
                        *word |= 1 << b;
                    } else if set < n {
                        *word &= !(1 << b);
                    }
                }
            }
        }
    }
    codes
}

/// A two-level codebook over `width`-word signatures.
pub struct Codebook {
    width: usize,
    fanout: usize,
    coarse: Vec<u64>,
    /// Each coarse code's fine codes; empty for a coarse code no point chose.
    fine: Vec<Vec<u64>>,
    id: u64,
}

impl Codebook {
    /// Train on `points`, `width` words each: `coarse` codes, each split into
    /// up to `fine` over its members, `iterations` rounds of k-means a level.
    /// Deterministic in `seed`.
    pub fn train(
        points: &[u64],
        width: usize,
        coarse: usize,
        fine: usize,
        iterations: usize,
        seed: u64,
    ) -> Codebook {
        assert!(width > 0 && points.len().is_multiple_of(width));
        let top = train_level(points, width, coarse, iterations, seed);
        let k = top.len() / width;
        let mut members: Vec<Vec<u64>> = vec![Vec::new(); k];
        for p in points.chunks_exact(width) {
            members[nearest(p, &top, width) as usize].extend_from_slice(p);
        }
        let fine_codes: Vec<Vec<u64>> = members
            .par_iter()
            .enumerate()
            .map(|(c, m)| train_level(m, width, fine, iterations, seed ^ c as u64))
            .collect();
        Self::from_tables(width, fine, top, fine_codes)
    }

    /// The codebook of these tables, its id the first eight bytes of their
    /// encoding's content hash — what every member and every build computes
    /// alike (`docs/gallery_dedup.md` §1.1).
    fn from_tables(width: usize, fanout: usize, coarse: Vec<u64>, fine: Vec<Vec<u64>>) -> Self {
        let mut book = Codebook {
            width,
            fanout,
            coarse,
            fine,
            id: 0,
        };
        let digest = hash_bytes(&book.to_bytes()).to_bytes();
        book.id = u64::from_le_bytes(digest[..8].try_into().expect("8 bytes"));
        book
    }

    /// The tables as the substrate keeps them, little-endian: `width`,
    /// `coarse`, `fanout` (u32 each), the coarse codes, then each coarse
    /// code's fine count (u32) and fine codes.
    pub fn to_bytes(&self) -> Vec<u8> {
        let n_coarse = self.coarse.len() / self.width;
        let words = self.coarse.len() + self.fine.iter().map(Vec::len).sum::<usize>();
        let mut out = Vec::with_capacity(12 + 4 * n_coarse + 8 * words);
        for v in [self.width, n_coarse, self.fanout] {
            out.extend_from_slice(&(v as u32).to_le_bytes());
        }
        for w in &self.coarse {
            out.extend_from_slice(&w.to_le_bytes());
        }
        for f in &self.fine {
            out.extend_from_slice(&((f.len() / self.width) as u32).to_le_bytes());
            for w in f {
                out.extend_from_slice(&w.to_le_bytes());
            }
        }
        out
    }

    /// The codebook `bytes` hold ([`Self::to_bytes`]), or why they hold none.
    pub fn from_bytes(bytes: &[u8]) -> Result<Self, String> {
        let mut at = 0usize;
        let u32_at = |at: &mut usize| -> Result<usize, String> {
            let b = bytes
                .get(*at..*at + 4)
                .ok_or_else(|| format!("the codebook ends at byte {at} inside a count"))?;
            *at += 4;
            Ok(u32::from_le_bytes(b.try_into().expect("4 bytes")) as usize)
        };
        let width = u32_at(&mut at)?;
        let n_coarse = u32_at(&mut at)?;
        let fanout = u32_at(&mut at)?;
        if width == 0 || n_coarse == 0 || fanout == 0 {
            return Err(format!(
                "a codebook of width {width}, {n_coarse} coarse codes, fanout {fanout}"
            ));
        }
        let words = |at: &mut usize, n: usize| -> Result<Vec<u64>, String> {
            let b = bytes
                .get(*at..*at + 8 * n)
                .ok_or_else(|| format!("the codebook ends at byte {at} inside {n} words"))?;
            *at += 8 * n;
            Ok(b.chunks_exact(8)
                .map(|w| u64::from_le_bytes(w.try_into().expect("8 bytes")))
                .collect())
        };
        let coarse = words(&mut at, n_coarse * width)?;
        let mut fine = Vec::with_capacity(n_coarse);
        for _ in 0..n_coarse {
            let n = u32_at(&mut at)?;
            if n > fanout {
                return Err(format!("{n} fine codes under a fanout of {fanout}"));
            }
            fine.push(words(&mut at, n * width)?);
        }
        if at != bytes.len() {
            return Err(format!(
                "{} bytes after the codebook's last code",
                bytes.len() - at
            ));
        }
        Ok(Self::from_tables(width, fanout, coarse, fine))
    }

    /// Words a signature it names holds.
    #[inline]
    pub fn width(&self) -> usize {
        self.width
    }

    /// Identifies the codes: two codebooks with one id name every point alike.
    #[inline]
    pub fn id(&self) -> u64 {
        self.id
    }

    /// Fine codes a coarse code's slot spans: a code is `coarse × fanout +
    /// fine`.
    #[inline]
    pub fn fanout(&self) -> usize {
        self.fanout
    }

    /// The coarse codes, flat at [`Self::width`] words apiece.
    pub fn coarse(&self) -> &[u64] {
        &self.coarse
    }

    /// Every coarse code's fine codes back to back, flat at [`Self::width`]
    /// words apiece, and the prefix of where each coarse code's fine codes
    /// start — the
    /// tables the card names tokens from (`prov_dedup_codes.cu`).
    pub fn fine_table(&self) -> (Vec<u64>, Vec<i32>) {
        let mut start = Vec::with_capacity(self.fine.len() + 1);
        let mut words = Vec::with_capacity(self.fine.iter().map(Vec::len).sum());
        start.push(0);
        for f in &self.fine {
            words.extend_from_slice(f);
            start.push((words.len() / self.width) as i32);
        }
        (words, start)
    }

    /// `point`'s code: its nearest coarse code's slot, `× fanout`, plus its
    /// nearest fine code within it.
    pub fn code(&self, point: &[u64]) -> u32 {
        let c = nearest(point, &self.coarse, self.width) as usize;
        let f = if self.fine[c].is_empty() {
            0
        } else {
            nearest(point, &self.fine[c], self.width)
        };
        (c * self.fanout) as u32 + f
    }

    /// Every point's code, `points` flat at [`Self::width`] words apiece.
    pub fn codes(&self, points: &[u64]) -> Vec<u32> {
        points
            .par_chunks_exact(self.width)
            .map(|p| self.code(p))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Distance is bits that differ; the nearest code wins, the first on a
    /// tie.**
    #[test]
    fn the_nearest_code_is_the_one_fewest_bits_away() {
        assert_eq!(distance(&[0b1011, 0], &[0b0001, 1]), 3);
        let codes = [0b1111u64, 0b0000, 0b0011];
        assert_eq!(
            nearest(&[0b0001], &codes, 1),
            1,
            "1 bit from 0000, 1 from 0011"
        );
        assert_eq!(nearest(&[0b0111], &codes, 1), 0);
        assert_eq!(
            nearest(&[0b0011, 0], &[0, 0, 0b0011, 1], 2),
            1,
            "2 bits from the first code, 1 from the second"
        );
    }

    /// **Two well-separated clusters train to their majorities**: three points
    /// near all-zeros, three near all-ones, two codes.
    #[test]
    fn two_clusters_train_to_their_majorities() {
        let points = [0b0000_0001u64, 0b0000_0010, 0b0000_0000, 0xFF, 0xFE, 0xFD];
        let mut codes = train_level(&points, 1, 2, 4, 7);
        codes.sort();
        assert_eq!(codes, vec![0x00, 0xFF]);
    }

    /// Starting codes are distinct points; a pool of one value gives one code.
    #[test]
    fn starts_are_distinct_points() {
        assert_eq!(starts(&[5, 5, 5, 5], 1, 3, 1), vec![5]);
        let mut s = starts(&[0, 0xFF, 0, 0xFF], 1, 2, 1);
        s.sort();
        assert_eq!(s, vec![0, 0xFF]);
    }

    /// **A two-level code is the coarse code's slot plus the fine code within
    /// it**: two clusters, each split in two.
    #[test]
    fn a_code_is_its_coarse_slot_and_fine_code() {
        let points = [0x00u64, 0x01, 0x10, 0x11, 0xF0F0, 0xF0F1, 0xFFF0, 0xFFF1];
        let book = Codebook::train(&points, 1, 2, 2, 4, 3);
        let codes = book.codes(&points);
        let low = codes[0] / 2;
        assert!(codes[..4].iter().all(|c| c / 2 == low), "{codes:?}");
        assert!(codes[4..].iter().all(|c| c / 2 != low), "{codes:?}");
        assert_eq!(book.code(&points[5..6]), codes[5]);
        assert_eq!(book.width(), 1);
    }

    /// **The tables encode to exactly these bytes and decode to the same
    /// codebook**: width 1, two coarse codes 0x01 and 0x02, fanout 2, the
    /// first with one fine code 0x03 and the second with none. A truncated or
    /// overlong encoding, or one with more fine codes than its fanout, is
    /// refused.
    #[test]
    fn the_tables_encode_to_their_bytes_and_back() {
        let book = Codebook::from_tables(1, 2, vec![0x01, 0x02], vec![vec![0x03], vec![]]);
        let bytes = book.to_bytes();
        let mut expect = Vec::new();
        expect.extend_from_slice(&[1, 0, 0, 0, 2, 0, 0, 0, 2, 0, 0, 0]);
        expect.extend_from_slice(&[1, 0, 0, 0, 0, 0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0]);
        expect.extend_from_slice(&[1, 0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0]);
        expect.extend_from_slice(&[0, 0, 0, 0]);
        assert_eq!(bytes, expect);
        let back = Codebook::from_bytes(&bytes).unwrap();
        assert_eq!(back.id(), book.id());
        assert_eq!(back.to_bytes(), bytes);
        assert_eq!((back.code(&[0x03]), back.code(&[0x02])), (0, 2));
        assert!(Codebook::from_bytes(&bytes[..bytes.len() - 1]).is_err());
        let mut long = bytes.clone();
        long.push(0);
        assert!(Codebook::from_bytes(&long).is_err());
        let mut wide = bytes.clone();
        wide[28] = 3;
        assert!(
            Codebook::from_bytes(&wide).is_err(),
            "3 fine codes under fanout 2"
        );
    }

    /// **Training is deterministic in its seed**, and the id names the codes.
    #[test]
    fn training_is_seeded_and_the_id_names_the_codes() {
        let points: Vec<u64> = (0..64u64)
            .map(|i| i.wrapping_mul(0x9e37_79b9_7f4a_7c15))
            .collect();
        let a = Codebook::train(&points, 2, 4, 4, 3, 11);
        let b = Codebook::train(&points, 2, 4, 4, 3, 11);
        assert_eq!(a.id(), b.id());
        assert_eq!(a.codes(&points), b.codes(&points));
        let c = Codebook::train(&points, 2, 2, 4, 3, 11);
        assert_ne!(a.id(), c.id(), "a different shape is a different codebook");
    }
}
