//! The attention's rotation on the host, and the bands a head's dims fall in.
//!
//! Stored Q and K are un-rotated, in the kernels' half-split order: rotary pair
//! `i` is dims `i` and `i + head_dim / 2`, turned at `p · θ^(−i / pairs)` for a
//! token at position `p`; the dims of the pairs past `pairs` do not turn. A
//! score is `R(p_q)·q · R(p_k)·k`, so each row is rotated once by its own
//! position and scores are plain dots after.
//!
//! The dims split three ways by how they carry position
//! (`docs/kv_reading_adapter.md` §5.4): **fast** pairs, which turn a full
//! circle within [`FAST_WAVELENGTH`] tokens and so carry position; **slow**
//! pairs, which barely turn across a section and carry content; and **flat**
//! dims, which never turn.

/// The longest wavelength, in tokens, a pair counted fast turns at: about a
/// section's length.
pub const FAST_WAVELENGTH: f64 = 1024.0;

/// Where a dim falls.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Band {
    Fast,
    Slow,
    Flat,
}

impl Band {
    pub const ALL: [Band; 3] = [Band::Fast, Band::Slow, Band::Flat];

    pub fn name(self) -> &'static str {
        match self {
            Band::Fast => "fast",
            Band::Slow => "slow",
            Band::Flat => "flat",
        }
    }

    pub fn index(self) -> usize {
        self as usize
    }
}

/// A head's rotation.
#[derive(Debug, Clone)]
pub struct Rotary {
    head_dim: usize,
    inv_freq: Vec<f64>,
    bands: Vec<Band>,
}

impl Rotary {
    /// `pairs` rotary pairs at base `theta`, over heads of `head_dim`.
    pub fn new(pairs: usize, theta: f32, head_dim: usize) -> anyhow::Result<Self> {
        anyhow::ensure!(
            head_dim.is_multiple_of(2) && pairs <= head_dim / 2,
            "{pairs} rotary pairs do not fit a head of {head_dim}"
        );
        let inv_freq: Vec<f64> = (0..pairs)
            .map(|i| f64::from(theta).powf(-(i as f64) / pairs as f64))
            .collect();
        let half = head_dim / 2;
        let bands = (0..head_dim)
            .map(|d| {
                let pair = d % half;
                match inv_freq.get(pair) {
                    Some(&w) if std::f64::consts::TAU / w <= FAST_WAVELENGTH => Band::Fast,
                    Some(_) => Band::Slow,
                    None => Band::Flat,
                }
            })
            .collect();
        Ok(Self {
            head_dim,
            inv_freq,
            bands,
        })
    }

    pub fn head_dim(&self) -> usize {
        self.head_dim
    }

    /// The band of each dim.
    pub fn bands(&self) -> &[Band] {
        &self.bands
    }

    /// `row` turned to position `pos`, in place.
    pub fn rotate(&self, row: &mut [f64], pos: usize) {
        let half = self.head_dim / 2;
        for (i, &w) in self.inv_freq.iter().enumerate() {
            let (s, c) = (pos as f64 * w).sin_cos();
            let (a, b) = (row[i], row[i + half]);
            row[i] = a * c - b * s;
            row[i + half] = a * s + b * c;
        }
    }

    /// The dot of two rotated rows, split by band.
    pub fn dot_bands(&self, a: &[f64], b: &[f64]) -> [f64; 3] {
        let mut out = [0.0; 3];
        for ((x, y), band) in a.iter().zip(b).zip(&self.bands) {
            out[band.index()] += x * y;
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The bands follow the wavelengths**: at θ 10000 over 4 pairs of a
    /// 10-dim head, pairs 0–2 turn within 1024 tokens (2π, 62.8, 628) and pair
    /// 3 does not (6283); dim 4 and its partner 9 are flat.
    #[test]
    fn the_bands_follow_the_wavelengths() {
        let r = Rotary::new(4, 10000.0, 10).unwrap();
        use Band::*;
        assert_eq!(
            r.bands(),
            &[Fast, Fast, Fast, Slow, Flat, Fast, Fast, Fast, Slow, Flat]
        );
        assert!(Rotary::new(6, 10000.0, 10).is_err());
    }

    /// **A score depends on the distance alone**: q at 7 against k at 3 is q
    /// at 4 against k at 0, and pair 0 turns at one radian a token.
    #[test]
    fn a_score_depends_on_the_distance_alone() {
        let r = Rotary::new(1, 10000.0, 4).unwrap();
        let (q, k) = ([1.0, 0.5, 0.0, 2.0], [0.0, 3.0, 1.0, 1.0]);
        let at = |qp: usize, kp: usize| {
            let (mut a, mut b) = (q.to_vec(), k.to_vec());
            r.rotate(&mut a, qp);
            r.rotate(&mut b, kp);
            r.dot_bands(&a, &b)
        };
        let (x, y) = (at(7, 3), at(4, 0));
        for i in 0..3 {
            assert!((x[i] - y[i]).abs() < 1e-12);
        }
        // Pair 0 is dims 0 and 2: q (1, 0) against k (0, 1) at distance −4
        // scores sin(4); dims 1 and 3 do not turn: 0.5·3 + 2·1.
        assert!((x[0] - 4f64.sin()).abs() < 1e-12);
        assert_eq!(x[2], 3.5);
        assert_eq!(x[1], 0.0);
    }
}
