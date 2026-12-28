//! A probe turn's raw Q and K: every real token's captured query and key at
//! every capture layer, as the R16 blocks hold them.
//!
//! The R16 K format co-stores, beside each token's K, the Q of the first query
//! head of its KV group, in F16 — the values a signature is taken from
//! ([`super::sig_v2::capture`]). A signature keeps two bits a dim of the Q at
//! three layers; a capture keeps the values of both, so a reader can run attention either
//! way: the question's queries against the content's keys, or the content's
//! queries against the question's keys. Each band is laid
//! `[token][layer][kv head][dim]`, in the kernels' dim order, un-rotated — the
//! order and frame the stored K is in.
//!
//! On the wire each band is F16, little-endian: the values were F16 in the
//! block, so the encoding loses nothing.

use candle_transformers::models::hit_layers::KeptQueries;
use half::f16;

use super::sig_v2::{ProbeRows, SigRecord};

/// What an ephemeral probe turn gathered at its completion: one signature a
/// real token, the same tokens' int8 probe rows (the scan's query side), and
/// their raw Q and K when the slot was created to capture them.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProbeCapture {
    pub sigs: Vec<SigRecord>,
    pub rows: Vec<ProbeRows>,
    /// The Q band, then the K band.
    pub qk: Option<(ProbeBand, ProbeBand)>,
    /// The index queries the model kept of the turn's last rows, captured with
    /// them.
    pub index: Vec<KeptQueries>,
}

/// One tensor of one probe turn — its Q or its K — every real token at every
/// capture layer.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct ProbeBand {
    /// Capture layers per token.
    pub layers: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// `[token][layer][kv head][dim]`.
    pub values: Vec<f32>,
}

impl ProbeBand {
    /// Values per token.
    pub fn width(&self) -> usize {
        self.layers * self.n_kv_head * self.head_dim
    }

    /// Tokens held.
    pub fn tokens(&self) -> usize {
        self.values.len().checked_div(self.width()).unwrap_or(0)
    }

    /// The values as F16, little-endian.
    pub fn encode_f16(&self) -> Vec<u8> {
        self.values
            .iter()
            .flat_map(|&x| f16::from_f32(x).to_le_bytes())
            .collect()
    }

    /// Values from [`Self::encode_f16`]'s bytes, or `None` when they are not
    /// whole tokens of this geometry.
    pub fn decode_f16(
        bytes: &[u8],
        layers: usize,
        n_kv_head: usize,
        head_dim: usize,
    ) -> Option<Self> {
        let width = layers * n_kv_head * head_dim;
        if width == 0 || !bytes.len().is_multiple_of(2 * width) {
            return None;
        }
        Some(Self {
            layers,
            n_kv_head,
            head_dim,
            values: bytes
                .chunks_exact(2)
                .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
                .collect(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **F16 values round-trip exactly**, little-endian, and the geometry
    /// gives the token count.
    #[test]
    fn f16_values_round_trip_exactly() {
        let q = ProbeBand {
            layers: 2,
            n_kv_head: 1,
            head_dim: 2,
            values: vec![1.0, -2.5, 0.0, 65504.0, 0.5, -0.25, 3.0, 1024.0],
        };
        assert_eq!(q.tokens(), 2);
        let bytes = q.encode_f16();
        assert_eq!(&bytes[..4], &[0x00, 0x3C, 0x00, 0xC1]);
        assert_eq!(ProbeBand::decode_f16(&bytes, 2, 1, 2), Some(q));
        assert_eq!(ProbeBand::decode_f16(&bytes[..6], 2, 1, 2), None);
    }
}
