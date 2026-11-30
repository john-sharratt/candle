//! Token embeddings, where a missing token embeds as zero.
//!
//! The reference marks "no input on this stream" with the token −1 and gives it
//! a zero vector rather than a row of the table (`ScaledEmbedding`'s
//! `zero_idx`). Here that token is `None`.

use candle::{Result, Tensor};
use candle_nn::VarBuilder;

/// One embedding table, `[vocab, d]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    table: Tensor,
}

impl Embedding {
    /// Load `{vb}.weight`.
    pub fn load(vocab: usize, d: usize, vb: VarBuilder) -> Result<Self> {
        Ok(Self {
            table: vb.get((vocab, d), "weight")?,
        })
    }

    pub fn from_table(table: Tensor) -> Self {
        Self { table }
    }

    pub fn dim(&self) -> Result<usize> {
        self.table.dim(1)
    }

    /// `[1, d]` for `token`, or zeros for `None`.
    pub fn row(&self, token: Option<u32>) -> Result<Tensor> {
        match token {
            Some(t) => self.table.narrow(0, t as usize, 1),
            None => Tensor::zeros((1, self.dim()?), self.table.dtype(), self.table.device()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::Device;

    #[test]
    fn a_missing_token_embeds_as_zero() -> Result<()> {
        let dev = Device::Cpu;
        let e = Embedding::from_table(Tensor::new(&[[1.0f32, 2.0], [3.0, 4.0]], &dev)?);
        assert_eq!(e.row(Some(1))?.to_vec2::<f32>()?, vec![vec![3.0, 4.0]]);
        assert_eq!(e.row(None)?.to_vec2::<f32>()?, vec![vec![0.0, 0.0]]);
        Ok(())
    }
}
