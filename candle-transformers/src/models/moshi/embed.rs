//! Token embeddings, where a missing token embeds as zero.
//!
//! The reference marks "no input on this stream" with the token −1 and gives it
//! a zero vector rather than a row of the table (`ScaledEmbedding`'s
//! `zero_idx`). Here that token is `None`.
//!
//! The table is the pack's Q8_0, read in the activations' type at load.

use candle::{DType, Result, Tensor};

use crate::quantized_var_builder::VarBuilder;

/// One embedding table, `[vocab, d]`.
#[derive(Debug, Clone)]
pub struct Embedding {
    table: Tensor,
}

impl Embedding {
    /// `{vb}.{name}`, `[vocab, d]`, in `dtype` — a conversion at load, once.
    pub fn load(vb: &VarBuilder, name: &str, vocab: usize, d: usize, dtype: DType) -> Result<Self> {
        let table = vb
            .get((vocab, d), name)?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        Ok(Self { table })
    }

    pub fn from_table(table: Tensor) -> Self {
        Self { table }
    }

    /// `[tokens.len(), d]`: each token's row, zeros for `None`.
    pub fn rows(&self, tokens: &[Option<u32>]) -> Result<Tensor> {
        let d = self.table.dim(1)?;
        let rows = tokens
            .iter()
            .map(|t| match t {
                Some(t) => self.table.narrow(0, *t as usize, 1),
                None => Tensor::zeros((1, d), self.table.dtype(), self.table.device()),
            })
            .collect::<Result<Vec<_>>>()?;
        Tensor::cat(&rows, 0)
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
        assert_eq!(
            e.rows(&[Some(1), None, Some(0)])?.to_vec2::<f32>()?,
            vec![vec![3.0, 4.0], vec![0.0, 0.0], vec![1.0, 2.0]]
        );
        Ok(())
    }
}
