//! Token embeddings, where a missing token embeds as zero.
//!
//! The reference marks "no input on this stream" with the token −1 and gives it
//! a zero vector rather than a row of the table (`ScaledEmbedding`'s
//! `zero_idx`). Here that token is `None`, read as one row past the
//! vocabulary, which the table carries as zeros — so a step's lookup is one
//! gather whatever its tokens, with no zeros made and nothing concatenated.
//!
//! The table is the pack's Q8_0, read in the activations' type at load.

use candle::{DType, Device, Result, Tensor};

use crate::quantized_var_builder::VarBuilder;

/// One embedding table, `[vocab + 1, d]`, its last row zeros.
#[derive(Debug, Clone)]
pub struct Embedding {
    table: Tensor,
    /// The row a missing token reads.
    zero_row: u32,
}

impl Embedding {
    /// `{vb}.{name}`, `[vocab, d]`, in `dtype` with its zero row — built at
    /// load, once.
    pub fn load(vb: &VarBuilder, name: &str, vocab: usize, d: usize, dtype: DType) -> Result<Self> {
        let table = vb
            .get((vocab, d), name)?
            .dequantize(vb.device())?
            .to_dtype(dtype)?;
        Self::from_table(table)
    }

    /// From a `[vocab, d]` table, its zero row added.
    pub fn from_table(table: Tensor) -> Result<Self> {
        let (vocab, d) = table.dims2()?;
        let zero = Tensor::zeros((1, d), table.dtype(), table.device())?;
        Ok(Self {
            table: Tensor::cat(&[&table, &zero], 0)?,
            zero_row: vocab as u32,
        })
    }

    pub fn device(&self) -> &Device {
        self.table.device()
    }

    /// `[tokens.len(), d]`: each token's row, zeros for `None`.
    pub fn rows(&self, tokens: &[Option<u32>]) -> Result<Tensor> {
        let ids: Vec<u32> = tokens.iter().map(|t| t.unwrap_or(self.zero_row)).collect();
        let ids = Tensor::from_vec(ids, tokens.len(), self.table.device())?;
        self.table.index_select(&ids, 0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_token_embeds_as_zero() -> Result<()> {
        let dev = Device::Cpu;
        let e = Embedding::from_table(Tensor::new(&[[1.0f32, 2.0], [3.0, 4.0]], &dev)?)?;
        assert_eq!(
            e.rows(&[Some(1), None, Some(0)])?.to_vec2::<f32>()?,
            vec![vec![3.0, 4.0], vec![0.0, 0.0], vec![1.0, 2.0]]
        );
        Ok(())
    }
}
