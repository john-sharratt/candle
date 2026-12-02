//! Mimi read from moshi.cpp's GGUF, under the names this module's code reads.
//!
//! The GGUF keeps the PyTorch checkpoint's names under `mimi.` — the ones
//! Kyutai's own code reads — with the attention's projections as
//! `in_projs.0` / `out_projs.0` and every name of 64 bytes or more stored as
//! its CRC (`ggml_names`). The modules here read the Hugging Face layout of
//! the same weights. Each stored tensor is read in F32, given the name the
//! code asks for, and the attention's stacked `q ‖ k ‖ v` split into its three
//! projections:
//!
//! | stored | read as |
//! |---|---|
//! | `{en,de}coder.model.N.….conv.conv.*` | `{en,de}coder.layers.N.….conv.*` |
//! | `decoder.model.N.convtr.convtr.*` | `decoder.layers.N.conv.*` |
//! | `downsample.conv.conv.conv.weight` | `downsample.conv.weight` |
//! | `upsample.convtr.convtr.convtr.weight` | `upsample.conv.weight` |
//! | `…_transformer.transformer.layers.L.norm{1,2}.*` | `…_transformer.layers.L.{input,post_attention}_layernorm.*` |
//! | `….layer_scale_{1,2}.scale` | `….{self_attn,mlp}_layer_scale.scale` |
//! | `….linear{1,2}.weight` | `….mlp.fc{1,2}.weight` |
//! | `….self_attn.in_projs.0.weight` | `….self_attn.{q,k,v}_proj.weight` |
//! | `….self_attn.out_projs.0.weight` | `….self_attn.o_proj.weight` |
//! | `quantizer.rvq_first.…` / `rvq_rest.…` | `quantizer.{semantic,acoustic}_residual_vector_quantizer.…` |
//! | `….vq.layers.I._codebook.embedding` | `….layers.I.codebook.embedding` |
//!
//! A bias stored `[c, 1]` is read `[c]`, and a convolution stored without its
//! leading 1 (`[in, k]`, GGML dropping it) is read `[1, in, k]`. A stored
//! tensor no row of the table names is refused, so nothing in the file is
//! silently left out.

use std::collections::HashMap;
use std::fs::File;
use std::path::Path;

use candle::quantized::gguf_file::Content;
use candle::{DType, Device, Result, Tensor};
use candle_nn::VarBuilder;

use super::encodec::{Config, Encodec};
use super::ggml_names::stored_name;

/// The prefix every stored name carries.
const PREFIX: &str = "mimi.";

/// The attention names moshi.cpp hashes, by the name each is stored under:
/// both transformers' layers' projections and layer scales.
fn hashed(layers: usize) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    for side in ["encoder", "decoder"] {
        for l in 0..layers {
            for leaf in [
                "self_attn.in_projs.0.weight",
                "self_attn.out_projs.0.weight",
                "layer_scale_1.scale",
                "layer_scale_2.scale",
            ] {
                let full = format!("{PREFIX}{side}_transformer.transformer.layers.{l}.{leaf}");
                let stored = stored_name(&full);
                if let Some(other) = out.insert(stored.clone(), full.clone()) {
                    candle::bail!("mimi: {full} and {other} are both stored as {stored}");
                }
            }
        }
    }
    Ok(out)
}

/// The names `name` (stored, `mimi.` taken off) is read as, with `t` split
/// where one stored tensor is several read ones.
fn translate(
    name: &str,
    t: Tensor,
    d_model: usize,
    out: &mut HashMap<String, Tensor>,
) -> Result<()> {
    // GGML keeps no leading dimension of 1: a convolution with one output
    // channel comes back `[in, k]`, and is read `[1, in, k]` again.
    let t = match t.dims() {
        [c, 1] if name.ends_with(".bias") => t.reshape(*c)?,
        [_, _] if name.ends_with("conv.conv.weight") => t.unsqueeze(0)?,
        _ => t,
    };
    let mut put = |n: String, t: Tensor| {
        out.insert(n, t);
    };
    if let Some(rest) = name.strip_prefix("encoder.model.") {
        put(
            format!("encoder.layers.{}", rest.replace("conv.conv.", "conv.")),
            t,
        );
    } else if let Some(rest) = name.strip_prefix("decoder.model.") {
        let rest = rest
            .replace("convtr.convtr.", "conv.")
            .replace("conv.conv.", "conv.");
        put(format!("decoder.layers.{rest}"), t);
    } else if name == "downsample.conv.conv.conv.weight" {
        put("downsample.conv.weight".into(), t);
    } else if name == "upsample.convtr.convtr.convtr.weight" {
        put("upsample.conv.weight".into(), t);
    } else if let Some((side, rest)) = name.split_once("_transformer.transformer.layers.") {
        let (layer, leaf) = rest
            .split_once('.')
            .ok_or_else(|| candle::Error::Msg(format!("mimi: no layer in {name}")))?;
        let base = format!("{side}_transformer.layers.{layer}");
        let read = match leaf {
            "self_attn.in_projs.0.weight" => {
                for (i, p) in ["q_proj", "k_proj", "v_proj"].into_iter().enumerate() {
                    put(
                        format!("{base}.self_attn.{p}.weight"),
                        t.narrow(0, i * d_model, d_model)?.contiguous()?,
                    );
                }
                return Ok(());
            }
            "self_attn.out_projs.0.weight" => "self_attn.o_proj.weight".to_string(),
            "layer_scale_1.scale" => "self_attn_layer_scale.scale".into(),
            "layer_scale_2.scale" => "mlp_layer_scale.scale".into(),
            "linear1.weight" => "mlp.fc1.weight".into(),
            "linear2.weight" => "mlp.fc2.weight".into(),
            other => match other.split_once('.') {
                Some(("norm1", p)) => format!("input_layernorm.{p}"),
                Some(("norm2", p)) => format!("post_attention_layernorm.{p}"),
                _ => candle::bail!("mimi: {name} is not a tensor this codec reads"),
            },
        };
        put(format!("{base}.{read}"), t);
    } else if let Some(rest) = name.strip_prefix("quantizer.") {
        let (which, rest) = if let Some(r) = rest.strip_prefix("rvq_first.") {
            ("semantic_residual_vector_quantizer", r)
        } else if let Some(r) = rest.strip_prefix("rvq_rest.") {
            ("acoustic_residual_vector_quantizer", r)
        } else {
            candle::bail!("mimi: {name} is not a tensor this codec reads")
        };
        let rest = rest
            .replace("vq.layers.", "layers.")
            .replace("._codebook.", ".codebook.");
        put(format!("quantizer.{which}.{rest}"), t);
    } else {
        candle::bail!("mimi: {name} is not a tensor this codec reads");
    }
    Ok(())
}

/// Every tensor of the GGUF at `path`, in F32 on `dev`, under the names the
/// codec reads.
pub fn read_pack(path: &Path, cfg: &Config, dev: &Device) -> Result<HashMap<String, Tensor>> {
    let mut file = File::open(path)?;
    let content = Content::read(&mut file)?;
    let hashed = hashed(cfg.transformer.num_layers)?;
    let mut out = HashMap::new();
    for stored in content.tensor_infos.keys() {
        let full = match hashed.get(stored) {
            Some(full) => full.as_str(),
            None => stored.as_str(),
        };
        // A hashed name no expected name produces is left unprefixed, and
        // refused here with the rest.
        let Some(name) = full.strip_prefix(PREFIX) else {
            candle::bail!("mimi: {stored} is not a tensor this codec reads");
        };
        let t = content.tensor(&mut file, stored, dev)?.dequantize(dev)?;
        translate(
            name,
            t.to_dtype(DType::F32)?,
            cfg.transformer.d_model,
            &mut out,
        )?;
    }
    Ok(out)
}

/// The codec from the GGUF at `path`, with `num_codebooks` codebooks.
pub fn load_pack(path: &Path, num_codebooks: usize, dev: &Device) -> Result<Encodec> {
    let cfg = Config::v0_1(Some(num_codebooks));
    let tensors = read_pack(path, &cfg, dev)?;
    Encodec::new(cfg, VarBuilder::from_tensors(tensors, DType::F32, dev))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn names_of(stored: &str, dims: &[usize]) -> Vec<(String, Vec<usize>)> {
        let mut out = HashMap::new();
        let t = Tensor::zeros(dims, DType::F32, &Device::Cpu).unwrap();
        translate(stored, t, 4, &mut out).unwrap();
        let mut v: Vec<_> = out
            .into_iter()
            .map(|(k, t)| (k, t.dims().to_vec()))
            .collect();
        v.sort();
        v
    }

    /// Each row of the table, on one stored name: the name read, and the
    /// shape — a `[c, 1]` bias read `[c]`, the stacked attention split in
    /// three of `d_model` rows.
    #[test]
    fn stored_names_are_read_as_the_table_says() {
        assert_eq!(
            names_of("encoder.model.1.block.3.conv.conv.bias", &[64, 1]),
            [("encoder.layers.1.block.3.conv.bias".to_string(), vec![64])]
        );
        assert_eq!(
            names_of("decoder.model.2.convtr.convtr.weight", &[8, 4, 16]),
            [("decoder.layers.2.conv.weight".to_string(), vec![8, 4, 16])]
        );
        assert_eq!(
            names_of("decoder.model.3.block.1.conv.conv.weight", &[2, 4, 3]),
            [(
                "decoder.layers.3.block.1.conv.weight".to_string(),
                vec![2, 4, 3]
            )]
        );
        assert_eq!(
            names_of("decoder.model.14.conv.conv.weight", &[64, 3]),
            [("decoder.layers.14.conv.weight".to_string(), vec![1, 64, 3])]
        );
        assert_eq!(
            names_of("upsample.convtr.convtr.convtr.weight", &[4, 1, 4]),
            [("upsample.conv.weight".to_string(), vec![4, 1, 4])]
        );
        assert_eq!(
            names_of(
                "encoder_transformer.transformer.layers.2.self_attn.in_projs.0.weight",
                &[12, 4]
            ),
            [
                (
                    "encoder_transformer.layers.2.self_attn.k_proj.weight".to_string(),
                    vec![4, 4]
                ),
                (
                    "encoder_transformer.layers.2.self_attn.q_proj.weight".to_string(),
                    vec![4, 4]
                ),
                (
                    "encoder_transformer.layers.2.self_attn.v_proj.weight".to_string(),
                    vec![4, 4]
                ),
            ]
        );
        assert_eq!(
            names_of("decoder_transformer.transformer.layers.0.norm2.bias", &[4]),
            [(
                "decoder_transformer.layers.0.post_attention_layernorm.bias".to_string(),
                vec![4]
            )]
        );
        assert_eq!(
            names_of(
                "decoder_transformer.transformer.layers.0.layer_scale_2.scale",
                &[4]
            ),
            [(
                "decoder_transformer.layers.0.mlp_layer_scale.scale".to_string(),
                vec![4]
            )]
        );
        assert_eq!(
            names_of(
                "quantizer.rvq_rest.vq.layers.6._codebook.embedding",
                &[8, 4]
            ),
            [(
                "quantizer.acoustic_residual_vector_quantizer.layers.6.codebook.embedding"
                    .to_string(),
                vec![8, 4]
            )]
        );
        assert_eq!(
            names_of("quantizer.rvq_first.input_proj.weight", &[2, 4, 1]),
            [(
                "quantizer.semantic_residual_vector_quantizer.input_proj.weight".to_string(),
                vec![2, 4, 1]
            )]
        );
    }

    /// A stored tensor the table does not name is refused.
    #[test]
    fn an_unknown_tensor_is_refused() {
        let t = Tensor::zeros(4, DType::F32, &Device::Cpu).unwrap();
        assert!(translate(
            "encoder_transformer.transformer.layers.0.gate.weight",
            t.clone(),
            4,
            &mut HashMap::new()
        )
        .is_err());
        assert!(translate("lm.text_emb.weight", t, 4, &mut HashMap::new()).is_err());
    }

    /// The 64 hashed names of the two eight-layer transformers do not
    /// collide.
    #[test]
    fn the_hashed_names_are_distinct() {
        assert_eq!(hashed(8).unwrap().len(), 64);
    }
}
