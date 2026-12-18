//! The fitted reading adapters the repository carries, one per trunk
//! (`docs/kv_reading_adapter.md` §9).
//!
//! A fit writes one file: per KV layer and head, `layers.{l}.heads.{h}.lora_A`
//! (`rank × head_dim`) and `lora_B` (`head_dim × rank`), f32, and in the
//! file's metadata what it was fitted against ([`Fitted`]). Kept as
//! `candle-conversation/reading_adapters/<trunk>.safetensors`, it is embedded
//! in the build ([`BOLT_ONS`]) and found by the trunk of the model that reads
//! it ([`ReadingAdapter::bolted_on`]); a trunk the repository carries no
//! adapter for has none. Named by the trunk, an adapter is never read with
//! another model's K/V.
//!
//! The seal recipe is the other half of what it was fitted against: a
//! substrate whose knowledge base is addressed behind another frame was
//! sealed behind another prompt, and its placed sections read base
//! ([`ReadingAdapter::reads`]).

use std::collections::HashMap;
use std::fmt::Write as _;
use std::path::Path;

use anyhow::Context;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;

use crate::persistence::content_hash::ContentHash;

include!(concat!(env!("OUT_DIR"), "/reading_adapters.rs"));

/// The collection whose frame an adapter is fitted behind: the knowledge
/// base's files.
pub const FITTED_COLLECTION: &str = "files";

/// What an adapter was fitted against, as its file's metadata records it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fitted {
    /// The trunk digest (`ModelKey::trunk`).
    pub trunk: [u8; 32],
    /// The frame the fitting substrate's knowledge base was addressed behind
    /// ([`crate::members_frame_of`]), when it had one.
    pub frame: Option<ContentHash>,
    pub rank: usize,
    /// The KV layers adapted, from the first: the trunk's attention layers.
    pub kv_layers: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
}

/// Lowercase hex of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

/// The 32 bytes `text` spells in hex.
fn unhex32(text: &str) -> anyhow::Result<[u8; 32]> {
    anyhow::ensure!(text.len() == 64, "a digest of {} hex digits", text.len());
    let mut out = [0u8; 32];
    for (i, b) in out.iter_mut().enumerate() {
        *b = u8::from_str_radix(&text[2 * i..2 * i + 2], 16)
            .with_context(|| format!("{text:?} is not hex"))?;
    }
    Ok(out)
}

/// The file name the adapter of `trunk` is kept under.
pub fn file_name(trunk: &[u8; 32]) -> String {
    format!("{}.safetensors", hex(trunk))
}

impl Fitted {
    fn to_metadata(&self) -> anyhow::Result<HashMap<String, String>> {
        Ok(HashMap::from([
            ("trunk".to_string(), hex(&self.trunk)),
            (
                "frame".to_string(),
                match &self.frame {
                    Some(f) => serde_json::to_string(f)?,
                    None => String::new(),
                },
            ),
            ("rank".to_string(), self.rank.to_string()),
            ("kv_layers".to_string(), self.kv_layers.to_string()),
            ("n_kv_head".to_string(), self.n_kv_head.to_string()),
            ("head_dim".to_string(), self.head_dim.to_string()),
        ]))
    }

    fn from_metadata(meta: &HashMap<String, String>) -> anyhow::Result<Self> {
        let get = |k: &str| {
            meta.get(k)
                .with_context(|| format!("the adapter's metadata has no {k:?}"))
        };
        let number = |k: &str| -> anyhow::Result<usize> {
            get(k)?
                .parse()
                .with_context(|| format!("the adapter's {k:?} is not a number"))
        };
        let frame = get("frame")?;
        Ok(Self {
            trunk: unhex32(get("trunk")?)?,
            frame: if frame.is_empty() {
                None
            } else {
                Some(serde_json::from_str(frame).context("the adapter's frame")?)
            },
            rank: number("rank")?,
            kv_layers: number("kv_layers")?,
            n_kv_head: number("n_kv_head")?,
            head_dim: number("head_dim")?,
        })
    }
}

/// `values` as the little-endian bytes a safetensors F32 tensor holds.
fn le_bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

/// The adapter file of `lora` — `(name, values, (rows, cols))` per tensor —
/// fitted as `fitted` says.
pub fn adapter_bytes(
    lora: &[(String, Vec<f32>, (usize, usize))],
    fitted: &Fitted,
) -> anyhow::Result<Vec<u8>> {
    let bytes: Vec<Vec<u8>> = lora.iter().map(|(_, v, _)| le_bytes(v)).collect();
    let views = lora
        .iter()
        .zip(&bytes)
        .map(|((name, _, (r, c)), b)| {
            Ok((
                name.clone(),
                TensorView::new(Dtype::F32, vec![*r, *c], b)
                    .with_context(|| format!("the tensor {name}"))?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    safetensors::serialize(views, &Some(fitted.to_metadata()?)).context("writing the adapter")
}

/// Write [`adapter_bytes`] to `path`.
pub fn write_adapter(
    path: &Path,
    lora: &[(String, Vec<f32>, (usize, usize))],
    fitted: &Fitted,
) -> anyhow::Result<()> {
    std::fs::write(path, adapter_bytes(lora, fitted)?)
        .with_context(|| format!("writing {}", path.display()))
}

/// One KV layer's weights: per head, A then B, row-major.
fn layer_weights(st: &SafeTensors<'_>, fitted: &Fitted, l: usize) -> anyhow::Result<Vec<f32>> {
    let (r, d) = (fitted.rank, fitted.head_dim);
    let mut out = Vec::with_capacity(fitted.n_kv_head * 2 * r * d);
    for h in 0..fitted.n_kv_head {
        for (part, shape) in [("lora_A", [r, d]), ("lora_B", [d, r])] {
            let name = format!("layers.{l}.heads.{h}.{part}");
            let view = st
                .tensor(&name)
                .with_context(|| format!("the adapter has no {name}"))?;
            anyhow::ensure!(
                view.dtype() == Dtype::F32 && view.shape() == shape,
                "{name} is {:?} {:?}, {shape:?} F32 expected",
                view.dtype(),
                view.shape()
            );
            out.extend(
                view.data()
                    .chunks_exact(4)
                    .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]])),
            );
        }
    }
    Ok(out)
}

/// A fitted reading adapter: per KV layer it adapts, from the first, each
/// head's A then B ([`layer_weights`]).
#[derive(Debug, Clone)]
pub struct ReadingAdapter {
    pub fitted: Fitted,
    layers: Vec<Vec<f32>>,
}

impl ReadingAdapter {
    /// The adapter of the file `bytes`.
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes).context("reading the adapter")?;
        let fitted = Fitted::from_metadata(
            meta.metadata()
                .as_ref()
                .context("the adapter carries no metadata")?,
        )?;
        anyhow::ensure!(
            (1..=fitted.head_dim).contains(&fitted.rank),
            "an adapter of rank {} for heads of {}",
            fitted.rank,
            fitted.head_dim
        );
        let st = SafeTensors::deserialize(bytes).context("reading the adapter")?;
        let layers = (0..fitted.kv_layers)
            .map(|l| layer_weights(&st, &fitted, l))
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self { fitted, layers })
    }

    /// The adapter the repository carries for `trunk`: `None` when it carries
    /// none. A file that names another trunk than its own name, or holds
    /// other heads than the model's, is an error.
    pub fn bolted_on(
        trunk: &[u8; 32],
        n_kv_head: usize,
        head_dim: usize,
    ) -> anyhow::Result<Option<Self>> {
        let name = file_name(trunk);
        let Some((_, bytes)) = BOLT_ONS.iter().find(|(n, _)| *n == name) else {
            return Ok(None);
        };
        let adapter = Self::from_bytes(bytes).with_context(|| name.clone())?;
        anyhow::ensure!(
            adapter.fitted.trunk == *trunk,
            "{name} says it was fitted to trunk {}",
            hex(&adapter.fitted.trunk)
        );
        anyhow::ensure!(
            (adapter.fitted.n_kv_head, adapter.fitted.head_dim) == (n_kv_head, head_dim),
            "{name} holds {} heads of {}, the model {n_kv_head} of {head_dim}",
            adapter.fitted.n_kv_head,
            adapter.fitted.head_dim
        );
        Ok(Some(adapter))
    }

    /// KV layer `l`'s weights — per head, A then B — when it adapts that
    /// layer.
    pub fn layer(&self, l: usize) -> Option<&[f32]> {
        self.layers.get(l).map(Vec::as_slice)
    }

    /// Whether it reads a substrate whose knowledge base is addressed behind
    /// `frame`: the frame it was fitted behind, and no other.
    pub fn reads(&self, frame: Option<ContentHash>) -> bool {
        frame.is_some() && frame == self.fitted.frame
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fitted() -> Fitted {
        Fitted {
            trunk: [0xab; 32],
            frame: Some(ContentHash { lo: 7, hi: 9 }),
            rank: 1,
            kv_layers: 1,
            n_kv_head: 2,
            head_dim: 2,
        }
    }

    /// A rank-1 adapter of one layer, two heads of width 2: each tensor's
    /// values name where they sit.
    fn lora() -> Vec<(String, Vec<f32>, (usize, usize))> {
        vec![
            ("layers.0.heads.0.lora_A".into(), vec![1.0, 2.0], (1, 2)),
            ("layers.0.heads.0.lora_B".into(), vec![3.0, 4.0], (2, 1)),
            ("layers.0.heads.1.lora_A".into(), vec![5.0, 6.0], (1, 2)),
            ("layers.0.heads.1.lora_B".into(), vec![7.0, 8.0], (2, 1)),
        ]
    }

    /// **An adapter file reads back as it was written**: its metadata whole,
    /// and each layer's weights per head A then B.
    #[test]
    fn an_adapter_file_round_trips() {
        let bytes = adapter_bytes(&lora(), &fitted()).unwrap();
        let (_, meta) = SafeTensors::read_metadata(&bytes).unwrap();
        let back = Fitted::from_metadata(meta.metadata().as_ref().unwrap()).unwrap();
        assert_eq!(back, fitted());
        let adapter = ReadingAdapter::from_bytes(&bytes).unwrap();
        assert_eq!(adapter.fitted, fitted());
        assert_eq!(
            adapter.layer(0).unwrap(),
            &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]
        );
        assert!(adapter.layer(1).is_none());
    }

    /// **A rank of zero, or wider than a head, is refused.**
    #[test]
    fn a_rank_outside_the_head_is_refused() {
        for rank in [0, 3] {
            let mut f = fitted();
            f.rank = rank;
            let bytes = adapter_bytes(&lora(), &f).unwrap();
            assert!(ReadingAdapter::from_bytes(&bytes).is_err(), "rank {rank}");
        }
    }

    /// **No frame is recorded as an empty string, and read back as none.**
    #[test]
    fn no_frame_round_trips() {
        let mut f = fitted();
        f.frame = None;
        assert_eq!(Fitted::from_metadata(&f.to_metadata().unwrap()).unwrap(), f);
    }

    /// **A tensor of another shape is refused.**
    #[test]
    fn a_tensor_of_another_shape_is_refused() {
        let mut bad = lora();
        bad[1].2 = (1, 2);
        let bytes = adapter_bytes(&bad, &fitted()).unwrap();
        assert!(ReadingAdapter::from_bytes(&bytes).is_err());
    }

    /// **It reads the frame it was fitted behind, and no other** — nor a
    /// substrate with no frame recorded.
    #[test]
    fn it_reads_its_own_frame_alone() {
        let bytes = adapter_bytes(&lora(), &fitted()).unwrap();
        let adapter = ReadingAdapter::from_bytes(&bytes).unwrap();
        assert!(adapter.reads(Some(ContentHash { lo: 7, hi: 9 })));
        assert!(!adapter.reads(Some(ContentHash { lo: 7, hi: 8 })));
        assert!(!adapter.reads(None));
    }

    /// **A trunk is named by its hex, and read back from it.**
    #[test]
    fn a_trunk_is_named_by_its_hex() {
        let mut trunk = [0u8; 32];
        trunk[0] = 0x0f;
        trunk[31] = 0xa0;
        let name = file_name(&trunk);
        assert_eq!(
            name,
            "0f000000000000000000000000000000000000000000000000000000000000a0.safetensors"
        );
        assert_eq!(unhex32(&name[..64]).unwrap(), trunk);
        assert!(unhex32("0f").is_err());
    }

    /// **A trunk the repository carries no adapter for reads base.**
    #[test]
    fn an_unknown_trunk_has_no_adapter() {
        assert!(ReadingAdapter::bolted_on(&[0x5a; 32], 2, 256)
            .unwrap()
            .is_none());
    }
}
