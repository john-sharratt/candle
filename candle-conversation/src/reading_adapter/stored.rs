//! The reading adapter as the substrate keeps it (`docs/kv_reading_adapter.md`
//! §8.1): one keyed object per trunk, written by the calibration pass that
//! fits it and installed by every member as the record is applied.
//!
//! The object's blob is `{"b": "<base64>"}` of a safetensors file: per KV
//! layer and head the class core ([`HeadCore`](super::class_core::HeadCore))
//! — `layers.{l}.heads.{h}.a` (`rank × head_dim`), `.w_x`
//! (`head_dim × head_dim`) and `.w_core` (`classes × rank × head_dim`) —
//! BF16, and in the file's metadata what it was fitted against ([`Fitted`]).
//! A trunk with no object reads base; so does a substrate whose knowledge
//! base is addressed behind another frame than the one fitted
//! ([`StoredAdapter::reads`]), since its sections were sealed behind another
//! prompt.

use std::collections::HashMap;
use std::fmt::Write as _;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use half::bf16;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;
use serde_json::{json, Value};

use candle_transformers::models::reading_adapter::{AdapterHost, LayerHost};

use super::class_core::{HeadCore, Layout, CLASSES};
use crate::persistence::content_hash::ContentHash;

/// The collection whose frame an adapter is fitted behind: the knowledge
/// base's files.
pub const FITTED_COLLECTION: &str = "files";

/// Every key the adapter is kept under begins with this.
pub const PREFIX: &str = "reading_adapter/";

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

/// The key the adapter of `trunk` is kept under.
pub fn key(trunk: &[u8; 32]) -> String {
    format!("{PREFIX}{}", hex(trunk))
}

/// What an adapter was fitted against, and how well it did.
#[derive(Debug, Clone, PartialEq)]
pub struct Fitted {
    /// The trunk digest (`ModelKey::trunk`).
    pub trunk: [u8; 32],
    /// The frame the knowledge base was addressed behind
    /// ([`crate::members_frame_of`]).
    pub frame: ContentHash,
    /// The core's rank `r`.
    pub rank: usize,
    pub classes: usize,
    /// The KV layers adapted, from the first: the trunk's attention layers.
    pub kv_layers: usize,
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// The held-out share of the displacement it explains, weighed by energy
    /// over every head.
    pub share: f64,
    /// The pairs it was fitted and scored on.
    pub pairs: u64,
}

impl Fitted {
    fn layout(&self) -> Layout {
        Layout {
            d: self.head_dim,
            r: self.rank,
            classes: self.classes,
        }
    }

    fn to_metadata(&self) -> anyhow::Result<HashMap<String, String>> {
        Ok(HashMap::from([
            ("trunk".to_string(), hex(&self.trunk)),
            ("frame".to_string(), serde_json::to_string(&self.frame)?),
            ("rank".to_string(), self.rank.to_string()),
            ("classes".to_string(), self.classes.to_string()),
            ("kv_layers".to_string(), self.kv_layers.to_string()),
            ("n_kv_head".to_string(), self.n_kv_head.to_string()),
            ("head_dim".to_string(), self.head_dim.to_string()),
            ("share".to_string(), self.share.to_string()),
            ("pairs".to_string(), self.pairs.to_string()),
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
        Ok(Self {
            trunk: unhex32(get("trunk")?)?,
            frame: serde_json::from_str(get("frame")?).context("the adapter's frame")?,
            rank: number("rank")?,
            classes: number("classes")?,
            kv_layers: number("kv_layers")?,
            n_kv_head: number("n_kv_head")?,
            head_dim: number("head_dim")?,
            share: get("share")?.parse().context("the adapter's share")?,
            pairs: get("pairs")?.parse().context("the adapter's pairs")?,
        })
    }
}

/// One KV head's weights ([`HeadCore`]).
#[derive(Debug, Clone, PartialEq)]
pub struct HeadWeights {
    /// `rank × head_dim`, row-major: `A`.
    pub a: Vec<f32>,
    /// `head_dim × head_dim`, row-major: `W_x`.
    pub w_x: Vec<f32>,
    /// `classes × rank × head_dim`, row-major: `W_c` per class.
    pub w_core: Vec<f32>,
}

/// A fitted class core: per KV layer, from the first, each head's weights.
#[derive(Debug, Clone, PartialEq)]
pub struct StoredAdapter {
    pub fitted: Fitted,
    /// `kv_layers × n_kv_head`, layer-major.
    heads: Vec<HeadWeights>,
}

fn bf16_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|v| bf16::from_f32(*v).to_le_bytes())
        .collect()
}

fn bf16_values(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|b| bf16::from_le_bytes([b[0], b[1]]).to_f32())
        .collect()
}

impl StoredAdapter {
    /// The adapter of `cores` (per KV layer, each head's core), fitted as
    /// `fitted` says.
    pub fn from_cores(fitted: Fitted, cores: &[Vec<HeadCore>]) -> anyhow::Result<Self> {
        anyhow::ensure!(
            cores.len() == fitted.kv_layers && cores.iter().all(|l| l.len() == fitted.n_kv_head),
            "cores of {} layers for {} layers of {} heads",
            cores.len(),
            fitted.kv_layers,
            fitted.n_kv_head
        );
        let layout = fitted.layout();
        let heads = cores
            .iter()
            .flatten()
            .map(|core| {
                anyhow::ensure!(
                    core.layout == layout,
                    "a core of {:?} in an adapter of {layout:?}",
                    core.layout
                );
                Ok(HeadWeights {
                    a: core.a.clone(),
                    w_x: core.w_x.clone(),
                    w_core: core.w_core.clone(),
                })
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        Ok(Self { fitted, heads })
    }

    /// KV layer `l`'s head `h`, when it adapts that layer.
    pub fn head(&self, l: usize, h: usize) -> Option<&HeadWeights> {
        (l < self.fitted.kv_layers && h < self.fitted.n_kv_head)
            .then(|| &self.heads[l * self.fitted.n_kv_head + h])
    }

    /// The shape of each of a head's tensors, by name.
    fn shapes(&self) -> [(&'static str, Vec<usize>); 3] {
        let f = &self.fitted;
        Self::shapes_of(f)
    }

    fn shapes_of(f: &Fitted) -> [(&'static str, Vec<usize>); 3] {
        [
            ("a", vec![f.rank, f.head_dim]),
            ("w_x", vec![f.head_dim, f.head_dim]),
            ("w_core", vec![f.classes, f.rank, f.head_dim]),
        ]
    }

    /// The safetensors file it is kept as.
    pub fn to_bytes(&self) -> anyhow::Result<Vec<u8>> {
        let f = &self.fitted;
        let mut tensors: Vec<(String, Vec<u8>, Vec<usize>)> = Vec::new();
        for l in 0..f.kv_layers {
            for h in 0..f.n_kv_head {
                let head = &self.heads[l * f.n_kv_head + h];
                for (part, shape) in self.shapes() {
                    let values = match part {
                        "a" => &head.a,
                        "w_x" => &head.w_x,
                        _ => &head.w_core,
                    };
                    tensors.push((
                        format!("layers.{l}.heads.{h}.{part}"),
                        bf16_bytes(values),
                        shape,
                    ));
                }
            }
        }
        let views = tensors
            .iter()
            .map(|(name, bytes, shape)| {
                Ok((
                    name.clone(),
                    TensorView::new(Dtype::BF16, shape.clone(), bytes)
                        .with_context(|| format!("the tensor {name}"))?,
                ))
            })
            .collect::<anyhow::Result<Vec<_>>>()?;
        safetensors::serialize(views, &Some(f.to_metadata()?)).context("writing the adapter")
    }

    /// The adapter a safetensors file holds.
    pub fn from_bytes(bytes: &[u8]) -> anyhow::Result<Self> {
        let (_, meta) = SafeTensors::read_metadata(bytes).context("reading the adapter")?;
        let fitted = Fitted::from_metadata(
            meta.metadata()
                .as_ref()
                .context("the adapter carries no metadata")?,
        )?;
        anyhow::ensure!(
            (1..=fitted.head_dim).contains(&fitted.rank) && fitted.classes > 0,
            "an adapter of rank {} and {} classes for heads of {}",
            fitted.rank,
            fitted.classes,
            fitted.head_dim
        );
        let st = SafeTensors::deserialize(bytes).context("reading the adapter")?;
        let read = |name: String, shape: &[usize]| -> anyhow::Result<Vec<f32>> {
            let view = st
                .tensor(&name)
                .with_context(|| format!("the adapter has no {name}"))?;
            anyhow::ensure!(
                view.dtype() == Dtype::BF16 && view.shape() == shape,
                "{name} is {:?} {:?}, {shape:?} BF16 expected",
                view.dtype(),
                view.shape()
            );
            Ok(bf16_values(view.data()))
        };
        let [(_, a_shape), (_, x_shape), (_, core_shape)] = Self::shapes_of(&fitted);
        let mut heads = Vec::with_capacity(fitted.kv_layers * fitted.n_kv_head);
        for l in 0..fitted.kv_layers {
            for h in 0..fitted.n_kv_head {
                let at = |part: &str| format!("layers.{l}.heads.{h}.{part}");
                heads.push(HeadWeights {
                    a: read(at("a"), &a_shape)?,
                    w_x: read(at("w_x"), &x_shape)?,
                    w_core: read(at("w_core"), &core_shape)?,
                });
            }
        }
        Ok(Self { fitted, heads })
    }

    /// The custom object's blob.
    pub fn to_json(&self) -> anyhow::Result<Value> {
        Ok(json!({ "b": STANDARD.encode(self.to_bytes()?) }))
    }

    /// The adapter a custom object's blob holds.
    pub fn from_json(value: &Value) -> anyhow::Result<Self> {
        let b = value
            .get("b")
            .and_then(Value::as_str)
            .context("the adapter's blob carries no bytes")?;
        Self::from_bytes(&STANDARD.decode(b).context("the adapter's blob")?)
    }

    /// Whether a model of `trunk`, with KV heads of `n_kv_head × head_dim`,
    /// reads it over a knowledge base addressed behind `frame`: its own trunk
    /// and heads, and the frame it was fitted behind.
    pub fn reads(
        &self,
        trunk: &[u8; 32],
        n_kv_head: usize,
        head_dim: usize,
        frame: Option<ContentHash>,
    ) -> bool {
        self.fitted.trunk == *trunk
            && (self.fitted.n_kv_head, self.fitted.head_dim) == (n_kv_head, head_dim)
            && frame == Some(self.fitted.frame)
    }

    /// The adapter as a model installs it: per KV layer each tensor's heads
    /// back to back in BF16, the layout the attention kernels read. Refused
    /// for another class count than the kernels sum.
    pub fn host(&self) -> anyhow::Result<AdapterHost> {
        let f = &self.fitted;
        anyhow::ensure!(
            f.classes == CLASSES,
            "an adapter of {} classes: the kernels sum {CLASSES}",
            f.classes
        );
        let layers = (0..f.kv_layers)
            .map(|l| {
                let heads = &self.heads[l * f.n_kv_head..(l + 1) * f.n_kv_head];
                let packed = |part: fn(&HeadWeights) -> &Vec<f32>| -> Vec<u8> {
                    heads.iter().flat_map(|h| bf16_bytes(part(h))).collect()
                };
                LayerHost {
                    w_x: packed(|h| &h.w_x),
                    a: packed(|h| &h.a),
                    w_core: packed(|h| &h.w_core),
                }
            })
            .collect();
        Ok(AdapterHost {
            head_dim: f.head_dim,
            n_kv_head: f.n_kv_head,
            rank: f.rank,
            layers,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn fitted() -> Fitted {
        Fitted {
            trunk: [0xab; 32],
            frame: ContentHash { lo: 7, hi: 9 },
            rank: 1,
            classes: 2,
            kv_layers: 1,
            n_kv_head: 2,
            head_dim: 2,
            share: 0.345,
            pairs: 160,
        }
    }

    /// One layer of two heads, two classes, heads of 2, rank 1: every value
    /// exact in BF16 and naming where it sits.
    fn cores() -> Vec<Vec<HeadCore>> {
        let layout = fitted().layout();
        let core = |base: f32| HeadCore {
            layout,
            a: vec![base, base + 0.5],
            w_x: (0..4).map(|i| base + i as f32 * 0.25).collect(),
            w_core: vec![base * 2.0, base * 4.0, base * 8.0, base * 16.0],
            ridge: 1e-3,
            held: 0.3,
            held_energy: 1.0,
        };
        vec![vec![core(1.0), core(-2.0)]]
    }

    /// **An adapter reads back as it was written**, through its blob: its
    /// metadata whole, each head's weights in place.
    #[test]
    fn an_adapter_round_trips_through_its_blob() {
        let adapter = StoredAdapter::from_cores(fitted(), &cores()).unwrap();
        let back = StoredAdapter::from_json(&adapter.to_json().unwrap()).unwrap();
        assert_eq!(back, adapter);
        assert_eq!(back.head(0, 1).unwrap().a, vec![-2.0, -1.5]);
        assert_eq!(back.head(0, 0).unwrap().w_x[3], 1.75);
        assert_eq!(back.head(0, 1).unwrap().w_core[3], -32.0);
        assert!(back.head(1, 0).is_none());
        assert!(back.head(0, 2).is_none());
    }

    /// **Cores of another shape are refused.**
    #[test]
    fn cores_of_another_shape_are_refused() {
        let mut bad = cores();
        bad[0].pop();
        assert!(StoredAdapter::from_cores(fitted(), &bad).is_err());
        let mut other = cores();
        other[0][0].layout.r = 2;
        assert!(StoredAdapter::from_cores(fitted(), &other).is_err());
    }

    /// **It reads its own trunk, heads and frame, and nothing else** — nor a
    /// substrate with no frame recorded.
    #[test]
    fn it_reads_its_own_trunk_heads_and_frame() {
        let adapter = StoredAdapter::from_cores(fitted(), &cores()).unwrap();
        let frame = Some(ContentHash { lo: 7, hi: 9 });
        assert!(adapter.reads(&[0xab; 32], 2, 2, frame));
        assert!(!adapter.reads(&[0xac; 32], 2, 2, frame));
        assert!(!adapter.reads(&[0xab; 32], 4, 2, frame));
        assert!(!adapter.reads(&[0xab; 32], 2, 2, Some(ContentHash { lo: 7, hi: 8 })));
        assert!(!adapter.reads(&[0xab; 32], 2, 2, None));
    }

    /// **A trunk's key is its hex under the prefix.**
    #[test]
    fn a_trunk_is_keyed_by_its_hex() {
        let mut trunk = [0u8; 32];
        trunk[0] = 0x0f;
        trunk[31] = 0xa0;
        assert_eq!(
            key(&trunk),
            "reading_adapter/0f000000000000000000000000000000000000000000000000000000000000a0"
        );
        assert_eq!(unhex32(&key(&trunk)[PREFIX.len()..]).unwrap(), trunk);
        assert!(unhex32("0f").is_err());
    }

    /// **A model installs each layer's heads back to back in BF16**: head 0's
    /// tensor then head 1's, little-endian, and an adapter of another class
    /// count than the kernels' is refused.
    #[test]
    fn a_layer_installs_its_heads_back_to_back() {
        let at = |c: usize| -> Fitted {
            Fitted {
                classes: c,
                ..fitted()
            }
        };
        // Cores of the kernels' 30 classes, rank 1, heads of 2.
        let layout = at(CLASSES).layout();
        let core = |base: f32| HeadCore {
            layout,
            a: vec![base, 0.5],
            w_x: vec![base, 0.0, 0.0, 1.0],
            w_core: vec![0.0; CLASSES * 2],
            ridge: 1e-3,
            held: 0.3,
            held_energy: 1.0,
        };
        let adapter =
            StoredAdapter::from_cores(at(CLASSES), &[vec![core(1.0), core(-2.0)]]).unwrap();
        let host = adapter.host().unwrap();
        assert_eq!((host.head_dim, host.n_kv_head, host.rank), (2, 2, 1));
        assert_eq!(host.layers.len(), 1);
        // 1.0 = 0x3f80, 0.5 = 0x3f00, -2.0 = 0xc000 in BF16.
        assert_eq!(
            host.layers[0].a,
            vec![0x80, 0x3f, 0x00, 0x3f, 0x00, 0xc0, 0x00, 0x3f]
        );
        assert_eq!(&host.layers[0].w_x[..2], &[0x80, 0x3f]);
        assert_eq!(&host.layers[0].w_x[8..10], &[0x00, 0xc0]);
        assert_eq!(host.layers[0].w_core.len(), 2 * CLASSES * 2 * 2);
        let other = StoredAdapter::from_cores(fitted(), &cores()).unwrap();
        assert!(other.host().is_err());
    }

    /// **A blob with no bytes is refused.**
    #[test]
    fn a_blob_with_no_bytes_is_refused() {
        assert!(StoredAdapter::from_json(&json!({})).is_err());
        assert!(StoredAdapter::from_json(&json!({"b": "!!"})).is_err());
    }
}
