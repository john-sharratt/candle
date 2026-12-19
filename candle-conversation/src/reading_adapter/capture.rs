//! A pair's rows kept on disk, for the reading adapter's experiments
//! (`docs/kv_reading_adapter.md` §5.3).
//!
//! The fit sums statistics and drops rows; trying another form of the adapter
//! would mean prefilling every pair again. A capture keeps the rows instead, so
//! the lab (`lab/`) fits any form against the same draws in minutes. One folder
//! per pair:
//!
//! - `places.safetensors`: per kept row its offset, its section's ordinal and
//!   its kind (an index into the metadata's `kinds`), U32.
//! - `layer{l}.safetensors`: per KV head the kept rows' sealed and fresh V
//!   (`sealed`, `fresh`, F16 `[head][row][dim]`), and per corrected section
//!   what precedes it in the reading slot (`ctx_all`, `ctx_local`, F32
//!   `[head][section][dim]`, [`SectionContext`]).
//!
//! Every row of a section's first [`HEAD_ROWS`] is kept, where the
//! displacement concentrates, and one in [`BODY_STRIDE`] after.

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;
use half::f16;
use safetensors::tensor::{Dtype, TensorView};
use safetensors::SafeTensors;

use super::breakdown::RowPlace;
use super::context::SectionContext;
use super::rows::LayerRows;

/// A section's leading rows, all kept.
pub const HEAD_ROWS: usize = 32;
/// One row in this many kept past a section's head.
pub const BODY_STRIDE: usize = 8;

/// The rows of `places` a capture keeps, in row order.
pub fn kept(places: &[RowPlace]) -> Vec<usize> {
    (0..places.len())
        .filter(|&r| places[r].offset < HEAD_ROWS || r % BODY_STRIDE == 0)
        .collect()
}

/// One KV layer of a capture: per head, `rows × d` and `sections × d`.
#[derive(Debug, Clone, PartialEq)]
pub struct CaptureLayer {
    pub sealed: Vec<Vec<f32>>,
    pub fresh: Vec<Vec<f32>>,
    pub context: SectionContext,
}

/// Where each kept row sits, and the kinds they name.
#[derive(Debug, Clone, PartialEq)]
pub struct CapturePlaces {
    pub n_kv_head: usize,
    pub head_dim: usize,
    pub layers: usize,
    pub sections: usize,
    pub places: Vec<RowPlace>,
}

fn u32_bytes(values: impl Iterator<Item = usize>) -> Vec<u8> {
    values.flat_map(|v| (v as u32).to_le_bytes()).collect()
}

fn f16_bytes(values: &[Vec<f32>]) -> Vec<u8> {
    values
        .iter()
        .flatten()
        .flat_map(|v| f16::from_f32(*v).to_le_bytes())
        .collect()
}

fn f32_bytes(values: &[Vec<f32>]) -> Vec<u8> {
    values
        .iter()
        .flatten()
        .flat_map(|v| v.to_le_bytes())
        .collect()
}

fn write(
    path: &Path,
    tensors: Vec<(&str, Dtype, Vec<usize>, Vec<u8>)>,
    meta: HashMap<String, String>,
) -> anyhow::Result<()> {
    let views = tensors
        .iter()
        .map(|(name, dtype, shape, bytes)| {
            Ok((
                name.to_string(),
                TensorView::new(*dtype, shape.clone(), bytes)
                    .with_context(|| format!("the tensor {name}"))?,
            ))
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    let bytes = safetensors::serialize(views, &Some(meta)).context("writing a capture")?;
    if let Some(dir) = path.parent() {
        std::fs::create_dir_all(dir).with_context(|| format!("creating {}", dir.display()))?;
    }
    std::fs::write(path, bytes).with_context(|| format!("writing {}", path.display()))
}

/// Write `places`' kept rows' places into `dir`.
pub fn write_places(dir: &Path, places: &CapturePlaces) -> anyhow::Result<()> {
    let mut kinds: Vec<String> = Vec::new();
    let kind_index: Vec<usize> = places
        .places
        .iter()
        .map(|p| match kinds.iter().position(|k| *k == p.kind) {
            Some(i) => i,
            None => {
                kinds.push(p.kind.clone());
                kinds.len() - 1
            }
        })
        .collect();
    let n = places.places.len();
    let meta = HashMap::from([
        ("kinds".to_string(), serde_json::to_string(&kinds)?),
        ("n_kv_head".to_string(), places.n_kv_head.to_string()),
        ("head_dim".to_string(), places.head_dim.to_string()),
        ("layers".to_string(), places.layers.to_string()),
        ("sections".to_string(), places.sections.to_string()),
    ]);
    write(
        &dir.join("places.safetensors"),
        vec![
            (
                "offset",
                Dtype::U32,
                vec![n],
                u32_bytes(places.places.iter().map(|p| p.offset)),
            ),
            (
                "ordinal",
                Dtype::U32,
                vec![n],
                u32_bytes(places.places.iter().map(|p| p.ordinal)),
            ),
            (
                "kind",
                Dtype::U32,
                vec![n],
                u32_bytes(kind_index.into_iter()),
            ),
        ],
        meta,
    )
}

/// Write KV layer `layer` of a capture into `dir`: of `rows`, the rows
/// `keep` names.
pub fn write_layer(
    dir: &Path,
    layer: usize,
    rows: &LayerRows,
    keep: &[usize],
    context: &SectionContext,
) -> anyhow::Result<()> {
    let d = rows.head_dim;
    let pick = |all: &[Vec<f32>]| -> Vec<Vec<f32>> {
        all.iter()
            .map(|head| {
                keep.iter()
                    .flat_map(|&r| head[r * d..(r + 1) * d].iter().copied())
                    .collect()
            })
            .collect()
    };
    let (h, n) = (rows.n_kv_head, keep.len());
    let sections = context.all.first().map_or(0, |c| c.len() / d.max(1));
    write(
        &dir.join(format!("layer{layer}.safetensors")),
        vec![
            (
                "sealed",
                Dtype::F16,
                vec![h, n, d],
                f16_bytes(&pick(&rows.sealed)),
            ),
            (
                "fresh",
                Dtype::F16,
                vec![h, n, d],
                f16_bytes(&pick(&rows.fresh)),
            ),
            (
                "ctx_all",
                Dtype::F32,
                vec![h, sections, d],
                f32_bytes(&context.all),
            ),
            (
                "ctx_local",
                Dtype::F32,
                vec![h, sections, d],
                f32_bytes(&context.local),
            ),
        ],
        HashMap::new(),
    )
}

fn tensor<'a>(st: &'a SafeTensors<'a>, name: &str) -> anyhow::Result<TensorView<'a>> {
    st.tensor(name)
        .with_context(|| format!("the capture has no {name}"))
}

fn read_u32(st: &SafeTensors<'_>, name: &str) -> anyhow::Result<Vec<usize>> {
    Ok(tensor(st, name)?
        .data()
        .chunks_exact(4)
        .map(|b| u32::from_le_bytes([b[0], b[1], b[2], b[3]]) as usize)
        .collect())
}

/// Per head, the `[head][...]` tensor `name` as `f32`.
fn read_heads(st: &SafeTensors<'_>, name: &str) -> anyhow::Result<Vec<Vec<f32>>> {
    let view = tensor(st, name)?;
    let heads = *view.shape().first().context("a tensor of no dimensions")?;
    let values: Vec<f32> = match view.dtype() {
        Dtype::F16 => view
            .data()
            .chunks_exact(2)
            .map(|b| f16::from_le_bytes([b[0], b[1]]).to_f32())
            .collect(),
        Dtype::F32 => view
            .data()
            .chunks_exact(4)
            .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
            .collect(),
        other => anyhow::bail!("{name} is {other:?}"),
    };
    let per = values.len() / heads.max(1);
    Ok(values.chunks(per.max(1)).map(<[f32]>::to_vec).collect())
}

/// The places of the capture in `dir`.
pub fn read_places(dir: &Path) -> anyhow::Result<CapturePlaces> {
    let path = dir.join("places.safetensors");
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let (_, meta) = SafeTensors::read_metadata(&bytes)?;
    let meta = meta
        .metadata()
        .as_ref()
        .context("a capture with no metadata")?;
    let number = |k: &str| -> anyhow::Result<usize> {
        meta.get(k)
            .with_context(|| format!("a capture with no {k}"))?
            .parse()
            .with_context(|| format!("a capture's {k}"))
    };
    let kinds: Vec<String> =
        serde_json::from_str(meta.get("kinds").context("a capture with no kinds")?)?;
    let st = SafeTensors::deserialize(&bytes)?;
    let offset = read_u32(&st, "offset")?;
    let ordinal = read_u32(&st, "ordinal")?;
    let kind = read_u32(&st, "kind")?;
    let places = offset
        .into_iter()
        .zip(ordinal)
        .zip(kind)
        .map(|((offset, ordinal), k)| {
            Ok(RowPlace {
                offset,
                ordinal,
                kind: kinds.get(k).context("a kind past the capture's")?.clone(),
            })
        })
        .collect::<anyhow::Result<Vec<_>>>()?;
    Ok(CapturePlaces {
        n_kv_head: number("n_kv_head")?,
        head_dim: number("head_dim")?,
        layers: number("layers")?,
        sections: number("sections")?,
        places,
    })
}

/// KV layer `layer` of the capture in `dir`.
pub fn read_layer(dir: &Path, layer: usize) -> anyhow::Result<CaptureLayer> {
    let path = dir.join(format!("layer{layer}.safetensors"));
    let bytes = std::fs::read(&path).with_context(|| format!("reading {}", path.display()))?;
    let st = SafeTensors::deserialize(&bytes)?;
    Ok(CaptureLayer {
        sealed: read_heads(&st, "sealed")?,
        fresh: read_heads(&st, "fresh")?,
        context: SectionContext {
            all: read_heads(&st, "ctx_all")?,
            local: read_heads(&st, "ctx_local")?,
        },
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(offset: usize, ordinal: usize, kind: &str) -> RowPlace {
        RowPlace {
            offset,
            ordinal,
            kind: kind.to_string(),
        }
    }

    /// **A section's head is kept whole, its body one row in the stride.**
    #[test]
    fn heads_are_kept_and_bodies_thinned() {
        let places: Vec<RowPlace> = (0..48).map(|o| at(o, 0, "s")).collect();
        let k = kept(&places);
        let mut want: Vec<usize> = (0..32).collect();
        want.extend([32, 40]);
        assert_eq!(k, want);
    }

    /// **A capture reads back as it was written**: places whole, values to
    /// F16's precision (exact here), context exact.
    #[test]
    fn a_capture_round_trips() {
        // A layer is written before the places, into a folder not yet made.
        let dir = std::env::temp_dir().join(format!("ra_capture_{}", std::process::id()));
        let places = CapturePlaces {
            n_kv_head: 2,
            head_dim: 2,
            layers: 1,
            sections: 1,
            places: vec![at(0, 0, "tools"), at(1, 0, "section"), at(40, 0, "tools")],
        };
        let rows = LayerRows {
            n_kv_head: 2,
            head_dim: 2,
            rows: 3,
            sealed: vec![vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0], vec![-1.0; 6]],
            fresh: vec![vec![0.5; 6], vec![0.25; 6]],
        };
        let context = SectionContext {
            all: vec![vec![0.1, 0.2], vec![0.3, 0.4]],
            local: vec![vec![0.5, 0.6], vec![0.7, 0.8]],
        };
        write_layer(&dir, 0, &rows, &[0, 2], &context).unwrap();
        let back = read_layer(&dir, 0).unwrap();
        assert_eq!(back.sealed, vec![vec![1.0, 2.0, 5.0, 6.0], vec![-1.0; 4]]);
        assert_eq!(back.fresh, vec![vec![0.5; 4], vec![0.25; 4]]);
        assert_eq!(back.context, context);
        write_places(&dir, &places).unwrap();
        assert_eq!(read_places(&dir).unwrap(), places);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
