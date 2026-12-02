//! A model's version-2 signature order from captured Q
//! (`docs/provenance_signature_v2.md` §2): for each signed layer, the rotary
//! pairs first and the other dims ranked by `E|q| · p(1 − p)`, and the dims
//! that are massive. Printed as the rows of the model's parameters file.

use std::fs;
use std::path::Path;

use anyhow::Context;
use candle_conversation::provenance::sig_v2::derive::{derive_layer, kernel_rotary_pairs};
use candle_conversation::provenance::sig_v2::GroupLayout;
use candle_conversation::provenance::ProbeBand;

use crate::captured::read_captured;
use crate::q_stats::{layer_rows, LAYERS};

/// The level threshold the parameters are derived and stored at.
const TAU: f32 = 1.5;

/// Every capture's Q in `dir`.
fn captures(dir: &Path) -> anyhow::Result<Vec<ProbeBand>> {
    let mut ids: Vec<String> = fs::read_dir(dir)
        .with_context(|| format!("reading {}", dir.display()))?
        .filter_map(|e| e.ok())
        .filter_map(|e| {
            e.file_name()
                .to_str()
                .and_then(|n| n.strip_suffix(".json"))
                .map(str::to_string)
        })
        .collect();
    ids.sort();
    let mut out = Vec::new();
    for id in &ids {
        if let Some((q, _)) = read_captured(dir, id)? {
            out.push(q);
        }
    }
    Ok(out)
}

/// Print each signed layer's order and massive dims.
pub fn run(dir: &Path) -> anyhow::Result<()> {
    let qs = captures(dir)?;
    let Some(head_dim) = qs.first().map(|b| b.head_dim) else {
        anyhow::bail!("no captured Q in {}", dir.display());
    };
    let pairs = 32;
    let layout = GroupLayout::of(head_dim, pairs)
        .ok_or_else(|| anyhow::anyhow!("no level layout for head_dim {head_dim}"))?;
    let rotary = kernel_rotary_pairs(pairs, head_dim / 2);
    println!(
        "{} captures; head_dim {head_dim}, layout {layout:?}, τ {TAU}",
        qs.len()
    );
    for (layer, label) in LAYERS {
        let rows: Vec<Vec<f32>> = qs.iter().flat_map(|b| layer_rows(b, layer)).collect();
        let got = derive_layer(&rows, head_dim, &rotary, layout, TAU);
        let join = |v: &[u16]| v.iter().map(u16::to_string).collect::<Vec<_>>().join(", ");
        println!("{label} (capture {layer}) order: [{}]", join(&got.order));
        println!(
            "{label} (capture {layer}) massive: [{}]",
            join(&got.massive)
        );
    }
    Ok(())
}
