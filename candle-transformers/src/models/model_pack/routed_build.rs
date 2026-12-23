//! Building the model pack of a routed checkpoint.
//!
//! A routed checkpoint's merged experts go to the pack's expert section,
//! repacked to the card's KO twins; everything else rides in the GGUF part as
//! the checkpoint stores it. Two more kinds of source join the checkpoint:
//!
//! * a **draft head** (`mtp`) published as a sidecar beside the trunk
//!   (ggml-org's convention, [`super::draft_head`]). Its dense tensors join the
//!   GGUF part as the block past the trunk; its experts join the expert section
//!   as that block's layer, so they stream through the same three tiers as the
//!   trunk's. Its experts are repacked to the twin of their own stored format,
//!   so a head stored like the trunk takes the trunk's slot geometry;
//! * **tensor overrides** (`override:<tensor>`), named tensors taken from
//!   another conversion of the same base — validated by the loader's own rule
//!   ([`TensorOverrides`]: same shape, never an expert or the embedding) and
//!   then simply the pack's copy of that tensor.
//!
//! The sparse-latent family names its tensors through its arch and publishes
//! no sidecars, so it takes neither: a request naming one is refused rather than
//! built without it.

use super::build::{write_pack, PackBuild, TokenizerSource};
use super::compose::{checkpoint_bytes, Composition, MappedSource};
use super::draft_head::{declared_head, fold_draft_head, trunk_blocks};
use super::experts::{latent_expert_blocks, qwen_expert_blocks, ExpertNames};
use super::family::{cuda_of, expert_section};
use super::provenance::Provenance;
use super::request::{PackFamily, PackRequest, MTP_ROLE, OVERRIDE_ROLE};
use crate::models::qwen35::tensor_override::{TensorOverride, TensorOverrides};
use candle::quantized::gguf_file::{Content, Value};
use candle::quantized::Int8Mode;
use candle::{Device, Result};
use std::collections::HashSet;
use std::path::{Path, PathBuf};

/// `general.architecture`, which a routed checkpoint's metadata keys hang off.
fn architecture(content: &Content) -> Result<String> {
    match content.metadata.get("general.architecture") {
        Some(Value::String(a)) => Ok(a.clone()),
        _ => candle::bail!("model pack: the checkpoint declares no general.architecture"),
    }
}

/// Build a routed (or sparse-latent) pack from `sources` into `dir`.
pub(crate) fn build_routed(
    request: &PackRequest,
    mode: Int8Mode,
    sources: &[MappedSource],
    provenance: Provenance,
    tokenizer: TokenizerSource,
    device: &Device,
    dir: &Path,
) -> Result<PathBuf> {
    let primary = &sources[0];
    let latent = match request.family {
        PackFamily::Latent(arch) => Some(arch),
        _ => None,
    };
    let mut mtp = None;
    let mut override_specs: Vec<(usize, TensorOverride)> = Vec::new();
    for (i, s) in request.sources.iter().enumerate().skip(1) {
        if s.role == MTP_ROLE {
            if mtp.is_some() {
                candle::bail!("model pack: a request names two draft heads");
            }
            mtp = Some(i);
        } else if let Some(tensor) = s.role.strip_prefix(OVERRIDE_ROLE) {
            override_specs.push((i, TensorOverride::new(tensor, &sources[i].path)));
        } else {
            candle::bail!(
                "model pack: a routed build takes a draft head ({MTP_ROLE}) and tensor overrides \
                 ({OVERRIDE_ROLE}<tensor>), not a `{}` source",
                s.role
            );
        }
    }
    if latent.is_some() && (mtp.is_some() || !override_specs.is_empty()) {
        candle::bail!(
            "model pack: a sparse-latent build takes its checkpoint alone — its tensors are named \
             through its arch, which no sidecar or override is"
        );
    }
    // Headers only: an override of the wrong shape, of an expert or of the
    // embedding is refused before a byte is read.
    TensorOverrides::new(
        &primary.content,
        override_specs
            .iter()
            .map(|(i, spec)| (spec, &sources[*i].content, &sources[*i].mmap[..])),
    )?;

    let mut layers: Vec<(usize, ExpertNames)> = match latent {
        Some(arch) => latent_expert_blocks(&primary.content, arch),
        None => qwen_expert_blocks(&primary.content),
    }
    .into_iter()
    .map(|l| (0, l))
    .collect();
    if layers.is_empty() {
        candle::bail!(
            "model pack: {} carries no merged expert tensors — not a routed checkpoint",
            primary.path.display()
        );
    }
    let trunk_experts: HashSet<String> = layers
        .iter()
        .flat_map(|(_, l)| l.all().map(str::to_string))
        .collect();
    let mut composition = Composition::from_checkpoint(sources, &|n| !trunk_experts.contains(n));

    if let Some(m) = mtp {
        let arch = architecture(&primary.content)?;
        let trunk = trunk_blocks(&primary.content, &arch)?;
        if declared_head(&primary.content, &arch) > 0 {
            candle::bail!(
                "model pack: {} already carries its draft head, so a sidecar has nothing to add",
                primary.path.display()
            );
        }
        let head: Vec<ExpertNames> = qwen_expert_blocks(&sources[m].content)
            .into_iter()
            .filter(|l| l.block as usize >= trunk)
            .collect();
        let head_experts: HashSet<String> = head
            .iter()
            .flat_map(|l| l.all().map(str::to_string))
            .collect();
        fold_draft_head(&mut composition, sources, m, &arch, trunk, &|n| {
            !head_experts.contains(n)
        })?;
        layers.extend(head.into_iter().map(|l| (m, l)));
    }
    for (i, spec) in &override_specs {
        composition.take(sources, *i, &spec.tensor)?;
    }

    let (section, _) = expert_section(
        sources,
        &layers,
        mode,
        request.expert_twins,
        cuda_of(device)?,
    )?;
    let out = dir.join(request.file_name(mode, None));
    write_pack(
        PackBuild {
            sources,
            provenance,
            composition,
            int8_mode: mode,
            narrow: None,
            checkpoint_bytes: checkpoint_bytes(&primary.content),
            tokenizer,
            experts: Some(section),
            layers: None,
        },
        &out,
    )?;
    Ok(out)
}
