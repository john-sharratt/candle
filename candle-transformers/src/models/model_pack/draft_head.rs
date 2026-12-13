//! A draft head published in its own file, folded into a pack.
//!
//! Some releases ship the NextN / MTP draft head as a sidecar GGUF beside the
//! trunk (ggml-org's convention): its block is `blk.{trunk}` under the trunk's
//! own tensor names, and the trunk file declares no head at all. A pack folds it
//! in by the *embedded* convention — the head's block joins the trunk's,
//! `block_count` counts it, and `nextn_predict_layers` says how much of it is
//! head — so a load opens one file and reads the head through the same names
//! whether the release embedded it or published it apart.
//!
//! The head's blocks are found from the tensors the sidecar carries, and
//! checked against what it declares: they must run `trunk..trunk + n` with no
//! gap, and a declared `nextn_predict_layers` must say `n`. A head whose blocks
//! skip one, or start anywhere but at the trunk's end, would load as a layer the
//! trunk never feeds.

use super::compose::{Composition, MappedSource};
use candle::quantized::gguf_file::{Content, Value};
use candle::Result;
use std::collections::BTreeSet;

/// The block a tensor name sits in (`blk.{n}.…`), if it is a block tensor.
fn block_of(name: &str) -> Option<usize> {
    name.strip_prefix("blk.")?.split_once('.')?.0.parse().ok()
}

/// An unsigned metadata value, at whichever integer width it was written.
fn uint(v: &Value) -> Option<usize> {
    v.to_u32()
        .map(|x| x as usize)
        .or_else(|_| v.to_u64().map(|x| x as usize))
        .or_else(|_| v.to_i32().map(|x| x as usize))
        .ok()
}

fn meta(content: &Content, arch: &str, key: &str) -> Option<usize> {
    content
        .metadata
        .get(&format!("{arch}.{key}"))
        .and_then(uint)
}

/// The head blocks `content` declares it carries: its
/// `{arch}.nextn_predict_layers`, `0` when it declares none.
pub fn declared_head(content: &Content, arch: &str) -> usize {
    meta(content, arch, "nextn_predict_layers").unwrap_or(0)
}

/// The trunk depth of `content`: its `{arch}.block_count`, less any head it
/// already declares.
pub fn trunk_blocks(content: &Content, arch: &str) -> Result<usize> {
    let blocks = meta(content, arch, "block_count").ok_or_else(|| {
        candle::Error::Msg(format!(
            "model pack: the checkpoint declares no {arch}.block_count"
        ))
    })?;
    let head = declared_head(content, arch);
    blocks.checked_sub(head).ok_or_else(|| {
        candle::Error::Msg(format!(
            "model pack: {arch}.nextn_predict_layers {head} exceeds block_count {blocks}"
        ))
    })
}

/// The number of head blocks `side` carries past a trunk of `trunk` blocks.
///
/// Refuses a sidecar with no block past the trunk, one whose head blocks do not
/// run `trunk..trunk + n` without a gap, and one whose declared
/// `{arch}.nextn_predict_layers` disagrees with the blocks it carries.
pub fn head_blocks(side: &Content, arch: &str, trunk: usize) -> Result<usize> {
    let blocks: BTreeSet<usize> = side
        .tensor_infos
        .keys()
        .filter_map(|k| block_of(k))
        .filter(|&b| b >= trunk)
        .collect();
    let n = blocks.len();
    if n == 0 {
        candle::bail!(
            "model pack: the draft-head file carries no block past the trunk's {trunk}, so it \
             holds no head for this checkpoint"
        );
    }
    if !blocks.iter().copied().eq(trunk..trunk + n) {
        candle::bail!(
            "model pack: the draft-head file's blocks past the trunk are {blocks:?}, not \
             {trunk}..{} — a head must start where the trunk ends, with no gap",
            trunk + n
        );
    }
    if let Some(declared) = meta(side, arch, "nextn_predict_layers") {
        if declared != n {
            candle::bail!(
                "model pack: the draft-head file declares {arch}.nextn_predict_layers {declared} \
                 but carries {n} head block(s)"
            );
        }
    }
    Ok(n)
}

/// Fold the draft head of `sources[side]` into `composition` past a trunk of
/// `trunk` blocks, returning how many head blocks it has.
///
/// Every head-block tensor `keep` admits is taken from the sidecar; the rest
/// are the caller's to place (a routed build's head experts go to its expert
/// section with the trunk's). The sidecar's copies of the trunk's own tensors —
/// its embedding and LM head — are never taken here: which copy a pack keeps is
/// the family's rule. `block_count` and `nextn_predict_layers` are set to the
/// embedded convention.
pub fn fold_draft_head(
    composition: &mut Composition,
    sources: &[MappedSource],
    side: usize,
    arch: &str,
    trunk: usize,
    keep: &dyn Fn(&str) -> bool,
) -> Result<usize> {
    let content = &sources[side].content;
    let n = head_blocks(content, arch, trunk)?;
    let mut head: Vec<&String> = content
        .tensor_infos
        .keys()
        .filter(|k| block_of(k).is_some_and(|b| b >= trunk) && keep(k))
        .collect();
    head.sort();
    for name in head {
        composition.take(sources, side, name)?;
    }
    extend_per_layer(composition, content, arch, trunk, n);
    composition.set_metadata(
        &format!("{arch}.nextn_predict_layers"),
        Value::U32(n as u32),
    );
    composition.set_metadata(
        &format!("{arch}.block_count"),
        Value::U32((trunk + n) as u32),
    );
    Ok(n)
}

/// Extend each of the trunk's per-layer arrays — an `{arch}.*` array with one
/// entry per trunk block, `attention.compress_ratios` among them — with the
/// head's own entries, the last `n` of the sidecar's copy, which covers the
/// trunk and the head. Left at the trunk's length, the head would read no
/// entry of its own and fall back to whatever the engine infers for it.
fn extend_per_layer(
    composition: &mut Composition,
    side: &Content,
    arch: &str,
    trunk: usize,
    n: usize,
) {
    let prefix = format!("{arch}.");
    for (key, value) in composition.metadata.iter_mut() {
        let Value::Array(ours) = value else { continue };
        if !key.starts_with(&prefix) || ours.len() != trunk {
            continue;
        }
        if let Some(Value::Array(theirs)) = side.metadata.get(key.as_str()) {
            if theirs.len() == trunk + n {
                ours.extend_from_slice(&theirs[trunk..]);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle::quantized::gguf_file::{TensorInfo, VersionedMagic};
    use candle::quantized::gguf_writer::{GgufPlan, GgufStreamWriter, PlannedTensor};
    use candle::quantized::GgmlDType;
    use candle::Shape;
    use std::collections::HashMap;
    use std::fs::File;
    use std::path::Path;

    fn content(names: &[&str], md: &[(&str, Value)]) -> Content {
        let tensor_infos = names
            .iter()
            .enumerate()
            .map(|(i, n)| {
                (
                    (*n).to_string(),
                    TensorInfo {
                        ggml_dtype: GgmlDType::F32,
                        shape: Shape::from(vec![4]),
                        offset: (i * 16) as u64,
                    },
                )
            })
            .collect();
        Content {
            magic: VersionedMagic::GgufV3,
            metadata: md
                .iter()
                .map(|(k, v)| ((*k).to_string(), v.clone()))
                .collect::<HashMap<_, _>>(),
            tensor_infos,
            tensor_data_offset: 0,
        }
    }

    /// The trunk is `block_count` less any head the file already declares —
    /// the trunk file of a sidecar release declares none.
    #[test]
    fn the_trunk_is_block_count_less_any_declared_head() {
        let bare = content(&[], &[("a.block_count", Value::U32(40))]);
        assert_eq!(trunk_blocks(&bare, "a").unwrap(), 40);
        let embedded = content(
            &[],
            &[
                ("a.block_count", Value::U32(41)),
                ("a.nextn_predict_layers", Value::U32(1)),
            ],
        );
        assert_eq!(trunk_blocks(&embedded, "a").unwrap(), 40);
        let e = trunk_blocks(&content(&[], &[]), "a")
            .unwrap_err()
            .to_string();
        assert!(e.contains("declares no a.block_count"), "{e}");
    }

    /// The head is the sidecar's blocks past the trunk, counted from its
    /// tensors and checked against what it declares — Qwen4-35B's sidecar
    /// carries `blk.40` and declares `block_count 41`, `nextn_predict_layers 1`.
    #[test]
    fn the_head_is_the_blocks_past_the_trunk() {
        let side = content(
            &[
                "blk.40.attn_q.weight",
                "blk.40.nextn.enorm.weight",
                "token_embd.weight",
            ],
            &[
                ("a.block_count", Value::U32(41)),
                ("a.nextn_predict_layers", Value::U32(1)),
            ],
        );
        assert_eq!(head_blocks(&side, "a", 40).unwrap(), 1);
    }

    #[test]
    fn a_head_that_does_not_start_at_the_trunks_end_is_refused() {
        let side = content(&["blk.41.attn_q.weight"], &[]);
        let e = head_blocks(&side, "a", 40).unwrap_err().to_string();
        assert!(e.contains("are {41}, not 40..41"), "{e}");
        let none = content(&["blk.3.attn_q.weight", "output.weight"], &[]);
        let e = head_blocks(&none, "a", 40).unwrap_err().to_string();
        assert!(e.contains("no block past the trunk's 40"), "{e}");
    }

    /// A GGUF file at `dir/file` with F32 tensors `names` and metadata `md`.
    fn source(dir: &Path, file: &str, names: &[&str], md: &[(&str, Value)]) -> MappedSource {
        let mut plan = GgufPlan::new(32).unwrap();
        for (k, v) in md {
            plan.push_metadata(*k, v.clone()).unwrap();
        }
        for n in names {
            plan.push_tensor(PlannedTensor {
                name: (*n).into(),
                dtype: GgmlDType::F32,
                dims: vec![2],
            })
            .unwrap();
        }
        let path = dir.join(file);
        let mut w = GgufStreamWriter::new(plan, File::create(&path).unwrap()).unwrap();
        for _ in names {
            w.write_tensor_bytes(&[0u8; 8]).unwrap();
        }
        w.finish().unwrap();
        MappedSource::open(&path).unwrap()
    }

    /// **The fold takes the head's block and nothing of the trunk's.** The
    /// sidecar's own `token_embd`/`output` copies stay out, `keep` holds back
    /// the head experts a routed build sections, and the metadata takes the
    /// embedded convention: 41 blocks, one of them head.
    #[test]
    fn the_fold_takes_the_head_block_and_counts_it() {
        let dir = tempfile::tempdir().unwrap();
        let sources = [
            source(
                dir.path(),
                "trunk.gguf",
                &["token_embd.weight", "blk.39.attn_q.weight", "output.weight"],
                &[("a.block_count", Value::U32(40))],
            ),
            source(
                dir.path(),
                "head.gguf",
                &[
                    "token_embd.weight",
                    "blk.40.attn_q.weight",
                    "blk.40.ffn_gate_exps.weight",
                    "blk.40.nextn.eh_proj.weight",
                    "output.weight",
                ],
                &[
                    ("a.block_count", Value::U32(41)),
                    ("a.nextn_predict_layers", Value::U32(1)),
                ],
            ),
        ];
        let trunk = trunk_blocks(&sources[0].content, "a").unwrap();
        let mut c = Composition::from_checkpoint(&sources, &|_| true);
        let n =
            fold_draft_head(&mut c, &sources, 1, "a", trunk, &|t| !t.contains("_exps")).unwrap();
        assert_eq!(n, 1);
        let from: Vec<(&str, usize)> = c
            .tensors
            .iter()
            .map(|t| (t.name.as_str(), t.source))
            .collect();
        assert_eq!(
            from,
            [
                ("token_embd.weight", 0),
                ("blk.39.attn_q.weight", 0),
                ("output.weight", 0),
                ("blk.40.attn_q.weight", 1),
                ("blk.40.nextn.eh_proj.weight", 1),
            ]
        );
        let md: HashMap<&str, &Value> = c.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        assert_eq!(md["a.block_count"].to_u32().unwrap(), 41);
        assert_eq!(md["a.nextn_predict_layers"].to_u32().unwrap(), 1);
    }

    /// **The head keeps its own per-layer entries.** The trunk's arrays cover
    /// its blocks alone; the fold appends the head's entry from the sidecar's
    /// copy, so a head declared at a ratio of its own is read at it. An array
    /// the sidecar does not cover past the trunk is left as the trunk wrote it.
    #[test]
    fn the_fold_carries_the_heads_per_layer_entries() {
        let ratios = |v: &[u32]| Value::Array(v.iter().map(|r| Value::U32(*r)).collect());
        let dir = tempfile::tempdir().unwrap();
        let sources = [
            source(
                dir.path(),
                "trunk.gguf",
                &["blk.1.attn_q.weight"],
                &[
                    ("a.block_count", Value::U32(2)),
                    ("a.attention.compress_ratios", ratios(&[0, 4])),
                    ("a.feed_forward_length", ratios(&[8, 8])),
                ],
            ),
            source(
                dir.path(),
                "head.gguf",
                &["blk.2.attn_q.weight"],
                &[
                    ("a.block_count", Value::U32(3)),
                    ("a.nextn_predict_layers", Value::U32(1)),
                    ("a.attention.compress_ratios", ratios(&[0, 4, 0])),
                ],
            ),
        ];
        let mut c = Composition::from_checkpoint(&sources, &|_| true);
        fold_draft_head(&mut c, &sources, 1, "a", 2, &|_| true).unwrap();
        let md: HashMap<&str, &Value> = c.metadata.iter().map(|(k, v)| (k.as_str(), v)).collect();
        let read = |key: &str| -> Vec<u32> {
            md[key]
                .to_vec()
                .unwrap()
                .iter()
                .map(|v| v.to_u32().unwrap())
                .collect()
        };
        assert_eq!(read("a.attention.compress_ratios"), [0, 4, 0]);
        assert_eq!(read("a.feed_forward_length"), [8, 8]);
    }

    #[test]
    fn a_head_disagreeing_with_its_declaration_is_refused() {
        let side = content(
            &["blk.40.attn_q.weight"],
            &[("a.nextn_predict_layers", Value::U32(2))],
        );
        let e = head_blocks(&side, "a", 40).unwrap_err().to_string();
        assert!(
            e.contains("declares a.nextn_predict_layers 2 but carries 1"),
            "{e}"
        );
    }
}
