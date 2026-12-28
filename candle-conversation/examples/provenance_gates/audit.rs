//! The knowledge base's sections checked whole, read-only (`audit`).
//!
//! A section stream's chunk records are laid `chunk_index = layer ×
//! chunks_per_layer + chunk` (`key_reads`). A whole one holds every index
//! from 0 through its last with no gap, is committed through its last, covers
//! the tokens its signatures were taken over in its first layer's records,
//! and holds as many whole layers as every other section. A seal cut off part
//! way — the process stopped while its chunks were being written — leaves a
//! stream that fails one of these, and the selection then fails on every
//! question that shortlists it. Each such section's file path is written out,
//! one a line, for `POST /v1/substrate/zend/files/reseal`, which seals those
//! files again and nothing else.

use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::path::Path;
use std::time::Instant;

use anyhow::Context;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::history_len;
use candle_conversation::provenance::three_phase::stored_chunks::chunks_per_layer;
use candle_conversation::substrate::Substrate;

use crate::key_reads::section_path;

/// One way a section stream is not whole.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Defect {
    /// No chunk record at all.
    NoChunks,
    /// No `Commit` record states it.
    Uncommitted,
    /// Indices below its last that hold no record: how many, and the first.
    Gap { missing: u64, first: u64 },
    /// Its commit states a different last index than its records reach.
    Commit { committed_through: u64, last: u64 },
    /// Its first records' token counts never sum to its signatures' tokens.
    NoCover { tokens: usize },
    /// Its records are not a whole number of layers.
    PartialLayer { records: usize, per_layer: usize },
    /// Whole layers, but not as many as the knowledge base's sections hold.
    Layers { have: usize, expected: usize },
}

impl fmt::Display for Defect {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Defect::NoChunks => write!(f, "no chunk records"),
            Defect::Uncommitted => write!(f, "no commit"),
            Defect::Gap { missing, first } => {
                write!(f, "{missing} indices missing, the first {first}")
            }
            Defect::Commit {
                committed_through,
                last,
            } => write!(
                f,
                "committed through {committed_through}, records reach {last}"
            ),
            Defect::NoCover { tokens } => {
                write!(f, "first records never sum to its {tokens} tokens")
            }
            Defect::PartialLayer { records, per_layer } => {
                write!(f, "{records} records are not whole layers of {per_layer}")
            }
            Defect::Layers { have, expected } => write!(f, "{have} layers of {expected}"),
        }
    }
}

/// What one stream holds, as the audit reads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    /// `(chunk index, token count)` of every record, in index order.
    pub chunks: Vec<(u64, u64)>,
    pub committed_through: Option<u64>,
    /// The tokens its signatures were taken over, when it holds them.
    pub tokens: Option<usize>,
}

impl Held {
    /// Its layer count, when its records are whole layers over its tokens.
    pub fn layers(&self) -> Option<usize> {
        let tokens = self.tokens?;
        let cpl = chunks_per_layer(self.chunks.iter().map(|&(_, n)| n), tokens)?;
        let records = self.chunks.len();
        records.is_multiple_of(cpl).then_some(records / cpl)
    }
}

/// Every way `held` is not whole, against `expected_layers` — the layer
/// count the knowledge base's sections hold.
pub fn defects(held: &Held, expected_layers: usize) -> Vec<Defect> {
    let Some(&(last, _)) = held.chunks.last() else {
        return vec![Defect::NoChunks];
    };
    let mut out = Vec::new();
    match held.committed_through {
        None => out.push(Defect::Uncommitted),
        Some(c) if c != last => out.push(Defect::Commit {
            committed_through: c,
            last,
        }),
        Some(_) => {}
    }
    let missing = last + 1 - held.chunks.len() as u64;
    if missing > 0 {
        let first = held
            .chunks
            .iter()
            .enumerate()
            .find(|&(i, &(idx, _))| idx != i as u64)
            .map_or(0, |(i, _)| i as u64);
        out.push(Defect::Gap { missing, first });
    }
    if let Some(tokens) = held.tokens {
        let records = held.chunks.len();
        match chunks_per_layer(held.chunks.iter().map(|&(_, n)| n), tokens) {
            None => out.push(Defect::NoCover { tokens }),
            Some(cpl) if !records.is_multiple_of(cpl) => out.push(Defect::PartialLayer {
                records,
                per_layer: cpl,
            }),
            Some(cpl) if records / cpl != expected_layers => out.push(Defect::Layers {
                have: records / cpl,
                expected: expected_layers,
            }),
            Some(_) => {}
        }
    }
    out
}

/// The layer count most sections hold — the model's, as the knowledge base
/// was sealed under it.
pub fn usual_layers(held: &[Held]) -> Option<usize> {
    let mut seen: BTreeMap<usize, usize> = BTreeMap::new();
    for h in held {
        if let Some(l) = h.layers() {
            *seen.entry(l).or_default() += 1;
        }
    }
    seen.into_iter().max_by_key(|&(_, n)| n).map(|(l, _)| l)
}

/// Audit every knowledge-base section of `workspace`, opened read-only, and
/// write the paths of the files holding a broken one to `out`.
pub fn run(workspace: &Path, out: &Path) -> anyhow::Result<()> {
    let t = Instant::now();
    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    println!(
        "opened {} read-only in {:.1}s",
        workspace.display(),
        t.elapsed().as_secs_f64()
    );
    let mut sections: Vec<(StreamId, String, Held)> = Vec::new();
    for (sid, e) in sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        if !d.debug_name.starts_with("shared/files/") {
            continue;
        }
        let tokens = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| history_len(&b));
        sections.push((
            sid,
            d.debug_name.clone(),
            Held {
                chunks: e.chunks.iter().map(|(&i, c)| (i, c.token_count)).collect(),
                committed_through: e.committed_through,
                tokens,
            },
        ));
    }
    let held: Vec<Held> = sections.iter().map(|(_, _, h)| h.clone()).collect();
    let layers = usual_layers(&held).context("no section holds whole layers")?;
    let mut broken: BTreeSet<String> = BTreeSet::new();
    let mut count = 0usize;
    for (sid, name, h) in &sections {
        let found = defects(h, layers);
        if found.is_empty() {
            continue;
        }
        count += 1;
        let list: Vec<String> = found.iter().map(ToString::to_string).collect();
        println!("stream {} {name}: {}", sid.0, list.join("; "));
        broken.insert(section_path(name).to_string());
    }
    println!(
        "{} sections audited against {layers} layers: {count} broken, in {} files",
        sections.len(),
        broken.len()
    );
    let lines: String = broken.iter().map(|p| format!("{p}\n")).collect();
    std::fs::write(out, lines).with_context(|| format!("writing {}", out.display()))?;
    println!("their paths are in {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Two layers of two records over 40 tokens: `[32, 8]` each.
    fn whole() -> Held {
        Held {
            chunks: vec![(0, 32), (1, 8), (2, 32), (3, 8)],
            committed_through: Some(3),
            tokens: Some(40),
        }
    }

    /// **A whole section has no defect.**
    #[test]
    fn a_whole_section_has_no_defect() {
        assert_eq!(defects(&whole(), 2), vec![]);
        assert_eq!(whole().layers(), Some(2));
    }

    /// **A seal cut off part way is found however it was cut**: a missing
    /// middle record, a lost last layer, a commit short of its records, and
    /// a first layer that never reaches its tokens.
    #[test]
    fn a_cut_seal_is_found_however_it_was_cut() {
        let mut gap = whole();
        gap.chunks.remove(1);
        assert_eq!(
            defects(&gap, 2),
            vec![
                Defect::Gap {
                    missing: 1,
                    first: 1
                },
                Defect::NoCover { tokens: 40 },
            ]
        );

        let mut short = whole();
        short.chunks.truncate(2);
        assert_eq!(
            defects(&short, 2),
            vec![
                Defect::Commit {
                    committed_through: 3,
                    last: 1
                },
                Defect::Layers {
                    have: 1,
                    expected: 2
                },
            ]
        );

        let mut uncovered = whole();
        uncovered.tokens = Some(41);
        assert_eq!(defects(&uncovered, 2), vec![Defect::NoCover { tokens: 41 }]);

        let mut uncommitted = whole();
        uncommitted.committed_through = None;
        assert_eq!(defects(&uncommitted, 2), vec![Defect::Uncommitted]);

        let empty = Held {
            chunks: vec![],
            committed_through: None,
            tokens: Some(40),
        };
        assert_eq!(defects(&empty, 2), vec![Defect::NoChunks]);
    }

    /// **The expected layer count is the one most sections hold.**
    #[test]
    fn the_expected_layers_are_the_most_held() {
        let mut one = whole();
        one.chunks.truncate(2);
        one.committed_through = Some(1);
        assert_eq!(usual_layers(&[whole(), one, whole()]), Some(2));
        assert_eq!(usual_layers(&[]), None);
    }
}
