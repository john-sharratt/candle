//! One file's section streams laid open, read-only (`inspect`).
//!
//! A stream id is one section's content address, and every writer that
//! declared it holds its own copy (`StreamKey`): a reseal keeps the id and
//! declares a new generation beside the ended one. The logical view a reader
//! takes resolves to one of them. This prints every copy of every stream any
//! of the file's sections was declared under — its writer, its declaration's
//! order, its chunk records, its commit and its signatures' tokens — with the
//! copy the logical view resolves to marked, so a section the selection reads
//! as empty can be told apart from one whose chunks went to another copy.

use std::collections::BTreeSet;
use std::path::Path;
use std::ptr;

use anyhow::Context;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::history_len;
use candle_conversation::substrate::Substrate;

use crate::key_reads::section_path;

/// Print every copy of every section stream of `path` in `workspace`.
pub fn run(workspace: &Path, path: &str) -> anyhow::Result<()> {
    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let ids: BTreeSet<StreamId> = sub
        .all_physical_streams()
        .filter(|(_, rt)| {
            matches!(&rt.decl, Some(StreamDecl::PromptSection(d))
                if d.debug_name.starts_with("shared/files/") && section_path(&d.debug_name) == path)
        })
        .map(|(key, _)| key.stream_id)
        .collect();
    anyhow::ensure!(!ids.is_empty(), "no section of {path} is declared");
    for (key, rt) in sub.all_physical_streams() {
        if !ids.contains(&key.stream_id) {
            continue;
        }
        let name = match &rt.decl {
            Some(StreamDecl::PromptSection(d)) => d.debug_name.as_str(),
            Some(StreamDecl::Turn(_)) => "(a turn)",
            None => "(undeclared)",
        };
        let tokens = rt
            .wide_q_sigs
            .as_ref()
            .and_then(|v| sub.located_bytes(v, rt.ids.wide_q_sigs).ok())
            .and_then(|b| history_len(&b));
        let resolved = sub.stream_of(key.stream_id).is_some_and(|r| ptr::eq(r, rt));
        println!(
            "stream {} writer {:x} decl oseq {} {}: {} chunks, committed {:?}, sig tokens {:?}, tombstoned {}{}",
            key.stream_id.0,
            key.writer,
            rt.ids.decl.oseq,
            name,
            rt.chunks.len(),
            rt.committed_through,
            tokens,
            sub.is_section_tombstoned(key.stream_id),
            if resolved { "  <- resolved" } else { "" },
        );
    }
    Ok(())
}
