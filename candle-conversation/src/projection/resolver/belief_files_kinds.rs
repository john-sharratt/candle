//! Scores the knowledge base's sections, kind by kind
//! (`docs/provenance_system_collection.md` §4,
//! `docs/placed_section_layout.md` §3.5c).
//!
//! Each kind's sections are assembled from their members
//! ([`super::super::belief_members`]) and scored as a turn group's files are:
//! one batched launch with the pinned question window as a second probe, each
//! section one case (`cases: section`), read as a robust z among the kind's
//! sections — by file extension when the kind reads by kind — the tail and the
//! question max-fused after normalization, and the kind cut to its pool
//! (`docs/provenance_selection_v2.md` §4.5). The result is each section's fresh
//! score with its file, what the knowledge base's working set builds its
//! momentum from.

use super::super::belief_members::{assemble_member_scans, live_questions_per_section, section_of};
use super::super::files_kinds::kind_records;
use super::*;
use crate::files::{FileKey, FileRecord, FreshSection, SectionKey};
use crate::persistence::content_hash::section_stream_id;
use crate::provenance::gallery_arena::release;

impl Conversation {
    /// Every live file record of the knowledge base.
    pub fn files_records(&self) -> Vec<Arc<FileRecord>> {
        self.inner.read().file_records()
    }

    /// Score every section of each of `kinds` against `probe` — and
    /// `probe_q`, the question window, for a kind that pins it — and return
    /// each kind's sections with their files and fresh scores.
    pub fn score_belief_files(
        &self,
        kinds: &[&GroupSchema],
        probe: &[ProbeRows],
        probe_q: Option<&[ProbeRows]>,
        arena: Option<&dyn BeliefArena>,
    ) -> Vec<(GroupId, Vec<FreshSection>)> {
        let mut out = Vec::new();
        if probe.is_empty() {
            return out;
        }
        let records = self.files_records();
        for kind in kinds {
            let held = kind_records(kind, kinds, &records);
            if held.is_empty() {
                continue;
            }
            // Every section of the kind's files, each its own case, with its
            // file and path.
            let mut members: Vec<(SectionKey, StreamId)> = Vec::new();
            let mut of: HashMap<SectionKey, (FileKey, &str)> = HashMap::new();
            for r in &held {
                for (i, c) in r.chunks.iter().enumerate() {
                    let key = r.section_key(i);
                    members.push((key, section_stream_id(c.member.address)));
                    of.insert(key, (r.key(), r.path.as_str()));
                }
            }
            let (sections, cut) = {
                let sub = self.inner.read();
                assemble_member_scans(&sub, &members, live_questions_per_section())
            };
            // The questions the cut leaves out hold no ground the scan reads.
            release(cut);
            if sections.is_empty() {
                continue;
            }
            let scores = score_kind(kind, &sections, &of, probe, probe_q, arena);
            out.push((kind.id, scores));
        }
        out
    }
}

/// One kind's assembled `sections` scored, read as robust z-scores on the
/// band, and cut to the kind's pool.
fn score_kind(
    kind: &GroupSchema,
    files: &[FileScan],
    of: &HashMap<SectionKey, (FileKey, &str)>,
    probe: &[ProbeRows],
    probe_q: Option<&[ProbeRows]>,
    arena: Option<&dyn BeliefArena>,
) -> Vec<FreshSection> {
    let plans = ScanPlans::default();
    let question = match probe_q {
        Some(q) if kind.policy.scan.question_pin && !q.is_empty() => Some(q),
        _ => None,
    };
    let mut scanned = match question {
        Some(q) => scan_file_scans(files, kind, &[probe, q], arena, Holder::Shared, &plans),
        None => scan_file_scans(files, kind, &[probe], arena, Holder::Shared, &plans),
    };
    let question_scan = question.and_then(|_| scanned.pop());
    let tail_scan = scanned.pop().unwrap_or_default();
    let raw = |per_file: &[(Vec<f32>, Vec<f32>)]| -> Vec<f32> {
        per_file
            .iter()
            .map(|(fused, _)| fused.first().copied().unwrap_or(0.0))
            .collect()
    };
    let tail_raw = raw(&tail_scan);
    let question_raw = question_scan.as_deref().map(raw);
    let extensions: Option<Vec<String>> =
        (kind.policy.scan.normalize == ScanNorm::Kind).then(|| {
            files
                .iter()
                .map(|f| {
                    of.get(&section_of(f.timeline))
                        .map_or(String::new(), |(_, p)| path_kind(p).to_string())
                })
                .collect()
        });
    let band_of = |scores: &[f32]| robust_band(scores, extensions.as_deref());
    let tail_band = band_of(&tail_raw);
    let question_band = question_raw.as_deref().map(band_of);
    let fused: Vec<f32> = tail_band
        .iter()
        .enumerate()
        .map(|(i, &t)| {
            let q = question_band
                .as_ref()
                .and_then(|q| q.get(i).copied())
                .unwrap_or(0.0);
            t.max(q)
        })
        .collect();
    let pooled = pooled_band(&fused, &tail_raw, Pool::START);
    files
        .iter()
        .zip(pooled)
        .filter_map(|(f, score)| {
            let section = section_of(f.timeline);
            let &(file, _) = of.get(&section)?;
            Some((section, file, score))
        })
        .collect()
}
