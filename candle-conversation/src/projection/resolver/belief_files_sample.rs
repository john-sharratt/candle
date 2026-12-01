//! The knowledge base's sections scored for a normalization to be fitted to
//! (`docs/provenance_score_normalization.md`): each of a batch of probes
//! against every section of one kind, as [`Conversation::score_belief_files`]
//! scores a live probe, each section's raw score kept beside the band value
//! today's normalization reads it as.
//!
//! The scan is production's: the kind's sections assembled from their
//! members, every probe in one launch, each section one case. Only the
//! normalization is left to the caller, which is what a fit replaces.

use super::super::belief_members::{assemble_member_scans, section_of};
use super::super::files_kinds::kind_records;
use super::*;
use crate::files::{FileKey, SectionKey};
use crate::persistence::content_hash::section_stream_id;

/// One section of a kind, as a sample names it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SampledSection {
    pub section: SectionKey,
    pub file: FileKey,
    pub path: String,
}

/// One probe's score for one section: raw, and on today's band.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SectionScore {
    pub raw: f32,
    pub band: f32,
}

/// `raw`, each with the band value `normalize` gives it.
pub fn with_band(raw: &[f32], normalize: impl Fn(&[f32]) -> Vec<f32>) -> Vec<SectionScore> {
    let band = normalize(raw);
    raw.iter()
        .zip(band)
        .map(|(&raw, band)| SectionScore { raw, band })
        .collect()
}

impl Conversation {
    /// Each of `probes` scored against every section of `kind` — one of
    /// `kinds`, the knowledge base's kinds, which decide what it draws — and
    /// the sections, in the order each probe's scores follow.
    pub fn section_scores(
        &self,
        kinds: &[&GroupSchema],
        kind: &GroupSchema,
        probes: &[Vec<WideQSig>],
        arena: Option<&dyn BeliefArena>,
    ) -> (Vec<SampledSection>, Vec<Vec<SectionScore>>) {
        let records = self.files_records();
        let held = kind_records(kind, kinds, &records);
        let mut members: Vec<(SectionKey, StreamId)> = Vec::new();
        let mut of: HashMap<SectionKey, (FileKey, &str)> = HashMap::new();
        for r in &held {
            for (i, c) in r.chunks.iter().enumerate() {
                let key = r.section_key(i);
                members.push((key, section_stream_id(c.member.address)));
                of.insert(key, (r.key(), r.path.as_str()));
            }
        }
        let scans = {
            let sub = self.inner.read();
            assemble_member_scans(&sub, &members)
        };
        let sections: Vec<SampledSection> = scans
            .iter()
            .filter_map(|f| {
                let section = section_of(f.timeline);
                let &(file, path) = of.get(&section)?;
                Some(SampledSection {
                    section,
                    file,
                    path: path.to_string(),
                })
            })
            .collect();
        if scans.is_empty() || probes.is_empty() {
            return (sections, Vec::new());
        }
        let probe_refs: Vec<&[WideQSig]> = probes.iter().map(Vec::as_slice).collect();
        let scanned = scan_file_scans(
            &scans,
            kind,
            &probe_refs,
            arena,
            Holder::Shared,
            &ScanPlans::default(),
        );
        let extensions: Vec<String> = scans
            .iter()
            .map(|f| {
                of.get(&section_of(f.timeline))
                    .map_or(String::new(), |(_, p)| path_kind(p).to_string())
            })
            .collect();
        let by_kind = kind.policy.scan.normalize == ScanNorm::KindZ;
        let pool_scope = ScopeKey::pool(kind.id.raw() as u64);
        let scores: Vec<Vec<SectionScore>> = scanned
            .iter()
            .zip(probes)
            .map(|(per_file, probe)| {
                let raw: Vec<f32> = per_file
                    .iter()
                    .map(|(fused, _)| fused.first().copied().unwrap_or(0.0))
                    .collect();
                with_band(&raw, |raw| {
                    if by_kind {
                        kind_z_band(raw, &extensions)
                    } else {
                        let pairs: Vec<(ChildKey, f32)> = scans
                            .iter()
                            .zip(raw)
                            .map(|(f, &s)| (ChildKey::timeline(f.timeline.raw()), s))
                            .collect();
                        self.normalization
                            .normalize(&pool_scope, &pairs, probe.len())
                            .into_iter()
                            .map(|(_, s)| s)
                            .collect()
                    }
                })
            })
            .collect();
        // Only the sections that name a file are reported; a scan whose
        // section has no record is dropped from every probe alike.
        let named: Vec<bool> = scans
            .iter()
            .map(|f| of.contains_key(&section_of(f.timeline)))
            .collect();
        let scores = scores
            .into_iter()
            .map(|s| {
                s.into_iter()
                    .zip(&named)
                    .filter(|(_, &n)| n)
                    .map(|(s, _)| s)
                    .collect()
            })
            .collect();
        (sections, scores)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each raw score keeps its band value beside it**, in order.
    #[test]
    fn each_raw_score_keeps_its_band() {
        let s = with_band(&[0.0, 2.0, 5.0], |r| r.iter().map(|x| x * 100.0).collect());
        assert_eq!(
            s,
            vec![
                SectionScore {
                    raw: 0.0,
                    band: 0.0
                },
                SectionScore {
                    raw: 2.0,
                    band: 200.0
                },
                SectionScore {
                    raw: 5.0,
                    band: 500.0
                },
            ]
        );
    }
}
