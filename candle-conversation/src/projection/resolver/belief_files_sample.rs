//! The knowledge base's sections scored for a normalization to be fitted to
//! (`docs/provenance_score_normalization.md`): each of a batch of probes
//! against every section of one kind, as [`Conversation::score_belief_files`]
//! scores a live probe, each section's raw score kept beside the band value
//! today's normalization reads it as.
//!
//! The scan is production's: the kind's sections assembled from their
//! members, every probe in one launch, each section one case. Only the
//! normalization is left to the caller, which is what a fit replaces.

use std::mem::replace;

use super::super::belief_files::FileScan;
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
    /// `kinds`, the knowledge base's kinds, which decide what it draws — the
    /// sections, in the order each probe's scores follow, and how many probes
    /// found the calibration they leave out.
    ///
    /// `exclude[i]`, when present, is the turn stream of a calibration that
    /// probe `i` IS — a calibration question scored as a live question — and
    /// that one window is left out of its section's gallery for that probe, so
    /// the question does not find itself. Its section keeps its other
    /// calibrations, as it does for a live question.
    pub fn section_scores(
        &self,
        kinds: &[&GroupSchema],
        kind: &GroupSchema,
        probes: &[Vec<ProbeRows>],
        exclude: &[Option<StreamId>],
        arena: Option<&dyn BeliefArena>,
    ) -> (Vec<SampledSection>, Vec<Vec<SectionScore>>, usize) {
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
            return (sections, Vec::new(), 0);
        }
        let raws = |scans: &[FileScan], probes: &[&[ProbeRows]]| -> Vec<Vec<f32>> {
            scan_file_scans(
                scans,
                kind,
                probes,
                arena,
                Holder::Shared,
                &ScanPlans::default(),
            )
            .iter()
            .map(|per_file| {
                per_file
                    .iter()
                    .map(|(fused, _)| fused.first().copied().unwrap_or(0.0))
                    .collect()
            })
            .collect()
        };
        // Probes that leave nothing out share one launch; each that names a
        // calibration of its own is scanned with that one window gone from its
        // section, every other section as it is.
        let mut raw_of: Vec<Vec<f32>> = vec![Vec::new(); probes.len()];
        let shared: Vec<usize> = (0..probes.len())
            .filter(|&i| exclude.get(i).copied().flatten().is_none())
            .collect();
        if !shared.is_empty() {
            let refs: Vec<&[ProbeRows]> = shared.iter().map(|&i| probes[i].as_slice()).collect();
            for (&i, raw) in shared.iter().zip(raws(&scans, &refs)) {
                raw_of[i] = raw;
            }
        }
        let mut holder: HashMap<StreamId, usize> = HashMap::new();
        for (j, f) in scans.iter().enumerate() {
            for &(k, _, _) in &f.cal_windows {
                holder.insert(f.sid(k), j);
            }
        }
        let mut scans = scans;
        let mut excluded = 0usize;
        for (i, probe) in probes.iter().enumerate() {
            let Some(sid) = exclude.get(i).copied().flatten() else {
                continue;
            };
            let held = holder.get(&sid).map(|&j| {
                let (left, dropped) = scans[j].without_calibration(sid);
                excluded += usize::from(dropped);
                (j, replace(&mut scans[j], left))
            });
            raw_of[i] = raws(&scans, &[probe.as_slice()]).remove(0);
            if let Some((j, whole)) = held {
                scans[j] = whole;
            }
        }
        let extensions: Vec<String> = scans
            .iter()
            .map(|f| {
                of.get(&section_of(f.timeline))
                    .map_or(String::new(), |(_, p)| path_kind(p).to_string())
            })
            .collect();
        let by_kind = kind.policy.scan.normalize == ScanNorm::KindZ;
        let pool_scope = ScopeKey::pool(kind.id.raw() as u64);
        let scores: Vec<Vec<SectionScore>> = raw_of
            .iter()
            .zip(probes)
            .map(|(raw, probe)| {
                with_band(raw, |raw| {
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
        (sections, scores, excluded)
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
