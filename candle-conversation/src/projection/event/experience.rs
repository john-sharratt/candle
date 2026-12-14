//! A calibration run's experience records (`docs/calibration_experience.md`
//! §2.1): at each point where the three phases chose — a question's first
//! reading, a window of the reasoning — what they ranked, and which of it the
//! reasoning went on to use.
//!
//! A record names the span of its turn the window read and keeps no signature
//! of its own: the turn's signature for that span is the record's. It is
//! pending on the slot while its turn decodes, its hits marked used as decode
//! steps read them or a tool's read places them, and finished at the turn's
//! decode end, kept only if any hit was used.

use serde::{Deserialize, Serialize};

use crate::files::SectionKey;

/// Where in a run a record was taken.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum ExperienceKind {
    /// A round's opening or a window of its reasoning.
    Thinking,
    /// The last window of the reasoning of a turn that ended in a tool call.
    ToolCall,
}

/// Which half of its turn a record's window read.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum SpanPart {
    /// The turn's user half: the question a first reading read.
    User,
    /// The tokens the turn decoded: a window of the reasoning.
    Decoded,
}

/// The tokens of its turn a record's window read: `start..end` of `part`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct WindowSpan {
    pub part: SpanPart,
    pub start: u32,
    pub end: u32,
}

/// One section the three phases ranked, its score, and whether it was used.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct ExperienceHit {
    /// The section's key, raw.
    pub section: u64,
    /// Its phase-3 forward score.
    pub score: f32,
    pub used: bool,
}

/// One record: what a window of a run's turn ranked, and what of it was used.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ExperienceRecord {
    pub kind: ExperienceKind,
    pub window: WindowSpan,
    /// The sections the slot read hardest when the window was taken, raw keys,
    /// hardest first: where the reasoning stood. The experience table goes
    /// from these to the hits the reasoning used (`files::experience_table`).
    pub reading: Vec<u64>,
    pub hits: Vec<ExperienceHit>,
}

impl ExperienceRecord {
    /// A pending record of `window`'s `ranked` sections, none used yet, taken
    /// while the slot read `reading` hardest.
    pub fn pending(
        window: WindowSpan,
        ranked: &[(SectionKey, f32)],
        reading: &[SectionKey],
    ) -> Self {
        Self {
            kind: ExperienceKind::Thinking,
            window,
            reading: reading.iter().map(|s| s.0).collect(),
            hits: ranked
                .iter()
                .map(|&(s, score)| ExperienceHit {
                    section: s.0,
                    score,
                    used: false,
                })
                .collect(),
        }
    }

    /// Mark `section` used, when it is one of the hits.
    pub fn mark_used(&mut self, section: SectionKey) {
        for h in self.hits.iter_mut().filter(|h| h.section == section.0) {
            h.used = true;
        }
    }

    /// Whether any hit was used: a record whose hits all went unused teaches
    /// nothing and is not kept.
    pub fn any_used(&self) -> bool {
        self.hits.iter().any(|h| h.used)
    }
}

/// `pending`'s records worth keeping at the decode's end, in the order taken:
/// those with a used hit.
pub fn finished(pending: Vec<ExperienceRecord>) -> Vec<ExperienceRecord> {
    pending.into_iter().filter(|r| r.any_used()).collect()
}

/// A turn that ended in a tool call: its last record is the call's
/// (`ExperienceKind::ToolCall`).
pub fn mark_tool_call(records: &mut [ExperienceRecord]) {
    if let Some(last) = records.last_mut() {
        last.kind = ExperienceKind::ToolCall;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn span(start: u32) -> WindowSpan {
        WindowSpan {
            part: SpanPart::Decoded,
            start,
            end: start + 64,
        }
    }

    /// **A record keeps its ranked hits unused until one is used, and is kept
    /// only then**; a tool call names the turn's last record.
    #[test]
    fn a_record_is_kept_once_a_hit_is_used() {
        let mut a =
            ExperienceRecord::pending(span(0), &[(SectionKey(1), 0.9), (SectionKey(2), 0.4)], &[]);
        let b = ExperienceRecord::pending(span(64), &[(SectionKey(3), 0.7)], &[]);
        assert!(!a.any_used());
        a.mark_used(SectionKey(2));
        a.mark_used(SectionKey(9));
        assert_eq!(
            a.hits.iter().map(|h| h.used).collect::<Vec<_>>(),
            vec![false, true]
        );
        let mut kept = finished(vec![a.clone(), b]);
        assert_eq!(kept, vec![a]);
        mark_tool_call(&mut kept);
        assert_eq!(kept[0].kind, ExperienceKind::ToolCall);
        mark_tool_call(&mut []);
    }

    /// **A record reads back as it was written**, its kind and part spelled
    /// in snake case.
    #[test]
    fn a_record_round_trips_through_json() {
        let mut r = ExperienceRecord::pending(
            WindowSpan {
                part: SpanPart::User,
                start: 3,
                end: 67,
            },
            &[(SectionKey(42), 0.5)],
            &[SectionKey(7)],
        );
        r.mark_used(SectionKey(42));
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"thinking","window":{"part":"user","start":3,"end":67},"reading":[7],"hits":[{"section":42,"score":0.5,"used":true}]}"#
        );
        assert_eq!(serde_json::from_str::<ExperienceRecord>(&json).unwrap(), r);
    }
}
