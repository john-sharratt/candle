//! A calibration run's experience records (`docs/calibration_experience.md`
//! §2.1): at each point where the three phases chose — a question's first
//! reading, a window of the reasoning — what they ranked, and which of it the
//! reasoning went on to use.
//!
//! A record names the span of its turn the window read and keeps no signature
//! of its own: the turn's signature for that span is the record's. It is
//! pending on the slot while its turn decodes, its hits marked used as decode
//! steps read them or a tool's read places them, and finished at the turn's
//! decode end. One whose hits all went unused is kept too: what was offered and
//! passed over is half of what selection learns from.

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
    /// The range as it stood, from its front to the question: every placed
    /// section, raw, and its hit momentum. What was there to be read, read or
    /// not.
    #[serde(default)]
    pub standing: Vec<(u64, f32)>,
    /// The sections a tool read that the window had not ranked, raw keys: what
    /// selection missed.
    #[serde(default)]
    pub found: Vec<u64>,
    /// The window's whole capture, by its name in the window log
    /// (`files::window_log`); none for a conversation that keeps none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub capture: Option<u64>,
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
            standing: Vec::new(),
            found: Vec::new(),
            capture: None,
        }
    }

    /// This record of a window taken while the range stood as `standing`, its
    /// capture kept as `capture`.
    pub fn standing_on(mut self, standing: &[(SectionKey, f32)], capture: Option<u64>) -> Self {
        self.standing = standing.iter().map(|&(s, m)| (s.0, m)).collect();
        self.capture = capture;
        self
    }

    fn ranked(&self, section: SectionKey) -> bool {
        self.hits.iter().any(|h| h.section == section.0)
    }

    /// Mark `section` used, when it is one of the hits.
    pub fn mark_used(&mut self, section: SectionKey) {
        for h in self.hits.iter_mut().filter(|h| h.section == section.0) {
            h.used = true;
        }
    }

    /// What the reasoning went on to use, ranked or found.
    pub fn used(&self) -> impl Iterator<Item = SectionKey> + '_ {
        self.hits
            .iter()
            .filter(|h| h.used)
            .map(|h| h.section)
            .chain(self.found.iter().copied())
            .map(SectionKey)
    }
}

/// `pending`'s records worth keeping at the decode's end, in the order taken:
/// every one that ranked or found anything. One whose hits all went unused is a
/// selection that failed, and is kept as that.
pub fn finished(pending: Vec<ExperienceRecord>) -> Vec<ExperienceRecord> {
    pending
        .into_iter()
        .filter(|r| !r.hits.is_empty() || !r.found.is_empty())
        .collect()
}

/// The turn that took `records` ended in a tool that read `section`: used in
/// every window that ranked it, and, where none did, found by the last — the
/// window the call was reasoned in.
pub fn mark_read(records: &mut [ExperienceRecord], section: SectionKey) {
    if records.iter().any(|r| r.ranked(section)) {
        for r in records {
            r.mark_used(section);
        }
    } else if let Some(last) = records.last_mut() {
        if !last.found.contains(&section.0) {
            last.found.push(section.0);
        }
    }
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
    /// either way**; one that ranked and found nothing is not, and a tool call
    /// names the turn's last record.
    #[test]
    fn a_record_is_kept_used_or_not() {
        let mut a =
            ExperienceRecord::pending(span(0), &[(SectionKey(1), 0.9), (SectionKey(2), 0.4)], &[]);
        let b = ExperienceRecord::pending(span(64), &[(SectionKey(3), 0.7)], &[]);
        assert_eq!(a.used().count(), 0);
        a.mark_used(SectionKey(2));
        a.mark_used(SectionKey(9));
        assert_eq!(
            a.hits.iter().map(|h| h.used).collect::<Vec<_>>(),
            vec![false, true]
        );
        let empty = ExperienceRecord::pending(span(128), &[], &[]);
        let mut kept = finished(vec![a.clone(), b.clone(), empty]);
        assert_eq!(kept, vec![a, b]);
        mark_tool_call(&mut kept);
        assert_eq!(kept[0].kind, ExperienceKind::Thinking);
        assert_eq!(kept[1].kind, ExperienceKind::ToolCall);
        mark_tool_call(&mut []);
    }

    /// **What a tool read is used in the windows that ranked it, and found by
    /// the last where none did**, once however often it is read.
    #[test]
    fn a_tools_read_is_used_or_found() {
        let window =
            |start, s| ExperienceRecord::pending(span(start), &[(SectionKey(s), 0.9)], &[]);
        let mut rs = vec![window(0, 1), window(64, 2)];
        for s in [1, 7, 7] {
            mark_read(&mut rs, SectionKey(s));
        }
        assert_eq!(rs[0].used().collect::<Vec<_>>(), [SectionKey(1)]);
        assert_eq!(rs[1].used().collect::<Vec<_>>(), [SectionKey(7)]);
        assert_eq!(rs[1].found, [7]);
        mark_read(&mut [], SectionKey(1));
    }

    /// **A record reads back as it was written**, its kind and part spelled
    /// in snake case; one written before it said how the range stood reads with
    /// nothing standing.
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
        )
        .standing_on(&[(SectionKey(7), 0.25)], Some(5));
        r.mark_used(SectionKey(42));
        let json = serde_json::to_string(&r).unwrap();
        assert_eq!(
            json,
            r#"{"kind":"thinking","window":{"part":"user","start":3,"end":67},"reading":[7],"hits":[{"section":42,"score":0.5,"used":true}],"standing":[[7,0.25]],"found":[],"capture":5}"#
        );
        assert_eq!(serde_json::from_str::<ExperienceRecord>(&json).unwrap(), r);
        let old = r#"{"kind":"thinking","window":{"part":"user","start":3,"end":67},"reading":[7],"hits":[]}"#;
        let old = serde_json::from_str::<ExperienceRecord>(old).unwrap();
        assert!(old.standing.is_empty() && old.found.is_empty() && old.capture.is_none());
    }
}
