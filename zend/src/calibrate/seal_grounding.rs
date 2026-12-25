//! A section's calibration grounded at its seal
//! (`docs/calibration_experience.md` §2): whether its questions name what the
//! section holds, against the section's own sealed text and its file's, as the
//! review grounds a set (`super::review`). Kept on the calibration
//! ([`super::grounding::GROUNDING_KEY`]), so a run starts only from a set that
//! is not invented without the review's pass over the whole knowledge base.

use candle_conversation::files::FileRecord;
use candle_conversation::ConversationEngine;

use super::grounding::{grounding, Grounding};
use crate::files::unit_sections::{sections, SectionText};

/// `questions`' grounding against section `i` of `record` and the file's
/// other sections, read from the sections `held` decodes.
fn ground(
    held: &[SectionText],
    record: &FileRecord,
    i: usize,
    questions: &[String],
) -> Option<Grounding> {
    let lines = record.chunks.get(i)?.lines;
    let section = held
        .iter()
        .find(|s| s.first == lines.first && s.last == lines.last)?
        .text
        .as_deref()?;
    let file: String = held.iter().filter_map(|s| s.text.as_deref()).collect();
    Some(grounding(questions, section, &file))
}

/// The grounding of `questions`, the questions drafted for section `i` of
/// `record`; `None` where this process holds none of its sealed text.
pub fn seal_grounding(
    engine: &ConversationEngine,
    record: &FileRecord,
    i: usize,
    questions: &[String],
) -> Option<Grounding> {
    let tokenizer = engine.tokenizer();
    let decode = |tokens: &[u32]| tokenizer.decode(tokens, false).unwrap_or_default();
    let held = sections(&engine.conversation(), &record.path, &record.blob, &decode)?;
    ground(&held, record, i, questions)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::files::{ChunkRecord, FileUnit, LineSpan, MemberRef};
    use candle_conversation::persistence::content_hash::ContentHash;
    use candle_conversation::persistence::streams::ContentAddress;

    fn record() -> FileRecord {
        FileRecord {
            content_key: "v1:candle/a.rs@01".into(),
            path: "candle/a.rs".into(),
            blob: "01".into(),
            unit: FileUnit::File,
            lines: 20,
            lang: "rs".into(),
            branches: vec!["main".into()],
            chunks: (0..2)
                .map(|i| ChunkRecord {
                    lines: LineSpan {
                        first: i * 10 + 1,
                        last: i * 10 + 10,
                    },
                    member: MemberRef {
                        address: ContentAddress {
                            prefix_hash: ContentHash::ZERO,
                            section_hash: ContentHash::ZERO,
                        },
                        tokens: 10,
                    },
                })
                .collect(),
            sealed_by: 0,
            groups: None,
            headers: None,
        }
    }

    fn held(first: Option<&str>, second: Option<&str>) -> Vec<SectionText> {
        vec![
            SectionText {
                first: 1,
                last: 10,
                tokens: 10,
                text: first.map(str::to_string),
            },
            SectionText {
                first: 11,
                last: 20,
                tokens: 10,
                text: second.map(str::to_string),
            },
        ]
    }

    /// **A section's questions are grounded against its own text and its
    /// file's**: names of the second section asked of the first are the
    /// file's, not the section's; a section whose text is not held grounds
    /// nothing.
    #[test]
    fn a_sections_questions_are_grounded_against_it_and_its_file() {
        let r = record();
        let qs: Vec<String> = [
            "What is `alpha_one`?",
            "What is `beta_two`?",
            "What is `gamma_three`?",
        ]
        .map(str::to_string)
        .to_vec();
        let both = held(
            Some("fn alpha_one() {}"),
            Some("fn beta_two() {}\nfn gamma_three() {}"),
        );
        assert_eq!(
            ground(&both, &r, 0, &qs),
            Some(Grounding {
                names: 3,
                in_section: 1,
                in_file: 3,
            })
        );
        assert_eq!(ground(&held(None, Some("x")), &r, 0, &qs), None);
        assert_eq!(ground(&both, &r, 5, &qs), None);
    }
}
