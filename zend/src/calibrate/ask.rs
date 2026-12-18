//! One prompt a unit is asked in its calibration draft, and how many questions
//! it asks for (`docs/provenance_scoped_signatures.md` §2.5).
//!
//! A layer asks several, each for its own kind of question — what a file
//! defines, how it is used, what it is for — because one prompt asked for all
//! of them wrote mostly one kind: on BlackWorld (2026-11-15) a single prompt
//! asking for definitions, callers, dependents and purpose together wrote
//! nearly all "what does X do / why" questions and almost no "what calls X" or
//! "where is X defined" ones. Each prompt carries its own budget, so a kind of
//! question is asked for as often as the file has things to ask it about.

use serde::Deserialize;
use sha2::{Digest, Sha256};

use super::count::QuestionCount;

/// What a prompt is asked of (`docs/placed_section_layout.md` §3.5d).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum AskScope {
    /// Each section of a file, counted by the section's tokens, its questions
    /// voting for the section.
    #[default]
    Section,
    /// The file as a whole, once, from its first section, counted by the
    /// file's tokens, its questions voting for that first section.
    File,
}

impl AskScope {
    fn tag(self) -> u8 {
        match self {
            AskScope::Section => 0,
            AskScope::File => 1,
        }
    }
}

/// The rounds a question's run is given when its prompt declares none
/// (`docs/calibration_experience.md` §2).
pub const DEFAULT_ROUNDS: usize = 6;

/// The most rounds any prompt may give its runs.
pub const MAX_ROUNDS: usize = 16;

/// One prompt as the schema declares it.
#[derive(Debug, Deserialize)]
#[serde(deny_unknown_fields)]
pub(super) struct RawAsk {
    pub name: String,
    pub questions: QuestionCount,
    #[serde(default)]
    pub per: AskScope,
    /// The rounds a run of one of its questions is given.
    #[serde(default)]
    pub rounds: Option<usize>,
    pub prompt: String,
}

/// One prompt of a calibration draft.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Ask {
    /// What kind of question it asks for — `definitions`, `uses`, `purpose`.
    pub name: String,
    /// How many, by the size of what it is asked of.
    pub questions: QuestionCount,
    /// What it is asked of: each section, or the file once.
    pub per: AskScope,
    /// The rounds a run of one of its questions is given before it stops
    /// without a response (`docs/calibration_experience.md` §2). A run rule,
    /// not a drafting one: it is no part of the calibration marker.
    pub rounds: usize,
    /// What it asks, with `<<n>>`, `<<subject>>`, and for a file subject
    /// `<<file>>`, `<<repo>>` and `<<path>>` filled in.
    pub prompt: String,
}

impl Ask {
    /// The ask a schema declared, or why it cannot be used.
    pub(super) fn of(raw: RawAsk) -> Result<Self, String> {
        if raw.name.trim().is_empty() {
            return Err("a prompt's `name` is empty".into());
        }
        if let Some(why) = raw.questions.invalid() {
            return Err(format!("prompt '{}': `questions`: {why}", raw.name));
        }
        if raw.prompt.trim().is_empty() {
            return Err(format!("prompt '{}': `prompt` is empty", raw.name));
        }
        let rounds = raw.rounds.unwrap_or(DEFAULT_ROUNDS);
        if !(1..=MAX_ROUNDS).contains(&rounds) {
            return Err(format!(
                "prompt '{}': `rounds` must be 1..={MAX_ROUNDS}, not {rounds}",
                raw.name
            ));
        }
        Ok(Self {
            name: raw.name,
            questions: raw.questions,
            per: raw.per,
            rounds,
            prompt: raw.prompt,
        })
    }

    /// The prompt asking the unit whose subject is `subject` — a file's
    /// workspace-relative path, its repository first, or a day — for
    /// `questions` questions.
    pub fn prompt_for(&self, subject: &str, questions: usize) -> String {
        let (_, path) = crate::repo_path::split(subject);
        self.prompt_naming(subject, questions, path)
    }

    /// [`Self::prompt_for`] with `<<path>>` spelled `shown` — the unit's path
    /// inside its repository as the prompts are written, or its workspace path
    /// as the knowledge base's heading spells it (`calibrate::framing`).
    pub fn prompt_naming(&self, subject: &str, questions: usize, shown: &str) -> String {
        let (repo, _) = crate::repo_path::split(subject);
        self.prompt
            .replace("<<n>>", &questions.to_string())
            .replace("<<subject>>", subject)
            .replace("<<file>>", subject)
            .replace("<<repo>>", repo)
            .replace("<<path>>", shown)
    }

    /// Feed the ask into a calibration marker's digest: its name, its rule,
    /// its scope and its template, each closed by a zero byte so no two asks
    /// run together.
    pub fn digest_into(&self, h: &mut Sha256) {
        h.update(self.name.as_bytes());
        h.update([0u8]);
        self.questions.digest_into(h);
        h.update([self.per.tag(), 0u8]);
        h.update(self.prompt.as_bytes());
        h.update([0u8]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn raw(name: &str, prompt: &str) -> RawAsk {
        RawAsk {
            name: name.into(),
            questions: QuestionCount {
                per_tokens: 300,
                per_definitions: None,
                min: 4,
                max: 32,
            },
            per: AskScope::Section,
            rounds: None,
            prompt: prompt.into(),
        }
    }

    #[test]
    fn a_prompt_names_its_count_and_subject() {
        let a = Ask::of(raw(
            "definitions",
            "<<n>> about `<<path>>` in <<repo>> (<<file>>)",
        ))
        .unwrap();
        assert_eq!(
            a.prompt_for("candle/docs/paper.md", 10),
            "10 about `docs/paper.md` in candle (candle/docs/paper.md)"
        );
        assert_eq!(
            a.prompt_naming("candle/docs/paper.md", 10, "candle/docs/paper.md"),
            "10 about `candle/docs/paper.md` in candle (candle/docs/paper.md)"
        );
    }

    #[test]
    fn an_ask_without_a_name_rule_or_prompt_is_refused() {
        assert_eq!(
            Ask::of(raw(" ", "x")).unwrap_err(),
            "a prompt's `name` is empty"
        );
        assert_eq!(
            Ask::of(raw("uses", " ")).unwrap_err(),
            "prompt 'uses': `prompt` is empty"
        );
        let mut bad = raw("uses", "x");
        bad.questions.min = 33;
        assert_eq!(
            Ask::of(bad).unwrap_err(),
            "prompt 'uses': `questions`: `min` must be 0..=`max` (32), not 33"
        );
    }

    /// The name, the rule and the template each move the digest.
    #[test]
    fn each_part_moves_the_digest() {
        let digest = |a: &Ask| {
            let mut h = Sha256::new();
            a.digest_into(&mut h);
            h.finalize().to_vec()
        };
        let a = Ask::of(raw("uses", "x")).unwrap();
        let base = digest(&a);
        let mut renamed = a.clone();
        renamed.name = "callers".into();
        assert_ne!(digest(&renamed), base);
        let mut more = a.clone();
        more.questions.per_tokens = 200;
        assert_ne!(digest(&more), base);
        let mut reworded = a.clone();
        reworded.prompt.push('!');
        assert_ne!(digest(&reworded), base);
        let mut whole = a.clone();
        whole.per = AskScope::File;
        assert_ne!(digest(&whole), base);
        assert_eq!(digest(&a), base);
        // The rounds a run is given are a run's rule: no redraft follows them.
        let mut longer = a.clone();
        longer.rounds = 10;
        assert_eq!(digest(&longer), base);
    }

    /// **A prompt gives its runs 6 rounds unless it says otherwise**, and a
    /// count outside 1..=16 is refused.
    #[test]
    fn a_prompts_rounds_default_to_six_and_are_bounded() {
        assert_eq!(Ask::of(raw("uses", "x")).unwrap().rounds, DEFAULT_ROUNDS);
        let mut ten = raw("uses", "x");
        ten.rounds = Some(10);
        assert_eq!(Ask::of(ten).unwrap().rounds, 10);
        for bad in [0, MAX_ROUNDS + 1] {
            let mut r = raw("uses", "x");
            r.rounds = Some(bad);
            assert_eq!(
                Ask::of(r).unwrap_err(),
                format!("prompt 'uses': `rounds` must be 1..=16, not {bad}")
            );
        }
        let declared: RawAsk = serde_yaml::from_str(
            "{name: d, questions: {per_tokens: 300, min: 1, max: 4}, rounds: 10, prompt: x}",
        )
        .unwrap();
        assert_eq!(declared.rounds, Some(10));
    }

    /// **A prompt is asked of each section unless it says `per: file`.**
    #[test]
    fn a_prompt_is_per_section_unless_it_says_per_file() {
        let section: RawAsk = serde_yaml::from_str(
            "{name: d, questions: {per_tokens: 300, min: 1, max: 4}, prompt: x}",
        )
        .unwrap();
        assert_eq!(section.per, AskScope::Section);
        let file: RawAsk = serde_yaml::from_str(
            "{name: purpose, questions: {per_tokens: 3000, min: 1, max: 4}, per: file, prompt: x}",
        )
        .unwrap();
        assert_eq!(file.per, AskScope::File);
    }
}
