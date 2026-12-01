//! A labelled sample of scores from the dependency battery's own questions:
//! each question probed as a live turn makes it (`/project`: the question
//! prefilled as a thinking turn, then the model's reasoning decoded after
//! it), scored on the daemon's GPU gallery against every section of the
//! code-reading kind (`POST /v1/substrate/zend/section-scores`), and each
//! score written out with whether its section is in one of the files the
//! battery says must be selected to answer it.
//!
//! None of these questions is in any gallery, so nothing scores itself. The
//! report covers the battery's answer files and, beside them, a seeded pick
//! of the kind's other files up to the sample's size: the wrong sections a
//! normalization must keep out.
//!
//! Each question is scored as four probes, the windows a live turn's
//! reprojections read: the question alone; the first reprojection's window
//! of reasoning; a full probe's window of reasoning; and the question with
//! that reasoning.

use std::collections::{BTreeSet, HashSet};
use std::fs;
use std::io::Write;
use std::ops::Range;
use std::path::Path;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::{encode_wide_sigs, WideQSig};
use candle_conversation::{REPROJECT_EVERY_N_TOKENS, REPROJECT_MAX_PROBE_TOKENS};
use serde::Deserialize;
use serde_json::json;

use crate::lab_probes::probed;
use crate::remote_gallery::Daemon;
use crate::sample_gate::{ask, pick, quoted};

/// The code-reading kind's group.
pub const GROUP: &str = "scopes";

/// Probes per request.
const BATCH: usize = 64;

/// A battery question, as the sample reads it.
#[derive(Deserialize)]
pub struct BatteryQuestion {
    pub id: String,
    pub category: String,
    pub question: String,
    #[serde(default)]
    pub files: Vec<String>,
}

#[derive(Deserialize)]
struct Battery {
    questions: Vec<BatteryQuestion>,
}

/// Which part of a probed turn a probe is.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    /// The question's own words.
    Question,
    /// The first reprojection's window of reasoning.
    Early,
    /// A full probe's window of reasoning.
    Thinking,
    /// The question, then that reasoning.
    Whole,
}

impl Part {
    pub const ALL: [Part; 4] = [Part::Question, Part::Early, Part::Thinking, Part::Whole];

    /// The part `name` names.
    pub fn named(name: &str) -> Option<Part> {
        Part::ALL.into_iter().find(|p| p.name() == name)
    }

    pub fn name(self) -> &'static str {
        match self {
            Part::Question => "question",
            Part::Early => "early",
            Part::Thinking => "thinking",
            Part::Whole => "whole",
        }
    }

    /// This part's span of a probe of `len` signatures whose first `question`
    /// are the question's.
    pub fn span(self, question: usize, len: usize) -> Range<usize> {
        match self {
            Part::Question => 0..question,
            Part::Early => question..(question + REPROJECT_EVERY_N_TOKENS).min(len),
            Part::Thinking => question..(question + REPROJECT_MAX_PROBE_TOKENS).min(len),
            Part::Whole => 0..(question + REPROJECT_MAX_PROBE_TOKENS).min(len),
        }
    }
}

/// Whether the section at `path` is in one of `files`, which the battery
/// names from the repository root while the knowledge base names them from
/// the workspace (`candle/…`).
pub fn is_answer(path: &str, files: &[String]) -> bool {
    let path = path.replace('\\', "/");
    files
        .iter()
        .any(|f| path == *f || path.ends_with(&format!("/{f}")))
}

/// One probe to score: its question (an index into the sample's questions),
/// its part, its signatures.
pub struct Probe {
    pub question: usize,
    pub part: Part,
    pub sigs: Vec<WideQSig>,
}

/// One row of the sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Row<'a> {
    pub id: &'a str,
    pub category: &'a str,
    pub part: Part,
    pub sigs: usize,
    pub section: &'a str,
    pub path: &'a str,
    pub raw: f32,
    pub band: f32,
    pub answer: bool,
}

impl Row<'_> {
    pub fn csv(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{}",
            self.id,
            self.category,
            self.part.name(),
            self.sigs,
            self.section,
            quoted(self.path),
            self.raw,
            self.band,
            u8::from(self.answer),
        )
    }
}

/// `batteries`' questions that name answer files, in order, the first `limit`.
pub fn read_questions(batteries: &[&Path], limit: usize) -> anyhow::Result<Vec<BatteryQuestion>> {
    let mut questions: Vec<BatteryQuestion> = Vec::new();
    for b in batteries {
        let battery: Battery = serde_yaml::from_str(
            &fs::read_to_string(b).with_context(|| format!("reading {}", b.display()))?,
        )
        .with_context(|| format!("parsing {}", b.display()))?;
        questions.extend(
            battery
                .questions
                .into_iter()
                .filter(|q| !q.files.is_empty()),
        );
    }
    questions.truncate(limit);
    Ok(questions)
}

/// The battery's first `limit` questions sampled: `count` files reported,
/// the padding picked by `seed`, the rows written to `out`.
pub fn run(
    batteries: &[&Path],
    limit: usize,
    count: usize,
    seed: u64,
    out: &Path,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let questions = read_questions(batteries, limit)?;
    let agent = ureq::AgentBuilder::new().build();
    let reported = reported_files(daemon, &agent, &questions, count, seed)?;
    let probes = probe_parts(daemon, &questions, &Part::ALL)?;
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(out).with_context(|| format!("creating {}", out.display()))?;
    writeln!(w, "id,category,part,sigs,section,path,raw,band,answer")?;
    let written = score_into(daemon, &agent, &questions, &reported, &probes, "", &mut w)?;
    println!("wrote {written} rows to {}", out.display());
    Ok(())
}

/// The files a sample reports: every file that answers one of `questions`,
/// and a pick of the kind's other files by `seed` up to `count`.
pub fn reported_files(
    daemon: &Daemon,
    agent: &ureq::Agent,
    questions: &[BatteryQuestion],
    count: usize,
    seed: u64,
) -> anyhow::Result<Vec<String>> {
    let listed = ask(daemon, agent, &json!({ "group": GROUP }))?;
    let paths: BTreeSet<String> = listed.sections.iter().map(|s| s.path.clone()).collect();
    let answers: BTreeSet<String> = paths
        .iter()
        .filter(|p| questions.iter().any(|q| is_answer(p, &q.files)))
        .cloned()
        .collect();
    let named: HashSet<&str> = questions
        .iter()
        .flat_map(|q| q.files.iter().map(String::as_str))
        .collect();
    let unheld: Vec<&str> = named
        .iter()
        .copied()
        .filter(|f| !answers.iter().any(|p| is_answer(p, &[f.to_string()])))
        .collect();
    let others: Vec<String> = paths.difference(&answers).cloned().collect();
    let padding = pick(&others, count.saturating_sub(answers.len()), seed);
    let reported: Vec<String> = answers.iter().cloned().chain(padding).collect();
    println!(
        "{} questions; {GROUP}: {} files, {} of them answers ({} named files not held: {:?}); reporting {} files (seed {seed})",
        questions.len(),
        paths.len(),
        answers.len(),
        unheld.len(),
        unheld,
        reported.len()
    );
    Ok(reported)
}

/// Each of `questions` probed as a live turn makes it (from the probe cache
/// when it holds it), and cut into `parts`.
pub fn probe_parts(
    daemon: &Daemon,
    questions: &[BatteryQuestion],
    parts: &[Part],
) -> anyhow::Result<Vec<Probe>> {
    let mut probes: Vec<Probe> = Vec::new();
    for (i, q) in questions.iter().enumerate() {
        let p = probed(daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)
            .with_context(|| format!("probing {}", q.id))?;
        for &part in parts {
            let span = part.span(p.question, p.probe.len());
            if !span.is_empty() {
                probes.push(Probe {
                    question: i,
                    part,
                    sigs: p.probe[span].to_vec(),
                });
            }
        }
        println!(
            "  probed {} ({} of {}): {} question + {} reasoning signatures",
            q.id,
            i + 1,
            questions.len(),
            p.question,
            p.probe.len() - p.question
        );
    }
    Ok(probes)
}

/// `probes` scored against every section of the kind, the sections of
/// `reported` written to `w`, each row led by `lead` (a column of the
/// caller's, with its comma, or nothing). Returns the rows written.
pub fn score_into(
    daemon: &Daemon,
    agent: &ureq::Agent,
    questions: &[BatteryQuestion],
    reported: &[String],
    probes: &[Probe],
    lead: &str,
    w: &mut impl Write,
) -> anyhow::Result<usize> {
    let mut written = 0usize;
    for (b, batch) in probes.chunks(BATCH).enumerate() {
        let body = json!({
            "group": GROUP,
            "files": reported,
            "probes": batch.iter().map(|p| STANDARD.encode(encode_wide_sigs(&p.sigs))).collect::<Vec<_>>(),
        });
        let view = ask(daemon, agent, &body)?;
        anyhow::ensure!(
            view.probes.len() == batch.len(),
            "the daemon scored {} of {} probes",
            view.probes.len(),
            batch.len()
        );
        for (p, scores) in batch.iter().zip(&view.probes) {
            let q = &questions[p.question];
            for (j, s) in view.sections.iter().enumerate() {
                let row = Row {
                    id: &q.id,
                    category: &q.category,
                    part: p.part,
                    sigs: p.sigs.len(),
                    section: &s.section,
                    path: &s.path,
                    raw: scores.raw[j],
                    band: scores.band[j],
                    answer: is_answer(&s.path, &q.files),
                };
                writeln!(w, "{lead}{}", row.csv())?;
                written += 1;
            }
        }
        println!(
            "  {} of {} probes scored",
            b * BATCH + batch.len(),
            probes.len()
        );
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A battery file is found under the workspace's folder**, by whole
    /// path components only.
    #[test]
    fn a_battery_file_is_found_under_the_workspace() {
        let files = vec!["zend/src/api/substrate.rs".to_string()];
        assert!(is_answer("candle/zend/src/api/substrate.rs", &files));
        assert!(is_answer("candle\\zend\\src\\api\\substrate.rs", &files));
        assert!(is_answer("zend/src/api/substrate.rs", &files));
        assert!(!is_answer("candle/xzend/src/api/substrate.rs", &files));
        assert!(!is_answer("candle/zend/src/api/substrate.rs.bak", &files));
    }

    /// **Each part is its window of the probed turn**, cut short where the
    /// decode was.
    #[test]
    fn each_part_is_its_window_of_the_turn() {
        assert_eq!(Part::Question.span(20, 300), 0..20);
        assert_eq!(Part::Early.span(20, 300), 20..84);
        assert_eq!(Part::Thinking.span(20, 300), 20..276);
        assert_eq!(Part::Whole.span(20, 300), 0..276);
        assert_eq!(Part::Early.span(20, 50), 20..50);
        assert!(Part::Thinking.span(20, 20).is_empty());
        assert_eq!(Part::named("early"), Some(Part::Early));
        assert_eq!(Part::named("tail"), None);
    }

    /// **A row carries its question, part and label.**
    #[test]
    fn a_row_carries_its_label() {
        let r = Row {
            id: "d01",
            category: "direct",
            part: Part::Early,
            sigs: 64,
            section: "7",
            path: "candle/a.rs",
            raw: 12.5,
            band: 300.0,
            answer: true,
        };
        assert_eq!(r.csv(), "d01,direct,early,64,7,\"candle/a.rs\",12.5,300,1");
    }
}
