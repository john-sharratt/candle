//! A labelled sample of scores to fit a normalization to: a seeded pick of
//! the code-reading kind's calibrated files, every one of their calibration
//! questions scored once on the daemon's GPU gallery as a live question's
//! scan scores it (`POST /v1/substrate/zend/section-scores`), and each
//! question's score against every section of every sampled file written out
//! with whether it is the question's own section, or own file.
//!
//! A section's gallery holds its calibration questions, so each question is
//! scored with its own calibration window left out (`exclude`): it meets its
//! section as a new question would, the section's other calibrations still
//! there, instead of matching itself on every token.
//!
//! One row per (question, sampled section): the raw score, and the band value
//! today's normalization reads it as, so a fitted normalization and today's
//! are judged on the same rows.

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::persistence::content_hash::ContentHasher;
use candle_conversation::provenance::{encode_wide_sigs, WideQSig};
use serde::Deserialize;
use serde_json::json;

use crate::corpus::Question;
use crate::remote_gallery::{Daemon, ADMIN_HEADERS};

/// The code-reading kind's group.
const GROUP: &str = "scopes";

/// Questions per request.
const BATCH: usize = 64;

#[derive(Deserialize)]
pub struct SectionView {
    pub section: String,
    pub path: String,
}

#[derive(Deserialize)]
pub struct ProbeScores {
    pub raw: Vec<f32>,
    pub band: Vec<f32>,
}

#[derive(Deserialize)]
pub struct View {
    pub sections: Vec<SectionView>,
    pub probes: Vec<ProbeScores>,
    #[serde(default)]
    pub excluded: usize,
}

/// The daemon's `section-scores` answer to `body`.
pub fn ask(daemon: &Daemon, agent: &ureq::Agent, body: &serde_json::Value) -> anyhow::Result<View> {
    let mut req = agent
        .post(&format!("{}/v1/substrate/zend/section-scores", daemon.url))
        .set("x-tokera-node", &daemon.node)
        .set("content-type", "application/json");
    for (k, v) in ADMIN_HEADERS {
        req = req.set(k, v);
    }
    match req.send_string(&body.to_string()) {
        Ok(resp) => serde_json::from_str(&resp.into_string()?).context("reading the scores"),
        Err(ureq::Error::Status(code, resp)) => anyhow::bail!(
            "the daemon refused: {code} {}",
            resp.into_string().unwrap_or_default()
        ),
        Err(e) => Err(e).context("reaching the daemon"),
    }
}

/// `count` of `paths`, picked by `seed`: each ranked by a hash of itself and
/// the seed, the first `count` taken, returned sorted.
pub fn pick(paths: &[String], count: usize, seed: u64) -> Vec<String> {
    let mut ranked: Vec<(u128, &String)> = paths
        .iter()
        .map(|p| {
            let mut h = ContentHasher::new();
            h.update(&seed.to_le_bytes());
            h.update(p.as_bytes());
            let k = h.finish();
            (((k.hi as u128) << 64) | k.lo as u128, p)
        })
        .collect();
    ranked.sort_unstable();
    let mut chosen: Vec<String> = ranked
        .into_iter()
        .take(count)
        .map(|(_, p)| p.clone())
        .collect();
    chosen.sort_unstable();
    chosen
}

/// The files, by path, at least one of whose sections — `sections`, each a
/// `(scan id, path)` — has a calibration question.
pub fn calibrated_files(
    sections: &[(u64, String)],
    asked: &HashMap<u64, Vec<Question>>,
) -> Vec<String> {
    let mut out: Vec<String> = sections
        .iter()
        .filter(|(id, _)| asked.get(id).is_some_and(|q| !q.is_empty()))
        .map(|(_, p)| p.clone())
        .collect();
    out.sort_unstable();
    out.dedup();
    out
}

/// One question of the sample: its own section and file, and its words.
pub struct Asked<'a> {
    pub section: u64,
    pub path: String,
    /// Its calibration turn's stream, which its scan leaves out of its
    /// section's gallery: the question must not find itself there.
    pub stream: u64,
    pub sigs: &'a [WideQSig],
}

/// One row of the sample.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    pub question: usize,
    /// The question's signature count: how many probe tokens its scan fused.
    pub sigs: usize,
    pub own_section: u64,
    pub own_path: String,
    pub section: u64,
    pub path: String,
    pub raw: f32,
    pub band: f32,
}

impl Row {
    fn csv(&self) -> String {
        format!(
            "{},{},{},{},{},{},{},{},{},{}",
            self.question,
            self.sigs,
            self.own_section,
            quoted(&self.own_path),
            self.section,
            quoted(&self.path),
            self.raw,
            self.band,
            u8::from(self.path == self.own_path),
            u8::from(self.section == self.own_section),
        )
    }
}

/// `s` as one CSV field.
pub fn quoted(s: &str) -> String {
    format!("\"{}\"", s.replace('"', "\"\""))
}

/// The rows of one batch: `asked[i]`'s scores against `sections`, from
/// `first`, the batch's first question's index in the sample.
pub fn rows(
    first: usize,
    asked: &[Asked],
    sections: &[(u64, String)],
    scores: &[(Vec<f32>, Vec<f32>)],
) -> Vec<Row> {
    let mut out = Vec::new();
    for (i, (a, (raw, band))) in asked.iter().zip(scores).enumerate() {
        for (j, (id, path)) in sections.iter().enumerate() {
            out.push(Row {
                question: first + i,
                sigs: a.sigs.len(),
                own_section: a.section,
                own_path: a.path.clone(),
                section: *id,
                path: path.clone(),
                raw: raw[j],
                band: band[j],
            });
        }
    }
    out
}

pub fn run(
    asked: &HashMap<u64, Vec<Question>>,
    count: usize,
    seed: u64,
    out: &Path,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let agent = ureq::AgentBuilder::new().build();
    let listed = ask(daemon, &agent, &json!({ "group": GROUP }))?;
    let all: Vec<(u64, String)> = listed
        .sections
        .iter()
        .filter_map(|s| Some((s.section.parse().ok()?, s.path.clone())))
        .collect();
    let calibrated = calibrated_files(&all, asked);
    let picked = pick(&calibrated, count, seed);
    println!(
        "{GROUP}: {} sections, {} calibrated files; picked {} (seed {seed})",
        all.len(),
        calibrated.len(),
        picked.len()
    );
    // Every question of every section of a picked file, its words alone.
    let by_path: BTreeMap<&str, Vec<u64>> = all.iter().fold(BTreeMap::new(), |mut m, (id, p)| {
        m.entry(p.as_str()).or_default().push(*id);
        m
    });
    let mut questions: Vec<Asked> = Vec::new();
    for p in &picked {
        for id in by_path.get(p.as_str()).into_iter().flatten() {
            for q in asked.get(id).into_iter().flatten() {
                let sigs = q.body_sigs();
                if !sigs.is_empty() {
                    questions.push(Asked {
                        section: *id,
                        path: p.clone(),
                        stream: q.stream,
                        sigs,
                    });
                }
            }
        }
    }
    println!("{} questions to score", questions.len());

    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(out).with_context(|| format!("creating {}", out.display()))?;
    writeln!(
        w,
        "question,sigs,own_section,own_path,section,path,raw,band,own_file,own_section_hit"
    )?;
    let (mut written, mut own_raw, mut other_raw) = (0usize, Vec::new(), Vec::new());
    let mut excluded = 0usize;
    for (b, batch) in questions.chunks(BATCH).enumerate() {
        let body = json!({
            "group": GROUP,
            "files": picked,
            "probes": batch.iter().map(|a| STANDARD.encode(encode_wide_sigs(a.sigs))).collect::<Vec<_>>(),
            "exclude": batch.iter().map(|a| a.stream.to_string()).collect::<Vec<_>>(),
        });
        let view = ask(daemon, &agent, &body)?;
        excluded += view.excluded;
        let sections: Vec<(u64, String)> = view
            .sections
            .iter()
            .filter_map(|s| Some((s.section.parse().ok()?, s.path.clone())))
            .collect();
        let scores: Vec<(Vec<f32>, Vec<f32>)> =
            view.probes.into_iter().map(|p| (p.raw, p.band)).collect();
        for r in rows(b * BATCH, batch, &sections, &scores) {
            if r.path == r.own_path {
                own_raw.push(r.raw);
            } else {
                other_raw.push(r.raw);
            }
            writeln!(w, "{}", r.csv())?;
            written += 1;
        }
        println!(
            "  {} of {} questions scored",
            (b * BATCH + batch.len()),
            questions.len()
        );
    }
    println!("wrote {written} rows to {}", out.display());
    println!(
        "{excluded} of {} questions scored without their own calibration window",
        questions.len()
    );
    for (name, v) in [("own file", &mut own_raw), ("other", &mut other_raw)] {
        v.sort_by(f32::total_cmp);
        let q = |f: f32| {
            v.get(((v.len().max(1) - 1) as f32 * f) as usize)
                .copied()
                .unwrap_or(f32::NAN)
        };
        let zero = v.iter().filter(|&&x| x <= 0.0).count() as f32 / v.len().max(1) as f32;
        println!(
            "{name:<9} n={:<8} zero={:>5.1}%  p50={:>9.3} p90={:>9.3} p99={:>9.3} max={:>9.3}",
            v.len(),
            100.0 * zero,
            q(0.5),
            q(0.9),
            q(0.99),
            v.last().copied().unwrap_or(f32::NAN)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn question() -> Question {
        Question {
            timeline: 1,
            turn: 0,
            stream: 0,
            sigs: Vec::new(),
            body: 0..0,
            answer: 0..0,
        }
    }

    /// **The pick is the seed's**, sorted, and never more than there are.
    #[test]
    fn the_pick_is_the_seeds() {
        let paths: Vec<String> = (0..20).map(|i| format!("f{i}.rs")).collect();
        let a = pick(&paths, 5, 7);
        assert_eq!(a, pick(&paths, 5, 7));
        assert_eq!(a.len(), 5);
        assert!(a.windows(2).all(|w| w[0] < w[1]));
        assert_eq!(pick(&paths, 50, 7).len(), 20);
    }

    /// **A file is calibrated when any of its sections has a question**, and
    /// is named once.
    #[test]
    fn a_file_is_calibrated_by_any_of_its_sections() {
        let sections = vec![
            (1, "a.rs".to_string()),
            (2, "a.rs".into()),
            (3, "b.rs".into()),
            (4, "c.rs".into()),
        ];
        let asked = HashMap::from([(2, vec![question()]), (4, vec![]), (1, vec![question()])]);
        assert_eq!(
            calibrated_files(&sections, &asked),
            vec!["a.rs".to_string()]
        );
    }

    /// **A row per question and reported section**, labelled own section and
    /// own file.
    #[test]
    fn every_question_meets_every_reported_section() {
        let asked = [Asked {
            section: 2,
            path: "a.rs".into(),
            stream: 0,
            sigs: &[],
        }];
        let sections = vec![
            (1, "a.rs".to_string()),
            (2, "a.rs".into()),
            (9, "b.rs".into()),
        ];
        let scores = vec![(vec![1.0, 5.0, 0.0], vec![100.0, 900.0, 0.0])];
        let r = rows(10, &asked, &sections, &scores);
        assert_eq!(r.len(), 3);
        assert_eq!(r[1].csv(), "10,0,2,\"a.rs\",2,\"a.rs\",5,900,1,1");
        assert_eq!(r[0].csv(), "10,0,2,\"a.rs\",1,\"a.rs\",1,100,1,0");
        assert_eq!(r[2].csv(), "10,0,2,\"a.rs\",9,\"b.rs\",0,0,0,0");
    }
}
