//! A battery's captured questions through a running daemon's production scan
//! (`POST /v1/substrate/zend/section-scores`) over one knowledge-base kind,
//! and where each answer file's best section lands among every section —
//! under each of a list of calibration-ranking cuts
//! (`docs/calibration_ranking.md` §6): the questions a ranked section brings,
//! 0 for every one. Each cut rides its own request
//! (`questions_per_section`), so the cuts are measured against one another on
//! the same data and the daemon's live dial is never moved.
//!
//! Each probe is the question window of its capture: the records of the
//! question's own tokens, as the live scan's question window reads them.

use std::path::Path;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::sig_v2::encode_history;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use serde::Deserialize;
use serde_json::{json, Value};

use crate::battery::{kb_path, read_questions};
use crate::captured::{read_captured, read_captured_sigs};
use crate::daemon::Daemon;

/// The route's answer, as far as this reads it.
#[derive(Deserialize)]
struct Scores {
    sections: Vec<SectionView>,
    probes: Vec<ProbeScores>,
}

#[derive(Deserialize)]
struct SectionView {
    path: String,
}

#[derive(Deserialize)]
struct ProbeScores {
    raw: Vec<f32>,
    band: Vec<f32>,
}

/// The cuts a run measures, from `0,1,2,4,6`: each the questions a ranked
/// section brings. None given is one run at the daemon's own setting.
pub fn parse_cuts(arg: Option<&str>) -> anyhow::Result<Vec<Option<usize>>> {
    let Some(arg) = arg else {
        return Ok(vec![None]);
    };
    arg.split(',')
        .map(|c| {
            c.trim()
                .parse::<usize>()
                .map(Some)
                .with_context(|| format!("cut {c:?} is not a number of questions"))
        })
        .collect()
}

/// The rank, 1 the best, of the best of `answers`' sections on one probe,
/// by band then raw; `None` when no section is an answer's.
pub fn answer_rank(
    paths: &[String],
    band: &[f32],
    raw: &[f32],
    answers: &[String],
) -> Option<usize> {
    let mut order: Vec<usize> = (0..paths.len()).collect();
    order.sort_by(|&a, &b| band[b].total_cmp(&band[a]).then(raw[b].total_cmp(&raw[a])));
    order
        .iter()
        .position(|&i| answers.iter().any(|a| a == &paths[i]))
        .map(|p| p + 1)
}

/// What a cut placed: how many answers within 1, 10, 100 and 300, and the
/// mean reciprocal rank.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Placed {
    pub top1: usize,
    pub top10: usize,
    pub top100: usize,
    pub top300: usize,
    pub mrr: f64,
}

/// `ranks` summed up; an answer found nowhere counts 0 towards the MRR.
pub fn placed(ranks: &[Option<usize>]) -> Placed {
    let within = |n: usize| ranks.iter().filter(|r| r.is_some_and(|r| r <= n)).count();
    let mrr = ranks
        .iter()
        .map(|r| r.map_or(0.0, |r| 1.0 / r as f64))
        .sum::<f64>()
        / ranks.len().max(1) as f64;
    Placed {
        top1: within(1),
        top10: within(10),
        top100: within(100),
        top300: within(300),
        mrr,
    }
}

/// The daemon's scores for `probes` over `group` under `cut`.
fn scores(
    daemon: &Daemon,
    group: &str,
    probes: &[String],
    cut: Option<usize>,
) -> anyhow::Result<Scores> {
    let mut body = json!({ "group": group, "probes": probes });
    if let Some(k) = cut {
        body["questions_per_section"] = Value::from(k);
    }
    let mut req = ureq::AgentBuilder::new()
        .build()
        .post(&format!("{}/v1/substrate/zend/section-scores", daemon.url))
        .set("x-tokera-node", &daemon.node)
        .set("content-type", "application/json");
    for (k, v) in daemon.admin_headers() {
        req = req.set(k, v);
    }
    match req.send_string(&body.to_string()) {
        Ok(resp) => resp.into_json().context("reading the scores"),
        Err(ureq::Error::Status(code, resp)) => anyhow::bail!(
            "the daemon refused the scores: {code} {}",
            resp.into_string().unwrap_or_default()
        ),
        Err(e) => Err(e).context("reaching the daemon"),
    }
}

fn cut_name(cut: Option<usize>) -> String {
    match cut {
        None => "own".to_string(),
        Some(0) => "all".to_string(),
        Some(k) => k.to_string(),
    }
}

pub fn run(
    captured: &Path,
    questions_file: &Path,
    group: &str,
    cuts: &[Option<usize>],
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let mut ids = Vec::new();
    let mut answers = Vec::new();
    let mut probes = Vec::new();
    for q in read_questions(&[questions_file], usize::MAX)? {
        let Some((_, n)) = read_captured(captured, &q.id)? else {
            continue;
        };
        let sigs = read_captured_sigs(captured, &q.id)?
            .with_context(|| format!("{}: the capture holds no signatures", q.id))?;
        anyhow::ensure!(
            sigs.len() >= n,
            "{}: {} signatures for {n} tokens",
            q.id,
            sigs.len()
        );
        probes.push(STANDARD.encode(encode_history(&params, &sigs[..n])));
        answers.push(q.files.iter().map(|f| kb_path(f)).collect::<Vec<_>>());
        ids.push(q.id);
    }
    anyhow::ensure!(
        !probes.is_empty(),
        "no question of {} is captured",
        questions_file.display()
    );
    // `ranks[c][q]`: question `q`'s answer rank under cut `c`.
    let mut ranks: Vec<Vec<Option<usize>>> = Vec::new();
    let mut sections = Vec::new();
    for &cut in cuts {
        let got = scores(daemon, group, &probes, cut)?;
        let paths: Vec<String> = got.sections.into_iter().map(|s| s.path).collect();
        sections.push(paths.len());
        ranks.push(
            answers
                .iter()
                .zip(&got.probes)
                .map(|(want, p)| answer_rank(&paths, &p.band, &p.raw, want))
                .collect(),
        );
    }
    let names: Vec<String> = cuts.iter().map(|&c| cut_name(c)).collect();
    println!("question,{}", names.join(","));
    for (q, id) in ids.iter().enumerate() {
        let row: Vec<String> = ranks
            .iter()
            .map(|r| r[q].map_or("-".to_string(), |r| r.to_string()))
            .collect();
        println!("{id},{}", row.join(","));
    }
    for ((name, r), n) in names.iter().zip(&ranks).zip(&sections) {
        let p = placed(r);
        println!(
            "cut {name}: {} questions over {n} sections: top 1 {}, top 10 {}, top 100 {}, \
             top 300 {}, MRR {:.3}",
            r.len(),
            p.top1,
            p.top10,
            p.top100,
            p.top300,
            p.mrr
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An answer ranks by its best section, band first and raw to break a
    /// tie**; a probe none of whose sections is an answer's ranks none.
    #[test]
    fn an_answer_ranks_by_its_best_section() {
        let paths: Vec<String> = ["a", "b", "a", "c"].iter().map(|s| s.to_string()).collect();
        let band = [1.0, 3.0, 2.0, 2.0];
        let raw = [0.0, 0.0, 5.0, 9.0];
        assert_eq!(answer_rank(&paths, &band, &raw, &["a".into()]), Some(3));
        assert_eq!(answer_rank(&paths, &band, &raw, &["b".into()]), Some(1));
        assert_eq!(answer_rank(&paths, &band, &raw, &["z".into()]), None);
    }

    /// **The cuts are read as numbers of questions**, none given one run at
    /// the daemon's own; anything else is refused.
    #[test]
    fn the_cuts_are_numbers_of_questions() {
        assert_eq!(
            parse_cuts(Some("0,4, 6")).unwrap(),
            vec![Some(0), Some(4), Some(6)]
        );
        assert_eq!(parse_cuts(None).unwrap(), vec![None]);
        assert!(parse_cuts(Some("4,x")).is_err());
    }

    /// **A cut's placements count within each depth, and an answer found
    /// nowhere adds nothing to the MRR.**
    #[test]
    fn a_cuts_placements_count_within_each_depth() {
        let p = placed(&[Some(1), Some(4), Some(150), None]);
        assert_eq!((p.top1, p.top10, p.top100, p.top300), (1, 2, 2, 3));
        assert_eq!(p.mrr, (1.0 + 0.25 + 1.0 / 150.0) / 4.0);
    }
}
