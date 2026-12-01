//! One battery question set beside the calibration questions written for its
//! answer files: their words, and how their signatures meet the real
//! question's.
//!
//! A calibration question is drafted from its section's reading to stand for
//! the questions a section answers. For a question the scan misses, this
//! shows whether its answer's calibrations resemble it at all — in words and
//! in signatures — against a seeded background of other files' calibration
//! questions. Each is measured against the real question's own words (its
//! question window as a live turn probes it):
//! - **best agreement**: each real-question token's best agreement with any
//!   of the calibration's tokens, averaged;
//! - **locks**: the phase locks between the two ([`crate::phase_lock`]).

use std::collections::HashMap;
use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::resume::decode_token_ids;
use candle_conversation::persistence::streams::StreamId;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::projection::TimelineId;
use candle_conversation::provenance::WideQSig;
use candle_conversation::substrate::Substrate;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;
use serde_json::json;
use tokenizers::Tokenizer;

use crate::battery_common::{agreement, seeded};
use crate::battery_sample::{is_answer, read_questions, GROUP};
use crate::corpus::Question;
use crate::lab_probes::probed;
use crate::phase_lock::{locks, Locks};
use crate::remote_gallery::Daemon;
use crate::sample_gate::ask;

/// Background calibration questions from other files.
const BACKGROUND: usize = 60;

/// Each of `probe`'s tokens' best agreement with any of `other`'s, averaged.
pub fn best_agreement(probe: &[WideQSig], other: &[WideQSig]) -> f32 {
    if probe.is_empty() || other.is_empty() {
        return 0.0;
    }
    probe
        .iter()
        .map(|p| other.iter().map(|o| agreement(p, o)).fold(0.0f32, f32::max))
        .sum::<f32>()
        / probe.len() as f32
}

/// One calibration question as it meets the real one.
struct Met {
    path: String,
    text: String,
    best: f32,
    locks: Locks,
}

pub struct CalCompare<'a> {
    pub batteries: &'a [&'a Path],
    pub id: &'a str,
    pub asked: &'a HashMap<u64, Vec<Question>>,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub tokenizer: &'a Tokenizer,
    pub daemon: &'a Daemon,
}

/// `q`'s words: decoded from its turn's tokens over its body, or — a
/// calibration being distilled provenance-only, which drops them — read from
/// the questions its calibration keeps ([`Substrate::calibration_questions`]);
/// a calibration sealed before it kept them is named as such, its signatures
/// still measured.
fn words(
    sp: &mut SubstratePersistence,
    sub: &Substrate,
    tokenizer: &Tokenizer,
    q: &Question,
) -> anyhow::Result<String> {
    let Some(bytes) = sp.read_tokens(sub, StreamId(q.stream))? else {
        let kept = TimelineId::from_raw(q.timeline)
            .map(|t| sub.calibration_questions(t))
            .unwrap_or_default();
        return Ok(kept
            .get(q.turn as usize)
            .cloned()
            .unwrap_or_else(|| "(sealed before its questions were kept)".to_string()));
    };
    let ids = decode_token_ids(&bytes)?;
    let body = &ids[q.body.start.min(ids.len())..q.body.end.min(ids.len())];
    Ok(tokenizer
        .decode(body, false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .replace('\n', " "))
}

pub fn run(r: CalCompare) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, usize::MAX)?;
    let q = questions
        .iter()
        .find(|q| q.id == r.id)
        .with_context(|| format!("no battery question `{}`", r.id))?;
    let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)?;
    let real = &p.probe[..p.question];
    println!(
        "{} ({} question signatures): {}",
        q.id,
        real.len(),
        q.question
    );
    println!("answer files: {}", q.files.join(", "));

    let agent = ureq::AgentBuilder::new().build();
    let listed = ask(r.daemon, &agent, &json!({ "group": GROUP }))?;
    let sections: Vec<(u64, String)> = listed
        .sections
        .iter()
        .filter_map(|s| Some((s.section.parse().ok()?, s.path.clone())))
        .collect();

    let mut answer: Vec<Met> = Vec::new();
    let mut others: Vec<(u64, &Question, &str)> = Vec::new();
    for (id, path) in &sections {
        let Some(cals) = r.asked.get(id) else {
            continue;
        };
        for c in cals.iter().filter(|c| !c.body.is_empty()) {
            if is_answer(path, &q.files) {
                answer.push(Met {
                    path: path.clone(),
                    text: words(r.sp, r.sub, r.tokenizer, c)?,
                    best: best_agreement(real, c.body_sigs()),
                    locks: locks(real, c.body_sigs()),
                });
            } else {
                others.push((c.stream, c, path));
            }
        }
    }
    others.sort_by_key(|(stream, ..)| seeded(1, *stream));
    let mut background: Vec<Met> = Vec::new();
    for &(_, c, path) in others.iter().take(BACKGROUND) {
        background.push(Met {
            path: path.to_string(),
            text: words(r.sp, r.sub, r.tokenizer, c)?,
            best: best_agreement(real, c.body_sigs()),
            locks: locks(real, c.body_sigs()),
        });
    }

    let show = |title: &str, v: &mut Vec<Met>| {
        v.sort_by(|a, b| b.best.total_cmp(&a.best));
        println!("\n{title} ({}), by best agreement:", v.len());
        println!("  best   peak  run long  file / words");
        for m in v.iter() {
            let file = m.path.rsplit('/').next().unwrap_or(&m.path);
            let text: String = m.text.chars().take(150).collect();
            println!(
                "  {:.3}  {:.2}  {:>3} {:>4}  {file}: {text}",
                m.best, m.locks.peak, m.locks.run_at_peak, m.locks.long_runs
            );
        }
        let mut b: Vec<f32> = v.iter().map(|m| m.best).collect();
        b.sort_by(f32::total_cmp);
        if let (Some(lo), Some(hi)) = (b.first(), b.last()) {
            println!(
                "  best agreement: min {lo:.3} median {:.3} max {hi:.3}",
                b[b.len() / 2]
            );
        }
    };
    show("calibration questions of the answer files", &mut answer);
    show(
        "background: other files' calibration questions",
        &mut background,
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn sig(w: u64) -> WideQSig {
        WideQSig {
            n_heads: 1,
            words: vec![w],
        }
    }

    /// **Each probe token takes its best match, and the bests are
    /// averaged**; nothing to meet is no agreement.
    #[test]
    fn each_probe_token_takes_its_best_match() {
        let a = best_agreement(&[sig(0), sig(u64::MAX)], &[sig(0), sig(0xFFFF_FFFF)]);
        assert_eq!(a, (1.0 + 0.5) / 2.0);
        assert_eq!(best_agreement(&[], &[sig(0)]), 0.0);
        assert_eq!(best_agreement(&[sig(0)], &[]), 0.0);
    }
}
