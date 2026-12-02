//! One battery question along one file's content, window by window: where in
//! the content its signatures meet the question's, and whether that is where
//! the words it asks about are.
//!
//! A file's score sums every token of it, so a match local to the lines a
//! question is about — a definition, a call site — sits under thousands of
//! tokens that are about something else. This slides a window along each of
//! the file's sections and reads, for each window, the question's best
//! agreement with it ([`crate::cal_compare::best_agreement`]) and its phase
//! locks ([`crate::phase_lock`]), each window's text decoded so the windows
//! holding a given `needle` (the identifier the question names) are marked.
//! A seeded set of other files' windows gives the background.

use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::resume::decode_token_ids;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;
use tokenizers::Tokenizer;

use crate::battery_common::{section_path, seeded};
use crate::battery_sample::read_questions;
use crate::cal_compare::best_agreement;
use crate::lab_probes::probed;
use crate::phase_lock::locks;
use crate::remote_gallery::Daemon;

/// Tokens in a window, and the step between windows.
const WINDOW: usize = 64;
const STRIDE: usize = 32;

/// Background windows from other files.
const BACKGROUND: usize = 400;

/// The windows of `len` tokens: `window` long, `stride` apart, the last one
/// ending at `len`.
pub fn windows(len: usize, window: usize, stride: usize) -> Vec<(usize, usize)> {
    if len <= window {
        return vec![(0, len)];
    }
    let mut out: Vec<(usize, usize)> = (0..=len - window)
        .step_by(stride)
        .map(|s| (s, s + window))
        .collect();
    if out.last().map(|&(_, e)| e) != Some(len) {
        out.push((len - window, len));
    }
    out
}

/// One window as the question meets it.
struct Met {
    start: usize,
    best: f32,
    peak: f32,
    run: usize,
    holds: bool,
    text: String,
}

pub struct RegionProfile<'a> {
    pub batteries: &'a [&'a Path],
    pub id: &'a str,
    pub needle: &'a str,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub tokenizer: &'a Tokenizer,
    pub daemon: &'a Daemon,
}

pub fn run(r: RegionProfile) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, usize::MAX)?;
    let q = questions
        .iter()
        .find(|q| q.id == r.id)
        .with_context(|| format!("no battery question `{}`", r.id))?;
    let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)?;
    let real = &p.probe[..p.question];
    println!("{}: {}", q.id, q.question);

    // Every section stream, its path, its signatures and its tokens.
    let mut answer: Vec<(String, Vec<WideQSig>, Vec<u32>)> = Vec::new();
    let mut others: Vec<(u128, String, Vec<WideQSig>)> = Vec::new();
    for (sid, e) in r.sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let path = section_path(&d.debug_name).to_string();
        let Some(sigs) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| r.sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| decode_wide_sigs(&b))
        else {
            continue;
        };
        if q.files.iter().any(|f| path.ends_with(f.as_str())) {
            let tokens = match r.sp.read_tokens(r.sub, sid)? {
                Some(b) => decode_token_ids(&b)?,
                None => Vec::new(),
            };
            answer.push((d.debug_name.clone(), sigs, tokens));
        } else if path.starts_with("candle/") && path.ends_with(".rs") {
            others.push((seeded(7, sid.0), path, sigs));
        }
    }
    anyhow::ensure!(
        !answer.is_empty(),
        "no section of the answer files holds signatures"
    );

    // The background: windows of other Rust files.
    others.sort_by_key(|(k, ..)| *k);
    let mut back: Vec<(f32, f32, usize)> = Vec::new();
    for (_, _, sigs) in others.iter().take(BACKGROUND / 4) {
        for (s, e) in windows(sigs.len(), WINDOW, STRIDE).into_iter().take(4) {
            let w = &sigs[s..e];
            let l = locks(real, w);
            back.push((best_agreement(real, w), l.peak, l.run_at_peak));
        }
    }
    let mut bb: Vec<f32> = back.iter().map(|b| b.0).collect();
    let mut bp: Vec<f32> = back.iter().map(|b| b.1).collect();
    bb.sort_by(f32::total_cmp);
    bp.sort_by(f32::total_cmp);
    let q_at = |v: &[f32], p: f32| v[((v.len() - 1) as f32 * p) as usize];
    println!(
        "background: {} windows of other Rust files — best agreement p50 {:.3} p90 {:.3} p99 {:.3} | peak p50 {:.2} p90 {:.2} p99 {:.2}",
        back.len(),
        q_at(&bb, 0.5),
        q_at(&bb, 0.9),
        q_at(&bb, 0.99),
        q_at(&bp, 0.5),
        q_at(&bp, 0.9),
        q_at(&bp, 0.99),
    );

    for (name, sigs, tokens) in &answer {
        let mut met: Vec<Met> = windows(sigs.len(), WINDOW, STRIDE)
            .into_iter()
            .map(|(s, e)| {
                let w = &sigs[s..e];
                let l = locks(real, w);
                let text = tokens
                    .get(s..e.min(tokens.len()))
                    .and_then(|t| r.tokenizer.decode(t, false).ok())
                    .unwrap_or_default()
                    .replace('\n', "⏎");
                Met {
                    start: s,
                    best: best_agreement(real, w),
                    peak: l.peak,
                    run: l.run_at_peak,
                    holds: text.contains(r.needle),
                    text,
                }
            })
            .collect();
        let holding = met.iter().filter(|m| m.holds).count();
        println!(
            "\n{name}: {} tokens, {} windows, {holding} holding `{}`",
            sigs.len(),
            met.len(),
            r.needle
        );
        println!("  start  best   peak run  holds  text");
        met.sort_by(|a, b| b.best.total_cmp(&a.best));
        for m in met.iter().filter(|m| m.holds).chain(met.iter().take(5)) {
            let text: String = m.text.chars().take(110).collect();
            println!(
                "  {:>5}  {:.3}  {:.2}  {:>2}   {}   {text}",
                m.start,
                m.best,
                m.peak,
                m.run,
                if m.holds { "yes" } else { " - " }
            );
        }
        let rank = |pred: &dyn Fn(&Met) -> bool| {
            met.iter().position(pred).map_or("none".to_string(), |i| {
                format!("{} of {}", i + 1, met.len())
            })
        };
        println!(
            "  the best window holding `{}` ranks {} by best agreement",
            r.needle,
            rank(&|m: &Met| m.holds)
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Windows cover the content**, a stride apart, the last one ending at
    /// its end; content shorter than a window is one window.
    #[test]
    fn windows_cover_the_content() {
        assert_eq!(windows(10, 64, 32), vec![(0, 10)]);
        assert_eq!(windows(64, 64, 32), vec![(0, 64)]);
        assert_eq!(windows(100, 64, 32), vec![(0, 64), (32, 96), (36, 100)]);
        assert_eq!(windows(128, 64, 32), vec![(0, 64), (32, 96), (64, 128)]);
    }
}
