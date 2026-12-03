//! Whether a question's signatures meet the content where it uses what the
//! question names: each question token against the content tokens that spell
//! a given identifier (`needle`), wherever an answer file uses it — its
//! definition, a call — and against every other token of the same files.
//!
//! A file scored whole sums every token of it, and the lines that use the
//! identifier are a few of thousands. This reads only those: for each
//! question token, its best agreement with the identifier's tokens, and where
//! that best stands among its agreements with every token of the files (as a
//! percentile, 100 the very best). A question token that names the identifier
//! and meets it in the code far above the rest says the signal is there at the
//! point of use; one at the background's level says the signatures do not
//! carry it across contexts.
//!
//! The question's tokens are decoded from the question's text, aligned to the
//! end of its probe's question window (the chat framing ahead of them);
//! the content's from each section's stored tokens, one per signature.

use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::resume::decode_token_ids;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::decode_wide_sigs;
use candle_conversation::substrate::Substrate;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;
use tokenizers::Tokenizer;

use crate::battery_common::{agreement, section_path};
use crate::battery_sample::read_questions;
use crate::lab_probes::probed;
use crate::remote_gallery::Daemon;

/// The positions of the tokens whose decoded text overlaps an occurrence of
/// `needle`, given each token's decoded text in order.
pub fn spelling(pieces: &[String], needle: &str) -> Vec<usize> {
    let mut text = String::new();
    let mut spans: Vec<(usize, usize)> = Vec::with_capacity(pieces.len());
    for p in pieces {
        let start = text.len();
        text.push_str(p);
        spans.push((start, text.len()));
    }
    let hits: Vec<(usize, usize)> = text
        .match_indices(needle)
        .map(|(i, m)| (i, i + m.len()))
        .collect();
    spans
        .iter()
        .enumerate()
        .filter(|(_, &(s, e))| hits.iter().any(|&(a, b)| s < b && a < e))
        .map(|(i, _)| i)
        .collect()
}

/// Where `x` stands among `all`, as the share of `all` at or below it.
pub fn percentile(x: f32, all: &[f32]) -> f32 {
    100.0 * all.iter().filter(|&&v| v <= x).count() as f32 / all.len().max(1) as f32
}

/// Each token of `ids`, decoded alone.
fn pieces(tokenizer: &Tokenizer, ids: &[u32]) -> Vec<String> {
    ids.iter()
        .map(|&t| tokenizer.decode(&[t], false).unwrap_or_default())
        .collect()
}

pub struct IdentMatch<'a> {
    pub batteries: &'a [&'a Path],
    pub id: &'a str,
    pub needle: &'a str,
    pub sub: &'a Substrate,
    pub sp: &'a mut SubstratePersistence,
    pub tokenizer: &'a Tokenizer,
    pub daemon: &'a Daemon,
}

pub fn run(r: IdentMatch) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, usize::MAX)?;
    let q = questions
        .iter()
        .find(|q| q.id == r.id)
        .with_context(|| format!("no battery question `{}`", r.id))?;
    let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)?;
    let real = &p.probe[..p.question];
    let q_ids = r
        .tokenizer
        .encode(q.question.as_str(), false)
        .map_err(|e| anyhow::anyhow!("{e}"))?
        .get_ids()
        .to_vec();
    let q_pieces = pieces(r.tokenizer, &q_ids);
    // The question's words close its window; the chat framing leads it.
    let offset = real.len().saturating_sub(q_pieces.len());
    let q_needle: Vec<usize> = spelling(&q_pieces, r.needle)
        .into_iter()
        .map(|i| i + offset)
        .collect();
    println!(
        "{}: {} question signatures, the question's words {} of them; `{}` spelled by question rows {:?}",
        q.id,
        real.len(),
        q_pieces.len(),
        r.needle,
        q_needle
    );

    // The answer files' content: every token, and which spell the needle.
    for (sid, e) in r.sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        let path = section_path(&d.debug_name);
        if !q.files.iter().any(|f| path.ends_with(f.as_str())) {
            continue;
        }
        let Some(sigs) = e
            .wide_q_sigs
            .as_ref()
            .and_then(|v| r.sub.located_bytes(v, e.ids.wide_q_sigs).ok())
            .and_then(|b| decode_wide_sigs(&b))
        else {
            continue;
        };
        let Some(bytes) = r.sp.read_tokens(r.sub, sid)? else {
            println!("\n{}: kept no tokens", d.debug_name);
            continue;
        };
        let ids = decode_token_ids(&bytes)?;
        let n = ids.len().min(sigs.len());
        let c_pieces = pieces(r.tokenizer, &ids[..n]);
        let spelled = spelling(&c_pieces, r.needle);
        println!(
            "\n{}: {n} tokens, {} spelling `{}`: {:?}",
            d.debug_name,
            spelled.len(),
            r.needle,
            spelled
                .iter()
                .map(|&i| c_pieces[i].as_str())
                .collect::<Vec<_>>()
        );
        if spelled.is_empty() {
            continue;
        }
        println!("  question row  token            best vs `{}` tokens  percentile among all {n} content tokens", r.needle);
        for (i, row) in real.iter().enumerate() {
            let all: Vec<f32> = sigs[..n].iter().map(|s| agreement(row, s)).collect();
            let best = spelled.iter().map(|&j| all[j]).fold(0.0f32, f32::max);
            let token = i
                .checked_sub(offset)
                .and_then(|k| q_pieces.get(k))
                .map_or("(framing)".to_string(), |t| format!("{t:?}"));
            let mark = if q_needle.contains(&i) {
                "  <- names it"
            } else {
                ""
            };
            println!(
                "  {i:>12}  {token:<16} {best:>24.3}  {:>8.1}{mark}",
                percentile(best, &all)
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The tokens spelling a needle are found through the decoded text**,
    /// however the tokenizer split it, each occurrence wherever it is.
    #[test]
    fn the_tokens_spelling_a_needle_are_found() {
        let pieces: Vec<String> = [
            " fn",
            " conversation",
            "_tools",
            "(",
            " x",
            " conversation",
            "_tools",
        ]
        .iter()
        .map(|s| s.to_string())
        .collect();
        assert_eq!(spelling(&pieces, "conversation_tools"), vec![1, 2, 5, 6]);
        assert!(spelling(&pieces, "repository_tools").is_empty());
    }

    /// **A percentile is the share at or below.**
    #[test]
    fn a_percentile_is_the_share_at_or_below() {
        assert_eq!(percentile(0.5, &[0.1, 0.5, 0.9, 0.2]), 75.0);
        assert_eq!(percentile(1.0, &[0.1]), 100.0);
    }
}
