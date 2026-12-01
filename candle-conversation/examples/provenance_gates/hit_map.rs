//! A probe against one file's section, token by token: the agreement of
//! every probe token's signature with every section token's, the matrix the
//! scan's votes are cast from, written out to be drawn.
//!
//! The probe is a battery question's part as `battery_sample` cuts it (from
//! the probe cache); the section is the file's section whose tokens the
//! probe matches best — each probe token's best agreement, summed — since
//! a file is several sections and the sample names a section by its scan
//! id, not its stream.

use std::fs;
use std::io::Write;
use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig};
use candle_conversation::substrate::Substrate;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;

use crate::battery_common::{agreement, section_path};
use crate::battery_sample::{read_questions, Part};
use crate::lab_probes::probed;
use crate::remote_gallery::Daemon;

/// `probe` against `section`: a row per probe token, a column per section
/// token.
pub fn matrix(probe: &[WideQSig], section: &[WideQSig]) -> Vec<Vec<f32>> {
    probe
        .iter()
        .map(|p| section.iter().map(|s| agreement(p, s)).collect())
        .collect()
}

/// The agreement of `a` and `b` within each of their heads.
pub fn head_agreements(a: &WideQSig, b: &WideQSig) -> Vec<f32> {
    let heads = a.n_heads.max(1) as usize;
    let per = a.words.len() / heads;
    (0..heads)
        .map(|h| {
            let r = h * per..(h + 1) * per;
            let differ: u32 = a.words[r.clone()]
                .iter()
                .zip(&b.words[r])
                .map(|(x, y)| (x ^ y).count_ones())
                .sum();
            1.0 - differ as f32 / (per * 64) as f32
        })
        .collect()
}

/// How well a matrix's probe matches its section: each probe token's best
/// agreement, summed.
pub fn fit(m: &[Vec<f32>]) -> f32 {
    m.iter()
        .map(|row| row.iter().copied().fold(0.0f32, f32::max))
        .sum()
}

pub struct HitMap<'a> {
    pub batteries: &'a [&'a Path],
    pub id: &'a str,
    pub part: Part,
    pub path: &'a str,
    pub out: &'a Path,
    pub sub: &'a Substrate,
    pub daemon: &'a Daemon,
}

pub fn run(r: HitMap) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, usize::MAX)?;
    let q = questions
        .iter()
        .find(|q| q.id == r.id)
        .with_context(|| format!("no battery question `{}`", r.id))?;
    let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)?;
    let probe = &p.probe[r.part.span(p.question, p.probe.len())];

    let mut best: Option<(f32, String, Vec<Vec<f32>>, Vec<WideQSig>)> = None;
    let mut sections = 0usize;
    for (_, e) in r.sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        if section_path(&d.debug_name) != r.path {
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
        sections += 1;
        let m = matrix(probe, &sigs);
        let f = fit(&m);
        if best.as_ref().is_none_or(|(b, _, _, _)| f > *b) {
            best = Some((f, d.debug_name.clone(), m, sigs));
        }
    }
    let (f, name, m, section) =
        best.with_context(|| format!("no section stream of `{}`", r.path))?;
    println!(
        "{} {} ({} probe tokens) against {name}: best of {sections} sections, fit {f:.1}",
        r.id,
        r.part.name(),
        probe.len()
    );
    if let Some(dir) = r.out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(r.out).with_context(|| format!("creating {}", r.out.display()))?;
    writeln!(w, "# {} {} vs {name}", r.id, r.part.name())?;
    for row in &m {
        let cells: Vec<String> = row.iter().map(|a| format!("{a:.4}")).collect();
        writeln!(w, "{}", cells.join(","))?;
    }

    // Each probe token's best section token: where, how well, how well in
    // each head, and the bits they differ in.
    let pairs = r.out.with_extension("pairs.csv");
    let mut w =
        fs::File::create(&pairs).with_context(|| format!("creating {}", pairs.display()))?;
    writeln!(
        w,
        "# probe token, best section token, agreement, n_heads, words per head, then each head's agreement, then the xor words in hex"
    )?;
    for (i, row) in m.iter().enumerate() {
        let (j, a) = row
            .iter()
            .copied()
            .enumerate()
            .fold((0, f32::MIN), |b, (j, a)| if a > b.1 { (j, a) } else { b });
        let (p, s) = (&probe[i], &section[j]);
        let heads: Vec<String> = head_agreements(p, s)
            .iter()
            .map(|h| format!("{h:.4}"))
            .collect();
        let xor: Vec<String> = p
            .words
            .iter()
            .zip(&s.words)
            .map(|(x, y)| format!("{:016x}", x ^ y))
            .collect();
        writeln!(
            w,
            "{i},{j},{a:.4},{},{},{},{}",
            p.n_heads,
            p.words.len() / p.n_heads.max(1) as usize,
            heads.join(","),
            xor.join(" ")
        )?;
    }
    println!("wrote {} and {}", r.out.display(), pairs.display());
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

    /// **A row per probe token, a column per section token**, each the
    /// pair's agreement; the fit sums each row's best.
    #[test]
    fn a_row_per_probe_token_a_column_per_section_token() {
        let m = matrix(
            &[sig(0), sig(u64::MAX)],
            &[sig(0), sig(0xFFFF_FFFF), sig(u64::MAX)],
        );
        assert_eq!(m, vec![vec![1.0, 0.5, 0.0], vec![0.0, 0.5, 1.0]]);
        assert_eq!(fit(&m), 2.0);
    }

    /// **Each head is read over its own words.**
    #[test]
    fn each_head_is_read_over_its_own_words() {
        let a = WideQSig {
            n_heads: 2,
            words: vec![0, 0],
        };
        let b = WideQSig {
            n_heads: 2,
            words: vec![0, 0xFFFF_FFFF],
        };
        assert_eq!(head_agreements(&a, &b), vec![1.0, 0.5]);
    }
}
