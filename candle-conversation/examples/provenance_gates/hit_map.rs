//! A probe against one file's section, token by token: the agreement of
//! every probe token's signature with every section token's, the matrix the
//! scan's votes are cast from, written out to be drawn.
//!
//! The probe is a battery question's part as `battery_sample` cuts it (from
//! the probe cache), or — for a case named `cal<section scan id>` — that
//! section's first calibration question that kept its reasoning, cut the same
//! way from its own turn. The section is the file's section whose tokens the
//! probe matches best — each probe token's best agreement, summed — since a
//! file is several sections and the sample names a section by its scan id,
//! not its stream. Only the section's own content stream is read, never its
//! calibrations, so a calibration question does not meet itself.

use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

use anyhow::Context;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::provenance::{decode_wide_sigs, WideQSig, FOLD_GROUPS};
use candle_conversation::substrate::Substrate;
use candle_conversation::{REPROJECT_EVERY_N_TOKENS, REPROJECT_MAX_PROBE_TOKENS};

use crate::battery_common::{agreement, section_path};
use crate::battery_sample::{read_questions, BatteryQuestion, Part};
use crate::corpus::Question;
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

/// The agreement of `a` and `b` within each fold group: its heads' matching
/// bits summed, over its heads' bits.
pub fn group_agreements(a: &WideQSig, b: &WideQSig) -> [f32; FOLD_GROUPS] {
    let heads = head_agreements(a, b);
    let per = (heads.len() / FOLD_GROUPS).max(1);
    let mut out = [0.0; FOLD_GROUPS];
    for (g, o) in out.iter_mut().enumerate() {
        let hs = &heads[(g * per).min(heads.len())..((g + 1) * per).min(heads.len())];
        *o = hs.iter().sum::<f32>() / hs.len().max(1) as f32;
    }
    out
}

/// How well a matrix's probe matches its section: each probe token's best
/// agreement, summed.
pub fn fit(m: &[Vec<f32>]) -> f32 {
    m.iter()
        .map(|row| row.iter().copied().fold(0.0f32, f32::max))
        .sum()
}

/// One map to draw: a battery question against one file, written to `out`.
pub struct Case {
    pub id: String,
    pub path: String,
    pub out: PathBuf,
}

impl Case {
    /// A case from `<question id>:<file path>`, written under `dir` as
    /// `<id>_<file name>.csv`.
    pub fn parse(spec: &str, dir: &Path) -> anyhow::Result<Case> {
        let (id, path) = spec
            .split_once(':')
            .with_context(|| format!("`{spec}` is not <question id>:<file path>"))?;
        let name = path.rsplit('/').next().unwrap_or(path);
        Ok(Case {
            id: id.to_string(),
            path: path.to_string(),
            out: dir.join(format!("{id}_{name}.csv")),
        })
    }
}

/// The section a case id names when it is a calibration's: `cal<scan id>`.
pub fn calibrated_section(id: &str) -> Option<u64> {
    id.strip_prefix("cal")?.parse().ok()
}

/// A calibration question's `part`: its words, its reasoning (the thinking
/// its turn kept, as much as a live probe holds) or both.
pub fn calibration_part(q: &Question, part: Part) -> Vec<WideQSig> {
    let think = q.answer.start
        ..q.answer
            .end
            .min(q.answer.start + REPROJECT_MAX_PROBE_TOKENS);
    let span = match part {
        Part::Question => q.body.clone(),
        Part::Early => think.start..think.end.min(think.start + REPROJECT_EVERY_N_TOKENS),
        Part::Thinking => think,
        Part::Whole => q.body.start..think.end.max(q.body.end),
    };
    q.sigs[span].to_vec()
}

pub struct HitMap<'a> {
    pub batteries: &'a [&'a Path],
    pub part: Part,
    pub cases: &'a [Case],
    /// The calibration questions, by the section they calibrate.
    pub asked: &'a HashMap<u64, Vec<Question>>,
    pub sub: &'a Substrate,
    pub daemon: &'a Daemon,
}

pub fn run(r: HitMap) -> anyhow::Result<()> {
    let questions = read_questions(r.batteries, usize::MAX)?;
    for case in r.cases {
        one(&r, &questions, case)?;
    }
    Ok(())
}

/// `case`'s probe: a battery question's part as a live turn probed it, or a
/// calibration question's own.
fn probe_of(
    r: &HitMap,
    questions: &[BatteryQuestion],
    case: &Case,
) -> anyhow::Result<Vec<WideQSig>> {
    if let Some(section) = calibrated_section(&case.id) {
        let q = r
            .asked
            .get(&section)
            .into_iter()
            .flatten()
            .find(|q| !q.answer.is_empty() && !q.body.is_empty())
            .with_context(|| {
                format!("section {section} has no calibration question that kept its reasoning")
            })?;
        return Ok(calibration_part(q, r.part));
    }
    let q = questions
        .iter()
        .find(|q| q.id == case.id)
        .with_context(|| format!("no battery question `{}`", case.id))?;
    let p = probed(r.daemon, &q.question, REPROJECT_MAX_PROBE_TOKENS)?;
    Ok(p.probe[r.part.span(p.question, p.probe.len())].to_vec())
}

fn one(r: &HitMap, questions: &[BatteryQuestion], case: &Case) -> anyhow::Result<()> {
    let probe = &probe_of(r, questions, case)?[..];
    anyhow::ensure!(!probe.is_empty(), "{}: the probe is empty", case.id);

    let mut best: Option<(f32, String, Vec<Vec<f32>>, Vec<WideQSig>)> = None;
    let mut sections = 0usize;
    for (_, e) in r.sub.all_streams() {
        let Some(StreamDecl::PromptSection(d)) = e.decl.as_ref() else {
            continue;
        };
        if section_path(&d.debug_name) != case.path {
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
        best.with_context(|| format!("no section stream of `{}`", case.path))?;
    println!(
        "{} {} ({} probe tokens) against {name}: best of {sections} sections, fit {f:.1}",
        case.id,
        r.part.name(),
        probe.len()
    );
    let out = &case.out;
    if let Some(dir) = out.parent() {
        fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    }
    let mut w = fs::File::create(out).with_context(|| format!("creating {}", out.display()))?;
    writeln!(w, "# {} {} vs {name}", case.id, r.part.name())?;
    for row in &m {
        let cells: Vec<String> = row.iter().map(|a| format!("{a:.4}")).collect();
        writeln!(w, "{}", cells.join(","))?;
    }

    // Each probe token's best section token: where, how well, how well in
    // each head, and the bits they differ in.
    let pairs = out.with_extension("pairs.csv");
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
    // Every pair's agreement in each fold group: a row per probe token, a
    // cell per section token, the groups space-separated.
    let groups = out.with_extension("groups.csv");
    let mut w =
        fs::File::create(&groups).with_context(|| format!("creating {}", groups.display()))?;
    writeln!(
        w,
        "# a row per probe token, a cell per section token: each fold group's agreement, space-separated"
    )?;
    for p in probe {
        let cells: Vec<String> = section
            .iter()
            .map(|s| {
                group_agreements(p, s)
                    .iter()
                    .map(|a| format!("{a:.4}"))
                    .collect::<Vec<_>>()
                    .join(" ")
            })
            .collect();
        writeln!(w, "{}", cells.join(","))?;
    }
    println!(
        "wrote {}, {} and {}",
        out.display(),
        pairs.display(),
        groups.display()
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

    /// **A case names its question and file, and is written under the
    /// directory by both**; a spec without a colon is refused.
    #[test]
    fn a_case_is_its_question_and_file() {
        let c = Case::parse("t05:candle/zend/src/a.rs", Path::new("out")).unwrap();
        assert_eq!(
            (c.id.as_str(), c.path.as_str()),
            ("t05", "candle/zend/src/a.rs")
        );
        assert_eq!(c.out, Path::new("out").join("t05_a.rs.csv"));
        assert!(Case::parse("t05", Path::new("out")).is_err());
    }

    /// **A calibration case names its section by scan id**; a battery id
    /// names none.
    #[test]
    fn a_calibration_case_names_its_section() {
        assert_eq!(calibrated_section("cal1234"), Some(1234));
        assert_eq!(calibrated_section("t05"), None);
        assert_eq!(calibrated_section("calx"), None);
    }

    /// **A calibration's parts are its words, its reasoning and both**, the
    /// reasoning held to a live probe's length.
    #[test]
    fn a_calibrations_parts_are_its_words_and_reasoning() {
        let q = Question {
            timeline: 1,
            turn: 0,
            stream: 0,
            sigs: (0..400).map(|i| sig(i as u64)).collect(),
            body: 3..10,
            answer: 12..400,
        };
        let first = |v: Vec<WideQSig>| (v.len(), v[0].words[0]);
        assert_eq!(first(calibration_part(&q, Part::Question)), (7, 3));
        assert_eq!(first(calibration_part(&q, Part::Early)), (64, 12));
        assert_eq!(first(calibration_part(&q, Part::Thinking)), (256, 12));
        assert_eq!(first(calibration_part(&q, Part::Whole)), (265, 3));
    }

    /// **A fold group is the mean of its heads.**
    #[test]
    fn a_fold_group_is_the_mean_of_its_heads() {
        let a = WideQSig {
            n_heads: 6,
            words: vec![0; 6],
        };
        let b = WideQSig {
            n_heads: 6,
            words: vec![0, 0, u64::MAX, 0, 0xFFFF_FFFF, 0xFFFF_FFFF],
        };
        assert_eq!(group_agreements(&a, &b), [1.0, 0.5, 0.5]);
    }
}
