//! A set as the arms read it: every recorded window a step, and each window the
//! phases were run over again a question.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use anyhow::Context;
use candle_conversation::files::window_log;
use candle_conversation::projection::{ExperienceRecord, SpanPart};
use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::Dump;
use candle_conversation::provenance::three_phase::place::{place, shortlist};
use candle_conversation::provenance::three_phase::recurse::Step;
use candle_conversation::provenance::three_phase::run::Captured;
use serde::Deserialize;

#[derive(Deserialize)]
struct Turn {
    records: Vec<ExperienceRecord>,
}

#[derive(Deserialize)]
struct Conversation {
    timeline: u64,
    turns: Vec<Turn>,
}

#[derive(Deserialize)]
struct Named {
    key: u64,
    path: String,
}

#[derive(Deserialize)]
struct Read {
    conversations: Vec<Conversation>,
    sections: Vec<Named>,
}

/// One window asked.
pub struct Asked {
    /// Its step.
    pub step: usize,
    /// Whether it is a question's own window, not one of the reasoning.
    pub opening: bool,
    /// Phase 1's files, best first, as far as the dump goes.
    pub ranked: Vec<u32>,
    /// The files standing in the range as it was taken.
    pub standing: BTreeSet<u32>,
    /// The files the three phases place from it.
    pub placed: BTreeSet<u32>,
    /// What this window and the rest of its conversation went on to use that did
    /// not stand already.
    pub needed: BTreeSet<u32>,
}

pub struct Set {
    pub conversations: usize,
    pub files: Vec<String>,
    pub steps: Vec<Step>,
    /// Each step's name in a dump, `<timeline>/<capture>`.
    pub ids: Vec<String>,
    pub windows: Vec<Captured>,
    pub asked: Vec<Asked>,
}

pub fn load(set: &Path, windows: &Path, dumps: &Path) -> anyhow::Result<Set> {
    let read: Read = serde_json::from_slice(&fs::read(set)?)?;
    let mut files: Vec<String> = Vec::new();
    let mut at: HashMap<String, u32> = HashMap::new();
    let mut file = |path: &str| {
        *at.entry(path.to_string()).or_insert_with(|| {
            files.push(path.to_string());
            files.len() as u32 - 1
        })
    };
    let of: HashMap<u64, u32> = read
        .sections
        .iter()
        .map(|s| (s.key, file(&s.path)))
        .collect();
    let distinct = |keys: &mut dyn Iterator<Item = u64>| -> Vec<u32> {
        let mut out: Vec<u32> = Vec::new();
        for f in keys.filter_map(|k| of.get(&k).copied()) {
            if !out.contains(&f) {
                out.push(f);
            }
        }
        out
    };
    let mut steps = Vec::new();
    let mut captured = Vec::new();
    let mut names: Vec<(u64, u64, bool)> = Vec::new();
    let mut standing: Vec<BTreeSet<u32>> = Vec::new();
    for c in &read.conversations {
        let folder = windows.join(c.timeline.to_string());
        let records = c.turns.iter().flat_map(|t| &t.records);
        for (place, r) in records.filter(|r| r.capture.is_some()).enumerate() {
            let name = r.capture.expect("kept above");
            let path = window_log::path_of(&folder, name);
            let bytes = fs::read(&path).with_context(|| path.display().to_string())?;
            captured.push(window_log::decode(&bytes)?);
            steps.push(Step {
                conversation: c.timeline,
                place: place as u32,
                stood: distinct(&mut r.reading.iter().copied()),
                used: distinct(&mut r.used().map(|s| s.0)),
            });
            names.push((c.timeline, name, r.window.part == SpanPart::User));
            standing.push(
                distinct(&mut r.standing.iter().map(|&(s, _)| s))
                    .into_iter()
                    .collect(),
            );
        }
    }
    // What each step's conversation still went on to use from it.
    let mut ahead: Vec<BTreeSet<u32>> = vec![BTreeSet::new(); steps.len()];
    for i in (0..steps.len()).rev() {
        let mut set: BTreeSet<u32> = steps[i].used.iter().copied().collect();
        if let Some(next) = steps
            .get(i + 1)
            .filter(|n| n.conversation == steps[i].conversation)
        {
            debug_assert_eq!(next.place, steps[i].place + 1);
            set.extend(&ahead[i + 1]);
        }
        ahead[i] = set;
    }
    let ids: Vec<String> = names.iter().map(|(t, n, _)| format!("{t}/{n}")).collect();
    let step_of: BTreeMap<&str, usize> = ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();
    let dials = Dials::production();
    let mut asked = Vec::new();
    let mut paths: Vec<_> = fs::read_dir(dumps)?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tpd"))
        .collect();
    paths.sort();
    for path in paths {
        let dump = Dump::decode(&fs::read(&path)?)?;
        let ours: Vec<u32> = dump.files.iter().map(|p| file(p)).collect();
        for q in &dump.questions {
            let Some(&step) = step_of.get(q.id.as_str()) else {
                continue;
            };
            let ranked = shortlist(&dump, &q.locks, &q.exact, dials.exact_weight, 300);
            let needed: BTreeSet<u32> = ahead[step].difference(&standing[step]).copied().collect();
            asked.push(Asked {
                step,
                opening: names[step].2,
                standing: standing[step].clone(),
                placed: place(&dump, q, &dials)
                    .placed
                    .iter()
                    .map(|&f| ours[f as usize])
                    .collect(),
                ranked: ranked.iter().map(|&f| ours[f as usize]).collect(),
                needed,
            });
        }
    }
    Ok(Set {
        conversations: read.conversations.len(),
        files,
        steps,
        ids,
        windows: captured,
        asked,
    })
}
