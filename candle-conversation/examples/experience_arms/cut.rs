//! What phase 2's cut costs a window: the files its pool held under a looser cut,
//! placed in the budget as selection places them.
//!
//! Read of dumps made with the whole pool among the files phase 3 was to read
//! (`--pools` writes that list), so a file the production cut drops has a forward
//! score. *Needed* is what a tool had to open; *attended* what the range gave and
//! the reasoning used, sections most conversations use left out: a looser cut
//! must not lose it.

use std::collections::{BTreeMap, BTreeSet, HashMap};
use std::fs;
use std::path::{Path, PathBuf};

use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::Dump;
use candle_conversation::provenance::three_phase::place::{place, Pool};

use crate::data::Set;

/// The share of the conversations a file may be used by and still say something of
/// the one that used it.
const COMMON: f64 = 0.1;

fn dumps(folder: &Path) -> anyhow::Result<Vec<PathBuf>> {
    let mut paths: Vec<_> = fs::read_dir(folder)?
        .filter_map(|e| Some(e.ok()?.path()))
        .filter(|p| p.extension().is_some_and(|x| x == "tpd"))
        .collect();
    paths.sort();
    Ok(paths)
}

/// Every asked window's phase 1 pool, by its id, to `out` as JSON.
pub fn write_pools(folder: &Path, out: &Path) -> anyhow::Result<()> {
    let dials = Dials::production();
    let mut pools: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for path in dumps(folder)? {
        let dump = Dump::decode(&fs::read(&path)?)?;
        for q in &dump.questions {
            let pool = Pool::phase1(&dump, &q.locks, &q.exact, &dials);
            let files = pool.files.iter();
            pools.insert(
                q.id.clone(),
                files
                    .map(|&(f, _)| dump.files[f as usize].clone())
                    .collect(),
            );
        }
    }
    fs::write(out, serde_json::to_vec(&pools)?)?;
    Ok(())
}

/// The files `attended` of each step once those most conversations use are out.
fn telling(set: &Set, attended: &[BTreeSet<u32>]) -> Vec<BTreeSet<u32>> {
    let mut by: HashMap<u32, BTreeSet<u64>> = HashMap::new();
    for (step, files) in set.steps.iter().zip(attended) {
        for &f in files {
            by.entry(f).or_default().insert(step.conversation);
        }
    }
    let most = (set.conversations as f64 * COMMON).ceil() as usize;
    attended
        .iter()
        .map(|a| a.iter().copied().filter(|f| by[f].len() <= most).collect())
        .collect()
}

#[derive(Default, Clone)]
struct Tally {
    needed: usize,
    placed_needed: usize,
    attended: usize,
    placed_attended: usize,
    /// Sections production places of the files attended, and those kept of them:
    /// what the breadth costs in depth.
    deep: usize,
    kept_deep: usize,
    files: usize,
    sections: usize,
    tokens: usize,
    asked: usize,
    /// By conversation: needed files gained over production, and needed.
    by: BTreeMap<u64, (f64, f64)>,
}

/// Each looser cut's placement over the set, against the cut at 0 with none spared.
pub fn print(set: &Set, attended: &[BTreeSet<u32>], folder: &Path) -> anyhow::Result<()> {
    let attended = telling(set, attended);
    let steps: HashMap<&str, usize> = set
        .asked
        .iter()
        .enumerate()
        .map(|(i, a)| (set.ids[a.step].as_str(), i))
        .collect();
    let base = Dials {
        cut_spares: 0,
        ..Dials::production()
    };
    let mut arms: Vec<(String, Dials)> = vec![("the cut at 0".into(), base.clone())];
    for tau in [-0.25f32, -0.5, -0.75, -1.0, -9.0] {
        let dials = Dials {
            cut_tau: tau,
            ..base.clone()
        };
        arms.push((format!("cut at {tau}"), dials));
    }
    for prior in [1.0f32, 2.0] {
        let dials = Dials {
            cut_prior: prior,
            ..base.clone()
        };
        arms.push((format!("phase 1 weighs {prior}"), dials));
    }
    for n in [5, 10, 15, 20, 30] {
        let dials = Dials {
            cut_spares: n,
            ..base.clone()
        };
        arms.push((format!("phase 1's best {n} spared"), dials));
    }
    let mut tallies = vec![Tally::default(); arms.len()];
    for path in dumps(folder)? {
        let dump = Dump::decode(&fs::read(&path)?)?;
        let at: HashMap<&str, u32> = dump
            .files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i as u32))
            .collect();
        for q in &dump.questions {
            let Some(&i) = steps.get(q.id.as_str()) else {
                continue;
            };
            let asked = &set.asked[i];
            let here = |files: &BTreeSet<u32>| -> BTreeSet<u32> {
                files
                    .iter()
                    .filter_map(|&f| at.get(set.files[f as usize].as_str()).copied())
                    .collect()
            };
            let (needed, used) = (here(&asked.needed), here(&attended[asked.step]));
            let mut plain = 0usize;
            let mut deep: BTreeSet<u32> = BTreeSet::new();
            for (n, ((_, dials), t)) in arms.iter().zip(&mut tallies).enumerate() {
                let p = place(&dump, q, dials);
                let held: BTreeSet<u32> = p.placed.iter().copied().collect();
                let got = needed.intersection(&held).count();
                let of_used: BTreeSet<u32> = p
                    .placed
                    .iter()
                    .zip(&p.sections)
                    .filter(|(f, _)| used.contains(f))
                    .flat_map(|(_, s)| s.iter().copied())
                    .collect();
                if n == 0 {
                    plain = got;
                    deep = of_used.clone();
                }
                t.deep += deep.len();
                t.kept_deep += deep.intersection(&of_used).count();
                t.asked += 1;
                t.needed += needed.len();
                t.placed_needed += got;
                t.attended += used.len();
                t.placed_attended += used.intersection(&held).count();
                t.files += p.placed.len();
                t.sections += p.sections.iter().map(Vec::len).sum::<usize>();
                t.tokens += p
                    .sections
                    .iter()
                    .flatten()
                    .map(|&s| dump.sections[s as usize].tokens as usize)
                    .sum::<usize>();
                let by = t.by.entry(set.steps[asked.step].conversation).or_default();
                by.0 += got as f64 - plain as f64;
                by.1 += needed.len() as f64;
            }
        }
    }
    println!(
        "\n{:26} {:>16} {:>13} {:>16} {:>15} {:>6} {:>9} {:>8}",
        "the cut",
        "needed placed",
        "over it",
        "attended placed",
        "their sections",
        "files",
        "sections",
        "tokens"
    );
    for ((name, ..), t) in arms.iter().zip(&tallies) {
        let share = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
        let (n, total) = (t.by.len() as f64, t.needed.max(1) as f64);
        let over = t.by.values().map(|b| b.0).sum::<f64>() / total;
        let spread: f64 = t.by.values().map(|b| (b.0 - over * b.1).powi(2)).sum();
        let error = (spread * n / (n - 1.0).max(1.0)).sqrt() / total;
        let each = |x: usize| x as f64 / t.asked.max(1) as f64;
        println!(
            "{name:26} {:4}/{:4} {:4.1}% {:+5.1} ± {:3.1}  {:4}/{:4} {:4.1}% {:4}/{:4} {:4.1}% {:6.1} {:9.1} {:8.0}",
            t.placed_needed,
            t.needed,
            share(t.placed_needed, t.needed),
            100.0 * over,
            100.0 * error,
            t.placed_attended,
            t.attended,
            share(t.placed_attended, t.attended),
            t.kept_deep,
            t.deep,
            share(t.kept_deep, t.deep),
            each(t.files),
            each(t.sections),
            each(t.tokens),
        );
    }
    Ok(())
}
