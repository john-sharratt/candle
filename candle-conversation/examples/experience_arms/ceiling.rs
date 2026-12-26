//! What a perfect phase 1.5 could give, and which way of judging lets it
//! (`docs/conversation_experience.md` §8.6, step 1): the files a window's
//! conversation went on to need, put into its pool in the weakest's places, and
//! how many of them are placed at the end.

use std::collections::{BTreeSet, HashMap};
use std::fs;
use std::path::Path;

use candle_conversation::provenance::three_phase::dials::Dials;
use candle_conversation::provenance::three_phase::dump::Dump;
use candle_conversation::provenance::three_phase::place::{place_from, Pool};

use crate::data::Set;

#[derive(Default)]
struct Tally {
    /// Needed files phase 1's pool held, and of them those placed.
    direct: (usize, usize),
    /// Needed files it did not hold, put in: placed under the question's own cut.
    judged: (usize, usize),
    /// The same, spared the cut.
    spared: usize,
    /// Needed files the pool held that are no longer placed once those are in,
    /// judged and spared.
    displaced: (usize, usize),
    /// Files placed, plain and with those spared.
    placed: (usize, usize),
    asked: usize,
}

pub fn print(set: &Set, dumps: &Path) -> anyhow::Result<()> {
    let dials = Dials::production();
    let needed: HashMap<&str, &BTreeSet<u32>> = set
        .asked
        .iter()
        .map(|a| (set.ids[a.step].as_str(), &a.needed))
        .collect();
    let mut t = Tally::default();
    for entry in fs::read_dir(dumps)? {
        let path = entry?.path();
        if path.extension().is_none_or(|x| x != "tpd") {
            continue;
        }
        let dump = Dump::decode(&fs::read(&path)?)?;
        let at: HashMap<&str, u32> = dump
            .files
            .iter()
            .enumerate()
            .map(|(i, f)| (f.as_str(), i as u32))
            .collect();
        for q in &dump.questions {
            let Some(want) = needed.get(q.id.as_str()) else {
                continue;
            };
            let want: BTreeSet<u32> = want
                .iter()
                .filter_map(|&f| at.get(set.files[f as usize].as_str()).copied())
                .collect();
            if want.is_empty() {
                continue;
            }
            t.asked += 1;
            let pool = Pool::phase1(&dump, &q.locks, &q.exact, &dials);
            let held: BTreeSet<u32> = pool.files.iter().map(|&(f, _)| f).collect();
            let missing: Vec<u32> = want.difference(&held).copied().take(20).collect();
            let placed = |p: &Pool| -> BTreeSet<u32> {
                place_from(&dump, q, p, &dials).placed.into_iter().collect()
            };
            let plain = placed(&pool);
            let mut files: Vec<u32> = pool.files.iter().map(|&(f, _)| f).collect();
            files.truncate(pool.files.len().saturating_sub(missing.len()));
            files.extend(&missing);
            let judged = placed(&pool.reshaped(&files, false));
            let spared = placed(&pool.reshaped(&files, true));
            let of = |s: &BTreeSet<u32>, w: &mut dyn Iterator<Item = &u32>| {
                w.filter(|f| s.contains(f)).count()
            };
            let direct: Vec<u32> = want.intersection(&held).copied().collect();
            t.direct.0 += direct.len();
            t.direct.1 += of(&plain, &mut direct.iter());
            t.judged.0 += missing.len();
            t.judged.1 += of(&judged, &mut missing.iter());
            t.spared += of(&spared, &mut missing.iter());
            let lost = |s: &BTreeSet<u32>| {
                direct
                    .iter()
                    .filter(|f| plain.contains(f) && !s.contains(f))
                    .count()
            };
            t.displaced.0 += lost(&judged);
            t.displaced.1 += lost(&spared);
            t.placed.0 += plain.len();
            t.placed.1 += spared.len();
        }
    }
    let share = |a: usize, b: usize| 100.0 * a as f64 / b.max(1) as f64;
    println!(
        "\nceiling over {} windows, {:.1} files placed each ({:.1} with the needed spared)",
        t.asked,
        t.placed.0 as f64 / t.asked.max(1) as f64,
        t.placed.1 as f64 / t.asked.max(1) as f64,
    );
    println!(
        "  needed, in phase 1's pool:      {:4}, placed {:4} ({:.0}%)",
        t.direct.0,
        t.direct.1,
        share(t.direct.1, t.direct.0)
    );
    println!(
        "  needed, not in it, put in:      {:4}, placed {:4} ({:.0}%) by the question's cut, \
         {:4} ({:.0}%) spared it",
        t.judged.0,
        t.judged.1,
        share(t.judged.1, t.judged.0),
        t.spared,
        share(t.spared, t.judged.0)
    );
    println!(
        "  direct ones lost to them:       {:4} judged, {:4} spared",
        t.displaced.0, t.displaced.1
    );
    Ok(())
}
