//! One arm over a set: what its pool gained and lost of what was needed.

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

use candle_conversation::provenance::three_phase::recurse::{
    swapped, Found, Step, Steps, Swap, Walk,
};
use rayon::prelude::*;

use crate::data::{Asked, Set};
use crate::likeness::Matrix;

/// What an arm does to phase 1's pool.
#[derive(Clone, Copy)]
enum Kind {
    Floor,
    Walk(Walk),
    /// The same swaps, of files at random from the folders of the pool's head.
    Random,
    /// The same swaps, of the files most other conversations used: what the
    /// stored conversations say with no matching at all.
    Popular,
    /// Nothing dropped: the pool as much longer.
    Wider,
}

pub struct Arm {
    name: String,
    kind: Kind,
    most: usize,
}

impl Arm {
    pub fn floor() -> Self {
        Self {
            name: "phase 1".into(),
            kind: Kind::Floor,
            most: 0,
        }
    }

    pub fn walk(from: &str, walk: Walk, most: usize) -> Self {
        Self {
            name: format!(
                "{from} h{}{} d{} m{most}",
                walk.hops,
                if walk.rematch { "+match" } else { "" },
                walk.decay
            ),
            kind: Kind::Walk(walk),
            most,
        }
    }

    pub fn random(most: usize) -> Self {
        Self {
            name: format!("random m{most}"),
            kind: Kind::Random,
            most,
        }
    }

    pub fn popular(most: usize) -> Self {
        Self {
            name: format!("popular m{most}"),
            kind: Kind::Popular,
            most,
        }
    }

    pub fn wider(most: usize) -> Self {
        Self {
            name: format!("wider m{most}"),
            kind: Kind::Wider,
            most,
        }
    }
}

/// An arm's tally, over the questions that needed anything.
pub struct Scored {
    name: String,
    asked: usize,
    needed: usize,
    held: usize,
    gained: usize,
    lost: usize,
    /// Held and needed, at the openings alone.
    opening: (usize, usize),
}

impl Scored {
    pub const HEADER: &'static str =
        "arm                              held   of  gained  lost   recall  opening";

    pub fn net(&self) -> f64 {
        self.held as f64
    }
}

impl fmt::Display for Scored {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let share = |(a, b): (usize, usize)| 100.0 * a as f64 / b.max(1) as f64;
        write!(
            f,
            "{:30} {:6} {:4} {:7} {:5} {:7.1}% {:7.1}%  ({} asked)",
            self.name,
            self.held,
            self.needed,
            self.gained,
            self.lost,
            share((self.held, self.needed)),
            share(self.opening),
            self.asked
        )
    }
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

/// The pool `arm` makes of question `q`'s, of `size` files or as many more.
fn pool_of(set: &Set, alike: &Matrix, arm: &Arm, q: &Asked, size: usize) -> Vec<u32> {
    let pool = &q.ranked[..size.min(q.ranked.len())];
    match arm.kind {
        Kind::Floor => pool.to_vec(),
        Kind::Wider => q.ranked[..(size + arm.most).min(q.ranked.len())].to_vec(),
        Kind::Random => {
            let head: HashSet<&str> = pool
                .iter()
                .take(10)
                .map(|&f| folder(&set.files[f as usize]))
                .collect();
            let held: HashSet<u32> = pool.iter().copied().collect();
            let near: Vec<u32> = (0..set.files.len() as u32)
                .filter(|f| !held.contains(f) && head.contains(folder(&set.files[*f as usize])))
                .collect();
            let mut out = pool[..pool.len() - arm.most.min(pool.len())].to_vec();
            // A fixed stride from a start of the question's own: the same draw
            // every run.
            let step = (near.len() / arm.most.max(1)).max(1);
            out.extend(near.iter().skip(q.step % step).step_by(step).take(arm.most));
            out
        }
        Kind::Popular => {
            let own = set.steps[q.step].conversation;
            let mut by: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
            for s in set.steps.iter().filter(|s| s.conversation != own) {
                for &f in &s.used {
                    by.entry(f).or_default().insert(s.conversation);
                }
            }
            let mut found: Vec<Found> = by
                .into_iter()
                .map(|(file, from)| Found {
                    file,
                    score: from.len() as f32,
                    hop: 1,
                    by: 0,
                    agree: from.len(),
                })
                .collect();
            found.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.file.cmp(&b.file)));
            swapped(pool, &found, |_| 0.0, |_| 1.0, &swap(arm.most, size))
        }
        Kind::Walk(walk) => {
            let own = set.steps[q.step].conversation;
            let kept: Vec<usize> = (0..set.steps.len())
                .filter(|&i| set.steps[i].conversation != own)
                .collect();
            let steps: Vec<Step> = kept.iter().map(|&i| set.steps[i].clone()).collect();
            let near: Vec<f32> = kept.iter().map(|&i| alike.at(q.step, i)).collect();
            let strong: Vec<(u32, f32)> = pool
                .iter()
                .take(10)
                .enumerate()
                .map(|(r, &f)| (f, 1.0 / (r + 1) as f32))
                .collect();
            let found =
                Steps::new(&steps).walk(&near, &strong, |a, b| alike.at(kept[a], kept[b]), &walk);
            swapped(pool, &found, |_| 0.0, |_| 1.0, &swap(arm.most, size))
        }
    }
}

/// The swap every arm makes: the pool's first two in five are safe.
fn swap(most: usize, size: usize) -> Swap {
    Swap {
        head: size * 2 / 5,
        most,
        margin: 0.0,
    }
}

pub fn score(set: &Set, alike: &Matrix, arm: &Arm, size: usize) -> Scored {
    let each: Vec<(bool, usize, usize, usize, usize)> = set
        .asked
        .par_iter()
        .filter(|q| !q.needed.is_empty())
        .map(|q| {
            let was: BTreeSet<u32> = q.ranked.iter().take(size).copied().collect();
            let now: BTreeSet<u32> = pool_of(set, alike, arm, q, size).into_iter().collect();
            let count = |p: &dyn Fn(&u32) -> bool| q.needed.iter().filter(|f| p(f)).count();
            (
                q.opening,
                q.needed.len(),
                count(&|f| now.contains(f)),
                count(&|f| now.contains(f) && !was.contains(f)),
                count(&|f| was.contains(f) && !now.contains(f)),
            )
        })
        .collect();
    let sum = |p: &dyn Fn(&(bool, usize, usize, usize, usize)) -> usize| each.iter().map(p).sum();
    Scored {
        name: arm.name.clone(),
        asked: each.len(),
        needed: sum(&|e| e.1),
        held: sum(&|e| e.2),
        gained: sum(&|e| e.3),
        lost: sum(&|e| e.4),
        opening: (
            sum(&|e| if e.0 { e.2 } else { 0 }),
            sum(&|e| if e.0 { e.1 } else { 0 }),
        ),
    }
}
