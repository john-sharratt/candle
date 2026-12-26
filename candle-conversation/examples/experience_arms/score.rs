//! One arm over a set: how much of what was needed is placed once the files it
//! finds are placed beside the three phases' own. What a walk finds is spared the
//! question's cut, which throws most of it out and which it displaces nothing by
//! skipping (`ceiling`).

use std::collections::{BTreeMap, BTreeSet, HashSet};
use std::fmt;

use candle_conversation::provenance::three_phase::recurse::{Step, Steps, Walk};
use rayon::prelude::*;

use crate::data::{Asked, Set};
use crate::likeness::Matrix;

/// Where an arm finds its files.
#[derive(Clone, Copy)]
enum Kind {
    Floor,
    Walk(Walk),
    /// As many at random from the folders of the files placed.
    Random,
    /// The files most other conversations used: what the stored conversations say
    /// with no matching at all.
    Popular,
    /// Phase 1's own next best.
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
            name: "the three phases".into(),
            kind: Kind::Floor,
            most: 0,
        }
    }

    pub fn walk(from: &str, walk: Walk, most: usize) -> Self {
        Self {
            name: format!(
                "{from} h{}{} d{} r{} k{} m{most}",
                walk.hops,
                if walk.rematch { "+match" } else { "" },
                walk.decay,
                walk.damp,
                walk.matches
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

/// By conversation: the needed files an arm's own finds placed, and how many were
/// needed.
pub type Gains = BTreeMap<u64, (usize, usize)>;

/// An arm's tally, over the questions that needed anything.
pub struct Scored {
    name: String,
    pub most: usize,
    pub gains: Gains,
    /// Points of recall over *popular* of as many files, and their standard error
    /// with a conversation the unit.
    over: Option<(f64, f64)>,
    asked: usize,
    needed: usize,
    held: usize,
    gained: usize,
    /// Files added for them.
    added: usize,
    /// Held and needed, at the openings alone.
    opening: (usize, usize),
}

impl Scored {
    pub const HEADER: &'static str =
        "arm                                      held   of  gained added  right   recall  opening   over popular";

    pub fn net(&self) -> f64 {
        self.held as f64
    }

    /// Read it against `popular`'s gains, question for question.
    pub fn against(&mut self, popular: &Gains) {
        let needed: usize = self.gains.values().map(|g| g.1).sum();
        let conversations = self.gains.len();
        if needed == 0 || conversations < 2 {
            return;
        }
        let each: Vec<(f64, f64)> = self
            .gains
            .iter()
            .map(|(c, g)| (g.0 as f64 - popular[c].0 as f64, g.1 as f64))
            .collect();
        let over = each.iter().map(|e| e.0).sum::<f64>() / needed as f64;
        let spread: f64 = each.iter().map(|(d, n)| (d - over * n).powi(2)).sum();
        let n = conversations as f64;
        let error = (spread * n / (n - 1.0)).sqrt() / needed as f64;
        self.over = Some((100.0 * over, 100.0 * error));
    }
}

impl fmt::Display for Scored {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let share = |(a, b): (usize, usize)| 100.0 * a as f64 / b.max(1) as f64;
        write!(
            f,
            "{:38} {:6} {:4} {:7} {:5} {:5.1}% {:7.1}% {:7.1}%  ({} asked)",
            self.name,
            self.held,
            self.needed,
            self.gained,
            self.added,
            share((self.gained, self.added)),
            share((self.held, self.needed)),
            share(self.opening),
            self.asked
        )?;
        match self.over {
            Some((d, e)) => write!(f, "  {d:+.1} ± {e:.1}"),
            None => Ok(()),
        }
    }
}

fn folder(path: &str) -> &str {
    path.rsplit_once('/').map_or("", |(d, _)| d)
}

/// The files `arm` finds for question `q`, best first, those placed already left
/// out.
fn found(set: &Set, alike: &Matrix, arm: &Arm, q: &Asked) -> Vec<u32> {
    let own = set.steps[q.step].conversation;
    let all: Vec<u32> = match arm.kind {
        Kind::Floor => Vec::new(),
        Kind::Wider => q.ranked.clone(),
        Kind::Random => {
            let near: HashSet<&str> = q
                .placed
                .iter()
                .map(|&f| folder(&set.files[f as usize]))
                .collect();
            let near: Vec<u32> = (0..set.files.len() as u32)
                .filter(|&f| near.contains(folder(&set.files[f as usize])))
                .collect();
            // A stride from a start of the question's own: the same draw every run.
            let step = (near.len() / arm.most.max(1)).max(1);
            near.into_iter().skip(q.step % step).step_by(step).collect()
        }
        Kind::Popular => {
            let mut by: BTreeMap<u32, BTreeSet<u64>> = BTreeMap::new();
            for s in set.steps.iter().filter(|s| s.conversation != own) {
                for &f in &s.used {
                    by.entry(f).or_default().insert(s.conversation);
                }
            }
            let mut by: Vec<(u32, usize)> = by.into_iter().map(|(f, c)| (f, c.len())).collect();
            by.sort_by(|a, b| b.1.cmp(&a.1).then(a.0.cmp(&b.0)));
            by.into_iter().map(|(f, _)| f).collect()
        }
        Kind::Walk(walk) => {
            let kept: Vec<usize> = (0..set.steps.len())
                .filter(|&i| set.steps[i].conversation != own)
                .collect();
            let steps: Vec<Step> = kept.iter().map(|&i| set.steps[i].clone()).collect();
            let near = alike.among(q.step, &kept);
            let strong: Vec<(u32, f32)> = q
                .ranked
                .iter()
                .take(10)
                .enumerate()
                .map(|(r, &f)| (f, 1.0 / (r + 1) as f32))
                .collect();
            Steps::new(&steps)
                .walk(&near, &strong, |a| alike.among(kept[a], &kept), &walk)
                .into_iter()
                .map(|f| f.file)
                .collect()
        }
    };
    all.into_iter()
        .filter(|f| !q.placed.contains(f) && !q.standing.contains(f))
        .take(arm.most)
        .collect()
}

pub fn score(set: &Set, alike: &Matrix, arm: &Arm) -> Scored {
    let each: Vec<(bool, usize, usize, usize, usize)> = set
        .asked
        .par_iter()
        .filter(|q| !q.needed.is_empty())
        .map(|q| {
            let add = found(set, alike, arm, q);
            let held = q.needed.intersection(&q.placed).count();
            let gained = add.iter().filter(|f| q.needed.contains(f)).count();
            (q.opening, q.needed.len(), held + gained, gained, add.len())
        })
        .collect();
    let mut gains = Gains::new();
    for (q, e) in set.asked.iter().filter(|q| !q.needed.is_empty()).zip(&each) {
        let g = gains.entry(set.steps[q.step].conversation).or_default();
        g.0 += e.3;
        g.1 += e.1;
    }
    let sum = |p: &dyn Fn(&(bool, usize, usize, usize, usize)) -> usize| each.iter().map(p).sum();
    Scored {
        name: arm.name.clone(),
        most: arm.most,
        gains,
        over: None,
        asked: each.len(),
        needed: sum(&|e| e.1),
        held: sum(&|e| e.2),
        gained: sum(&|e| e.3),
        added: sum(&|e| e.4),
        opening: (
            sum(&|e| if e.0 { e.2 } else { 0 }),
            sum(&|e| if e.0 { e.1 } else { 0 }),
        ),
    }
}
