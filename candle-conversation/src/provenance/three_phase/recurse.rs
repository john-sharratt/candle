//! Phase 1.5: strong candidates found through stored conversations
//! (`docs/conversation_experience.md` §8).
//!
//! Phase 1 matches words with words, so a file some hops from the question is
//! never a candidate. A stored conversation walked such hops: at each of its
//! windows it stood on some sections and went on to use others. Starting from the
//! stored windows a question resembles, and from the files phase 1 found
//! strongest, the walk is followed: what each window used is a candidate, and the
//! window after it is where to look next. Nothing is decoded.
//!
//! Everything here is arithmetic over the steps and two readings the caller
//! makes: how alike the question is to each step, and how alike the steps are to
//! one another.

use std::collections::{BTreeMap, HashMap, HashSet};

/// One window of a stored conversation. Files are the caller's indices.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Step {
    /// The conversation it is of, and its place in it: the next place is where
    /// the reasoning went.
    pub conversation: u64,
    pub place: u32,
    /// Where the reasoning stood.
    pub stood: Vec<u32>,
    /// What it went on to use.
    pub used: Vec<u32>,
}

/// How far the walk goes and what it counts.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Walk {
    /// Hops at most; none at zero.
    pub hops: usize,
    /// What each hop past the first keeps of its path's strength.
    pub decay: f32,
    /// Paths weaker than this, of the strongest start, are not followed.
    pub floor: f32,
    /// Steps each probe is matched with.
    pub matches: usize,
    /// Start from the steps that resemble the question.
    pub by_words: bool,
    /// Start from the steps that stood on phase 1's strongest files.
    pub by_files: bool,
    /// At each hop, look for steps that resemble the one reached, beside going
    /// on along its own conversation.
    pub rematch: bool,
}

/// A candidate and what brought it.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Found {
    pub file: u32,
    /// Its paths' strengths summed by conversation, over the root of how many
    /// steps used it.
    pub score: f32,
    /// The hop its strongest path found it at, from one.
    pub hop: usize,
    /// The step whose reasoning used it there.
    pub by: usize,
    /// Conversations that agree on it.
    pub agree: usize,
}

/// The steps a walk may draw on, indexed.
pub struct Steps<'a> {
    steps: &'a [Step],
    next: HashMap<(u64, u32), usize>,
    standing: HashMap<u32, Vec<usize>>,
    users: HashMap<u32, usize>,
}

impl<'a> Steps<'a> {
    /// `steps`, already only those the reader may draw on.
    pub fn new(steps: &'a [Step]) -> Self {
        let mut standing: HashMap<u32, Vec<usize>> = HashMap::new();
        let mut users: HashMap<u32, usize> = HashMap::new();
        for (i, s) in steps.iter().enumerate() {
            for &f in &s.stood {
                standing.entry(f).or_default().push(i);
            }
            for f in s.used.iter().collect::<HashSet<_>>() {
                *users.entry(*f).or_default() += 1;
            }
        }
        Self {
            next: steps
                .iter()
                .enumerate()
                .map(|(i, s)| ((s.conversation, s.place), i))
                .collect(),
            steps,
            standing,
            users,
        }
    }

    /// Follow the walk from a question. `alike[i]` is how alike it is to step
    /// `i`, from 0 to 1; `strong` phase 1's strongest files and their weights;
    /// `between(i, j)` how alike steps `i` and `j` are. Best first.
    pub fn walk(
        &self,
        alike: &[f32],
        strong: &[(u32, f32)],
        between: impl Fn(usize, usize) -> f32,
        dials: &Walk,
    ) -> Vec<Found> {
        let mut front: BTreeMap<usize, f32> = BTreeMap::new();
        if dials.by_words {
            for (i, a) in best(alike.iter().copied().enumerate(), dials.matches) {
                front.insert(i, a);
            }
        }
        if dials.by_files {
            let mut stood: HashMap<usize, f32> = HashMap::new();
            for &(file, weight) in strong {
                for &i in self.standing.get(&file).into_iter().flatten() {
                    *stood.entry(i).or_default() += weight;
                }
            }
            for (i, w) in best(stood.into_iter(), dials.matches) {
                let at = front.entry(i).or_default();
                *at = at.max(w.min(1.0));
            }
        }
        let bar = front.values().copied().fold(0.0, f32::max) * dials.floor;
        let mut seen: HashSet<usize> = HashSet::new();
        // Per file: each conversation's strongest path, and the strongest of all.
        let mut paths: HashMap<u32, (HashMap<u64, f32>, f32, usize, usize)> = HashMap::new();
        for hop in 1..=dials.hops {
            let mut on: BTreeMap<usize, f32> = BTreeMap::new();
            for (&i, &strength) in &front {
                if strength <= 0.0 || strength < bar || !seen.insert(i) {
                    continue;
                }
                let step = &self.steps[i];
                for &f in &step.used {
                    let p = paths.entry(f).or_insert((HashMap::new(), 0.0, hop, i));
                    let own = p.0.entry(step.conversation).or_default();
                    *own = own.max(strength);
                    if strength > p.1 {
                        (p.1, p.2, p.3) = (strength, hop, i);
                    }
                }
                let kept = strength * dials.decay;
                let mut reach = |j: usize, s: f32| {
                    let at = on.entry(j).or_default();
                    *at = at.max(s);
                };
                let after = self.next.get(&(step.conversation, step.place + 1));
                if let Some(&j) = after {
                    reach(j, kept);
                }
                if dials.rematch {
                    let probe = after.copied().unwrap_or(i);
                    let near = (0..self.steps.len())
                        .filter(|j| *j != probe && !seen.contains(j))
                        .map(|j| (j, between(probe, j)));
                    for (j, a) in best(near, dials.matches) {
                        reach(j, kept * a);
                    }
                }
            }
            front = on;
        }
        let mut out: Vec<Found> = paths
            .into_iter()
            .map(|(file, (by_conversation, _, hop, by))| {
                // Summed in one order, so equal walks score to the same bit.
                let mut each: Vec<f32> = by_conversation.values().copied().collect();
                each.sort_by(f32::total_cmp);
                Found {
                    file,
                    score: each.iter().sum::<f32>() / (self.users[&file] as f32).sqrt(),
                    hop,
                    by,
                    agree: each.len(),
                }
            })
            .collect();
        out.sort_by(|a, b| b.score.total_cmp(&a.score).then(a.file.cmp(&b.file)));
        out
    }
}

/// The `most` highest of `scored` above zero, highest first.
fn best(scored: impl Iterator<Item = (usize, f32)>, most: usize) -> Vec<(usize, f32)> {
    let mut v: Vec<(usize, f32)> = scored.filter(|&(_, s)| s > 0.0).collect();
    v.sort_by(|a, b| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0)));
    v.truncate(most);
    v
}

/// Who gives way to what the walk found.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Swap {
    /// The pool's first files, never dropped.
    pub head: usize,
    /// Files replaced at most.
    pub most: usize,
    /// How much better a candidate's chance of being needed must be.
    pub margin: f32,
}

/// `pool`, phase 1's files best first, with the best of `found` in the places of
/// its weakest. `direct(rank)` and `indirect(score)` are how often a file at that
/// rank, or found at that score, turned out to be needed. A file of the pool the
/// walk also found is not dropped, and moves up to the head's end. The length
/// stays `pool`'s.
pub fn swapped(
    pool: &[u32],
    found: &[Found],
    direct: impl Fn(usize) -> f32,
    indirect: impl Fn(f32) -> f32,
    dials: &Swap,
) -> Vec<u32> {
    let head = dials.head.min(pool.len());
    let ways: HashMap<u32, f32> = found.iter().map(|f| (f.file, f.score)).collect();
    let (mut both, mut rest): (Vec<u32>, Vec<(u32, f32)>) = (Vec::new(), Vec::new());
    for (rank, &f) in pool.iter().enumerate().skip(head) {
        match ways.contains_key(&f) {
            true => both.push(f),
            false => rest.push((f, direct(rank))),
        }
    }
    both.sort_by(|a, b| ways[b].total_cmp(&ways[a]).then(a.cmp(b)));
    let held: HashSet<u32> = pool.iter().copied().collect();
    let mut entering: Vec<u32> = Vec::new();
    for f in found.iter().filter(|f| !held.contains(&f.file)) {
        let Some(&(_, weakest)) = rest.last() else {
            break;
        };
        if entering.len() >= dials.most || indirect(f.score) < weakest + dials.margin {
            break;
        }
        rest.pop();
        entering.push(f.file);
    }
    pool[..head]
        .iter()
        .copied()
        .chain(both)
        .chain(entering)
        .chain(rest.into_iter().map(|(f, _)| f))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn step(conversation: u64, place: u32, stood: &[u32], used: &[u32]) -> Step {
        Step {
            conversation,
            place,
            stood: stood.to_vec(),
            used: used.to_vec(),
        }
    }

    const WALK: Walk = Walk {
        hops: 3,
        decay: 0.5,
        floor: 0.0,
        matches: 4,
        by_words: true,
        by_files: false,
        rematch: false,
    };

    fn files(found: &[Found]) -> Vec<(u32, f32, usize)> {
        found.iter().map(|f| (f.file, f.score, f.hop)).collect()
    }

    /// **The walk follows a conversation on**: matched at its first window, what
    /// each later one used is found, half as strong a hop, and no further than
    /// the hops allowed.
    #[test]
    fn the_walk_follows_a_conversation_on() {
        let steps = [
            step(1, 0, &[1], &[10]),
            step(1, 1, &[10], &[11]),
            step(1, 2, &[11], &[12]),
        ];
        let s = Steps::new(&steps);
        let alike = [0.8, 0.0, 0.0];
        let found = s.walk(&alike, &[], |_, _| 0.0, &WALK);
        assert_eq!(files(&found), [(10, 0.8, 1), (11, 0.4, 2), (12, 0.2, 3)]);
        assert_eq!(found[1].by, 1);
        let two = s.walk(&alike, &[], |_, _| 0.0, &Walk { hops: 2, ..WALK });
        assert_eq!(files(&two), [(10, 0.8, 1), (11, 0.4, 2)]);
        let none = s.walk(&alike, &[], |_, _| 0.0, &Walk { hops: 0, ..WALK });
        assert!(none.is_empty());
        let floored = s.walk(&alike, &[], |_, _| 0.0, &Walk { floor: 0.6, ..WALK });
        assert_eq!(files(&floored), [(10, 0.8, 1)]);
    }

    /// **From files as from words**: phase 1's strong file is one a step stood
    /// on, and what that step used is found with no window resembling the
    /// question.
    #[test]
    fn the_walk_starts_from_strong_files() {
        let steps = [step(1, 0, &[1, 2], &[10]), step(2, 0, &[3], &[20])];
        let s = Steps::new(&steps);
        let by_files = Walk {
            by_words: false,
            by_files: true,
            ..WALK
        };
        let found = s.walk(&[0.0, 0.9], &[(2, 0.6)], |_, _| 0.0, &by_files);
        assert_eq!(files(&found), [(10, 0.6, 1)]);
    }

    /// **A hop crosses to another conversation where the reasoning is alike**,
    /// and a circle of likeness ends.
    #[test]
    fn a_hop_crosses_where_the_reasoning_is_alike() {
        let steps = [step(1, 0, &[1], &[10]), step(2, 0, &[5], &[20])];
        let s = Steps::new(&steps);
        let crossing = Walk {
            rematch: true,
            ..WALK
        };
        let found = s.walk(&[1.0, 0.0], &[], |_, _| 0.8, &crossing);
        assert_eq!(files(&found), [(10, 1.0, 1), (20, 0.4, 2)]);
    }

    /// **Agreement counts by conversation**: two that used 10 outscore one that
    /// used 11 twice; and a file many steps used is damped by their number.
    #[test]
    fn agreement_counts_by_conversation() {
        let steps = [
            step(1, 0, &[], &[10]),
            step(2, 0, &[], &[10]),
            step(3, 0, &[], &[11]),
            step(3, 5, &[], &[11]),
        ];
        let s = Steps::new(&steps);
        let found = s.walk(&[0.5; 4], &[], |_, _| 0.0, &WALK);
        let root = 2f32.sqrt();
        assert_eq!(files(&found), [(10, 1.0 / root, 1), (11, 0.5 / root, 1)]);
        assert_eq!((found[0].agree, found[1].agree), (2, 1));
    }

    fn found(file: u32, score: f32) -> Found {
        Found {
            file,
            score,
            hop: 1,
            by: 0,
            agree: 1,
        }
    }

    /// **The weakest give way to the strongest found, the head never**, one found
    /// both ways moves up, and the pool keeps its size.
    #[test]
    fn the_weakest_give_way() {
        let pool = [1, 2, 3, 4, 5, 6];
        let direct = |rank: usize| 0.6 - 0.1 * rank as f32;
        let swap = Swap {
            head: 2,
            most: 2,
            margin: 0.0,
        };
        let f = [found(9, 0.5), found(5, 0.4), found(8, 0.3), found(7, 0.25)];
        assert_eq!(swapped(&pool, &f, direct, |s| s, &swap), [1, 2, 5, 9, 8, 3]);
        let one = Swap { most: 1, ..swap };
        assert_eq!(swapped(&pool, &f, direct, |s| s, &one), [1, 2, 5, 9, 3, 4]);
        let wide = Swap {
            margin: 0.45,
            ..swap
        };
        assert_eq!(swapped(&pool, &f, direct, |s| s, &wide), [1, 2, 5, 3, 4, 6]);
        let all_head = Swap { head: 9, ..swap };
        assert_eq!(swapped(&pool, &f, direct, |s| s, &all_head), pool);
        assert_eq!(swapped(&pool, &[], direct, |s| s, &swap), pool);
    }
}
