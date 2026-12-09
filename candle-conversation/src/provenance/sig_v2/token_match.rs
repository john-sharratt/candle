//! Exact matches of a question's tokens in a section's
//! (`docs/provenance_selection_v2.md` §5.8): the lock's evidence read by
//! token id instead of by signature, so an identifier the signatures fail to
//! lock on can still be found where it is written.
//!
//! [`longest_match`] reads one section against one question. [`SeedIndex`]
//! reads a whole pool against many: a match is seeded only at a question
//! token rare enough to name something, then grown both ways over any tokens,
//! so the common words that would seed a match in every section cost nothing.

use std::collections::HashMap;
use std::mem::swap;
use std::ops::Range;

/// Where a question's tokens appear in a section's, in order: the question
/// rows and the section tokens they match. Empty when nothing matches.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct ExactMatch {
    pub rows: Range<usize>,
    pub tokens: Range<usize>,
}

/// The longest run of `q`'s tokens that `s` holds in the same order, the
/// first of equal length — the earliest question row, then the earliest
/// section token.
pub fn longest_match(q: &[u32], s: &[u32]) -> ExactMatch {
    let mut best = ExactMatch::default();
    // `prev[t]`: the match ending at question row i − 1 and section token t − 1.
    let mut prev = vec![0usize; s.len() + 1];
    let mut cur = vec![0usize; s.len() + 1];
    for (i, &qt) in q.iter().enumerate() {
        for (t, &st) in s.iter().enumerate() {
            cur[t + 1] = if qt == st { prev[t] + 1 } else { 0 };
            let n = cur[t + 1];
            if n > best.rows.len() {
                best = ExactMatch {
                    rows: i + 1 - n..i + 1,
                    tokens: t + 1 - n..t + 1,
                };
            }
        }
        swap(&mut prev, &mut cur);
    }
    best
}

/// Many questions' rare tokens, indexed so a pool is read once for all of
/// them.
pub struct SeedIndex<'a> {
    questions: &'a [Vec<u32>],
    /// Each rare token: the (question, row) pairs holding it.
    seeds: HashMap<u32, Vec<(usize, usize)>>,
}

impl<'a> SeedIndex<'a> {
    /// Index the tokens of `questions` that `rare` admits.
    pub fn new(questions: &'a [Vec<u32>], rare: impl Fn(u32) -> bool) -> Self {
        let mut seeds: HashMap<u32, Vec<(usize, usize)>> = HashMap::new();
        for (qi, q) in questions.iter().enumerate() {
            for (i, &t) in q.iter().enumerate() {
                if rare(t) {
                    seeds.entry(t).or_default().push((qi, i));
                }
            }
        }
        SeedIndex { questions, seeds }
    }

    /// For each question with a seed in `s`, its best match there by
    /// `value` — the sum of `value[question][row]` over the rows a match
    /// covers — and that match: a seed grown both ways while the tokens
    /// agree. `(question, value, match)`, by question.
    pub fn best_matches(&self, s: &[u32], value: &[Vec<f32>]) -> Vec<(usize, f32, ExactMatch)> {
        let mut best: HashMap<usize, (f32, ExactMatch)> = HashMap::new();
        for (p, t) in s.iter().enumerate() {
            let Some(hits) = self.seeds.get(t) else {
                continue;
            };
            for &(qi, i) in hits {
                let q = &self.questions[qi];
                let back = (1..=i.min(p)).take_while(|&k| q[i - k] == s[p - k]).count();
                let fwd = (1..(q.len() - i).min(s.len() - p))
                    .take_while(|&k| q[i + k] == s[p + k])
                    .count();
                let rows = i - back..i + fwd + 1;
                let v: f32 = value[qi][rows.clone()].iter().sum();
                if best.get(&qi).is_none_or(|(b, _)| v > *b) {
                    best.insert(
                        qi,
                        (
                            v,
                            ExactMatch {
                                rows,
                                tokens: p - back..p + fwd + 1,
                            },
                        ),
                    );
                }
            }
        }
        let mut out: Vec<(usize, f32, ExactMatch)> =
            best.into_iter().map(|(q, (v, m))| (q, v, m)).collect();
        out.sort_by_key(|(q, _, _)| *q);
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The longest ordered match is found**, the first of equal length:
    /// question 1 2 3 4 against a section holding 2 3 4 at tokens 3 to 5 and
    /// 1 2 at 0 and 1.
    #[test]
    fn the_longest_ordered_match_is_found() {
        let q = [1, 2, 3, 4];
        let s = [1, 2, 9, 2, 3, 4, 7];
        assert_eq!(
            longest_match(&q, &s),
            ExactMatch {
                rows: 1..4,
                tokens: 3..6
            }
        );
        assert_eq!(longest_match(&q, &[9, 8]), ExactMatch::default());
        // 5 6 and 1 2 tie at two: the earlier question rows win.
        assert_eq!(
            longest_match(&[1, 2, 5, 6], &[5, 6, 1, 2]),
            ExactMatch {
                rows: 0..2,
                tokens: 2..4
            }
        );
    }

    /// **A seed grows both ways over any token**: question 0 is 10 20 30 40
    /// with 30 its only rare token; the section's 20 30 40 grows from the
    /// seed back over 20 and on over 40. Question 1 has no seed in it.
    /// Values are each row's: rows 1 to 3 add to 2 + 3 + 4.
    #[test]
    fn a_seed_grows_both_ways() {
        let questions = vec![vec![10, 20, 30, 40], vec![50, 60]];
        let index = SeedIndex::new(&questions, |t| t == 30 || t == 60);
        let value = vec![vec![1.0, 2.0, 3.0, 4.0], vec![1.0, 1.0]];
        assert_eq!(
            index.best_matches(&[7, 20, 30, 40, 8], &value),
            vec![(
                0,
                9.0,
                ExactMatch {
                    rows: 1..4,
                    tokens: 1..4
                }
            )]
        );
        assert!(index.best_matches(&[10, 20], &value).is_empty());
    }
}
