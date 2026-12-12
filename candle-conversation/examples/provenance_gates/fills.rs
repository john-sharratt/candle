//! Ways to fill phase 3's budget when a file's sections can be placed apart,
//! swept against one another. Each takes the kept files in placing order —
//! `sections[r]` the r-th file's sections as (tokens, forward score) in line
//! order, `file_score[r]` its order score — and answers each placed file's
//! rank with its placed sections in line order, files in placing order.
//!
//! A section the probe read no forward score for carries `f32::MIN`, and every
//! fill ranks it below every section it has a score for.

use candle_conversation::provenance::three_phase::formulas::{
    best_first, fill_sections, standardised, TypeCaps,
};

/// How a budget is filled from the placing order.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Fill {
    /// Whole files only, in order; a file too large for what is left is
    /// passed over.
    Whole,
    /// Every file that fits whole, in order, then the best sections of each
    /// file passed over that fit what is left.
    WholeFirst,
    /// In order, each file gives its best sections within `cap` tokens; then
    /// what is left takes each file's remaining sections, best first, in
    /// order.
    Cap(usize),
    /// In order, the r-th file gives its best sections within a share of
    /// `limit · (1 − d) · dʳ` tokens; then what is left takes each file's
    /// remaining sections, best first, in order.
    Quota(f32),
    /// In rounds, each file in order gives its best remaining section that
    /// fits, each type of file under its cap, until a round places nothing
    /// (production's `fill_sections`). The other fills hold no type to a cap.
    RoundRobin,
    /// Every section of every file ranked by its forward score plus `w` times
    /// its file's order score, each standardised (the forward over every
    /// section scored, the order over the files), and taken best first while
    /// it fits.
    Global(f32),
}

impl Fill {
    pub fn label(&self) -> String {
        match self {
            Fill::Whole => "whole".into(),
            Fill::WholeFirst => "whole-first".into(),
            Fill::Cap(c) => format!("cap {c}"),
            Fill::Quota(d) => format!("quota {d}"),
            Fill::RoundRobin => "round-robin".into(),
            Fill::Global(w) => format!("global {w}"),
        }
    }
}

/// The sections `fill` places under `limit` tokens, `caps` each type's most
/// for the fill that reads them.
pub fn place(
    fill: Fill,
    sections: &[Vec<(usize, f32)>],
    file_score: &[f32],
    limit: usize,
    caps: TypeCaps<'_>,
) -> Vec<(usize, Vec<usize>)> {
    let ranks: Vec<usize> = (0..sections.len()).collect();
    match fill {
        Fill::Whole => {
            let mut left = limit;
            let mut out = Vec::new();
            for (r, s) in sections.iter().enumerate() {
                let t: usize = s.iter().map(|&(t, _)| t).sum();
                if t <= left {
                    left -= t;
                    out.push((r, (0..s.len()).collect()));
                }
            }
            out
        }
        Fill::WholeFirst => whole_first(sections, limit),
        Fill::Cap(cap) => shares(sections, limit, |_| cap),
        Fill::Quota(d) => shares(sections, limit, |r| {
            (limit as f64 * (1.0 - d as f64) * (d as f64).powi(r as i32)) as usize
        }),
        Fill::RoundRobin => fill_sections(&ranks, sections, limit, caps),
        Fill::Global(w) => global(sections, file_score, w, limit),
    }
}

/// Each file's sections best first.
fn best_of(sections: &[Vec<(usize, f32)>]) -> Vec<Vec<usize>> {
    sections
        .iter()
        .map(|s| best_first(&s.iter().map(|&(_, v)| v).collect::<Vec<f32>>()))
        .collect()
}

/// Each placed file's rank and its taken sections in line order.
fn answer(taken: Vec<Vec<usize>>) -> Vec<(usize, Vec<usize>)> {
    taken
        .into_iter()
        .enumerate()
        .filter(|(_, t)| !t.is_empty())
        .map(|(r, mut t)| {
            t.sort_unstable();
            (r, t)
        })
        .collect()
}

/// In order, the r-th file gives its best sections within `share(r)` tokens
/// and what is left; then what is left takes each file's remaining sections,
/// best first, in order.
fn shares(
    sections: &[Vec<(usize, f32)>],
    limit: usize,
    share: impl Fn(usize) -> usize,
) -> Vec<(usize, Vec<usize>)> {
    let best = best_of(sections);
    let mut taken: Vec<Vec<usize>> = vec![Vec::new(); sections.len()];
    let mut left = limit;
    for (r, s) in sections.iter().enumerate() {
        let mut own = share(r);
        for &i in &best[r] {
            let t = s[i].0;
            if t <= own && t <= left {
                own -= t;
                left -= t;
                taken[r].push(i);
            }
        }
    }
    for (r, s) in sections.iter().enumerate() {
        for &i in &best[r] {
            if !taken[r].contains(&i) && s[i].0 <= left {
                left -= s[i].0;
                taken[r].push(i);
            }
        }
    }
    answer(taken)
}

/// Every file that fits whole in what is left, in order; then each file passed
/// over gives, in order, the best of its sections that fit in what the whole
/// files left.
fn whole_first(sections: &[Vec<(usize, f32)>], limit: usize) -> Vec<(usize, Vec<usize>)> {
    let best = best_of(sections);
    let mut taken: Vec<Vec<usize>> = vec![Vec::new(); sections.len()];
    let mut left = limit;
    for (r, s) in sections.iter().enumerate() {
        let whole: usize = s.iter().map(|&(t, _)| t).sum();
        if whole <= left {
            left -= whole;
            taken[r] = (0..s.len()).collect();
        }
    }
    for (r, s) in sections.iter().enumerate() {
        if !taken[r].is_empty() {
            continue;
        }
        for &i in &best[r] {
            if s[i].0 <= left {
                left -= s[i].0;
                taken[r].push(i);
            }
        }
    }
    answer(taken)
}

/// Every section ranked by its standardised forward score plus `w` times its
/// file's standardised order score, taken best first while it fits.
fn global(
    sections: &[Vec<(usize, f32)>],
    file_score: &[f32],
    w: f32,
    limit: usize,
) -> Vec<(usize, Vec<usize>)> {
    let flat: Vec<(usize, usize)> = sections
        .iter()
        .enumerate()
        .flat_map(|(r, s)| (0..s.len()).map(move |i| (r, i)))
        .collect();
    let scored: Vec<f32> = flat
        .iter()
        .map(|&(r, i)| sections[r][i].1)
        .filter(|&v| v > f32::MIN)
        .collect();
    let z = standardised(&scored);
    let zf = standardised(file_score);
    let mut next = z.iter();
    let combined: Vec<f32> = flat
        .iter()
        .map(|&(r, i)| {
            if sections[r][i].1 > f32::MIN {
                next.next().copied().unwrap_or(0.0) + w * zf[r]
            } else {
                f32::NEG_INFINITY
            }
        })
        .collect();
    let mut taken: Vec<Vec<usize>> = vec![Vec::new(); sections.len()];
    let mut left = limit;
    for k in best_first(&combined) {
        let (r, i) = flat[k];
        if sections[r][i].0 <= left {
            left -= sections[r][i].0;
            taken[r].push(i);
        }
    }
    answer(taken)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// File 0: 30 + 20 tokens, file 1: 40 + 40 + 10, file 2: 5; order scores
    /// 2, 1, 0.
    fn files() -> Vec<Vec<(usize, f32)>> {
        vec![
            vec![(30, 0.1), (20, 0.2)],
            vec![(40, 0.5), (40, 0.9), (10, 0.1)],
            vec![(5, 1.0)],
        ]
    }

    fn at(fill: Fill, limit: usize) -> Vec<(usize, Vec<usize>)> {
        place(fill, &files(), &[2.0, 1.0, 0.0], limit, TypeCaps::NONE)
    }

    /// **Whole files and whole first**: under 60, file 0 (50) and file 2 (5)
    /// go whole and file 1 has nothing that fits the 5 left.
    #[test]
    fn whole_files_take_the_budget_first() {
        assert_eq!(at(Fill::Whole, 60), vec![(0, vec![0, 1]), (2, vec![0])]);
        assert_eq!(
            at(Fill::WholeFirst, 60),
            vec![(0, vec![0, 1]), (2, vec![0])]
        );
        // Under 100 whole first leaves 45 after files 0 and 2, and file 1
        // gives its best section (40) of those.
        assert_eq!(
            at(Fill::WholeFirst, 100),
            vec![(0, vec![0, 1]), (1, vec![1]), (2, vec![0])]
        );
    }

    /// **A cap leaves room for later files**: at 25 a file, file 0 gives its
    /// best (20) but not its 30, file 1 its 10 (both 40s over the cap), file
    /// 2 its 5, leaving 25 — too little for file 0's 30 or a 40.
    #[test]
    fn a_cap_shares_the_budget() {
        assert_eq!(
            at(Fill::Cap(25), 60),
            vec![(0, vec![1]), (1, vec![2]), (2, vec![0])]
        );
        // At 100 the spill takes file 0's 30 into the 65 left, and neither of
        // file 1's 40s fits the 35 that leaves.
        assert_eq!(
            at(Fill::Cap(25), 100),
            vec![(0, vec![0, 1]), (1, vec![2]), (2, vec![0])]
        );
    }

    /// **A geometric quota**: at 0.5 under 60 the shares are 30, 15 and 7 —
    /// file 0 its 20, file 1 its 10, file 2 its 5, as the cap of 25.
    #[test]
    fn a_quota_halves_each_share() {
        assert_eq!(
            at(Fill::Quota(0.5), 60),
            vec![(0, vec![1]), (1, vec![2]), (2, vec![0])]
        );
    }

    /// **Round robin**: under 60 the first round takes file 0's best (20) and
    /// file 1's best (40), leaving nothing for file 2's 5.
    #[test]
    fn round_robin_gives_each_file_its_best_first() {
        assert_eq!(at(Fill::RoundRobin, 60), vec![(0, vec![1]), (1, vec![1])]);
        // Under 70 file 2's 5 fits the 10 left, and the second round has 5
        // left for nothing.
        assert_eq!(
            at(Fill::RoundRobin, 70),
            vec![(0, vec![1]), (1, vec![1]), (2, vec![0])]
        );
    }

    /// **Sections ranked together**: at weight 0 the forward scores alone
    /// take file 2's 1.0 (5), file 1's 0.9 (40) and then only file 1's 10;
    /// at weight 10 the file order dominates: file 0 whole, then file 1's
    /// 10, the only one of its sections that fits.
    #[test]
    fn global_ranks_every_section() {
        assert_eq!(
            at(Fill::Global(0.0), 60),
            vec![(1, vec![1, 2]), (2, vec![0])]
        );
        assert_eq!(
            at(Fill::Global(10.0), 60),
            vec![(0, vec![0, 1]), (1, vec![2])]
        );
    }

    /// **An unread section goes last**: file 1's 0.9 unread, the weight-0
    /// ranking takes file 2's 5, file 1's 0.5 (40), and then file 1's 10.
    #[test]
    fn an_unread_section_ranks_below_every_read_one() {
        let mut s = files();
        s[1][1].1 = f32::MIN;
        assert_eq!(
            place(Fill::Global(0.0), &s, &[2.0, 1.0, 0.0], 60, TypeCaps::NONE),
            vec![(1, vec![0, 2]), (2, vec![0])]
        );
    }
}
