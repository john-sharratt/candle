//! The sections of a file that promote together
//! (`docs/placed_section_layout.md` §3.5c): a section that enters brings the
//! part of its file it belongs to — a Markdown heading with its subsections, the
//! rest of an `impl` or `mod` block, a code file's head — so a read of one
//! heading's text is not cut from the rest of that heading.
//!
//! The parts are the file's own structure (`doc-units`), known at ingest: the
//! record carries them as runs of section indices ([`SectionGroups`]). Which run
//! a section brings is decided as it enters ([`SectionGroups::with`]): the
//! largest around it that fits the group cap, an eighth of the readings budget,
//! so a hit never places a whole large file.

use std::collections::BTreeSet;

use serde::{Deserialize, Serialize};

/// The share of the readings budget one group may take: an eighth (≈ 6.5K
/// tokens at a 52K budget).
pub const GROUP_SHARE: usize = 8;

/// A run of a file's sections, by their indices in its record, first to last
/// inclusive: one part of the file.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionRun {
    pub first: u32,
    pub last: u32,
}

impl SectionRun {
    fn holds(&self, i: usize) -> bool {
        self.first as usize <= i && i <= self.last as usize
    }

    fn indices(&self) -> impl Iterator<Item = usize> {
        self.first as usize..=self.last as usize
    }
}

/// The parts of a file that span more than one of its sections.
#[derive(Clone, Debug, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct SectionGroups {
    /// Whether the file's first section is its head — a code file's module
    /// doc, `use` lines and leading types — brought by every later section and
    /// kept while any section of the file is placed.
    pub head: bool,
    /// Every part spanning more than one section — a heading's subtree, an
    /// `impl` or `mod` block — an outer part before the parts inside it.
    pub runs: Vec<SectionRun>,
}

impl SectionGroups {
    /// The sections that enter with section `i` of a file whose sections are
    /// `tokens` long, under `cap` tokens, in line order, `i` among them: the
    /// head, when the file has one, then the largest run around `i` that fits
    /// whole with it. When a run is around `i` but none fits, the sections
    /// next to `i` alone, each that fits. A section over the cap enters alone.
    pub fn with(&self, i: usize, tokens: &[usize], cap: usize) -> Vec<usize> {
        let mut taken: BTreeSet<usize> = BTreeSet::from([i]);
        let mut used = tokens[i];
        let mut take = |j: usize, taken: &mut BTreeSet<usize>| {
            if j < tokens.len() && !taken.contains(&j) && used + tokens[j] <= cap {
                used += tokens[j];
                taken.insert(j);
            }
        };
        if self.head && i != 0 {
            take(0, &mut taken);
        }
        let cost = |run: &SectionRun, taken: &BTreeSet<usize>| -> usize {
            run.indices()
                .filter(|j| !taken.contains(j))
                .map(|j| tokens.get(j).copied().unwrap_or(usize::MAX / 2))
                .sum()
        };
        let around: Vec<&SectionRun> = self
            .runs
            .iter()
            .filter(|r| r.holds(i) && (r.last as usize) < tokens.len())
            .collect();
        if around.is_empty() {
            return taken.into_iter().collect();
        }
        let base = taken.iter().map(|&j| tokens[j]).sum::<usize>();
        let best = around
            .iter()
            .filter(|r| base + cost(r, &taken) <= cap)
            .max_by(|a, b| {
                let size = |r: &SectionRun| r.indices().map(|j| tokens[j]).sum::<usize>();
                size(a).cmp(&size(b)).then(b.first.cmp(&a.first))
            });
        match best {
            Some(run) => {
                for j in run.indices() {
                    take(j, &mut taken);
                }
            }
            None => {
                if i > 0 {
                    take(i - 1, &mut taken);
                }
                take(i + 1, &mut taken);
            }
        }
        taken.into_iter().collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn run(first: u32, last: u32) -> SectionRun {
        SectionRun { first, last }
    }

    /// A Markdown file of six sections: `#` 0-5 holds `##` 1-3 (holding `###`
    /// 2-3) and `##` 4-5.
    fn markdown() -> SectionGroups {
        SectionGroups {
            head: false,
            runs: vec![run(0, 5), run(1, 3), run(2, 3), run(4, 5)],
        }
    }

    /// **The largest heading subtree around the section that fits the cap**:
    /// at 1,000 tokens a section, the whole `#` (6,000) is over a 3,500 cap,
    /// so section 2 brings its `##` 1-3 (3,000) — not only its `###` 2-3; at
    /// 2,500 only the `###` fits; at 7,000 the whole file.
    #[test]
    fn a_section_brings_the_largest_subtree_that_fits() {
        let tokens = [1_000; 6];
        let g = markdown();
        assert_eq!(g.with(2, &tokens, 3_500), vec![1, 2, 3]);
        assert_eq!(g.with(2, &tokens, 2_500), vec![2, 3]);
        assert_eq!(g.with(2, &tokens, 7_000), vec![0, 1, 2, 3, 4, 5]);
        assert_eq!(g.with(5, &tokens, 2_000), vec![4, 5]);
    }

    /// **A run over the cap brings the sections next to the entering one,
    /// each that fits**: under a 2,500 cap, section 2 of a run of four 1,000
    /// sections has room for one beside it, the earlier, 1; under 3,000 for
    /// both.
    #[test]
    fn a_run_over_the_cap_brings_the_neighbours_that_fit() {
        let g = SectionGroups {
            head: false,
            runs: vec![run(0, 3)],
        };
        let tokens = [1_000; 4];
        assert_eq!(g.with(2, &tokens, 2_500), vec![1, 2]);
        assert_eq!(g.with(2, &tokens, 3_000), vec![1, 2, 3]);
        assert_eq!(g.with(0, &tokens, 2_500), vec![0, 1]);
    }

    /// **A code file's head comes with every later section, inside the cap,
    /// and the rest of the `impl` block it is in**: head 0 (500), `impl`
    /// 2-3. Section 3 brings 0 and 2; section 1, in no run, brings 0 alone;
    /// section 0 brings nothing; under a cap that holds section 3 alone, it
    /// enters alone.
    #[test]
    fn a_code_file_brings_its_head_and_its_block() {
        let g = SectionGroups {
            head: true,
            runs: vec![run(2, 3)],
        };
        let tokens = [500, 1_000, 1_000, 1_000];
        assert_eq!(g.with(3, &tokens, 3_000), vec![0, 2, 3]);
        assert_eq!(g.with(1, &tokens, 3_000), vec![0, 1]);
        assert_eq!(g.with(0, &tokens, 3_000), vec![0]);
        assert_eq!(g.with(3, &tokens, 1_000), vec![3]);
        assert_eq!(g.with(3, &tokens, 1_500), vec![0, 3]);
    }

    /// **A section in no run brings nothing**, and a run naming sections the
    /// file no longer has is passed over.
    #[test]
    fn a_section_in_no_run_enters_alone() {
        let g = SectionGroups {
            head: false,
            runs: vec![run(1, 9)],
        };
        assert_eq!(g.with(0, &[100, 100, 100], 10_000), vec![0]);
        assert_eq!(g.with(1, &[100, 100, 100], 10_000), vec![1]);
    }

    /// **The groups round-trip as their JSON.**
    #[test]
    fn groups_round_trip_as_json() {
        let g = SectionGroups {
            head: true,
            runs: vec![run(1, 3)],
        };
        let json = serde_json::to_string(&g).unwrap();
        assert_eq!(json, r#"{"head":true,"runs":[{"first":1,"last":3}]}"#);
        assert_eq!(serde_json::from_str::<SectionGroups>(&json).unwrap(), g);
    }
}
