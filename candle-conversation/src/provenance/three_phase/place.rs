//! What selection places for one question under a set of [`Dials`], from its
//! data ([`super::formulas`] over a [`QuestionDump`]): the shortlist, the files
//! phase 2's cut keeps, those of them phase 3's cut keeps in its order, and the
//! sections placed in the budget, each file in turn giving its best section not
//! yet placed. The files phase 3 reads ([`phase3_files`]) are the ones that
//! placement reads index scores of, computed by the same cut.

use std::collections::{BTreeMap, BTreeSet};

use super::attn::Attn;
use super::dials::Dials;
use super::dump::{Dump, QuestionDump, SectionAttn};
use super::exact::{joined_scores, FileExact};
use super::formulas::{
    best_first, cut, cut_scores, file_locks, fill_sections, index_scores, layer_heads, lock_first,
    order_scores, reverse_scores, TypeCaps,
};
use super::index_reading::IndexReading;

/// One question's placement, every list of files as indices into
/// [`Dump::files`].
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// Phase 1's best files, best first.
    pub shortlist: Vec<u32>,
    /// Those phase 2's cut keeps, in shortlist order.
    pub kept: Vec<u32>,
    /// The placing order: phase 1's reserved best, then the kept files phase
    /// 3's cut keeps, in its order.
    pub order: Vec<u32>,
    /// The files a section of which is placed in the budget, in placing
    /// order ([`fill_sections`]).
    pub placed: Vec<u32>,
    /// Each placed file's placed sections, indices into [`Dump::sections`]
    /// in pool order: all of them for a file placed whole.
    pub sections: Vec<Vec<u32>>,
    /// Every section phase 3 read, with its index score: the files in
    /// placing order, each file's sections best first — what a calibration
    /// run's record keeps as its hits (`docs/calibration_experience.md` §2.1).
    pub ranked: Vec<(u32, f32)>,
    /// The placed files the pool spared the cut: those stored conversations
    /// found.
    pub spared: Vec<u32>,
}

/// `order`'s files' sections with their phase-3 scores, `per_file[i]` the
/// `(tokens, score)` of `pool[order[i]]`'s sections: files in placing order,
/// each file's scored sections best first, unscored ones left out.
fn ranked_sections(
    order: &[u32],
    pool: &[Vec<u32>],
    per_file: &[Vec<(usize, f32)>],
) -> Vec<(u32, f32)> {
    let mut out = Vec::new();
    for (&f, scored) in order.iter().zip(per_file) {
        let mut file: Vec<(u32, f32)> = pool[f as usize]
            .iter()
            .zip(scored)
            .filter(|(_, &(_, score))| score > f32::MIN)
            .map(|(&s, &(_, score))| (s, score))
            .collect();
        file.sort_by(|a, b| b.1.total_cmp(&a.1));
        out.extend(file);
    }
    out
}

/// Phase 1's best `n` files, best first: its candidates (`exact`) ranked by
/// their files' locks — each pool section's in `locks` — and their exact
/// values weighted `weight` ([`joined_scores`]).
pub fn shortlist(
    dump: &Dump,
    locks: &[u32],
    exact: &[FileExact],
    weight: f64,
    n: usize,
) -> Vec<u32> {
    shortlist_scores(dump, locks, exact, weight, n)
        .into_iter()
        .map(|(f, _)| f)
        .collect()
}

/// [`shortlist`] with each file's joined score ([`joined_scores`]).
pub fn shortlist_scores(
    dump: &Dump,
    locks: &[u32],
    exact: &[FileExact],
    weight: f64,
    n: usize,
) -> Vec<(u32, f64)> {
    let section_file: Vec<u32> = dump.sections.iter().map(|s| s.file).collect();
    let files = file_locks(locks, &section_file, dump.files.len());
    let mut order = joined_scores(&files, exact, weight);
    order.truncate(n);
    order
}

/// The most of a budget of `budget` tokens each of `dump`'s types may hold.
pub fn type_tokens(dump: &Dump, budget: usize) -> Vec<usize> {
    dump.types
        .iter()
        .map(|&per_mille| budget * per_mille as usize / 1000)
        .collect()
}

/// Each file's tokens: its pool sections' summed.
pub fn file_tokens(dump: &Dump) -> Vec<usize> {
    let mut out = vec![0usize; dump.files.len()];
    for s in &dump.sections {
        out[s.file as usize] += s.tokens as usize;
    }
    out
}

/// `summaries`' sections grouped by file: file index → its sections'
/// summaries.
pub fn by_file<'a>(dump: &Dump, summaries: &'a [SectionAttn]) -> BTreeMap<u32, Vec<&'a Attn>> {
    let mut out: BTreeMap<u32, Vec<&Attn>> = BTreeMap::new();
    for s in summaries {
        out.entry(dump.sections[s.section as usize].file)
            .or_default()
            .push(&s.attn);
    }
    out
}

/// The files phases 2 and 3 choose among for one question.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Pool {
    /// Each file with its score going in, best first.
    pub files: Vec<(u32, f32)>,
    /// Files the cut keeps whatever phase 2 reads of them: found through stored
    /// conversations, they do not resemble the question phase 2 reads them by
    /// (`docs/conversation_experience.md` §8.4).
    pub spared: BTreeSet<u32>,
}

impl Pool {
    /// Phase 1's shortlist under `dials`.
    pub fn phase1(dump: &Dump, locks: &[u32], exact: &[FileExact], dials: &Dials) -> Self {
        Self {
            files: shortlist_scores(dump, locks, exact, dials.exact_weight, dials.shortlist)
                .into_iter()
                .map(|(f, s)| (f, s as f32))
                .collect(),
            spared: BTreeSet::new(),
        }
    }

    /// `files`, in their order, in place of this pool's: one it held keeps its
    /// score, and one it did not takes the weakest score held, whose place it has.
    /// `spares` keeps those from the cut.
    pub fn reshaped(&self, files: &[u32], spares: bool) -> Self {
        let held: BTreeMap<u32, f32> = self.files.iter().copied().collect();
        let weakest = held.values().copied().fold(f32::INFINITY, f32::min);
        let weakest = if weakest.is_finite() { weakest } else { 0.0 };
        Self {
            files: files
                .iter()
                .map(|f| (*f, held.get(f).copied().unwrap_or(weakest)))
                .collect(),
            spared: match spares {
                true => files
                    .iter()
                    .copied()
                    .filter(|f| !held.contains_key(f))
                    .collect(),
                false => BTreeSet::new(),
            },
        }
    }
}

/// One question's phase-2 cut: its pool, every file's cut score, and the pool
/// positions the cut keeps.
struct Cut {
    shortlist: Vec<u32>,
    z: Vec<f32>,
    kept_at: Vec<usize>,
}

/// The cut under `dials` of a question's `pool`, its reverse summaries
/// `reverse`.
fn phase2_cut(dump: &Dump, pool: &Pool, reverse: &[SectionAttn], dials: &Dials) -> Cut {
    let nh = dump.n_kv_head as usize;
    let (shortlist, prior): (Vec<u32>, Vec<f32>) = pool.files.iter().copied().unzip();
    let reverse = by_file(dump, reverse);
    let files: Vec<Vec<&Attn>> = shortlist
        .iter()
        .map(|f| reverse.get(f).cloned().unwrap_or_default())
        .collect();
    let reverse_lhs = layer_heads(&dials.reverse_layers, nh);
    let z = cut_scores(
        &reverse_scores(&files, dials.reverse_temp, &reverse_lhs),
        &prior,
        dials.cut_prior,
    );
    let mut kept_at = cut(&z, dials.cut_tau);
    kept_at.extend(
        (0..shortlist.len())
            .filter(|&i| i < dials.cut_spares || pool.spared.contains(&shortlist[i])),
    );
    kept_at.sort_unstable();
    kept_at.dedup();
    Cut {
        shortlist,
        z,
        kept_at,
    }
}

/// The files phase 3 reads for a question's `pool` under `dials`, ascending:
/// those phase 2's cut keeps and phase 1's best [`Dials::lock_reserve`] — every file
/// [`place`] reads an index score of, and no other.
pub fn phase3_files(dump: &Dump, pool: &Pool, reverse: &[SectionAttn], dials: &Dials) -> Vec<u32> {
    let c = phase2_cut(dump, pool, reverse, dials);
    let mut files: Vec<u32> = c
        .kept_at
        .iter()
        .map(|&i| c.shortlist[i])
        .chain(c.shortlist.iter().take(dials.lock_reserve).copied())
        .collect();
    files.sort_unstable();
    files.dedup();
    files
}

/// What selection places for `q` under `dials` from phase 1's own shortlist
/// ([`place_from`]). A shortlist longer than the
/// one the dump was read for reads no phase-2 or phase-3 data for the files
/// past it, and a file phase 3 did not read ([`phase3_files`] under the
/// dials it was read for) reads no index score.
pub fn place(dump: &Dump, q: &QuestionDump, dials: &Dials) -> Placement {
    place_from(
        dump,
        q,
        &Pool::phase1(dump, &q.locks, &q.exact, dials),
        dials,
    )
}

/// What selection places for `q` under `dials` from `pool`.
pub fn place_from(dump: &Dump, q: &QuestionDump, pool: &Pool, dials: &Dials) -> Placement {
    let Cut {
        shortlist,
        z,
        kept_at,
    } = phase2_cut(dump, pool, &q.reverse, dials);
    let kept: Vec<u32> = kept_at.iter().map(|&i| shortlist[i]).collect();

    // Each kept file's sections' readings: none for a file phase 3 did not
    // read, which is ordered last.
    let of_section: BTreeMap<u32, IndexReading> =
        q.index.iter().map(|s| (s.section, s.reading)).collect();
    let of_file = file_sections(dump);
    let readings: Vec<Vec<IndexReading>> = kept
        .iter()
        .map(|&f| {
            of_file[f as usize]
                .iter()
                .filter_map(|s| of_section.get(s).copied())
                .collect()
        })
        .collect();
    let all_tokens = file_tokens(dump);
    let ln_tokens: Vec<f32> = kept
        .iter()
        .map(|&f| (all_tokens[f as usize].max(1) as f32).ln())
        .collect();
    let kept_cut: Vec<f32> = kept_at.iter().map(|&i| z[i]).collect();
    let scores = order_scores(
        &index_scores(&readings),
        &kept_cut,
        &ln_tokens,
        dials.order_prior,
        dials.order_size,
    );
    // A question phase 3 read nothing for has only the score phase 2 cut by, and
    // is not cut by it twice.
    let stays = match q.index.is_empty() {
        true => (0..scores.len()).collect(),
        false => cut(&scores, dials.order_tau),
    };
    let index_at: Vec<usize> = best_first(&scores)
        .into_iter()
        .filter(|i| stays.contains(i))
        .map(|i| kept_at[i])
        .collect();
    let order: Vec<u32> = lock_first(&index_at, dials.lock_reserve, shortlist.len())
        .into_iter()
        .map(|i| shortlist[i])
        .collect();
    // Each placing-order file's pool sections with their own index scores, by
    // which each file gives its best section a round.
    let per_file: Vec<Vec<(usize, f32)>> = order
        .iter()
        .map(|&f| {
            of_file[f as usize]
                .iter()
                .map(|s| {
                    let score = of_section
                        .get(s)
                        .map_or(f32::MIN, |r| r.rate().max(f32::MIN));
                    (dump.sections[*s as usize].tokens as usize, score)
                })
                .collect()
        })
        .collect();
    let ranked = ranked_sections(&order, &of_file, &per_file);
    let ranks: Vec<usize> = (0..order.len()).collect();
    let lane: Vec<Option<usize>> = order.iter().map(|&f| dump.type_of(f)).collect();
    let tokens = type_tokens(dump, dials.budget);
    let caps = TypeCaps {
        lane: &lane,
        tokens: &tokens,
    };
    let (placed, sections): (Vec<u32>, Vec<Vec<u32>>) =
        fill_sections(&ranks, &per_file, dials.budget, caps)
            .into_iter()
            .map(|(i, part)| {
                let f = order[i];
                (
                    f,
                    part.into_iter().map(|j| of_file[f as usize][j]).collect(),
                )
            })
            .unzip();
    Placement {
        shortlist,
        kept,
        order,
        spared: placed
            .iter()
            .copied()
            .filter(|f| pool.spared.contains(f))
            .collect(),
        placed,
        sections,
        ranked,
    }
}

/// Each file's pool sections, in pool order.
pub fn file_sections(dump: &Dump) -> Vec<Vec<u32>> {
    let mut out = vec![Vec::new(); dump.files.len()];
    for (s, p) in dump.sections.iter().enumerate() {
        out[p.file as usize].push(s as u32);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::three_phase::attn::TEMPS;
    use crate::provenance::three_phase::dump::{PoolSection, SectionAttn, SectionRead, UNTYPED};

    /// **The ranked sections follow the placing order, each file's best
    /// first**: file 1 before file 0, as placed; within each, by score; an
    /// unscored section is left out.
    #[test]
    fn the_ranked_sections_follow_the_placing_order_best_first() {
        let pool = vec![vec![0, 1], vec![2, 3, 4]];
        let order = [1, 0];
        let per_file = vec![
            vec![(10, 0.2), (10, f32::MIN), (10, 0.9)],
            vec![(10, 0.1), (10, 0.5)],
        ];
        assert_eq!(
            ranked_sections(&order, &pool, &per_file),
            vec![(4, 0.9), (2, 0.2), (1, 0.5), (0, 0.1)]
        );
    }

    /// **A pool reshaped keeps the scores it held**, gives what enters the weakest
    /// of them, and spares it alone when asked to.
    #[test]
    fn a_reshaped_pool_keeps_the_scores_it_held() {
        let pool = Pool {
            files: vec![(4, 2.0), (7, 1.0), (9, -0.5)],
            spared: BTreeSet::new(),
        };
        let spared = pool.reshaped(&[4, 7, 30], true);
        assert_eq!(spared.files, [(4, 2.0), (7, 1.0), (30, -0.5)]);
        assert_eq!(spared.spared, BTreeSet::from([30]));
        assert!(pool.reshaped(&[4, 30], false).spared.is_empty());
        assert_eq!(Pool::default().reshaped(&[3], true).files, [(3, 0.0)]);
    }

    /// A summary of `n` tokens at `lh` layer-heads, every lse `lse`.
    fn summary(n: usize, lh: usize, lse: f32, tokens: usize) -> Attn {
        Attn {
            n,
            lh,
            tokens,
            lse: vec![lse; TEMPS.len() * lh * n],
            max: vec![0.0; lh * n],
        }
    }

    /// Six files of one section each (10, 20,000, 40,000, 10, 10 and 10
    /// tokens) and a question of 2 tokens over 6 layer-heads: locks 5, 7, 6,
    /// 0, 0, 0, no exact match, phase-2 densities of 3 for files 1 and 2 and
    /// 0 for the rest, phase-3 rates of 0, 0.1, 0.2, 0, 0.1, 0.2. The dials
    /// are production's under a budget of 57,344, which the 20,000- and
    /// 40,000-token files do not both fit: what is placed is the order's, not
    /// the production budget's; phase 1 spares none the cut, and phase 3 cuts
    /// none.
    fn six_files() -> (Dump, QuestionDump, Dials) {
        let tokens = [10u32, 20_000, 40_000, 10, 10, 10];
        let dump = Dump {
            n_kv_head: 2,
            head_dim: 256,
            files: (0..6).map(|i| format!("f{i}")).collect(),
            sections: tokens
                .iter()
                .enumerate()
                .map(|(f, &t)| PoolSection {
                    file: f as u32,
                    tokens: t,
                })
                .collect(),
            types: Vec::new(),
            file_types: vec![UNTYPED; 6],
            questions: Vec::new(),
        };
        // Densities (lse − ln tokens) / 4: lse chosen so they read `d`.
        let rev = |s: u32, d: f32| SectionAttn {
            section: s,
            attn: summary(
                2,
                6,
                4.0 * d + (dump.sections[s as usize].tokens as f32).ln(),
                dump.sections[s as usize].tokens as usize,
            ),
        };
        let q = QuestionDump {
            id: "q".into(),
            answers: Vec::new(),
            tokens: 2,
            locks: vec![5, 7, 6, 0, 0, 0],
            exact: (0..6).map(|file| FileExact { file, value: 0.0 }).collect(),
            reverse: (0..6)
                .map(|s| rev(s, if s == 1 || s == 2 { 3.0 } else { 0.0 }))
                .collect(),
            index: (0..6)
                .map(|section| SectionRead {
                    section,
                    reading: IndexReading {
                        hits: section % 3,
                        offered: 10,
                    },
                })
                .collect(),
            placed: Vec::new(),
        };
        let base = Dials {
            budget: 57_344,
            cut_spares: 0,
            order_tau: f32::NEG_INFINITY,
            ..Dials::production()
        };
        (dump, q, base)
    }

    /// **A kept file phase 3 did not read stands last, whatever the
    /// weights**: [`six_files`] with file 1's reading left out. Read in full,
    /// phase 2 keeps files 1 and 2 and production's order is 1 then 2, file 1
    /// (20,000 tokens) placed and file 2 (40,000) passed over; on the index
    /// score alone the order is 2 then 1 and file 2 is placed. With file 1
    /// unread phase 2's cut is the same and file 2 goes first under both
    /// settings, so file 2 is placed and file 1, whose 20,000 tokens no longer
    /// fit, is not.
    #[test]
    fn a_kept_file_phase_3_did_not_read_stands_last() {
        let (dump, q, base) = six_files();
        let index_only = Dials {
            order_prior: 0.0,
            order_size: 0.0,
            ..base.clone()
        };
        let p = place(&dump, &q, &base);
        assert_eq!(
            (p.kept, p.order, p.placed),
            (vec![1, 2], vec![1, 2], vec![1])
        );
        let p = place(&dump, &q, &index_only);
        assert_eq!(
            (p.kept, p.order, p.placed),
            (vec![1, 2], vec![2, 1], vec![2])
        );

        let unread = QuestionDump {
            index: q.index.iter().filter(|s| s.section != 1).copied().collect(),
            ..q.clone()
        };
        for dials in [&base, &index_only] {
            let p = place(&dump, &unread, dials);
            assert_eq!(p.kept, vec![1, 2]);
            assert_eq!(p.order, vec![2, 1]);
            assert_eq!(p.placed, vec![2]);
            assert_eq!(p.sections, vec![vec![2]]);
            assert_eq!(p.ranked.iter().map(|r| r.0).collect::<Vec<u32>>(), vec![2]);
        }
    }

    /// **Phase 3 cuts on its own score**: of [`six_files`]' two kept files,
    /// read by the index alone file 2 stands a spread above their mean and file
    /// 1 a spread below, so a cut at the mean leaves file 2; joined with the cut
    /// score and the size they stand level, and both stay. A file phase 3 did
    /// not read is cut. A question it read nothing for keeps every file, the one
    /// its cut score and size favour first.
    #[test]
    fn phase_3_cuts_on_its_own_score() {
        let (dump, q, base) = six_files();
        let cuts = Dials {
            order_tau: 0.0,
            ..base
        };
        let index_only = Dials {
            order_prior: 0.0,
            order_size: 0.0,
            ..cuts.clone()
        };
        let p = place(&dump, &q, &index_only);
        assert_eq!((p.kept, p.order), (vec![1, 2], vec![2]));
        assert_eq!(place(&dump, &q, &cuts).order, vec![1, 2]);
        let read = |keep: fn(&SectionRead) -> bool| QuestionDump {
            index: q.index.iter().filter(|s| keep(s)).copied().collect(),
            ..q.clone()
        };
        assert_eq!(place(&dump, &read(|s| s.section != 1), &cuts).order, [2]);
        assert_eq!(place(&dump, &read(|_| false), &cuts).order, [1, 2]);
    }

    /// **The three phases composed**: six files of one section each, the
    /// question of 2 tokens over 6 layer-heads. Files 3 to 5 have no lock and
    /// are shortlisted last, in file order. Phase 2's densities are 3 for
    /// files 1 and 2 and 0 for the rest: mean 1, spread √2, so those two stand
    /// √2 spreads above; joined with the locks 7, 6, 5, 0, 0, 0 at the
    /// prior's 0.5 they stand at 1.44 and 1.33 and file 0 at −0.26, and the
    /// cut keeps the two. Phase 3 puts file 2 before
    /// file 1, and a budget of 57,344 takes file 2 (40,000 tokens) and passes
    /// over file 1 (20,000). Phase 3 reading only the kept and reserved files
    /// places exactly as reading every file does.
    #[test]
    fn the_three_phases_composed() {
        let (dump, q, base) = six_files();
        let forward_only = Dials {
            lock_reserve: 0,
            order_prior: 0.0,
            order_size: 0.0,
            ..base.clone()
        };
        let p = place(&dump, &q, &forward_only);
        assert_eq!(p.shortlist, vec![1, 2, 0, 3, 4, 5]);
        assert_eq!(p.kept, vec![1, 2]);
        assert_eq!(p.order, vec![2, 1]);
        assert_eq!(p.placed, vec![2]);
        assert_eq!(p.sections, vec![vec![2]]);

        // Phase 3's order joined with the cut score and the size: of the two
        // kept, file 2 reads better forward (+1 standardised), file 1 stood
        // higher in the cut (+1) and is half the size (+1), so at weights
        // 0.5 and 0.5 they tie at 0 and file 1, first in the shortlist, goes
        // first; at size 1 alone file 1 leads outright.
        let p = place(&dump, &q, &base);
        assert_eq!(p.order, vec![1, 2]);
        assert_eq!(p.placed, vec![1]);
        let sized = Dials {
            order_prior: 0.0,
            order_size: 1.0,
            ..base.clone()
        };
        assert_eq!(place(&dump, &q, &sized).order, vec![1, 2]);

        // Phase 1's best two go first: file 1 (20,000 tokens) then file 2
        // (40,000), which no longer fits; file 0, cut by phase 2, is not
        // among them.
        let reserved = Dials {
            lock_reserve: 2,
            ..base.clone()
        };
        let p = place(&dump, &q, &reserved);
        assert_eq!(p.order, vec![1, 2]);
        assert_eq!(p.placed, vec![1]);

        // A reserve of three places file 0 though the cut dropped it.
        let three = Dials {
            lock_reserve: 3,
            ..base.clone()
        };
        let p = place(&dump, &q, &three);
        assert_eq!(p.order, vec![1, 2, 0]);
        assert_eq!(p.placed, vec![1, 0]);

        // Phase 1's best three spared the cut: file 0 is kept beside the two
        // it stood for, and phase 3 orders all three.
        let spares = Dials {
            cut_spares: 3,
            ..base.clone()
        };
        let p = place(&dump, &q, &spares);
        assert_eq!(p.kept, vec![1, 2, 0]);
        assert!(p.placed.contains(&0));
        assert!(p.spared.is_empty());

        // Phase 3 reads the files the cut keeps and the reserve, and no
        // other: placement from their readings alone is placement from
        // every file's, under each setting above.
        for (dials, files) in [
            (&forward_only, vec![1, 2]),
            (&base, vec![1, 2]),
            (&reserved, vec![1, 2]),
            (&three, vec![0, 1, 2]),
            (&spares, vec![0, 1, 2]),
        ] {
            let read = phase3_files(
                &dump,
                &Pool::phase1(&dump, &q.locks, &q.exact, dials),
                &q.reverse,
                dials,
            );
            assert_eq!(read, files);
            let only = QuestionDump {
                index: q
                    .index
                    .iter()
                    .filter(|s| read.contains(&dump.sections[s.section as usize].file))
                    .copied()
                    .collect(),
                ..q.clone()
            };
            assert_eq!(place(&dump, &only, dials), place(&dump, &q, dials));
        }
    }

    /// **The shortlist is the candidates by lock and exact value**: three
    /// files of one section each, locked 10, 0, 5, file 1 alone written
    /// with the question (value 9). At weight 0 the lock orders them; at 2
    /// file 1 leads (`exact::joined_order`); a file no candidate names is
    /// never shortlisted.
    #[test]
    fn the_shortlist_joins_the_exact_value() {
        let dump = Dump {
            n_kv_head: 2,
            head_dim: 256,
            files: (0..4).map(|i| format!("f{i}")).collect(),
            sections: (0..4).map(|f| PoolSection { file: f, tokens: 1 }).collect(),
            types: Vec::new(),
            file_types: vec![UNTYPED; 4],
            questions: Vec::new(),
        };
        let exact: Vec<FileExact> = [0.0, 9.0, 0.0]
            .iter()
            .enumerate()
            .map(|(f, &value)| FileExact {
                file: f as u32,
                value,
            })
            .collect();
        let locks = [10, 0, 5, 20];
        assert_eq!(shortlist(&dump, &locks, &exact, 0.0, 9), vec![0, 2, 1]);
        assert_eq!(shortlist(&dump, &locks, &exact, 2.0, 2), vec![1, 0]);
    }

    /// **A type holds its share of the budget, in whole tokens**: a cap of
    /// 250 per mille of 57,344.
    #[test]
    fn a_type_holds_its_share_of_the_budget() {
        let dump = Dump {
            n_kv_head: 2,
            head_dim: 256,
            files: vec!["f0".into()],
            sections: vec![PoolSection { file: 0, tokens: 1 }],
            types: vec![250],
            file_types: vec![0],
            questions: Vec::new(),
        };
        assert_eq!(type_tokens(&dump, 57_344), vec![14_336]);
    }
}
