//! What selection places for one question under a set of [`Dials`], from its
//! data ([`super::formulas`] over a [`QuestionDump`]): the shortlist, the files
//! the cut keeps, their forward order, and the sections placed in the budget,
//! each file in turn giving its best section not yet placed. The files phase 3
//! reads ([`phase3_files`]) are the ones that placement reads forward scores
//! of, computed by the same cut.

use std::collections::BTreeMap;

use super::attn::Attn;
use super::dials::Dials;
use super::dump::{Dump, QuestionDump, SectionAttn};
use super::exact::{joined_scores, FileExact};
use super::formulas::{
    best_first, cut, cut_scores, file_locks, fill_sections, forward_scores, layer_heads,
    lock_first, order_scores, reverse_scores, TypeCaps,
};
use crate::provenance::sig_v2::SIG_LAYERS;

/// One question's placement, every list of files as indices into
/// [`Dump::files`].
#[derive(Debug, Clone, PartialEq)]
pub struct Placement {
    /// Phase 1's best files, best first.
    pub shortlist: Vec<u32>,
    /// Those phase 2's cut keeps, in shortlist order.
    pub kept: Vec<u32>,
    /// The placing order: phase 1's reserved best, then the kept files in
    /// phase 3's order.
    pub order: Vec<u32>,
    /// The files a section of which is placed in the budget, in placing
    /// order ([`fill_sections`]).
    pub placed: Vec<u32>,
    /// Each placed file's placed sections, indices into [`Dump::sections`]
    /// in pool order: all of them for a file placed whole.
    pub sections: Vec<Vec<u32>>,
    /// Every section phase 3 scored, with its forward score: the files in
    /// placing order, each file's sections best first — what a calibration
    /// run's record keeps as its hits (`docs/calibration_experience.md` §2.1).
    pub ranked: Vec<(u32, f32)>,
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

/// One question's phase-2 cut: phase 1's shortlist, every shortlisted file's
/// cut score, and the shortlist positions the cut keeps.
struct Cut {
    shortlist: Vec<u32>,
    z: Vec<f32>,
    kept_at: Vec<usize>,
}

/// The cut under `dials` of a question locked `locks`, its exact matches
/// `exact` and its reverse summaries `reverse`.
fn phase2_cut(
    dump: &Dump,
    locks: &[u32],
    exact: &[FileExact],
    reverse: &[SectionAttn],
    dials: &Dials,
) -> Cut {
    let nh = dump.n_kv_head as usize;
    let (shortlist, prior): (Vec<u32>, Vec<f32>) =
        shortlist_scores(dump, locks, exact, dials.exact_weight, dials.shortlist)
            .into_iter()
            .map(|(f, s)| (f, s as f32))
            .unzip();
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
    let kept_at = cut(&z, dials.cut_tau);
    Cut {
        shortlist,
        z,
        kept_at,
    }
}

/// The files phase 3 reads for a question under `dials`, ascending: those
/// phase 2's cut keeps and phase 1's best [`Dials::lock_reserve`] — every file
/// [`place`] reads a forward score of, and no other.
pub fn phase3_files(
    dump: &Dump,
    locks: &[u32],
    exact: &[FileExact],
    reverse: &[SectionAttn],
    dials: &Dials,
) -> Vec<u32> {
    let c = phase2_cut(dump, locks, exact, reverse, dials);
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

/// What selection places for `q` under `dials`. A shortlist longer than the
/// one the dump was read for reads no phase-2 or phase-3 data for the files
/// past it, and a file phase 3 did not read ([`phase3_files`] under the
/// dials it was read for) reads no forward score.
pub fn place(dump: &Dump, q: &QuestionDump, dials: &Dials) -> Placement {
    let nh = dump.n_kv_head as usize;
    let Cut {
        shortlist,
        z,
        kept_at,
    } = phase2_cut(dump, &q.locks, &q.exact, &q.reverse, dials);
    let kept: Vec<u32> = kept_at.iter().map(|&i| shortlist[i]).collect();

    let forward = by_file(dump, &q.forward);
    let lhs = layer_heads(&dials.forward_layers, nh);
    let merged: Vec<Attn> = kept
        .iter()
        .map(|f| {
            // A file phase 3 did not read stands as nothing attended at
            // every layer-head a summary holds, so it reads no forward score
            // at any temperature and is ordered last.
            let sections = forward.get(f).cloned().unwrap_or_default();
            let mut m = Attn::empty(
                q.tokens as usize,
                sections.first().map_or(SIG_LAYERS * nh, |s| s.lh),
            );
            for s in sections {
                m.merge(s);
            }
            m
        })
        .collect();
    let refs: Vec<&Attn> = merged.iter().collect();
    let all_tokens = file_tokens(dump);
    let ln_tokens: Vec<f32> = kept
        .iter()
        .map(|&f| (all_tokens[f as usize].max(1) as f32).ln())
        .collect();
    let kept_cut: Vec<f32> = kept_at.iter().map(|&i| z[i]).collect();
    let scores = order_scores(
        &forward_scores(&refs, dials.forward_temp, &lhs, dials.forward_agg),
        &kept_cut,
        &ln_tokens,
        dials.order_prior,
        dials.order_size,
    );
    let forward_at: Vec<usize> = best_first(&scores)
        .into_iter()
        .map(|i| kept_at[i])
        .collect();
    let order: Vec<u32> = lock_first(&forward_at, dials.lock_reserve, shortlist.len())
        .into_iter()
        .map(|i| shortlist[i])
        .collect();
    // Each placing-order file's pool sections with their own forward
    // scores, by which each file gives its best section a round.
    let pool = file_sections(dump);
    let fwd_of: BTreeMap<u32, &Attn> = q.forward.iter().map(|s| (s.section, &s.attn)).collect();
    let per_file: Vec<Vec<(usize, f32)>> = order
        .iter()
        .map(|&f| {
            let ids = &pool[f as usize];
            let attn: Vec<Option<&Attn>> = ids.iter().map(|s| fwd_of.get(s).copied()).collect();
            let read: Vec<&Attn> = attn.iter().flatten().copied().collect();
            let mut scores =
                forward_scores(&read, dials.forward_temp, &lhs, dials.forward_agg).into_iter();
            ids.iter()
                .zip(&attn)
                .map(|(&s, a)| {
                    let score = match a {
                        Some(_) => scores.next().unwrap_or(f32::MIN),
                        None => f32::MIN,
                    };
                    (dump.sections[s as usize].tokens as usize, score)
                })
                .collect()
        })
        .collect();
    let ranked = ranked_sections(&order, &pool, &per_file);
    let ranks: Vec<usize> = (0..order.len()).collect();
    let lane: Vec<Option<usize>> = order.iter().map(|&f| dump.type_of(f)).collect();
    let tokens = type_tokens(dump, dials.budget);
    let caps = TypeCaps {
        lane: &lane,
        tokens: &tokens,
    };
    let (placed, sections) = fill_sections(&ranks, &per_file, dials.budget, caps)
        .into_iter()
        .map(|(i, part)| {
            let f = order[i];
            (f, part.into_iter().map(|j| pool[f as usize][j]).collect())
        })
        .unzip();
    Placement {
        shortlist,
        kept,
        order,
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
    use crate::provenance::three_phase::dump::{PoolSection, SectionAttn, UNTYPED};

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
    /// 0 for the rest, phase-3 per-key values of 0, 1, 2, 0, 1, 2. The dials
    /// are production's under a budget of 57,344, which the 20,000- and
    /// 40,000-token files do not both fit: what is placed is the order's, not
    /// the production budget's.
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
        let fwd = |s: u32, per_key: f32| SectionAttn {
            section: s,
            attn: summary(
                2,
                6,
                per_key + (dump.sections[s as usize].tokens as f32).ln(),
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
            forward: (0..6).map(|s| fwd(s, s as f32 % 3.0)).collect(),
            placed: Vec::new(),
        };
        let base = Dials {
            budget: 57_344,
            ..Dials::production()
        };
        (dump, q, base)
    }

    /// **A kept file phase 3 did not read stands last, whatever the
    /// temperature**: [`six_files`] with file 1's forward summary left out.
    /// Read in full, as before, the cut keeps files 1 and 2 and production's
    /// order is 1 then 2, file 1 (20,000 tokens) placed and file 2 (40,000)
    /// passed over; on the forward score alone at ×16 the order is 2 then 1
    /// and file 2 is placed. With file 1 unread the cut is the same and file 2
    /// goes first under both settings, so file 2 is placed and file 1, whose
    /// 20,000 tokens no longer fit, is not.
    #[test]
    fn a_kept_file_phase_3_did_not_read_stands_last() {
        let (dump, q, base) = six_files();
        let hardest = Dials {
            forward_temp: 4,
            order_prior: 0.0,
            order_size: 0.0,
            ..base.clone()
        };
        let p = place(&dump, &q, &base);
        assert_eq!(
            (p.kept, p.order, p.placed),
            (vec![1, 2], vec![1, 2], vec![1])
        );
        let p = place(&dump, &q, &hardest);
        assert_eq!(
            (p.kept, p.order, p.placed),
            (vec![1, 2], vec![2, 1], vec![2])
        );

        let unread = QuestionDump {
            forward: q
                .forward
                .iter()
                .filter(|s| s.section != 1)
                .cloned()
                .collect(),
            ..q.clone()
        };
        for dials in [&base, &hardest] {
            let p = place(&dump, &unread, dials);
            assert_eq!(p.kept, vec![1, 2]);
            assert_eq!(p.order, vec![2, 1]);
            assert_eq!(p.placed, vec![2]);
            assert_eq!(p.sections, vec![vec![2]]);
            assert_eq!(p.ranked.iter().map(|r| r.0).collect::<Vec<u32>>(), vec![2]);
        }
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

        // Phase 3 reads the files the cut keeps and the reserve, and no
        // other: placement from their forward data alone is placement from
        // every file's, under each setting above.
        for (dials, files) in [
            (&forward_only, vec![1, 2]),
            (&base, vec![1, 2]),
            (&reserved, vec![1, 2]),
            (&three, vec![0, 1, 2]),
        ] {
            let read = phase3_files(&dump, &q.locks, &q.exact, &q.reverse, dials);
            assert_eq!(read, files);
            let only = QuestionDump {
                forward: q
                    .forward
                    .iter()
                    .filter(|s| read.contains(&dump.sections[s.section as usize].file))
                    .cloned()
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
