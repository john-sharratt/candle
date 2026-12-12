//! What selection places for one question under a set of [`Dials`], from its
//! data ([`super::formulas`] over a [`QuestionDump`]): the shortlist, the files
//! the cut keeps, their forward order, and the sections placed in the budget,
//! each file in turn giving its best section not yet placed.

use std::collections::BTreeMap;

use super::attn::Attn;
use super::dials::Dials;
use super::dump::{Dump, QuestionDump};
use super::exact::{joined_scores, FileExact};
use super::formulas::{
    best_first, cut, cut_scores, file_locks, fill_sections, forward_scores, layer_heads,
    lock_first, order_scores, reverse_scores, TypeCaps,
};

/// One question's placement, every list of files as indices into
/// [`Dump::files`].
#[derive(Debug, Clone, PartialEq, Eq)]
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
}

/// Phase 1's best files, best first: its candidates (`exact`) ranked by
/// their files' locks — each pool section's in `locks` — and their exact
/// values weighted `weight` ([`joined_scores`]), shortlisted in lanes: the
/// best `n` of no type, and of each type its best `max_share × n`, rounded
/// up ([`Dump::types`]). A burst of one type cannot take the places of the
/// files of no type, nor of another type.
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
    let order = joined_scores(&files, exact, weight);
    let types: Vec<Option<usize>> = order.iter().map(|&(f, _)| dump.type_of(f)).collect();
    lanes(&types, &dump.types, n)
        .into_iter()
        .map(|i| order[i])
        .collect()
}

/// The positions of a ranking, best first, a shortlist of `n` takes in
/// lanes: `types[i]` is position `i`'s type, an index into `per_mille`, or
/// none. The lane of no type takes its best `n`; type `t`'s takes its best
/// `per_mille[t] × n / 1000`, rounded up. In ranking order.
pub fn lanes(types: &[Option<usize>], per_mille: &[u32], n: usize) -> Vec<usize> {
    let places: Vec<usize> = per_mille
        .iter()
        .map(|&p| (p as usize * n).div_ceil(1000))
        .collect();
    let mut typed = vec![0usize; places.len()];
    let mut untyped = 0usize;
    (0..types.len())
        .filter(|&i| {
            let (held, room) = match types[i] {
                Some(t) => (&mut typed[t], places[t]),
                None => (&mut untyped, n),
            };
            *held += 1;
            *held <= room
        })
        .collect()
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
pub fn by_file<'a>(
    dump: &Dump,
    summaries: &'a [super::dump::SectionAttn],
) -> BTreeMap<u32, Vec<&'a Attn>> {
    let mut out: BTreeMap<u32, Vec<&Attn>> = BTreeMap::new();
    for s in summaries {
        out.entry(dump.sections[s.section as usize].file)
            .or_default()
            .push(&s.attn);
    }
    out
}

/// What selection places for `q` under `dials`. A shortlist longer than the
/// one the dump was read for reads no phase-2 or phase-3 data for the files
/// past it.
pub fn place(dump: &Dump, q: &QuestionDump, dials: &Dials) -> Placement {
    let nh = dump.n_kv_head as usize;
    let (shortlist, prior): (Vec<u32>, Vec<f32>) = shortlist_scores(
        dump,
        &q.locks,
        &q.exact,
        dials.exact_weight,
        dials.shortlist,
    )
    .into_iter()
    .map(|(f, s)| (f, s as f32))
    .unzip();
    let reverse = by_file(dump, &q.reverse);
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
    let kept: Vec<u32> = kept_at.iter().map(|&i| shortlist[i]).collect();

    let forward = by_file(dump, &q.forward);
    let lhs = layer_heads(&dials.forward_layers, nh);
    let merged: Vec<Attn> = kept
        .iter()
        .map(|f| {
            let sections = forward.get(f).cloned().unwrap_or_default();
            let mut m = Attn::empty(
                q.tokens as usize,
                sections.first().map_or(lhs.len(), |s| s.lh),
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

    /// **The three phases composed**: six files of one section each, the
    /// question of 2 tokens over 6 layer-heads. Files 3 to 5 have no lock and
    /// are shortlisted last, in file order. Phase 2's densities are 3 for
    /// files 1 and 2 and 0 for the rest: mean 1, spread √2, so those two stand
    /// √2 spreads above; joined with the locks 7, 6, 5, 0, 0, 0 at the
    /// prior's 0.5 they stand at 1.44 and 1.33 and file 0 at −0.26, and the
    /// cut keeps the two. Phase 3 puts file 2 before
    /// file 1, and a budget of 57,344 takes file 2 (40,000 tokens) and passes
    /// over file 1 (20,000).
    #[test]
    fn the_three_phases_composed() {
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
        let forward_only = Dials {
            lock_reserve: 0,
            order_prior: 0.0,
            order_size: 0.0,
            ..Dials::production()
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
        let p = place(&dump, &q, &Dials::production());
        assert_eq!(p.order, vec![1, 2]);
        assert_eq!(p.placed, vec![1]);
        let sized = Dials {
            order_prior: 0.0,
            order_size: 1.0,
            ..Dials::production()
        };
        assert_eq!(place(&dump, &q, &sized).order, vec![1, 2]);

        // Phase 1's best two go first: file 1 (20,000 tokens) then file 2
        // (40,000), which no longer fits; file 0, cut by phase 2, is not
        // among them.
        let reserved = Dials {
            lock_reserve: 2,
            ..Dials::production()
        };
        let p = place(&dump, &q, &reserved);
        assert_eq!(p.order, vec![1, 2]);
        assert_eq!(p.placed, vec![1]);

        // A reserve of three places file 0 though the cut dropped it.
        let p = place(
            &dump,
            &q,
            &Dials {
                lock_reserve: 3,
                ..Dials::production()
            },
        );
        assert_eq!(p.order, vec![1, 2, 0]);
        assert_eq!(p.placed, vec![1, 0]);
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

    /// **The shortlist is taken in lanes**: six candidates locked 60 down to
    /// 10, files 0, 1, 2 and 4 of a type capped at 0.25. With a shortlist of
    /// 2 the type holds 0.25 × 2 = 0.5, rounded up to 1 place — file 0 —
    /// and the untyped lane its own 2 — files 3 and 5 — though files 1, 2 and
    /// 4 lock above file 5. With 4 the type holds 1 place still; with 8 it
    /// holds 2, files 0 and 1.
    #[test]
    fn the_shortlist_is_taken_in_lanes() {
        let dump = Dump {
            n_kv_head: 2,
            head_dim: 256,
            files: (0..6).map(|i| format!("f{i}")).collect(),
            sections: (0..6).map(|f| PoolSection { file: f, tokens: 1 }).collect(),
            types: vec![250],
            file_types: vec![0, 0, 0, UNTYPED, 0, UNTYPED],
            questions: Vec::new(),
        };
        let exact: Vec<FileExact> = (0..6).map(|file| FileExact { file, value: 0.0 }).collect();
        let locks = [60, 50, 40, 30, 20, 10];
        assert_eq!(shortlist(&dump, &locks, &exact, 0.0, 2), vec![0, 3, 5]);
        assert_eq!(shortlist(&dump, &locks, &exact, 0.0, 4), vec![0, 3, 5]);
        assert_eq!(shortlist(&dump, &locks, &exact, 0.0, 8), vec![0, 1, 3, 5]);
        assert_eq!(type_tokens(&dump, 57_344), vec![14_336]);
    }

    /// **Lanes over a ranking**: positions of types 0, none, 1, 0, none, 1,
    /// 0 at 500 and 200 per mille, a shortlist of 3 — type 0 takes 2 places
    /// (positions 0, 3), type 1 one (2), no type its 3 (1, 4).
    #[test]
    fn lanes_take_each_types_places_in_ranking_order() {
        let (a, b) = (Some(0), Some(1));
        let types = [a, None, b, a, None, b, a];
        assert_eq!(lanes(&types, &[500, 200], 3), vec![0, 1, 2, 3, 4]);
        // A shortlist of 1: one untyped, and each type its one place.
        assert_eq!(lanes(&types, &[500, 200], 1), vec![0, 1, 2]);
        assert_eq!(lanes(&[None, None, None], &[], 2), vec![0, 1]);
    }
}
