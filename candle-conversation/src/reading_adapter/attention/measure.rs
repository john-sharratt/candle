//! One reading pair measured in attention space, a KV layer at a time
//! (`docs/kv_reading_adapter.md` §5.4).
//!
//! The fresh slot is the reference: its every row's K and V, and the reader's
//! own Q from its R16 chunks. The sealed arm is the same slot with each
//! corrected section's K and V taken from the sealed slot, at the fresh
//! slot's positions — what the patching run's sealed transplant reads. Each
//! of the reader's last queries is scored against both ([`measure_query`]),
//! and the corrected rows' own geometry is tallied beside it ([`row_geometry`]).

use rayon::prelude::*;

use super::arms::{build_arms, class_arms, measure_arms};
use super::class_offset::ClassOffsets;
use super::geometry::row_geometry;
use super::query::{measure_query, HeadInputs, Section};
use super::rank::section_rank;
use super::rope::{Band, Rotary};
use super::rows::{chunk_range, chunk_starts, head_rows, HeadRows};
use super::tally::Tally;
use crate::reading_adapter::class_core::class_of;
use crate::reading_adapter::ReadingPair;
use crate::KvSide;
use candle_nn::kv_cache::ChunkValues;

/// One pair's measure: a tally per KV layer of the queries, and one of the
/// corrected rows.
#[derive(Debug, Clone, Default)]
pub struct PairMeasure {
    pub queries: Vec<Tally>,
    pub rows: Vec<Tally>,
    /// Reader queries scored a layer.
    pub reader: usize,
}

/// What a measured pair does with the class offsets (`class_offset.rs`).
pub enum Offsets<'a> {
    None,
    /// Add its corrected rows' displacements to the fit.
    Fit(&'a mut ClassOffsets),
    /// Score the fitted offsets as arms (`class_arms`).
    Apply(&'a ClassOffsets),
}

/// `pair` measured over its reader's last `queries` tokens, the corrected
/// sections `needle[i]` marks the draw's needle.
pub fn measure_pair(
    pair: &ReadingPair<'_>,
    needle: &[bool],
    queries: usize,
    offsets: &mut Offsets<'_>,
) -> anyhow::Result<PairMeasure> {
    let engine = pair.engine();
    let (pairs, theta) = engine
        .rotary()
        .ok_or_else(|| anyhow::anyhow!("this model does not report its rotary base"))?;
    let (sealed_cap, fresh_cap) = pair.captures();
    let m = &pair.matched;
    anyhow::ensure!(
        needle.len() == m.sealed.len(),
        "{} needle marks for {} corrected sections",
        needle.len(),
        m.sealed.len()
    );
    let read = |cap: u64, layer: usize, side: KvSide| {
        engine
            .read_capture_values(cap, layer, side)
            .map_err(|e| anyhow::anyhow!("reading layer {layer}'s {side:?}: {e}"))
    };
    let mut out = PairMeasure::default();
    for layer in 0..m.layers {
        let (fk, fv) = (
            read(fresh_cap, layer, KvSide::K)?,
            read(fresh_cap, layer, KvSide::V)?,
        );
        let (sk, sv) = (
            read(sealed_cap, layer, KvSide::K)?,
            read(sealed_cap, layer, KvSide::V)?,
        );
        let fq = engine
            .read_capture_queries(fresh_cap, layer)
            .map_err(|e| anyhow::anyhow!("reading layer {layer}'s Q: {e}"))?;
        let (nh, d) = (fk.n_kv_head, fk.head_dim);
        let rotary = Rotary::new(pairs, theta, d)?;
        let (starts, total) = chunk_starts(fk.chunks.iter().map(|c| c.tokens));
        let positions: Vec<usize> = (0..total).collect();

        // The corrected sections on the fresh slot, and their sealed rows at
        // the fresh positions.
        let mut sections = Vec::new();
        let mut sealed_pos = Vec::new();
        for (i, (&f, &s)) in m.fresh.iter().zip(&m.sealed).enumerate() {
            let rows = chunk_range(&starts, total, f);
            let sealed_tokens: usize = sk.chunks[s.0..s.1].iter().map(|c| c.tokens).sum();
            anyhow::ensure!(
                sealed_tokens == rows.len(),
                "layer {layer}, section {i}: {sealed_tokens} sealed rows against {} fresh",
                rows.len()
            );
            sections.push(Section {
                rows: rows.clone(),
                sealed_first: sealed_pos.len(),
                needle: needle[i],
            });
            sealed_pos.extend(rows);
        }
        let sealed_chunks = |v: &[ChunkValues]| -> Vec<ChunkValues> {
            m.sealed
                .iter()
                .flat_map(|&(a, b)| v[a..b].iter().cloned())
                .collect()
        };
        let fresh_chunks = |v: &[ChunkValues]| -> Vec<ChunkValues> {
            m.fresh
                .iter()
                .flat_map(|&(a, b)| v[a..b].iter().cloned())
                .collect()
        };
        let k = head_rows(&fk.chunks, nh, d, &positions, Some(&rotary))?;
        let v = head_rows(&fv.chunks, nh, d, &positions, None)?;
        let ks = head_rows(
            &sealed_chunks(&sk.chunks),
            nh,
            d,
            &sealed_pos,
            Some(&rotary),
        )?;
        let vs = head_rows(&sealed_chunks(&sv.chunks), nh, d, &sealed_pos, None)?;

        // The reader's queries: its chunks that kept their Q, the last
        // `queries` tokens of them.
        let mut q_chunks = Vec::new();
        let mut q_pos = Vec::new();
        for (c, q) in fq.chunks.iter().enumerate().skip(m.fresh_reader) {
            if let Some(q) = q {
                q_chunks.push(q.clone());
                q_pos.extend(starts[c]..starts[c] + q.tokens);
            }
        }
        let qs = head_rows(&q_chunks, nh, d, &q_pos, Some(&rotary))?;
        let n_q = qs.tokens();
        anyhow::ensure!(n_q > 0, "layer {layer}: the reader's chunks kept no Q");
        let chosen: Vec<usize> = (n_q.saturating_sub(queries)..n_q).collect();
        out.reader = chosen.len();

        // The corrected rows un-rotated, fresh and sealed, and the mean K of
        // the prompt's live rows — every row ahead of the reader no
        // corrected section holds.
        let unrotated = |chunks: Vec<ChunkValues>, pos: &[usize]| -> anyhow::Result<HeadRows> {
            head_rows(&chunks, nh, d, pos, None)
        };
        let row_pos: Vec<usize> = (0..sealed_pos.len()).collect();
        let kf_u = unrotated(fresh_chunks(&fk.chunks), &row_pos)?;
        let ks_u = unrotated(sealed_chunks(&sk.chunks), &row_pos)?;
        let all_u = head_rows(&fk.chunks, nh, d, &positions, None)?;
        let reader_start = starts.get(m.fresh_reader).copied().unwrap_or(total);
        let live: Vec<usize> = (0..reader_start)
            .filter(|t| !sections.iter().any(|s| s.rows.contains(t)))
            .collect();
        anyhow::ensure!(
            !live.is_empty(),
            "layer {layer}: the prompt has no live rows"
        );
        let live_mean = |h: usize| -> Vec<f64> {
            let mut mean = vec![0.0; d];
            for &t in &live {
                for (m, x) in mean.iter_mut().zip(all_u.row(h, t)) {
                    *m += x / live.len() as f64;
                }
            }
            mean
        };

        let vf_u = unrotated(fresh_chunks(&fv.chunks), &row_pos)?;
        let vs_u = unrotated(sealed_chunks(&sv.chunks), &row_pos)?;
        let classes: Vec<usize> = m.places.iter().map(class_of).collect();
        anyhow::ensure!(
            classes.len() == row_pos.len(),
            "layer {layer}: {} places for {} corrected rows",
            classes.len(),
            row_pos.len()
        );

        let scale = 1.0 / (d as f64).sqrt();
        let mut layer_tally = Tally::default();
        for h in 0..nh {
            let mut arms = build_arms(
                &rotary,
                &kf_u.rows[h],
                &ks_u.rows[h],
                &live_mean(h),
                &sealed_pos,
                &sections,
            );
            match offsets {
                Offsets::None => {}
                Offsets::Fit(fit) => {
                    let less = |a: &[f64], b: &[f64]| -> Vec<f64> {
                        a.iter().zip(b).map(|(s, f)| s - f).collect()
                    };
                    for (r, &c) in classes.iter().enumerate() {
                        let dk = less(ks_u.row(h, r), kf_u.row(h, r));
                        let dv = less(vs_u.row(h, r), vf_u.row(h, r));
                        fit.add(layer, h, c, &dk, &dv);
                    }
                }
                Offsets::Apply(fitted) => {
                    let mut dk = Vec::with_capacity(classes.len() * d);
                    let mut dv = Vec::with_capacity(classes.len() * d);
                    for &c in &classes {
                        let (k, v) = fitted
                            .means(&rotary, layer, h, c)
                            .unwrap_or_else(|| (vec![0.0; d], vec![0.0; d]));
                        dk.extend(k);
                        dv.extend(v);
                    }
                    arms.extend(class_arms(
                        &rotary,
                        &ks_u.rows[h],
                        &vs.rows[h],
                        &dk,
                        &dv,
                        &sealed_pos,
                    ));
                }
            }
            let inp = HeadInputs {
                rotary: &rotary,
                scale,
                k: &k.rows[h],
                v: &v.rows[h],
                k_sealed: &ks.rows[h],
                v_sealed: &vs.rows[h],
                sections: &sections,
            };
            let tallies: Vec<Tally> = chosen
                .par_iter()
                .map(|&i| {
                    let mut t = Tally::default();
                    measure_query(&inp, qs.row(h, i), q_pos[i], &mut t);
                    measure_arms(&inp, &arms, qs.row(h, i), q_pos[i], &mut t);
                    t
                })
                .collect();
            for t in &tallies {
                layer_tally.merge(t);
            }
        }
        out.queries.push(layer_tally);

        // A fitting pair adds its displacements and is not measured.
        if matches!(offsets, Offsets::Fit(_)) {
            out.rows.push(Tally::default());
            continue;
        }
        let mut rows_tally = row_geometry(&rotary, &kf_u, &ks_u, &vf_u, &vs_u, &sections);

        // How many directions each section's displacement spans: K in the
        // dims that never rotate, and V.
        let flat: Vec<usize> = (0..d)
            .filter(|&i| rotary.bands()[i] == Band::Flat)
            .collect();
        let jobs: Vec<(usize, usize)> = (0..nh)
            .flat_map(|h| (0..sections.len()).map(move |s| (h, s)))
            .collect();
        let ranked: Vec<Tally> = jobs
            .par_iter()
            .map(|&(h, s)| {
                let sec = &sections[s];
                let rows = sec.sealed_first..sec.sealed_first + sec.rows.len();
                let delta = |f: &HeadRows, s: &HeadRows, dims: &[usize]| -> Vec<Vec<f64>> {
                    rows.clone()
                        .map(|r| {
                            let (a, b) = (f.row(h, r), s.row(h, r));
                            dims.iter().map(|&i| b[i] - a[i]).collect()
                        })
                        .collect()
                };
                let all: Vec<usize> = (0..d).collect();
                let mut t = Tally::default();
                section_rank(&delta(&kf_u, &ks_u, &flat), flat.len(), "k_flat", &mut t);
                section_rank(&delta(&vf_u, &vs_u, &all), d, "v", &mut t);
                t
            })
            .collect();
        for t in &ranked {
            rows_tally.merge(t);
        }
        out.rows.push(rows_tally);
    }
    Ok(out)
}
