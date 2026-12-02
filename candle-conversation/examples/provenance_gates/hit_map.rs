//! A captured question against its answer file, token by token, on version-2
//! signatures (`docs/results/provenance_hit_maps_2026-12-01.md` §4–§5): the
//! scan's own reading of every (question token, section token) pair at each
//! signed layer, drawn as a map, and the same map through the phase-lock
//! filter.
//!
//! The question's rows are its captured raw Q as a live turn probes with it
//! (`live_rows`); the section's are its stored records. A pair's reading at
//! layer `l` is the shape dot (`dot::shape`, the scan's int8 MMA). The file's
//! section is the one the question fits best — each question token's best
//! standardised reading, summed — and every section is listed with its fit
//! and its lock features (`locks_ref`).
//!
//! Three images a case, with section tokens along X and question tokens down Y,
//! each pixel coloured by layer — red L15, green L43, blue L47:
//! - `<id>_map.png`: each layer's reading above its median, saturating at its
//!   top 0.1%;
//! - `<id>_locks.png`: each layer standardised and phase-lock filtered (a
//!   7-token diagonal less its anti-diagonal, floored at 0), saturating at the
//!   top 0.1% of the filtered values;
//! - `<id>_full.png`: every pair a square 2 × 2 cell, the map above the
//!   locks, so a lock runs at its true 45°;
//! - `<id>_zoom.png`: the 240 section tokens around the strongest filtered
//!   point, 4×, the map on the left and the locks on the right.

use std::collections::HashSet;
use std::fs;
use std::ops::Range;
use std::path::Path;

use anyhow::Context;
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::dot::shape;
use candle_conversation::provenance::sig_v2::locks_ref::{features, filter, HALF};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::{
    decode_history, live_rows, ProbeRows, SigParams, SigRecord, SIG_LAYERS,
};
use candle_conversation::provenance::ProbeBand;
use candle_conversation::substrate::Substrate;
use image::{Rgb, RgbImage};
use tokenizers::Tokenizer;

use crate::attention::{HEAD_DIM, N_KV_HEAD};
use crate::battery::{kb_path, read_questions};
use crate::captured::{read_captured, read_captured_sigs};
use crate::key_reads::section_streams;

/// Question rows drawn this many pixels tall in the full maps.
const ROW_PX: u32 = 6;
/// Section tokens one column of the full maps holds at most: its pixels
/// take each layer's largest.
const MAX_COLS: usize = 2400;
/// Section tokens in the zoom, around the strongest filtered point.
const ZOOM_TOKENS: usize = 240;
/// The zoom's magnification.
const ZOOM: u32 = 4;
/// Each pair's cell in the full-resolution image, square.
const FULL_PX: u32 = 2;
/// The share of a map's values above its saturation point.
const SATURATE: f64 = 0.001;

/// A question token's probe rows from its captured raw Q, as a live turn
/// builds them.
fn question_rows(band: &ProbeBand, params: &SigParams, n: usize) -> Vec<ProbeRows> {
    let w = band.width();
    (0..n)
        .map(|t| {
            let row = &band.values[t * w..(t + 1) * w];
            let layer = |l: usize| {
                let at = params.capture[l] as usize * N_KV_HEAD * HEAD_DIM;
                &row[at..at + N_KV_HEAD * HEAD_DIM]
            };
            live_rows(params, [layer(0), layer(1), layer(2)])
        })
        .collect()
}

/// Each layer's readings of `question` × `section`, `[layer]` of `[t][i]`.
fn readings(params: &SigParams, question: &[ProbeRows], section: &[SigRecord]) -> Vec<Vec<f32>> {
    (0..SIG_LAYERS)
        .map(|l| {
            let mut m = Vec::with_capacity(section.len() * question.len());
            for rec in section {
                for row in question {
                    m.push(shape(params, row, rec, l) as f32);
                }
            }
            m
        })
        .collect()
}

/// `m` standardised over itself.
pub(crate) fn standardise(m: &[f32]) -> Vec<f32> {
    let n = m.len().max(1) as f32;
    let mean = m.iter().sum::<f32>() / n;
    let sd = (m.iter().map(|x| (x - mean).powi(2)).sum::<f32>() / n)
        .sqrt()
        .max(f32::EPSILON);
    m.iter().map(|x| (x - mean) / sd).collect()
}

/// The `q` quantile of `v`.
pub(crate) fn quantile(v: &[f32], q: f64) -> f32 {
    let mut s = v.to_vec();
    s.sort_by(f32::total_cmp);
    s[((s.len() - 1) as f64 * q).round() as usize]
}

/// `v` mapped onto `0..=255`: `lo` and below black, `hi` and above full.
fn channel(v: f32, lo: f32, hi: f32) -> u8 {
    (((v - lo) / (hi - lo).max(f32::EPSILON)).clamp(0.0, 1.0) * 255.0) as u8
}

/// The RGB image of three `[t][i]` maps over `t_range`, one channel a map,
/// each scaled from `lo[c]` to `hi[c]`: section tokens along X — `per_col`
/// to a column, each channel its largest — question tokens down Y.
#[allow(clippy::too_many_arguments)]
pub(crate) fn draw(
    maps: &[Vec<f32>],
    n_q: usize,
    t_range: Range<usize>,
    per_col: usize,
    lo: [f32; SIG_LAYERS],
    hi: [f32; SIG_LAYERS],
    col_px: u32,
    row_px: u32,
) -> RgbImage {
    let cols = t_range.len().div_ceil(per_col);
    let mut img = RgbImage::new(cols as u32 * col_px, n_q as u32 * row_px);
    for c in 0..cols {
        let ts = t_range.start + c * per_col..(t_range.start + (c + 1) * per_col).min(t_range.end);
        for i in 0..n_q {
            let mut px = [0u8; 3];
            for (l, p) in px.iter_mut().enumerate() {
                let v = ts
                    .clone()
                    .map(|t| maps[l][t * n_q + i])
                    .fold(f32::NEG_INFINITY, f32::max);
                *p = channel(v, lo[l], hi[l]);
            }
            for dx in 0..col_px {
                for dy in 0..row_px {
                    img.put_pixel(c as u32 * col_px + dx, i as u32 * row_px + dy, Rgb(px));
                }
            }
        }
    }
    img
}

/// The locked run through `(t, i)` of a `[t][i]` filtered map of `n_q`
/// question tokens: how many pairs before and after it along its diagonal
/// stay at or above `theta`.
fn locked_run(f: &[f32], n_q: usize, t: usize, i: usize, theta: f32) -> (usize, usize) {
    let n_t = f.len() / n_q.max(1);
    let on = |t: usize, i: usize| f[t * n_q + i] >= theta;
    let mut before = 0;
    while before < t.min(i) && on(t - before - 1, i - before - 1) {
        before += 1;
    }
    let mut after = 0;
    while t + after + 1 < n_t && i + after + 1 < n_q && on(t + after + 1, i + after + 1) {
        after += 1;
    }
    (before, after)
}

/// `top` over `bottom`, 8 px apart.
pub(crate) fn above(top: &RgbImage, bottom: &RgbImage) -> RgbImage {
    let gap = 8;
    let mut img = RgbImage::from_pixel(
        top.width().max(bottom.width()),
        top.height() + gap + bottom.height(),
        Rgb([255, 255, 255]),
    );
    image::imageops::replace(&mut img, top, 0, 0);
    image::imageops::replace(&mut img, bottom, 0, (top.height() + gap) as i64);
    img
}

/// `left` and `right` side by side, 8 px apart.
fn beside(left: &RgbImage, right: &RgbImage) -> RgbImage {
    let gap = 8;
    let mut img = RgbImage::from_pixel(
        left.width() + gap + right.width(),
        left.height().max(right.height()),
        Rgb([255, 255, 255]),
    );
    image::imageops::replace(&mut img, left, 0, 0);
    image::imageops::replace(&mut img, right, (left.width() + gap) as i64, 0);
    img
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    out: &Path,
    ids: &[String],
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let mut sub = Substrate::new();
    let mut sp = SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    // The substrate's tokenizer, to read the words under a lock.
    let tokenizer = sp
        .read_tokenizer_bytes()?
        .map(Tokenizer::from_bytes)
        .transpose()
        .map_err(|e| anyhow::anyhow!("the substrate's tokenizer: {e}"))?;
    fs::create_dir_all(out).with_context(|| format!("making {}", out.display()))?;
    let wanted: HashSet<&str> = ids.iter().map(String::as_str).collect();
    for q in read_questions(&[questions_file], usize::MAX)? {
        if !wanted.is_empty() && !wanted.contains(q.id.as_str()) {
            continue;
        }
        let Some((band, n)) = read_captured(captured, &q.id)? else {
            println!("{}: not captured", q.id);
            continue;
        };
        let question = question_rows(&band, &params, n);
        let answers: HashSet<String> = q.files.iter().map(|f| kb_path(f)).collect();
        let mut best: Option<(f32, String, Vec<Vec<f32>>, Vec<SigRecord>)> = None;
        for s in section_streams(&sub, Some(&answers)) {
            let e = sub.stream_of(s.stream).context("a listed stream")?;
            let bytes = e
                .wide_q_sigs
                .as_ref()
                .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
                .with_context(|| format!("{}: no signatures", s.path))?;
            let section = decode_history(&params, &bytes)
                .map_err(|e| anyhow::anyhow!("{}: {e:?}", s.path))?;
            let maps = readings(&params, &question, &section);
            let z: Vec<f32> = {
                let zs: Vec<Vec<f32>> = maps.iter().map(|m| standardise(m)).collect();
                (0..zs[0].len())
                    .map(|k| zs.iter().map(|z| z[k]).sum())
                    .collect()
            };
            let fit: f32 = (0..n)
                .map(|i| {
                    (0..section.len())
                        .map(|t| z[t * n + i])
                        .fold(f32::NEG_INFINITY, f32::max)
                })
                .sum();
            let locks = filter(&z, n);
            let p99 = quantile(&locks, 0.99);
            let feat = features(&locks, n, p99.max(f32::MIN_POSITIVE));
            println!(
                "{} {} #{}: {} tokens, fit {fit:.1}, peak {:.2}, run at peak {}, longest {}, long runs {}",
                q.id,
                s.path,
                s.stream.0,
                section.len(),
                feat.peak,
                feat.run_at_peak,
                feat.longest,
                feat.long_runs
            );
            if best.as_ref().is_none_or(|(f, ..)| fit > *f) {
                best = Some((fit, s.path.clone(), maps, section));
            }
        }
        let Some((fit, path, maps, section)) = best else {
            println!(
                "{}: none of its answer files is in the knowledge base",
                q.id
            );
            continue;
        };
        let n_t = section.len();
        anyhow::ensure!(
            n_t > 2 * HALF && n > 2 * HALF,
            "{}: too small to filter",
            q.id
        );

        // Each layer's map above its median, saturating at its top 0.1%.
        let lo: [f32; SIG_LAYERS] = std::array::from_fn(|l| quantile(&maps[l], 0.5));
        let hi: [f32; SIG_LAYERS] = std::array::from_fn(|l| quantile(&maps[l], 1.0 - SATURATE));
        // Each layer standardised and filtered on its own.
        let locks: Vec<Vec<f32>> = maps.iter().map(|m| filter(&standardise(m), n)).collect();
        let lock_hi: [f32; SIG_LAYERS] =
            std::array::from_fn(|l| quantile(&locks[l], 1.0 - SATURATE).max(f32::MIN_POSITIVE));
        let per_col = n_t.div_ceil(MAX_COLS).max(1);
        let name = |what: &str| out.join(format!("{}_{what}.png", q.id));
        draw(&maps, n, 0..n_t, per_col, lo, hi, 1, ROW_PX).save(name("map"))?;
        draw(
            &locks,
            n,
            0..n_t,
            per_col,
            [0.0; SIG_LAYERS],
            lock_hi,
            1,
            ROW_PX,
        )
        .save(name("locks"))?;
        // Every pair a square cell, the map above its locks: a lock runs at
        // its true 45°.
        above(
            &draw(&maps, n, 0..n_t, 1, lo, hi, FULL_PX, FULL_PX),
            &draw(
                &locks,
                n,
                0..n_t,
                1,
                [0.0; SIG_LAYERS],
                lock_hi,
                FULL_PX,
                FULL_PX,
            ),
        )
        .save(name("full"))?;

        // The strongest filtered point over the layers together, and the
        // locked run along its diagonal.
        let combined: Vec<f32> = (0..n_t * n)
            .map(|k| locks.iter().map(|f| f[k]).sum::<f32>())
            .collect();
        let (peak, _) = combined
            .iter()
            .enumerate()
            .fold(
                (0, f32::NEG_INFINITY),
                |b, (k, &v)| if v > b.1 { (k, v) } else { b },
            );
        let (peak_t, peak_i) = (peak / n, peak % n);
        let theta = quantile(&combined, 0.99);
        let (before, after) = locked_run(&combined, n, peak_t, peak_i, theta);
        if let (Some(tok), Some(recs)) = (&tokenizer, read_captured_sigs(captured, &q.id)?) {
            let words = |ids: Vec<u32>| tok.decode(&ids, false).unwrap_or_default();
            let q_ids = (peak_i - before..=peak_i + after)
                .map(|i| recs[i].token())
                .collect();
            let s_ids = (peak_t - before..=peak_t + after)
                .map(|t| section[t].token())
                .collect();
            println!(
                "{}: a {}-token lock — the question's {:?} on the section's {:?}",
                q.id,
                before + after + 1,
                words(q_ids),
                words(s_ids)
            );
        }
        let start = peak_t
            .saturating_sub(ZOOM_TOKENS / 2)
            .min(n_t.saturating_sub(ZOOM_TOKENS));
        let window = start..(start + ZOOM_TOKENS).min(n_t);
        let left = draw(&maps, n, window.clone(), 1, lo, hi, ZOOM, ZOOM);
        let right = draw(
            &locks,
            n,
            window.clone(),
            1,
            [0.0; SIG_LAYERS],
            lock_hi,
            ZOOM,
            ZOOM,
        );
        beside(&left, &right).save(name("zoom"))?;
        println!(
            "{}: {path}, {n} question tokens × {n_t} section tokens (fit {fit:.1}), the strongest lock at section token {peak_t}; drew {}, {} and {}",
            q.id,
            name("map").display(),
            name("locks").display(),
            name("zoom").display()
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A channel runs black at `lo` to full at `hi`**, clamped either side.
    #[test]
    fn a_channel_runs_from_lo_to_hi() {
        assert_eq!(channel(1.0, 1.0, 3.0), 0);
        assert_eq!(channel(2.0, 1.0, 3.0), 127);
        assert_eq!(channel(3.0, 1.0, 3.0), 255);
        assert_eq!(channel(-5.0, 1.0, 3.0), 0);
        assert_eq!(channel(9.0, 1.0, 3.0), 255);
    }

    /// **A column holding several tokens takes each channel's largest**, and
    /// each token is a pixel tall per row.
    #[test]
    fn a_column_takes_each_channels_largest() {
        // Two question tokens × four section tokens, `[t][i]`.
        let red = vec![0.0, 0.0, 1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
        let zero = vec![0.0; 8];
        let img = draw(
            &[red, zero.clone(), zero],
            2,
            0..4,
            2,
            [0.0; 3],
            [1.0; 3],
            1,
            1,
        );
        assert_eq!((img.width(), img.height()), (2, 2));
        // Column 0 holds tokens 0–1: token 1 lights question token 0.
        assert_eq!(img.get_pixel(0, 0), &Rgb([255, 0, 0]));
        assert_eq!(img.get_pixel(0, 1), &Rgb([0, 0, 0]));
        // Column 1 holds tokens 2–3: token 2 lights question token 1.
        assert_eq!(img.get_pixel(1, 1), &Rgb([255, 0, 0]));
    }

    /// **A locked run follows the diagonal while it stays at θ**: in a 4 × 4
    /// map, (1,1), (2,2) and (3,3) are locked, (0,0) is not; from (2,2) one
    /// pair before and one after.
    #[test]
    fn a_locked_run_follows_the_diagonal() {
        let mut f = vec![0.0f32; 16];
        for k in 1..4 {
            f[k * 4 + k] = 2.0;
        }
        f[2 * 4 + 1] = 2.0; // off the diagonal: not part of the run
        assert_eq!(locked_run(&f, 4, 2, 2, 1.0), (1, 1));
        assert_eq!(locked_run(&f, 4, 1, 1, 1.0), (0, 2));
    }

    /// **The quantile reads the sorted values**, rounded to the nearest index.
    #[test]
    fn the_quantile_reads_the_sorted_values() {
        let v = [5.0, 1.0, 3.0, 2.0, 4.0];
        assert_eq!(quantile(&v, 0.5), 3.0);
        assert_eq!(quantile(&v, 1.0), 5.0);
        assert_eq!(quantile(&v, 0.0), 1.0);
    }
}
