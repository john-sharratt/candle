//! A captured question against sixteen sections, drawn as a 4 × 4 picture:
//! its answer file's best section and fifteen sections of other files drawn
//! at random (`docs/results/provenance_hit_maps_2026-12-01.md` §7).
//!
//! Both sides are signatures with their magnitudes: the question's own
//! version-2 records and each section's, rebuilt as Q — each place's sign
//! times `1 + level`, times its head's scale `G · r`, at the kernel-order dim
//! the place names ([`crate::queries::signature_rows`]). A pair's reading at a
//! signed layer is the two rebuilt vectors' dot, both KV heads summed.
//!
//! Each tile is the 160 section tokens around that section's strongest lock
//! (each layer standardised over its section, filtered for phase locks,
//! summed): the readings above, red L15, green L43, blue L47; the filtered
//! locks below. All sixteen tiles share one colour scale, so a random section
//! is never brightened by being scaled on its own. The hit sits at a place
//! drawn from the seed, framed in yellow.

use std::collections::HashSet;
use std::fs;
use std::ops::Range;
use std::path::Path;

use anyhow::Context;
use candle::{Device, Tensor};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::provenance::sig_v2::locks_ref::filter;
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::{decode_history, SigParams, SigRecord, SIG_LAYERS};
use candle_conversation::substrate::Substrate;
use image::{Rgb, RgbImage};

use crate::attention::{HEAD_DIM, LH, N_KV_HEAD};
use crate::battery::{kb_path, read_questions};
use crate::captured::{read_captured, read_captured_sigs};
use crate::hit_map::{above, draw, quantile, standardise};
use crate::key_reads::{section_streams, SectionStream};
use crate::queries::signature_rows;

/// Tiles a side.
const SIDE: usize = 4;
/// Section tokens a tile shows, around its strongest lock.
const TILE_TOKENS: usize = 160;
/// A pair's cell, square.
const CELL_PX: u32 = 3;
/// Between tiles, and around the hit's frame.
const GAP_PX: u32 = 32;
/// The hit's frame: an outer white band and an inner magenta one, colours
/// the maps' dark ground never takes.
const FRAME_PX: u32 = 14;
/// The frame's inner band.
const FRAME_INNER_PX: u32 = 8;
/// The share of the tiles' values above their saturation point.
const SATURATE: f64 = 0.001;

/// `records` rebuilt as Q, one `[token][dim]` matrix a signed layer, both KV
/// heads side by side.
pub(crate) fn layer_matrices(
    records: &[SigRecord],
    params: &SigParams,
) -> candle::Result<Vec<Tensor>> {
    let rows = signature_rows(records, params);
    let n = records.len();
    (0..SIG_LAYERS)
        .map(|l| {
            let mut m = Vec::with_capacity(n * N_KV_HEAD * HEAD_DIM);
            for t in 0..n {
                let at = (t * LH + l * N_KV_HEAD) * HEAD_DIM;
                m.extend_from_slice(&rows[at..at + N_KV_HEAD * HEAD_DIM]);
            }
            Tensor::from_vec(m, (n, N_KV_HEAD * HEAD_DIM), &Device::Cpu)
        })
        .collect()
}

/// Each signed layer's readings of `question` against `section`, `[layer]`
/// of `[t][i]`.
fn scaled_readings(question: &[Tensor], section: &[Tensor]) -> candle::Result<Vec<Vec<f32>>> {
    question
        .iter()
        .zip(section)
        .map(|(q, s)| s.matmul(&q.t()?)?.flatten_all()?.to_vec1())
        .collect()
}

/// One tile: a section's readings and locks over its crop.
struct Tile {
    path: String,
    hit: bool,
    maps: Vec<Vec<f32>>,
    locks: Vec<Vec<f32>>,
    /// The crop's section tokens.
    window: Range<usize>,
    /// The strongest lock, summed over the layers.
    peak: f32,
}

/// `section`'s tile against `question`.
fn tile(
    path: &str,
    hit: bool,
    question: &[Tensor],
    section: &[SigRecord],
    params: &SigParams,
    n_q: usize,
) -> anyhow::Result<Tile> {
    let maps = scaled_readings(question, &layer_matrices(section, params)?)?;
    let locks: Vec<Vec<f32>> = maps.iter().map(|m| filter(&standardise(m), n_q)).collect();
    let n_t = section.len();
    let (peak_at, peak) = (0..n_t * n_q)
        .map(|k| (k, locks.iter().map(|f| f[k]).sum::<f32>()))
        .fold((0, f32::NEG_INFINITY), |b, x| if x.1 > b.1 { x } else { b });
    let centre = peak_at / n_q;
    let start = centre
        .saturating_sub(TILE_TOKENS / 2)
        .min(n_t.saturating_sub(TILE_TOKENS));
    Ok(Tile {
        path: path.to_string(),
        hit,
        maps,
        locks,
        window: start..(start + TILE_TOKENS).min(n_t),
        peak,
    })
}

/// A seeded xorshift's next value.
fn next(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

/// The tile the hit takes for `seed`: splitmix64's finaliser over the seed,
/// so neighbouring small seeds land far apart.
fn hit_place(seed: u64) -> usize {
    let mut z = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^= z >> 31;
    (z % (SIDE * SIDE) as u64) as usize
}

/// `k` distinct indices below `n`, drawn from `seed`.
fn draw_distinct(n: usize, k: usize, seed: u64) -> Vec<usize> {
    let mut state = seed | 1;
    let mut out: Vec<usize> = Vec::with_capacity(k);
    while out.len() < k.min(n) {
        let i = (next(&mut state) % n as u64) as usize;
        if !out.contains(&i) {
            out.push(i);
        }
    }
    out
}

/// A section's records, decoded from the substrate.
pub(crate) fn records_of(
    sub: &Substrate,
    s: &SectionStream,
    params: &SigParams,
) -> anyhow::Result<Vec<SigRecord>> {
    let e = sub.stream_of(s.stream).context("a listed stream")?;
    let bytes = e
        .wide_q_sigs
        .as_ref()
        .and_then(|v| sub.located_bytes(v, e.ids.wide_q_sigs).ok())
        .with_context(|| format!("{}: no signatures", s.path))?;
    decode_history(params, &bytes).map_err(|e| anyhow::anyhow!("{}: {e:?}", s.path))
}

pub fn run(
    workspace: &Path,
    captured: &Path,
    questions_file: &Path,
    out: &Path,
    id: &str,
    seed: u64,
) -> anyhow::Result<()> {
    let params = qwen4exp::params();
    let q = read_questions(&[questions_file], usize::MAX)?
        .into_iter()
        .find(|q| q.id == id)
        .with_context(|| format!("no question `{id}`"))?;
    let (_, n) = read_captured(captured, id)?.with_context(|| format!("{id}: not captured"))?;
    let recs = read_captured_sigs(captured, id)?
        .with_context(|| format!("{id}: the capture holds no signatures"))?;
    let question = layer_matrices(&recs[..n], &params)?;

    let mut sub = Substrate::new();
    SubstratePersistence::open_in_with_substrate_read_only(workspace, &mut sub)
        .with_context(|| format!("opening {}", workspace.display()))?;
    let answers: HashSet<String> = q.files.iter().map(|f| kb_path(f)).collect();
    let all = section_streams(&sub, None);

    // The answer file's section the question fits best: each question
    // token's best standardised reading, summed over the layers.
    let mut best: Option<(f32, Tile)> = None;
    for s in all.iter().filter(|s| answers.contains(&s.path)) {
        let section = records_of(&sub, s, &params)?;
        let maps = scaled_readings(&question, &layer_matrices(&section, &params)?)?;
        let zs: Vec<Vec<f32>> = maps.iter().map(|m| standardise(m)).collect();
        let fit: f32 = (0..n)
            .map(|i| {
                (0..section.len())
                    .map(|t| zs.iter().map(|z| z[t * n + i]).sum::<f32>())
                    .fold(f32::NEG_INFINITY, f32::max)
            })
            .sum();
        if best.as_ref().is_none_or(|(f, _)| fit > *f) {
            best = Some((fit, tile(&s.path, true, &question, &section, &params, n)?));
        }
    }
    let (_, hit) = best.with_context(|| format!("{id}: no section of its answer files"))?;

    // Fifteen sections of other files, and the hit's place among them. The
    // substrate lists its streams in no fixed order, so they are sorted
    // first: a seed draws the same sections every run.
    let mut others: Vec<&SectionStream> = all
        .iter()
        .filter(|s| !answers.contains(&s.path) && s.tokens > TILE_TOKENS)
        .collect();
    others.sort_by(|a, b| a.path.cmp(&b.path).then(a.stream.0.cmp(&b.stream.0)));
    let mut tiles: Vec<Tile> = Vec::with_capacity(SIDE * SIDE);
    for i in draw_distinct(others.len(), SIDE * SIDE - 1, seed) {
        let s = others[i];
        let section = records_of(&sub, s, &params)?;
        tiles.push(tile(&s.path, false, &question, &section, &params, n)?);
    }
    let at = hit_place(seed);
    tiles.insert(at, hit);

    // One colour scale over every tile's crop.
    let crop = |m: &[f32], w: &Range<usize>| m[w.start * n..w.end * n].to_vec();
    let pooled = |of: &dyn Fn(&Tile) -> &Vec<Vec<f32>>, l: usize| -> Vec<f32> {
        tiles
            .iter()
            .flat_map(|t| crop(&of(t)[l], &t.window))
            .collect()
    };
    let lo: [f32; SIG_LAYERS] = std::array::from_fn(|l| quantile(&pooled(&|t| &t.maps, l), 0.5));
    let hi: [f32; SIG_LAYERS] =
        std::array::from_fn(|l| quantile(&pooled(&|t| &t.maps, l), 1.0 - SATURATE));
    let lock_hi: [f32; SIG_LAYERS] = std::array::from_fn(|l| {
        quantile(&pooled(&|t| &t.locks, l), 1.0 - SATURATE).max(f32::MIN_POSITIVE)
    });

    let images: Vec<RgbImage> = tiles
        .iter()
        .map(|t| {
            above(
                &draw(&t.maps, n, t.window.clone(), 1, lo, hi, CELL_PX, CELL_PX),
                &draw(
                    &t.locks,
                    n,
                    t.window.clone(),
                    1,
                    [0.0; SIG_LAYERS],
                    lock_hi,
                    CELL_PX,
                    CELL_PX,
                ),
            )
        })
        .collect();
    let (tw, th) = (
        images.iter().map(RgbImage::width).max().unwrap_or(0),
        images.iter().map(RgbImage::height).max().unwrap_or(0),
    );
    let side = SIDE as u32;
    let mut grid = RgbImage::from_pixel(
        side * tw + (side + 1) * GAP_PX,
        side * th + (side + 1) * GAP_PX,
        Rgb([48, 48, 48]),
    );
    for (k, (img, t)) in images.iter().zip(&tiles).enumerate() {
        let (x, y) = (
            GAP_PX + (k as u32 % side) * (tw + GAP_PX),
            GAP_PX + (k as u32 / side) * (th + GAP_PX),
        );
        if t.hit {
            for (width, colour) in [
                (FRAME_PX, Rgb([255, 255, 255])),
                (FRAME_INNER_PX, Rgb([255, 0, 255])),
            ] {
                let band =
                    RgbImage::from_pixel(img.width() + 2 * width, img.height() + 2 * width, colour);
                image::imageops::replace(&mut grid, &band, (x - width) as i64, (y - width) as i64);
            }
        }
        image::imageops::replace(&mut grid, img, x as i64, y as i64);
    }
    fs::create_dir_all(out).with_context(|| format!("making {}", out.display()))?;
    let path = out.join(format!("{id}_grid.png"));
    grid.save(&path)?;

    println!(
        "{id}: {n} question tokens against sixteen sections, the hit at row {}, column {}:",
        at / SIDE + 1,
        at % SIDE + 1
    );
    for (k, t) in tiles.iter().enumerate() {
        println!(
            "  {}{} {:>6.2}  {}",
            k / SIDE + 1,
            k % SIDE + 1,
            t.peak,
            if t.hit {
                format!("{}  (the hit)", t.path)
            } else {
                t.path.clone()
            }
        );
    }
    println!("drew {}", path.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Seeds spread the hit over the grid**: the first sixteen seeds put it
    /// on at least eight different tiles, every one on the grid.
    #[test]
    fn seeds_spread_the_hit_over_the_grid() {
        let places: HashSet<usize> = (1..=16).map(hit_place).collect();
        assert!(places.len() >= 8, "{places:?}");
        assert!(places.iter().all(|&p| p < SIDE * SIDE));
    }

    /// **The draw gives `k` distinct indices below `n`, the same for a seed.**
    #[test]
    fn the_draw_is_distinct_and_seeded() {
        let a = draw_distinct(40, 15, 7);
        assert_eq!(a.len(), 15);
        assert!(a.iter().all(|&i| i < 40));
        let set: HashSet<usize> = a.iter().copied().collect();
        assert_eq!(set.len(), 15);
        assert_eq!(a, draw_distinct(40, 15, 7));
        assert_eq!(draw_distinct(3, 5, 1).len(), 3);
    }
}
