//! Words as a field of distances (§8): every pixel how far it is from the
//! letters' edge, which the midnight shader engraves, outlines and lights
//! ([`super::midnight`]) at any size.

use glyphon::cosmic_text::Align;
use glyphon::{Attrs, Buffer, Color, Family, FontSystem, Metrics, Shaping, SwashCache, Weight};

/// How many pixels either side of the edge the field reaches.
pub const REACH: f32 = 40.0;

/// A field of distances: a byte a pixel, 128 on the edge, more inside the
/// letters and less outside, [`REACH`] pixels to either end.
#[derive(Debug, Clone, PartialEq)]
pub struct Field {
    pub width: u32,
    pub height: u32,
    pub bytes: Vec<u8>,
}

/// The squared distance of every place in `f` to the nearest zero, along a
/// line: the lower envelope of the parabolas on each.
fn along(f: &[f32], out: &mut [f32]) {
    let n = f.len();
    let (mut v, mut z) = (vec![0usize; n], vec![0f32; n + 1]);
    let mut k = 0;
    (z[0], z[1]) = (f32::NEG_INFINITY, f32::INFINITY);
    let meet = |q: usize, p: usize| {
        let (a, b) = (q as f32, p as f32);
        ((f[q] + a * a) - (f[p] + b * b)) / (2.0 * (a - b))
    };
    for q in 1..n {
        let mut s = meet(q, v[k]);
        while s <= z[k] {
            k -= 1;
            s = meet(q, v[k]);
        }
        k += 1;
        v[k] = q;
        (z[k], z[k + 1]) = (s, f32::INFINITY);
    }
    k = 0;
    for (q, o) in out.iter_mut().enumerate() {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let d = q as f32 - v[k] as f32;
        *o = d * d + f[v[k]];
    }
}

/// How far every pixel is from the nearest one of `on`.
fn far(on: impl Fn(usize) -> bool, w: usize, h: usize) -> Vec<f32> {
    /// Farther than any pixel is from any other.
    const NONE: f32 = 1e10;
    let mut d: Vec<f32> = (0..w * h).map(|i| if on(i) { 0.0 } else { NONE }).collect();
    let mut line = vec![0.0; h];
    for x in 0..w {
        let col: Vec<f32> = (0..h).map(|y| d[y * w + x]).collect();
        along(&col, &mut line);
        for y in 0..h {
            d[y * w + x] = line[y];
        }
    }
    let mut across = vec![0.0; w];
    for row in d.chunks_mut(w) {
        across.copy_from_slice(row);
        along(&across, row);
    }
    d.into_iter().map(f32::sqrt).collect()
}

/// The field of `mask`, a pixel's cover of the letters each, `width` across.
pub fn field(mask: &[u8], width: u32, height: u32) -> Field {
    let (w, h) = (width as usize, height as usize);
    let into = far(|i| mask[i] < 128, w, h);
    let out = far(|i| mask[i] >= 128, w, h);
    let d: Vec<f32> = into.iter().zip(&out).map(|(i, o)| i - o).collect();
    // The mean of each and its neighbours: the edge between two pixels, not
    // up and down their steps.
    let near = |i: usize, most: usize| i.saturating_sub(1)..(i + 2).min(most);
    let bytes = (0..w * h)
        .map(|i| {
            let (mut sum, mut n) = (0.0, 0.0);
            for y in near(i / w, h) {
                for x in near(i % w, w) {
                    sum += d[y * w + x];
                    n += 1.0;
                }
            }
            (128.0 + sum / n / REACH * 127.0).clamp(0.0, 255.0) as u8
        })
        .collect();
    Field {
        width,
        height,
        bytes,
    }
}

/// `text`'s lines set heavy at `size` in the middle of a field.
pub fn words(
    text: &str,
    size: f32,
    (width, height): (u32, u32),
    fonts: &mut FontSystem,
    swash: &mut SwashCache,
) -> Field {
    let leading = size * 1.1;
    let mut b = Buffer::new(fonts, Metrics::new(size, leading));
    b.set_size(Some(width as f32), Some(height as f32));
    let attrs = Attrs::new().family(Family::SansSerif).weight(Weight::BLACK);
    b.set_text(text, &attrs, Shaping::Advanced, Some(Align::Center));
    b.shape_until_scroll(fonts, false);
    let top = (height as f32 - leading * text.lines().count() as f32) / 2.0;
    let mut mask = vec![0u8; (width * height) as usize];
    b.draw(fonts, swash, Color::rgb(255, 255, 255), |x, y, w, h, c| {
        for (px, py) in (0..h as i32).flat_map(|j| (0..w as i32).map(move |i| (x + i, y + j))) {
            let py = py + top as i32;
            if (0..width as i32).contains(&px) && (0..height as i32).contains(&py) {
                let at = &mut mask[(py as u32 * width + px as u32) as usize];
                *at = (*at).max(c.a());
            }
        }
    });
    field(&centred(&mask, width as usize), width, height)
}

/// `mask` with its ink moved to the middle, top to bottom: numerals stand
/// high in their line, having nothing under it.
fn centred(mask: &[u8], w: usize) -> Vec<u8> {
    let inked = |r: &[u8]| r.iter().any(|x| *x > 0);
    let rows: Vec<&[u8]> = mask.chunks(w).collect();
    let Some(first) = rows.iter().position(|r| inked(r)) else {
        return mask.to_vec();
    };
    let last = rows.iter().rposition(|r| inked(r)).unwrap_or(first);
    let mut out = vec![0; mask.len()];
    let top = (rows.len() - (last + 1 - first)) / 2;
    let ink = &mask[first * w..(last + 1) * w];
    out[top * w..top * w + ink.len()].copy_from_slice(ink);
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A pixel says how far it is from the edge**: a square's middle the
    /// most inside, the far corner outside by the slant.
    #[test]
    fn a_field_is_distances_from_the_edge() {
        // Five by five, the middle three by three covered.
        let on = |x: usize, y: usize| (1..4).contains(&x) && (1..4).contains(&y);
        let mask: Vec<u8> = (0..25)
            .map(|i| if on(i % 5, i / 5) { 255 } else { 0 })
            .collect();
        let f = field(&mask, 5, 5);
        let step = |d: f32| (128.0 + d / REACH * 127.0) as u8;
        assert_eq!(f.bytes[12], step(10.0 / 9.0), "the middle, two in");
        assert_eq!(f.bytes[7], step((2.0 + 5.0 - 3.0) / 9.0), "just in");
        assert_eq!(
            f.bytes[0],
            step((1.0 - 2.0 - 2f32.sqrt()) / 4.0),
            "a corner"
        );
    }

    #[test]
    fn ink_is_moved_to_the_middle() {
        assert_eq!(centred(&[9, 9, 0, 0, 0, 0], 1), [0, 0, 9, 9, 0, 0]);
        assert_eq!(centred(&[0, 0], 1), [0, 0]);
    }
}
