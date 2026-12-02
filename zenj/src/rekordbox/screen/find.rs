//! A reference picture found in rekordbox's (§6.4): an icon with no words
//! to read — the Spotify source, a lit button — found where it is by how
//! closely each place's brightness follows the reference's (normalised
//! correlation, so a dimmer or brighter rendering still matches). A region
//! is searched at full size; an area too large for that is searched small
//! first, its best places again at full size.

use super::super::shot::Shot;
use super::pixels::{grey, Rect};

/// How well a place must follow the reference to be it, `-1..=1`.
pub const MATCHES: f32 = 0.9;
/// How many of the small search's best places are searched again.
const CANDIDATES: usize = 8;
/// The most pixel comparisons searched at full size; past it the search is
/// made small first. A region of the window searches in full; the whole
/// window, for a sizeable icon, small first.
const FULL_SEARCH: usize = 40_000_000;

/// Where the reference was found, and how closely it matched.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct Found {
    pub at: Rect,
    pub score: f32,
}

/// A picture's brightness, row by row.
struct Grey {
    w: usize,
    h: usize,
    v: Vec<f32>,
}

impl Grey {
    fn of(s: &Shot) -> Grey {
        Grey {
            w: s.width,
            h: s.height,
            v: grey(s).into_iter().map(f32::from).collect(),
        }
    }

    /// Smaller by `f`, each pixel the mean of its block.
    fn shrunk(&self, f: usize) -> Grey {
        let (w, h) = (self.w / f, self.h / f);
        let mut v = Vec::with_capacity(w * h);
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for dy in 0..f {
                    let row = (y * f + dy) * self.w + x * f;
                    s += self.v[row..row + f].iter().sum::<f32>();
                }
                v.push(s / (f * f) as f32);
            }
        }
        Grey { w, h, v }
    }
}

/// How closely `hay` at (`x`, `y`) follows `needle`: their normalised
/// correlation; for a flat needle, how near the place is to its one shade.
fn score(hay: &Grey, needle: &Grey, x: usize, y: usize) -> f32 {
    let n = (needle.w * needle.h) as f32;
    let at = |dx: usize, dy: usize| hay.v[(y + dy) * hay.w + x + dx];
    let mut hs = 0.0;
    for dy in 0..needle.h {
        for dx in 0..needle.w {
            hs += at(dx, dy);
        }
    }
    let nm = needle.v.iter().sum::<f32>() / n;
    let hm = hs / n;
    let (mut cross, mut hv, mut nv) = (0.0f32, 0.0f32, 0.0f32);
    for dy in 0..needle.h {
        for dx in 0..needle.w {
            let a = at(dx, dy) - hm;
            let b = needle.v[dy * needle.w + dx] - nm;
            cross += a * b;
            hv += a * a;
            nv += b * b;
        }
    }
    if nv < 1e-3 {
        return 1.0 - (hm - nm).abs() / 255.0 - (hv / n).sqrt() / 255.0;
    }
    if hv < 1e-3 {
        return 0.0;
    }
    cross / (hv * nv).sqrt()
}

/// Every place in `area` of `hay`, each scored, best first, at most `keep`.
fn search(hay: &Grey, needle: &Grey, area: Rect, keep: usize) -> Vec<(usize, usize, f32)> {
    let x_end = (area.x + area.w) as usize;
    let y_end = (area.y + area.h) as usize;
    let mut best: Vec<(usize, usize, f32)> = Vec::new();
    for y in area.y as usize..=y_end.saturating_sub(needle.h).min(hay.h - needle.h) {
        for x in area.x as usize..=x_end.saturating_sub(needle.w).min(hay.w - needle.w) {
            let s = score(hay, needle, x, y);
            if best.len() < keep || s > best[best.len() - 1].2 {
                let at = best.partition_point(|b| b.2 >= s);
                best.insert(at, (x, y, s));
                best.truncate(keep);
            }
        }
    }
    best
}

/// Where `needle` is in `hay` — within `region` when given — if anywhere it
/// matches at least [`MATCHES`].
pub fn find(hay: &Shot, needle: &Shot, region: Option<Rect>) -> Option<Found> {
    let area = region
        .unwrap_or(Rect {
            x: 0,
            y: 0,
            w: hay.width as i32,
            h: hay.height as i32,
        })
        .within(hay.width, hay.height);
    if needle.width == 0
        || needle.height == 0
        || needle.width > area.w as usize
        || needle.height > area.h as usize
    {
        return None;
    }
    let (h, n) = (Grey::of(hay), Grey::of(needle));
    let places = (area.w as usize - needle.width + 1) * (area.h as usize - needle.height + 1);
    let work = places * needle.width * needle.height;
    let f = match needle.width.min(needle.height) {
        _ if work <= FULL_SEARCH => 1,
        m if m >= 16 => 4,
        m if m >= 8 => 2,
        _ => 1,
    };
    let candidates = match f {
        1 => search(&h, &n, area, CANDIDATES),
        f => {
            let small = Rect {
                x: area.x / f as i32,
                y: area.y / f as i32,
                w: area.w / f as i32,
                h: area.h / f as i32,
            };
            search(&h.shrunk(f), &n.shrunk(f), small, CANDIDATES)
                .into_iter()
                .map(|(x, y, s)| (x * f, y * f, s))
                .collect()
        }
    };
    let mut best: Option<Found> = None;
    for (cx, cy, _) in candidates {
        let around = Rect {
            x: cx as i32 - f as i32,
            y: cy as i32 - f as i32,
            w: n.w as i32 + 2 * f as i32,
            h: n.h as i32 + 2 * f as i32,
        }
        .within(h.w, h.h);
        for (x, y, s) in search(&h, &n, around, 1) {
            if best.is_none_or(|b| s > b.score) {
                best = Some(Found {
                    at: Rect {
                        x: x as i32,
                        y: y as i32,
                        w: n.w as i32,
                        h: n.h as i32,
                    },
                    score: s,
                });
            }
        }
    }
    best.filter(|b| b.score >= MATCHES)
}

#[cfg(test)]
mod tests {
    use super::super::pixels::crop;
    use super::*;

    /// A picture of noise-like shades, so every place differs from the next.
    fn scene(w: usize, h: usize) -> Shot {
        let mut seed = 7u32;
        let rgba = (0..w * h)
            .flat_map(|_| {
                seed = seed.wrapping_mul(1_103_515_245).wrapping_add(12345);
                let v = (seed >> 16) as u8;
                [v, v, v, 255]
            })
            .collect();
        Shot {
            width: w,
            height: h,
            rgba,
        }
    }

    /// **A piece of the picture is found where it was cut from**, small
    /// search and full alike, and inside a region given.
    #[test]
    fn a_piece_is_found_where_it_was_cut() {
        let s = scene(200, 120);
        for (r, size) in [((37, 51), 24), ((101, 9), 10), ((5, 90), 6)] {
            let piece = crop(
                &s,
                Rect {
                    x: r.0,
                    y: r.1,
                    w: size,
                    h: size,
                },
            );
            let f = find(&s, &piece, None).unwrap();
            assert_eq!((f.at.x, f.at.y), r, "{size}px");
            assert!(f.score > 0.99);
        }
        let piece = crop(&s, Rect::new(150, 60, 20, 20));
        let within = find(&s, &piece, Some(Rect::new(120, 40, 80, 80)));
        assert_eq!(within.map(|f| (f.at.x, f.at.y)), Some((150, 60)));
    }

    /// **A whole window is searched small first and still finds the
    /// piece**: a smooth 1200×800 picture that repeats nowhere — noise
    /// blurred over 9 pixels each way, as an interface's shapes are smooth —
    /// and a 32-pixel piece off the small search's grid.
    #[test]
    fn a_whole_window_is_searched_small_first() {
        let (w, h) = (1200usize, 800usize);
        let noise = grey(&scene(w, h));
        let blur = |v: &[f32], step: usize, len: usize, lines: usize, across: usize| {
            let mut out = vec![0.0f32; v.len()];
            for line in 0..lines {
                for i in 0..len {
                    let (lo, hi) = (i.saturating_sub(4), (i + 5).min(len));
                    let sum: f32 = (lo..hi).map(|j| v[line * across + j * step]).sum();
                    out[line * across + i * step] = sum / (hi - lo) as f32;
                }
            }
            out
        };
        let v: Vec<f32> = noise.into_iter().map(f32::from).collect();
        let v = blur(&v, 1, w, h, w);
        let v = blur(&v, w, h, w, 1);
        let rgba = v
            .into_iter()
            .flat_map(|x| {
                let g = x as u8;
                [g, g, g, 255]
            })
            .collect();
        let s = Shot {
            width: w,
            height: h,
            rgba,
        };
        let piece = crop(&s, Rect::new(403, 251, 32, 32));
        let f = find(&s, &piece, None).unwrap();
        assert_eq!((f.at.x, f.at.y), (403, 251));
    }

    /// **A brighter rendering still matches**: the same piece, every shade
    /// raised.
    #[test]
    fn a_brighter_rendering_still_matches() {
        let s = scene(120, 80);
        let mut piece = crop(&s, Rect::new(30, 20, 16, 16));
        for v in piece.rgba.iter_mut() {
            *v = v.saturating_add(10).min(250);
        }
        let f = find(&s, &piece, None).unwrap();
        assert_eq!((f.at.x, f.at.y), (30, 20));
    }

    /// **What is not there is not found**, nor a reference bigger than
    /// where it is looked for.
    #[test]
    fn what_is_not_there_is_not_found() {
        let s = scene(120, 80);
        let other = crop(&scene(300, 300), Rect::new(200, 200, 20, 20));
        assert_eq!(find(&s, &other, None), None);
        assert_eq!(find(&s, &s, Some(Rect::new(0, 0, 50, 50))), None);
    }
}
