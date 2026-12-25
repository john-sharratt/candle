//! The browser's source strip (§6.4): the column of icons down the browser's
//! left edge — Collection, Playlists, Spotify, TIDAL, … — found in a picture
//! with no reference: the longest run of icons at an even pitch in the
//! window's leftmost band. The deck area's own icons above it are spaced
//! unevenly and fall out of the run.

use super::super::super::shot::Shot;

/// The band the strip lies in, from the picture's left edge, in pixels.
const BAND: (usize, usize) = (6, 52);
/// A pixel this bright is part of an icon.
const INK: u32 = 140;
/// The fewest pixels of ink a row of the band needs to be part of an icon.
const ROW_INK: usize = 2;
/// An icon's height, in pixels.
const ICON: (i32, i32) = (8, 34);
/// The pitch between icons, in pixels, and how far it may stray.
const PITCH: (i32, i32) = (16, 44);
const STRAY: i32 = 3;
/// The pitches from one icon found to the next, at most: TIDAL'"'"'s own is six
/// pixels high and is not told from a speck (BlackWorld, 2026-12-25).
const MISSED: i32 = 2;
/// The fewest icons a strip has.
const FEWEST: usize = 5;

fn bright(s: &Shot, x: usize, y: usize) -> bool {
    let p = (y * s.width + x) * 4;
    let [r, g, b] = [s.rgba[p], s.rgba[p + 1], s.rgba[p + 2]].map(u32::from);
    r.max(g).max(b) >= INK
}

/// The icons in the band, each its middle, top to bottom.
fn icons(s: &Shot) -> Vec<(i32, i32)> {
    let band = BAND.0..BAND.1.min(s.width);
    let mut out = Vec::new();
    let mut run: Option<(usize, Vec<usize>)> = None;
    for y in 0..=s.height {
        let xs: Vec<usize> = match y < s.height {
            true => band.clone().filter(|&x| bright(s, x, y)).collect(),
            false => Vec::new(),
        };
        if xs.len() >= ROW_INK {
            let r = run.get_or_insert((y, Vec::new()));
            r.1.extend(xs);
            continue;
        }
        if let Some((top, xs)) = run.take() {
            let h = (y - top) as i32;
            if (ICON.0..=ICON.1).contains(&h) {
                let x = xs.iter().sum::<usize>() / xs.len();
                out.push((x as i32, (top + y) as i32 / 2));
            }
        }
    }
    out
}

/// The strip's icons, each its middle, top to bottom: the longest run at one
/// pitch, if one is long enough to be the strip.
pub fn strip(s: &Shot) -> Vec<(i32, i32)> {
    let found = icons(s);
    let mut best: Vec<(i32, i32)> = Vec::new();
    for i in 0..found.len() {
        for j in i + 1..found.len() {
            let pitch = found[j].1 - found[i].1;
            if !(PITCH.0..=PITCH.1).contains(&pitch) {
                continue;
            }
            let mut run = vec![found[i], found[j]];
            let mut last = found[j];
            for &f in &found[j + 1..] {
                // A gap of two pitches is an icon too slight to be told.
                let gaps = (1..=MISSED).find(|k| (f.1 - last.1 - pitch * k).abs() <= STRAY);
                let Some(gaps) = gaps else { continue };
                run.extend((1..gaps).map(|k| (last.0, last.1 + pitch * k)));
                run.push(f);
                last = f;
            }
            if run.len() > best.len() {
                best = run;
            }
        }
    }
    match best.len() >= FEWEST {
        true => best,
        false => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A dark 80 × `h` picture with white squares of `size` at each `(x, y)`
    /// middle.
    fn picture(h: usize, squares: &[(usize, usize)], size: usize) -> Shot {
        let w = 80;
        let mut rgba = [20u8, 20, 20, 255].repeat(w * h);
        for &(cx, cy) in squares {
            for y in cy - size / 2..cy + size / 2 {
                for x in cx - size / 2..cx + size / 2 {
                    rgba[(y * w + x) * 4..(y * w + x) * 4 + 3].copy_from_slice(&[230, 230, 230]);
                }
            }
        }
        Shot {
            width: w,
            height: h,
            rgba,
        }
    }

    /// **The strip is the run at one pitch**: ten icons 25 apart from y 600,
    /// as on BlackWorld, and two deck icons above them at their own spacing.
    #[test]
    fn the_strip_is_the_run_at_one_pitch() {
        let mut squares = vec![(26, 440), (26, 520)];
        squares.extend((0..10).map(|i| (29, 607 + 25 * i)));
        let s = strip(&picture(900, &squares, 16));
        assert_eq!(s.len(), 10, "{s:?}");
        assert_eq!(s[0], (28, 607));
        assert_eq!(s[9].1, 832);
    }

    /// **Too few icons at a pitch is no strip**.
    #[test]
    fn too_few_icons_is_no_strip() {
        let squares: Vec<(usize, usize)> = (0..3).map(|i| (29, 100 + 25 * i)).collect();
        assert!(strip(&picture(300, &squares, 16)).is_empty());
    }

    /// **An icon too slight to be told is where the pitch puts it**: TIDAL's
    /// eleventh, the laptop below it found.
    #[test]
    fn a_slight_icon_is_placed_by_the_pitch() {
        let squares: Vec<(usize, usize)> = (0..12)
            .filter(|i| *i != 10)
            .map(|i| (29, 607 + 25 * i))
            .collect();
        let s = strip(&picture(960, &squares, 16));
        assert_eq!((s.len(), s[10], s[11]), (12, (28, 857), (28, 882)));
    }
}
