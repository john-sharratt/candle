//! How a scene moves to music, in numbers (§8), and what it is like to look
//! at: measured once for every scene, drawn off screen to a beat at two tempos
//! and then with the kick taken away (`tests/dances.rs`), and kept as a line
//! each in the dances' list, `kb/nye/dances.tsv`. The scenes are chosen by it
//! ([`super::choose`]), and told to Zen in its words ([`super::told`]).

/// The slower and the quicker tempo a scene is looked at at: an R&B song's and
/// a dance track's.
pub const SLOW: f64 = 90.0;
pub const QUICK: f64 = 120.0;
/// The parts a beat is laid over itself in.
const PARTS: usize = 10;
/// A scene whose movement jumps this much of its mean does not glide at all.
const JUMPY: f32 = 0.25;
/// A point brighter than this is lit.
const LIT: f32 = 0.1;

/// A picture as it is looked at: its light at points `wide` to a row, `0..=1`.
#[derive(Debug, Clone, PartialEq)]
pub struct Picture {
    pub wide: usize,
    pub light: Vec<f32>,
}

/// How a scene moves; every share is `0..=1`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Dance {
    /// How much of its coming and going is told by the beat alone, at
    /// [`SLOW`] and at [`QUICK`].
    pub slow: f32,
    pub quick: f32,
    /// How long after the beat it moves the most, in milliseconds.
    pub late: f32,
    /// How much it moves without a kick, of what it moves with one: 1 for a
    /// scene that goes on the same, 0 for one that stops.
    pub still: f32,
    /// How much its movement jumps from frame to frame, of its mean: low for
    /// one that glides.
    pub jumps: f32,
    /// How fine what it draws is: how much one point differs from the next.
    pub fine: f32,
    /// How much of its light is about its middle: 0.25 for one lit evenly.
    pub middle: f32,
    /// How alike its two halves are.
    pub mirror: f32,
    /// How much of the screen is lit.
    pub cover: f32,
}

fn mean(v: &[f32]) -> f32 {
    v.iter().sum::<f32>() / v.len().max(1) as f32
}

/// How much each of `seen` differs from the one before it.
pub fn motion(seen: &[Picture]) -> Vec<f32> {
    seen.windows(2)
        .map(|w| {
            let apart = w[0]
                .light
                .iter()
                .zip(&w[1].light)
                .map(|(a, b)| (a - b).abs());
            apart.sum::<f32>() / w[0].light.len().max(1) as f32
        })
        .collect()
}

/// `series`, the first of it `from` beats in and `step` beats between, laid
/// over itself beat upon beat: the mean of each part of a beat.
fn folded(series: &[f32], from: f64, step: f64) -> [f32; PARTS] {
    let mut sums = [(0.0f32, 0u32); PARTS];
    for (k, x) in series.iter().enumerate() {
        let beat = (from + k as f64 * step).rem_euclid(1.0);
        let part = &mut sums[(beat * PARTS as f64) as usize % PARTS];
        *part = (part.0 + x, part.1 + 1);
    }
    sums.map(|(sum, n)| sum / n.max(1) as f32)
}

/// The share of how `series` varies that the beat tells, as [`folded`] lays it.
fn follows(series: &[f32], from: f64, step: f64) -> f32 {
    let (all, parts) = (mean(series), folded(series, from, step));
    let varies: f32 = series.iter().map(|x| (x - all).powi(2)).sum();
    if varies <= 0.0 {
        return 0.0;
    }
    let told: f32 = (0..series.len())
        .map(|k| {
            let beat = (from + k as f64 * step).rem_euclid(1.0);
            (parts[(beat * PARTS as f64) as usize % PARTS] - all).powi(2)
        })
        .sum();
    (told / varies).min(1.0)
}

impl Dance {
    /// The dance of a scene seen as `slow` and `quick`, a frame each from a
    /// beat on at `fps`, and as `without` a kick.
    pub fn of(slow: &[Picture], quick: &[Picture], without: &[Picture], fps: f64) -> Dance {
        let (s, q, w) = (motion(slow), motion(quick), motion(without));
        let step = |bpm: f64| bpm / 60.0 / fps;
        // A motion is half way from a frame to the next.
        let follow = |m: &[f32], bpm| follows(m, step(bpm) / 2.0, step(bpm));
        let parts = folded(&q, step(QUICK) / 2.0, step(QUICK));
        let peak = (0..PARTS).max_by(|&a, &b| parts[a].total_cmp(&parts[b]));
        let moves = mean(&q).max(1e-6);
        let jumps: Vec<f32> = q.windows(2).map(|w| (w[1] - w[0]).abs()).collect();
        let shape = |f: fn(&Picture) -> f32| mean(&quick.iter().map(f).collect::<Vec<_>>());
        Dance {
            slow: follow(&s, SLOW),
            quick: follow(&q, QUICK),
            late: (peak.unwrap_or(0) as f64 / PARTS as f64 * 60_000.0 / QUICK) as f32,
            still: (mean(&w) / moves).min(1.0),
            jumps: (mean(&jumps) / moves).min(1.0),
            fine: shape(fine),
            middle: shape(middle),
            mirror: shape(mirror),
            cover: shape(cover),
        }
    }

    /// How much the beat tells of it at `bpm`.
    pub fn follows(&self, bpm: f64) -> f32 {
        let quick = ((bpm - SLOW) / (QUICK - SLOW)).clamp(0.0, 1.0) as f32;
        self.slow + (self.quick - self.slow) * quick
    }

    /// How far it goes with the beat at `bpm`, `0..=1`: as much as the beat
    /// tells of it, moving the most on the beat, and nothing of it between
    /// two.
    pub fn with_the_beat(&self, bpm: f64) -> f32 {
        let after = f64::from(self.late) * QUICK / 60_000.0;
        let on = 0.5 + 0.5 * (after * std::f64::consts::TAU).cos();
        self.follows(bpm) * on as f32
    }

    /// How smoothly it goes, `0..=1`.
    pub fn glides(&self) -> f32 {
        (1.0 - self.jumps / JUMPY).max(0.0)
    }

    fn numbers(&self) -> [f32; 9] {
        [
            self.slow,
            self.quick,
            self.late,
            self.still,
            self.jumps,
            self.fine,
            self.middle,
            self.mirror,
            self.cover,
        ]
    }

    /// Its line in the list: its numbers, tabs between.
    pub fn line(&self) -> String {
        let all = self.numbers().map(|x| format!("{x:.3}"));
        all.join("\t")
    }

    /// A dance read back from its [`Dance::line`]; none from anything else.
    pub fn read(line: &str) -> Option<Dance> {
        let v: Vec<f32> = line
            .split('\t')
            .map(|x| x.trim().parse().ok())
            .collect::<Option<_>>()?;
        let [slow, quick, late, still, jumps, fine, middle, mirror, cover] = v[..] else {
            return None;
        };
        Some(Dance {
            slow,
            quick,
            late,
            still,
            jumps,
            fine,
            middle,
            mirror,
            cover,
        })
    }
}

fn fine(p: &Picture) -> f32 {
    let steps: Vec<f32> = p
        .light
        .chunks(p.wide)
        .flat_map(|row| row.windows(2).map(|w| (w[1] - w[0]).abs()))
        .collect();
    mean(&steps)
}

/// The share of its light in the middle half of its width and height.
fn middle(p: &Picture) -> f32 {
    let tall = p.light.len() / p.wide;
    let inside = |at: usize, of: usize| (of / 4..of - of / 4).contains(&at);
    let (mut within, mut all) = (0.0, 0.0);
    for (i, x) in p.light.iter().enumerate() {
        all += x;
        if inside(i % p.wide, p.wide) && inside(i / p.wide, tall) {
            within += x;
        }
    }
    if all <= 0.0 {
        return 0.0;
    }
    within / all
}

/// How alike the halves are: 1 less how far they are apart, of their light.
fn mirror(p: &Picture) -> f32 {
    let (mut apart, mut all) = (0.0, 0.0);
    for row in p.light.chunks(p.wide) {
        for (a, b) in row.iter().zip(row.iter().rev()) {
            apart += (a - b).abs();
            all += a + b;
        }
    }
    if all <= 0.0 {
        return 0.0;
    }
    1.0 - apart / all
}

fn cover(p: &Picture) -> f32 {
    let lit = p.light.iter().filter(|x| **x > LIT).count();
    lit as f32 / p.light.len().max(1) as f32
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A picture of four points, all at `light`.
    fn flat(light: f32) -> Picture {
        Picture {
            wide: 2,
            light: vec![light; 4],
        }
    }

    /// Three seconds at 60 frames a second of a scene that goes from dark to
    /// light, or back, over the tenth of a beat after each at `bpm`.
    fn struck(bpm: f64) -> Vec<Picture> {
        (0..180)
            .map(|k| {
                let beat = k as f64 * bpm / 3_600.0;
                let there = (beat.fract() * 10.0).min(1.0) as f32;
                let up = (beat as u32).is_multiple_of(2);
                flat(if up { there } else { 1.0 - there })
            })
            .collect()
    }

    /// **A scene struck on the beat follows it at either tempo, at once, and
    /// stops without it**; one that glides does not.
    #[test]
    fn a_scene_struck_on_the_beat_follows_it() {
        let d = Dance::of(&struck(SLOW), &struck(QUICK), &vec![flat(0.5); 60], 60.0);
        assert!(d.slow > 0.6 && d.quick > 0.7, "{d:?}");
        assert!(d.late < 40.0, "{d:?}");
        assert_eq!(d.still, 0.0);
        let glides: Vec<Picture> = (0..180).map(|k| flat(k as f32 / 180.0)).collect();
        let g = Dance::of(&glides, &glides, &glides, 60.0);
        assert!(g.jumps < 0.01 && d.jumps > 0.1, "{g:?} {d:?}");
        assert_eq!(g.still, 1.0);
    }

    /// **Between the tempos a scene follows by what lies between**, and past
    /// them as at the nearer.
    #[test]
    fn a_tempo_between_is_between() {
        let d = Dance {
            slow: 0.2,
            quick: 0.6,
            ..Dance::default()
        };
        let at = [70.0, 90.0, 105.0, 120.0, 150.0].map(|b| (d.follows(b) * 100.0).round());
        assert_eq!(at, [20.0, 20.0, 40.0, 60.0, 60.0]);
        assert_eq!(d.with_the_beat(120.0), 0.6);
        let between = Dance { late: 250.0, ..d };
        assert!(between.with_the_beat(120.0) < 1e-6, "half a beat late");
    }

    /// **A picture's shape**: four by four, its middle four lit; and one half
    /// lit from the left.
    #[test]
    fn a_pictures_shape_is_measured() {
        let of = |lit: fn(usize, usize) -> bool| Picture {
            wide: 4,
            light: (0..16)
                .map(|i| f32::from(u8::from(lit(i % 4, i / 4))))
                .collect(),
        };
        let spot = of(|x, y| (1..3).contains(&x) && (1..3).contains(&y));
        let shape = |p: &Picture| [fine(p), middle(p), mirror(p), cover(p)];
        assert_eq!(shape(&spot), [1.0 / 3.0, 1.0, 1.0, 0.25]);
        let left = of(|x, _| x < 2);
        assert_eq!(shape(&left), [1.0 / 3.0, 0.25, 0.0, 0.5]);
        assert_eq!(shape(&of(|_, _| false)), [0.0; 4]);
    }

    /// **A line is read back as it was written.**
    #[test]
    fn a_line_is_read_back() {
        let line = "0.200\t0.600\t38.462\t0.500\t0.100\t0.050\t0.300\t0.900\t0.750";
        let d = Dance::read(line).unwrap();
        assert_eq!((d.slow, d.late, d.cover), (0.2, 38.462, 0.75));
        assert_eq!(d.line(), line);
        assert_eq!(Dance::read("0.1\t0.2"), None);
    }
}
