//! What a scene looks like, in numbers (§8): how bright it is, how much of it
//! moves, how much of that moves with the beat, and its colour. Measured once
//! for every preset of a pack, drawn off screen to a steady beat
//! (`tests/scenes.rs`), and kept as a line each in the scenes' list
//! ([`super::catalogue`]), since a pack says nothing of a preset but its name
//! and its folder.

/// A picture no brighter than this is black.
const BLACK: f32 = 0.02;
/// A scene moving no more than this from look to look stands still.
const STILL: f32 = 0.001;
/// The most milliseconds a frame may take: half of what a display drawing 60
/// a second gives it, since a fade draws two scenes at once.
const SLOW: f32 = 8.0;
/// The most a pixel may change on the mean from one look to the next, ten
/// looks a beat: past it the picture strobes, whether on the beat or off it.
const STROBES: f32 = 0.08;
/// The furthest its light or its motion may swing within a beat, of its mean.
const STRIKES: f32 = 0.8;

/// A scene's look; every share is of the most there could be, `0..=1`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct Look {
    /// Milliseconds a frame of it took to draw.
    pub ms: f32,
    /// How bright it is.
    pub light: f32,
    /// How much a pixel changes from one look to the next.
    pub motion: f32,
    /// How far its light or its motion swings within a beat, of its mean: over
    /// 1 for a scene that is all in the strike.
    pub pulse: f32,
    /// Its colour round the wheel, degrees.
    pub hue: f32,
    /// How much it is of that one colour: 0 for one that is grey, or every
    /// colour at once.
    pub colour: f32,
}

/// The hue of a pixel in degrees and how far it is from grey, `0..=1`.
fn hue([r, g, b]: [u8; 3]) -> (f32, f32) {
    let [r, g, b] = [r, g, b].map(|x| f32::from(x) / 255.0);
    let (most, least) = (r.max(g).max(b), r.min(g).min(b));
    let c = most - least;
    if c <= 0.0 {
        return (0.0, 0.0);
    }
    let sixth = if most == r {
        ((g - b) / c).rem_euclid(6.0)
    } else if most == g {
        (b - r) / c + 2.0
    } else {
        (r - g) / c + 4.0
    };
    (sixth * 60.0, c)
}

/// How far `series`, `per_beat` of it a beat, swings within a beat once its
/// beats are laid over each other, of its mean.
fn swing(series: &[f32], per_beat: usize) -> f32 {
    let beats: Vec<&[f32]> = series.chunks_exact(per_beat.max(1)).collect();
    if beats.is_empty() {
        return 0.0;
    }
    let folded: Vec<f32> = (0..per_beat)
        .map(|k| beats.iter().map(|b| b[k]).sum::<f32>() / beats.len() as f32)
        .collect();
    let mean = folded.iter().sum::<f32>() / folded.len() as f32;
    if mean <= 0.0 {
        return 0.0;
    }
    let most = folded.iter().copied().fold(0.0, f32::max);
    let least = folded.iter().copied().fold(f32::MAX, f32::min);
    (most - least) / mean
}

impl Look {
    /// The look of a scene seen as `pictures`, each the same pixels of it,
    /// `per_beat` a beat, a frame of it drawn in `ms`.
    pub fn of(pictures: &[Vec<[u8; 3]>], per_beat: usize, ms: f32) -> Look {
        let light: Vec<f32> = pictures
            .iter()
            .map(|p| {
                let sum: u64 = p.iter().flatten().map(|x| u64::from(*x)).sum();
                sum as f32 / (p.len().max(1) * 3 * 255) as f32
            })
            .collect();
        let motion: Vec<f32> = pictures
            .windows(2)
            .map(|w| {
                let (a, b) = (w[0].iter().flatten(), w[1].iter().flatten());
                let sum: u64 = a.zip(b).map(|(a, b)| u64::from(a.abs_diff(*b))).sum();
                sum as f32 / (w[0].len().max(1) * 3 * 255) as f32
            })
            .collect();
        let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len().max(1) as f32;
        let (mut x, mut y, mut n) = (0.0f64, 0.0f64, 0u64);
        for (h, c) in pictures.iter().flatten().map(|p| hue(*p)) {
            let h = f64::from(h).to_radians();
            x += f64::from(c) * h.cos();
            y += f64::from(c) * h.sin();
            n += 1;
        }
        Look {
            ms,
            light: mean(&light),
            motion: mean(&motion),
            pulse: swing(&light, per_beat).max(swing(&motion, per_beat)),
            hue: (y.atan2(x).to_degrees().rem_euclid(360.0)) as f32,
            colour: (x.hypot(y) / n.max(1) as f64) as f32,
        }
    }

    /// Whether it is fit to be shown: it is seen, it moves, and the screen can
    /// draw it in time.
    pub fn fit(&self) -> bool {
        self.light > BLACK && self.motion > STILL && self.ms <= SLOW
    }

    /// Whether it flashes: the whole picture changes from look to look, or it
    /// is struck on the beat. A room is not to be shown that at any strength.
    pub fn flashes(&self) -> bool {
        self.motion > STROBES || self.pulse > STRIKES
    }

    /// Its line in the list: its numbers, tabs between.
    pub fn line(&self) -> String {
        format!(
            "{:.1}\t{:.3}\t{:.4}\t{:.2}\t{:.0}\t{:.2}",
            self.ms, self.light, self.motion, self.pulse, self.hue, self.colour
        )
    }

    /// A look read back from its [`Look::line`]; none from anything else.
    pub fn read(line: &str) -> Option<Look> {
        let v: Vec<f32> = line
            .split('\t')
            .map(|x| x.trim().parse().ok())
            .collect::<Option<_>>()?;
        let [ms, light, motion, pulse, hue, colour] = v[..] else {
            return None;
        };
        Some(Look {
            ms,
            light,
            motion,
            pulse,
            hue,
            colour,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RED: [u8; 3] = [255, 0, 0];
    const BLUE: [u8; 3] = [0, 0, 255];
    const NONE: [u8; 3] = [0, 0, 0];

    /// **A scene that flashes red on the beat is bright a quarter of the time,
    /// moves, swings its whole light in a beat, and is red.**
    #[test]
    fn a_flash_on_the_beat_is_all_pulse() {
        let beat = [RED, NONE, NONE, NONE];
        let pictures: Vec<Vec<[u8; 3]>> = (0..8).map(|k| vec![beat[k % 4]; 10]).collect();
        let l = Look::of(&pictures, 4, 2.0);
        assert!((l.light - 1.0 / 12.0).abs() < 1e-6);
        // Three changes of the seven between eight looks, a third of a pixel's
        // most each.
        assert!((l.motion - 3.0 / 21.0).abs() < 1e-6);
        assert!((l.pulse - 4.0).abs() < 1e-5);
        assert_eq!(l.hue, 0.0);
        assert!((l.colour - 0.25).abs() < 1e-6);
        assert!(l.fit());
        assert!(l.flashes());
    }

    /// **A steady picture of two opposite colours has no pulse and little of
    /// one colour**, and standing still it is not shown.
    #[test]
    fn a_still_picture_is_not_shown() {
        let l = Look::of(&vec![vec![RED, BLUE, [0, 255, 0]]; 8], 4, 2.0);
        assert_eq!((l.motion, l.pulse), (0.0, 0.0));
        assert!(l.colour < 1e-6);
        assert!(!l.fit());
        let l = Look::of(&vec![vec![BLUE; 4]; 8], 4, 2.0);
        assert_eq!((l.hue.round(), l.colour), (240.0, 1.0));
    }

    /// **A strobe off the beat flashes too**: its beats laid over each other
    /// are even, and only how much of it changes tells.
    #[test]
    fn a_strobe_off_the_beat_flashes() {
        let pictures: Vec<Vec<[u8; 3]>> =
            (0..10).map(|k| vec![[RED, NONE][k % 2]; 10]).collect();
        let l = Look::of(&pictures, 5, 2.0);
        assert!(l.pulse < 1e-5);
        assert!(l.flashes());
        let drifts = Look {
            motion: 0.08,
            pulse: 0.8,
            ..l
        };
        assert!(!drifts.flashes());
    }

    #[test]
    fn a_black_one_and_a_slow_one_are_not_shown() {
        let good = Look {
            ms: 3.0,
            light: 0.3,
            motion: 0.05,
            pulse: 0.4,
            hue: 210.0,
            colour: 0.25,
        };
        assert!(good.fit());
        assert!(!Look {
            light: 0.01,
            ..good
        }
        .fit());
        assert!(!Look { ms: 9.0, ..good }.fit());
        assert_eq!(good.line(), "3.0\t0.300\t0.0500\t0.40\t210\t0.25");
        assert_eq!(Look::read(&good.line()), Some(good));
        assert_eq!(Look::read("unread"), None);
        assert_eq!(Look::read("1\t2"), None);
    }
}
