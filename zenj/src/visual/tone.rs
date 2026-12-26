//! The bands made into samples (§8): MilkDrop's scenes are moved by a sound's
//! low, mid and high as they find them in its samples, so a deck's bands are
//! given to them as three tones, each in the middle of its band and as strong
//! as the band is. The low strikes on the beat and dies away, as a kick does;
//! the high on the half beat, as a hat does; the mids are held.

use std::f64::consts::TAU;

use crate::music::sound::Bands;

/// Each band's tone, Hz.
const LOW: f64 = 60.0;
const MID: f64 = 1_000.0;
const HIGH: f64 = 6_000.0;
/// Each band's share of the whole: the three at their fullest stay within ±1.
const SHARE: (f64, f64, f64) = (0.5, 0.3, 0.2);
/// How much of a strike is left a beat later, as a power of e.
const DIES: f64 = 4.0;

/// Where the tones are in their waves, carried from frame to frame so no
/// frame's first sample jumps from the last one's end.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tone {
    at: f64,
}

/// How strong a strike on `phase` of a beat is, `phase` later.
fn strike(phase: f64) -> f64 {
    (-DIES * phase.rem_euclid(1.0)).exp()
}

impl Tone {
    /// `n` samples at `rate` a second, from `beat` at `bpm`, each beat sounding
    /// as `bands` says, onto the end of `out`.
    pub fn sound(
        &mut self,
        (beat, bpm): (f64, f64),
        rate: u32,
        n: usize,
        bands: impl Fn(f64) -> Bands,
        out: &mut Vec<f32>,
    ) {
        let rate = f64::from(rate.max(1));
        for i in 0..n {
            let b = beat + i as f64 / rate * bpm / 60.0;
            let k = bands(b);
            let wave = |hz: f64| (TAU * hz * (self.at + i as f64 / rate)).sin();
            let x = SHARE.0 * f64::from(k.low) * strike(b) * wave(LOW)
                + SHARE.1 * f64::from(k.mid) * wave(MID)
                + SHARE.2 * f64::from(k.high) * strike(b - 0.5) * wave(HIGH);
            out.push(x as f32);
        }
        // Every tone is a whole number of waves a second.
        self.at = (self.at + n as f64 / rate).fract();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const RATE: u32 = 48_000;

    fn made(at: f64, n: usize, k: Bands) -> Vec<f32> {
        let mut out = Vec::new();
        Tone::default().sound((at, 120.0), RATE, n, |_| k, &mut out);
        out
    }

    fn power(v: &[f32]) -> f32 {
        v.iter().map(|x| x * x).sum::<f32>() / v.len() as f32
    }

    fn bands(low: f32, mid: f32, high: f32) -> Bands {
        Bands { low, mid, high }
    }

    /// **The low strikes on the beat and the high between**: over a beat of
    /// 24,000 samples at 120, each loudest in the tenth it strikes in.
    #[test]
    fn the_low_strikes_on_the_beat_and_the_high_between() {
        let loudest = |k| {
            let beat = made(8.0, 24_000, k);
            let tenths: Vec<f32> = beat.chunks(2_400).map(power).collect();
            (0..10).max_by(|&a, &b| tenths[a].total_cmp(&tenths[b]))
        };
        assert_eq!(loudest(bands(1.0, 0.0, 0.0)), Some(0));
        assert_eq!(loudest(bands(0.0, 0.0, 1.0)), Some(5));
    }

    /// **A silent beat is silence, a full one within ±1.**
    #[test]
    fn silence_is_silent_and_the_fullest_is_within_one() {
        assert!(made(0.0, 4_800, bands(0.0, 0.0, 0.0))
            .iter()
            .all(|x| *x == 0.0));
        let full = made(0.0, 48_000, bands(1.0, 1.0, 1.0));
        assert!(full.iter().all(|x| x.abs() <= 1.0));
        assert!(power(&full) > 0.01);
    }

    /// **Frames join**: two of 800 samples are the one of 1,600.
    #[test]
    fn frames_join() {
        let k = bands(0.8, 0.6, 0.4);
        let whole = made(3.25, 1_600, k);
        let (mut t, mut parts) = (Tone::default(), Vec::new());
        t.sound((3.25, 120.0), RATE, 800, |_| k, &mut parts);
        let on = 3.25 + 800.0 / 48_000.0 * 2.0;
        t.sound((on, 120.0), RATE, 800, |_| k, &mut parts);
        let off = |(a, b): (&f32, &f32)| (a - b).abs();
        assert!(whole.iter().zip(&parts).map(off).all(|d| d < 1e-4));
    }
}
