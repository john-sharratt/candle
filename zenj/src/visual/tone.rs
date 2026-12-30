//! The bands made into samples (§8): MilkDrop's scenes are moved by a sound's
//! low, mid and high as they find them in its samples, so a deck's bands are
//! given to them as three tones, each in the band the scenes find it in and as
//! strong as the band is. The low strikes on the beat and dies away, as a kick
//! does; the high on the half beat, as a hat does; the mids are held.
//!
//! Those bands are not a mixer's. A scene's low is all under a twelfth of the
//! sample rate, 4 kHz of 48, its mid the 4 kHz over that and its high the 4
//! after, each measured against its own mean of the last seconds. So a tone at
//! 1 kHz is bass to it, and one at 60 Hz, less than a wave in the 10 ms it
//! listens to at once, is hardly there. The mids sound a little in the low as
//! well, as voices and strings do: where the kick stops the scenes have
//! something to go on, and where it comes back it is not from nothing.

use std::f64::consts::TAU;

use crate::music::sound::Bands;

/// Each band's tone, Hz.
const LOW: f64 = 300.0;
const MID: f64 = 6_000.0;
const HIGH: f64 = 10_000.0;
/// Each band's share of the whole: the three at their fullest stay within ±1.
/// The low's is the most, so the wave some scenes draw is a wave.
const SHARE: (f64, f64, f64) = (0.6, 0.12, 0.07);
/// How much of the mids sounds in the low.
const BODY: f64 = 0.35;
/// How much of a strike is left a beat later, as a power of e.
const DIES: f64 = 4.0;
/// How much of a band does not strike but is held through the beat: a scene
/// made for music leaps at more than twice the mean.
const HELD: f64 = 0.35;

/// Where the tones are in their waves, carried from frame to frame so no
/// frame's first sample jumps from the last one's end.
#[derive(Debug, Clone, Copy, Default)]
pub struct Tone {
    at: f64,
}

/// How strong a strike on `phase` of a beat is, `phase` later.
fn strike(phase: f64) -> f64 {
    HELD + (1.0 - HELD) * (-DIES * phase.rem_euclid(1.0)).exp()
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
            let low = f64::from(k.low) * strike(b) + BODY * f64::from(k.mid);
            let x = SHARE.0 * low * wave(LOW)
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
    use lactea_audio::Analyzer;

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

    /// The scenes' low, mid and high, as MilkDrop finds them, at each frame of
    /// 16 beats of `bands` and then 16 of `then`: 30 frames a beat.
    fn heard(bands: Bands, then: Bands) -> Vec<[f32; 3]> {
        let (mut t, mut a) = (Tone::default(), Analyzer::new(RATE));
        (0..960)
            .map(|k| {
                let mut out = Vec::new();
                let sounds = if k < 480 { bands } else { then };
                let beat = f64::from(k) / 30.0;
                t.sound((beat, 120.0), RATE, 800, |_| sounds, &mut out);
                a.push_pcm_f32(&out, 1);
                let f = a.update(60.0);
                [f.bass, f.mid, f.treb]
            })
            .collect()
    }

    /// The frame of a beat `band` is the strongest in, and how strong it is at
    /// its most and its least, over the 8 beats from `from`.
    fn beaten(heard: &[[f32; 3]], band: usize, from: usize) -> (usize, f32, f32) {
        let at = |k: usize| (0..8).map(|b| heard[from + b * 30 + k][band]).sum::<f32>() / 8.0;
        let most = (0..30).max_by(|&a, &b| at(a).total_cmp(&at(b))).unwrap();
        let least = (0..30).map(at).fold(f32::MAX, f32::min);
        (most, at(most), least)
    }

    /// **A scene finds the kick in its low on the beat, the hat in its high
    /// between, and the mids held**, each no more than music makes it; where
    /// the kick stops its low goes on evenly.
    #[test]
    fn a_scene_finds_each_band_where_it_looks() {
        let full = bands(0.9, 0.6, 0.5);
        let all = heard(full, Bands { low: 0.0, ..full });
        let (low, high) = (beaten(&all, 0, 240), beaten(&all, 2, 240));
        assert!(
            low.0 <= 1 && (15..=16).contains(&high.0),
            "{low:?} {high:?}"
        );
        assert!((1.5..2.2).contains(&low.1) && low.2 < 0.9, "{low:?}");
        assert!((1.5..2.2).contains(&high.1) && high.2 < 0.8, "{high:?}");
        let mid = beaten(&all, 1, 240);
        assert!(mid.1 < 1.1 && mid.2 > 0.9, "{mid:?}");
        let rest = beaten(&all, 0, 720);
        assert!(rest.1 < rest.2 * 1.05, "{rest:?}");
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
