//! Live music as the room's microphone hears it (`docs/house_lights.md`
//! §6.7, §6.9): what the lights follow when no deck is on air. Over the last
//! [`WINDOW`] of the room's levels it hears how hard the music is going — its
//! loudness, its low end and how strongly it beats — and its tempo, from how
//! the low end's onsets repeat. Silence is no mood. Pure: levels in, a mood
//! out.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use effector_bridge::show::arrange::Mood;

use super::levels::{Levels, BLOCK};

/// How much of the room's sound a mood is heard from.
pub const WINDOW: Duration = Duration::from_secs(8);
/// How little must be heard before there is a tempo to say.
pub const LEAST: Duration = Duration::from_secs(4);
/// Below this mean level, dBFS, the room is silent — and below it, the low
/// end carries no beat.
pub const QUIET_DB: f32 = -50.0;
/// The tempos listened for.
pub const TEMPI: std::ops::RangeInclusive<f64> = 70.0..=180.0;

pub struct Listener {
    seen: VecDeque<(Instant, Levels)>,
    /// How long one block of levels is, in seconds.
    block_s: f64,
}

impl Listener {
    /// A listener to blocks of [`BLOCK`] samples at `rate`.
    pub fn new(rate: u32) -> Listener {
        Listener {
            seen: VecDeque::new(),
            block_s: BLOCK as f64 / f64::from(rate.max(1)),
        }
    }

    pub fn push(&mut self, at: Instant, l: Levels) {
        self.seen.push_back((at, l));
        while self
            .seen
            .front()
            .is_some_and(|(t, _)| at.duration_since(*t) > WINDOW)
        {
            self.seen.pop_front();
        }
    }

    /// The music's mood as heard up to `now`; `None` while the room is
    /// silent or too little has been heard.
    pub fn mood(&self, now: Instant) -> Option<Mood> {
        let levels: Vec<&Levels> = self
            .seen
            .iter()
            .filter(|(t, _)| now.duration_since(*t) <= WINDOW)
            .map(|(_, l)| l)
            .collect();
        if (levels.len() as f64) * self.block_s < LEAST.as_secs_f64() {
            return None;
        }
        let n = levels.len() as f32;
        let mean_db = levels.iter().map(|l| l.rms_db).sum::<f32>() / n;
        if mean_db < QUIET_DB {
            return None;
        }
        let low = levels.iter().map(|l| l.bands[0]).sum::<f32>() / n;
        // The low end's energy, block by block, and its rises: the kicks.
        let env: Vec<f64> = levels
            .iter()
            .map(|l| 10f64.powf(f64::from(l.rms_db) / 10.0) * f64::from(l.bands[0]))
            .collect();
        let onsets: Vec<f64> = env.windows(2).map(|w| (w[1] - w[0]).max(0.0)).collect();
        // A beat is a low end that is heard: with none, what is left of it is
        // the analysis's own jitter, which repeats too.
        let low_db = mean_db + 10.0 * low.max(f32::MIN_POSITIVE).log10();
        let (bpm, beat) = match low_db >= QUIET_DB {
            true => tempo(&onsets, self.block_s).unzip(),
            false => (None, None),
        };
        let loud = ((mean_db - QUIET_DB) / 35.0).clamp(0.0, 1.0);
        let energy = 0.55 * loud + 0.25 * (low * 2.0).min(1.0) + 0.2 * beat.unwrap_or(0.0) as f32;
        Some(Mood {
            bpm,
            energy: energy.clamp(0.0, 1.0),
            genre: None,
            key: None,
        })
    }
}

/// The tempo `onsets` repeat at, a block every `block_s` seconds, and how
/// strongly, `0..=1`: the lag within [`TEMPI`] at which they best match
/// themselves, refined between blocks. `None` with no beat to find.
pub fn tempo(onsets: &[f64], block_s: f64) -> Option<(f64, f64)> {
    let mean = onsets.iter().sum::<f64>() / onsets.len().max(1) as f64;
    let x: Vec<f64> = onsets.iter().map(|o| o - mean).collect();
    let at = |lag: usize| -> f64 {
        x.iter()
            .zip(&x[lag.min(x.len())..])
            .map(|(a, b)| a * b)
            .sum()
    };
    let zero = at(0);
    if zero <= 0.0 {
        return None;
    }
    let lo = (60.0 / (TEMPI.end() * block_s)).floor().max(1.0) as usize;
    let hi = (60.0 / (TEMPI.start() * block_s)).ceil() as usize;
    if hi + 1 >= x.len() {
        return None;
    }
    let (best, peak) = (lo..=hi)
        .map(|lag| (lag, at(lag)))
        .max_by(|a, b| a.1.total_cmp(&b.1))?;
    if peak <= 0.0 {
        return None;
    }
    // A parabola through the peak and its neighbours places it between
    // blocks.
    let (l, r) = (at(best - 1), at(best + 1));
    let denom = l - 2.0 * peak + r;
    let shift = if denom.abs() > f64::EPSILON {
        (0.5 * (l - r) / denom).clamp(-0.5, 0.5)
    } else {
        0.0
    };
    let bpm = 60.0 / ((best as f64 + shift) * block_s);
    TEMPI
        .contains(&bpm)
        .then_some((bpm, (peak / zero).clamp(0.0, 1.0)))
}

#[cfg(test)]
mod tests {
    use std::f32::consts::PI;

    use super::*;
    use crate::room::levels::Analyser;

    const RATE: u32 = 48_000;

    /// `seconds` of generated sound at [`RATE`]: `f(t)` a sample.
    fn sound(seconds: f32, f: impl Fn(f32) -> f32) -> Vec<f32> {
        (0..(seconds * RATE as f32) as usize)
            .map(|i| f(i as f32 / RATE as f32))
            .collect()
    }

    /// A four-to-the-floor track at `bpm`: a decaying 55 Hz kick on every
    /// beat, a hi-hat's hiss between, a quiet pad under it.
    fn track(bpm: f32, seconds: f32) -> Vec<f32> {
        let beat = 60.0 / bpm;
        sound(seconds, |t| {
            let since = t % beat;
            let kick = 0.8 * (2.0 * PI * 55.0 * since).sin() * (-since * 18.0).exp();
            let hat_at = (t + beat / 2.0) % beat;
            let hiss = ((t * 9_973.0).sin() * 43_758.547).fract() - 0.5;
            let hat = 0.08 * hiss * (-hat_at * 60.0).exp();
            let pad = 0.05 * (2.0 * PI * 220.0 * t).sin();
            kick + hat + pad
        })
    }

    /// What a listener hears of `samples`, a block at a time, as the room's
    /// thread feeds it.
    fn heard(samples: &[f32]) -> Option<Mood> {
        let mut a = Analyser::new(RATE);
        let mut l = Listener::new(RATE);
        let start = Instant::now();
        let block_s = BLOCK as f64 / RATE as f64;
        let mut last = start;
        for (i, block) in samples.as_chunks::<BLOCK>().0.iter().enumerate() {
            last = start + Duration::from_secs_f64(i as f64 * block_s);
            l.push(last, a.levels(block));
        }
        l.mood(last)
    }

    /// **A dance track is heard at its tempo, going hard.**
    #[test]
    fn a_dance_track_is_heard_at_its_tempo() {
        for bpm in [100.0, 124.0, 128.0, 140.0] {
            let m = heard(&track(bpm, 10.0)).expect("music is heard");
            let got = m.bpm.expect("a tempo");
            assert!(
                (got - f64::from(bpm)).abs() / f64::from(bpm) < 0.04,
                "{bpm} BPM heard as {got:.1}"
            );
            assert!(m.energy > 0.55, "{bpm}: energy {}", m.energy);
        }
    }

    /// **A quiet pad with no beat is heard as low energy and no tempo**, and
    /// silence is no mood at all.
    #[test]
    fn a_quiet_pad_is_low_and_silence_is_nothing() {
        let pad = heard(&sound(10.0, |t| 0.02 * (2.0 * PI * 330.0 * t).sin())).unwrap();
        assert!(pad.energy < 0.3, "energy {} {:?}", pad.energy, pad.bpm);
        assert!(pad.bpm.is_none(), "{:?}", pad.bpm);
        assert!(heard(&sound(10.0, |_| 0.0)).is_none());
        assert!(heard(&track(124.0, 2.0)).is_none(), "too little heard yet");
    }

    /// **A track that eases off is heard to move down a band.**
    #[test]
    fn music_easing_off_is_heard() {
        let loud = heard(&track(124.0, 10.0)).unwrap();
        let soft: Vec<f32> = track(124.0, 10.0).into_iter().map(|s| s * 0.05).collect();
        let quiet = heard(&soft).unwrap();
        assert!(
            quiet.energy < loud.energy - 0.25,
            "{} then {}",
            loud.energy,
            quiet.energy
        );
    }
}
