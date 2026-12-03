//! The tempo the room hears: no deck heard pitched past what a listener
//! takes for the track itself, and the tempo on air never lurching — a ride
//! moves it a step at a time.

use std::collections::VecDeque;

use super::episode::Episode;
use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::Check;
use crate::music::TrackId;

/// How far from its own tempo a heard deck may play: past 8 % a track is
/// audibly not itself.
pub const PITCH: f32 = 0.08;
/// How long a deck may stand pitched past it before it is a fault.
pub const PITCH_MS: f64 = 2_000.0;
/// How far the tempo on air may move within [`LURCH_MS`].
pub const LURCH_BPM: f32 = 2.0;
pub const LURCH_MS: f64 = 1_000.0;

#[derive(Default)]
pub struct Tempo {
    pitched: [Episode; 4],
    worst: [f32; 4],
    /// The deck on air's tempo over the last [`LURCH_MS`]: deck, track, tempo.
    recent: VecDeque<(u8, TrackId, f32)>,
    hold_ms: f64,
}

impl Check for Tempo {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for d in m.decks.iter().take(4) {
            let i = usize::from(d.number) - 1;
            let off = d.bpm / d.own_bpm.max(1.0) - 1.0;
            let pitched = d.heard() && off.abs() > PITCH;
            if !self.pitched[i].running() {
                self.worst[i] = 0.0;
            }
            if pitched && off.abs() > self.worst[i].abs() {
                self.worst[i] = off;
            }
            if let Some(s) = self.pitched[i].step(pitched, m.at, m.phase, m.step_ms, PITCH_MS) {
                out.push(Failure {
                    at: s.from,
                    phase: s.phase,
                    rule: Rule::Pitched,
                    what: format!(
                        "deck {} pitched {:+.1} % off its {:.1} BPM for {:.1} s",
                        d.number,
                        self.worst[i] * 100.0,
                        d.own_bpm,
                        s.ms / 1000.0
                    ),
                });
            }
        }

        let window = (LURCH_MS / m.step_ms).round().max(1.0) as usize;
        self.hold_ms = (self.hold_ms - m.step_ms).max(0.0);
        let Some(d) = m.loudest() else {
            self.recent.clear();
            return;
        };
        let Some(track) = d.track.clone() else { return };
        if self
            .recent
            .back()
            .is_some_and(|(n, t, _)| *n != d.number || *t != track)
        {
            self.recent.clear();
        }
        if let Some((_, _, before)) = self.recent.front() {
            if self.recent.len() >= window
                && (d.bpm - before).abs() > LURCH_BPM
                && self.hold_ms <= 0.0
            {
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::TempoLurch,
                    what: format!(
                        "deck {} went from {before:.2} to {:.2} BPM within a second",
                        d.number, d.bpm
                    ),
                });
                self.hold_ms = 2_000.0;
            }
        }
        self.recent.push_back((d.number, track, d.bpm));
        while self.recent.len() > window {
            self.recent.pop_front();
        }
    }

    fn finish(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for (i, e) in self.pitched.iter_mut().enumerate() {
            if let Some(s) = e.close(PITCH_MS) {
                out.push(Failure {
                    at: s.from,
                    phase: s.phase,
                    rule: Rule::Pitched,
                    what: format!(
                        "deck {} pitched {:+.1} % off its {:.1} BPM for {:.1} s",
                        i + 1,
                        self.worst[i] * 100.0,
                        m.decks[i].own_bpm,
                        s.ms / 1000.0
                    ),
                });
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::music::track::fixture::club;
    use crate::sim::judge::tests::{at, Rig};

    /// **A ride a step at a time is clean; the fader knocked to +10 % is a
    /// lurch and a pitch the room hears.**
    #[test]
    fn a_ride_is_clean_and_a_knock_is_not() {
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.5)], at(22, 0));
        r.play(1, "a");
        for _ in 0..40 {
            r.rb.decks[0].tempo_step(true);
            r.run(500.0);
        }
        r.rb.decks[0].tempo_fader(1.0);
        r.run(3_000.0);
        r.rb.decks[0].tempo_fader(0.5);
        r.run(1_000.0);
        let v = r.verdict();
        let told: Vec<String> = v.failures.iter().map(|f| f.to_string()).collect();
        assert_eq!(
            told,
            [
                "22:00:20.005 [the party] tempo lurch: deck 1 went from 122.34 to 132.00 BPM within a second",
                "22:00:20.005 [the party] pitched: deck 1 pitched +10.0 % off its 120.0 BPM for 3.0 s",
                "22:00:23.005 [the party] tempo lurch: deck 1 went from 132.00 to 120.00 BPM within a second",
            ]
        );
    }
}
