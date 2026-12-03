//! What the room hears of the master: never silence once the music has
//! started — but for a beat — until the set is over; never far over one deck
//! at full; never a murmur through the party once its first track is in;
//! never a jump in level.

use std::collections::VecDeque;

use super::episode::{Episode, Span};
use super::failure::{Failure, Rule};
use super::moment::{Moment, HEARD};
use super::phase::Phase;
use super::Check;

/// The longest silence that is not one: a beat.
pub const SILENCE_MS: f64 = 600.0;
/// The master's level over which it is too loud: two decks near full.
pub const LOUD: f32 = 1.6;
/// How long it may stand too loud: a beat.
pub const LOUD_MS: f64 = 600.0;
/// The master's level under which the party is a murmur.
pub const QUIET: f32 = 0.35;
/// How long the party may stand that low: a breakdown's few bars.
pub const QUIET_MS: f64 = 8_000.0;
/// A change in level that is a jump, and the time it happens within.
pub const JUMP: f32 = 0.6;
pub const JUMP_MS: f64 = 100.0;

#[derive(Default)]
pub struct Sound {
    started: bool,
    silence: Episode,
    loud: Episode,
    peak: f32,
    quiet: Episode,
    floor: f32,
    /// Whether a track has come in since the doors.
    opened: bool,
    /// The level over the last [`JUMP_MS`].
    recent: VecDeque<f32>,
    /// Wall time until another jump is told.
    hold_ms: f64,
}

fn secs(s: &Span) -> f64 {
    s.ms / 1000.0
}

impl Sound {
    fn told(&mut self, s: Option<Span>, rule: Rule, out: &mut Vec<Failure>) {
        let Some(s) = s else { return };
        let what = match rule {
            Rule::Silence => format!("nothing heard for {:.1} s", secs(&s)),
            Rule::TooLoud => format!("the master at {:.2} for {:.1} s", self.peak, secs(&s)),
            _ => format!("the master down at {:.2} for {:.1} s", self.floor, secs(&s)),
        };
        out.push(Failure {
            at: s.from,
            phase: s.phase,
            rule,
            what,
        });
    }
}

impl Check for Sound {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        let level = m.level();
        self.started |= level > HEARD;
        let live = self.started && m.phase != Phase::End;

        let s = self
            .silence
            .step(live && level <= HEARD, m.at, m.phase, m.step_ms, SILENCE_MS);
        self.told(s, Rule::Silence, out);

        let loud = level > LOUD;
        if !self.loud.running() {
            self.peak = 0.0;
        }
        if loud {
            self.peak = self.peak.max(level);
        }
        let s = self.loud.step(loud, m.at, m.phase, m.step_ms, LOUD_MS);
        self.told(s, Rule::TooLoud, out);

        // The party is loud from its first track in: the afternoon's last
        // plays out at the background's level until the blend that opens it.
        let party = matches!(m.phase, Phase::DuringParty | Phase::WindDown);
        self.opened |= party && !m.entered.is_empty();
        let quiet = self.opened && party && level > HEARD && level < QUIET;
        if !self.quiet.running() {
            self.floor = f32::MAX;
        }
        if quiet {
            self.floor = self.floor.min(level);
        }
        let s = self.quiet.step(quiet, m.at, m.phase, m.step_ms, QUIET_MS);
        self.told(s, Rule::TooQuiet, out);

        // A jump: between two levels both heard — a start or a stop is
        // silence's to tell.
        let window = (JUMP_MS / m.step_ms).round().max(1.0) as usize;
        self.hold_ms = (self.hold_ms - m.step_ms).max(0.0);
        if let Some(&before) = self.recent.front() {
            if self.recent.len() >= window
                && before > HEARD
                && level > HEARD
                && (level - before).abs() > JUMP
                && self.hold_ms <= 0.0
            {
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::VolumeJump,
                    what: format!(
                        "the master went from {before:.2} to {level:.2} within {JUMP_MS:.0} ms"
                    ),
                });
                self.hold_ms = 1_000.0;
            }
        }
        self.recent.push_back(level);
        while self.recent.len() > window {
            self.recent.pop_front();
        }
    }

    fn finish(&mut self, _m: &Moment<'_>, out: &mut Vec<Failure>) {
        let s = self.silence.close(SILENCE_MS);
        self.told(s, Rule::Silence, out);
        let s = self.loud.close(LOUD_MS);
        self.told(s, Rule::TooLoud, out);
        let s = self.quiet.close(QUIET_MS);
        self.told(s, Rule::TooQuiet, out);
    }
}

#[cfg(test)]
mod tests {
    use crate::music::track::fixture::club;
    use crate::sim::judge::failure::{Rule, Verdict};
    use crate::sim::judge::tests::{at, Rig};

    fn rig() -> Rig {
        let mut r = Rig::new(
            vec![club("a", 120.0, "8A", 0.5), club("b", 120.0, "8A", 0.5)],
            at(21, 0),
        );
        r.play(1, "a");
        r
    }

    fn told(v: &Verdict) -> Vec<String> {
        v.failures
            .iter()
            .filter(|f| {
                matches!(
                    f.rule,
                    Rule::Silence | Rule::TooLoud | Rule::TooQuiet | Rule::VolumeJump
                )
            })
            .map(|f| f.to_string())
            .collect()
    }

    /// **One deck at full, steady, is clean; a stop is silence, told from
    /// when it began with its length.**
    #[test]
    fn a_stop_is_silence() {
        let mut r = rig();
        r.run(10_000.0);
        r.rb.decks[0].playing = false;
        r.run(2_000.0);
        r.rb.decks[0].playing = true;
        r.run(1_000.0);
        assert_eq!(
            told(&r.verdict()),
            ["21:00:10.005 [the party] silence: nothing heard for 2.0 s"]
        );
    }

    /// **Silence before the music starts, and after the end, is no fault; a
    /// gap of half a beat is none either.**
    #[test]
    fn silence_that_is_not_one() {
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.5)], at(2, 59));
        r.run(5_000.0);
        r.play(1, "a");
        r.run(30_000.0);
        r.rb.decks[0].playing = false;
        r.run(250.0);
        r.rb.decks[0].playing = true;
        r.run(40_000.0);
        r.rb.decks[0].playing = false;
        r.run(10_000.0);
        r.verdict().assert_clean();
    }

    /// **The afternoon's last track plays on at the background's level past
    /// the doors until the party's first comes in; after that, low is too
    /// quiet.**
    #[test]
    fn the_background_plays_out_past_the_doors() {
        let mut r = Rig::new(
            vec![club("a", 120.0, "8A", 0.5), club("b", 120.0, "8A", 0.5)],
            at(19, 59),
        );
        r.play(1, "a");
        r.rb.decks[0].fader = 0.3;
        r.run(90_000.0);
        r.rb.decks[0].playing = false;
        r.play(2, "b");
        r.rb.decks[1].fader = 0.3;
        r.run(10_000.0);
        assert_eq!(
            told(&r.verdict()),
            ["20:00:30.005 [the party] too quiet: the master down at 0.30 for 10.0 s"]
        );
    }

    /// **A second deck slammed in at full is a jump, and two decks at full
    /// for a beat too loud; a fader slammed down is a jump; a murmur through
    /// the party is too quiet.**
    #[test]
    fn too_loud_a_jump_and_too_quiet() {
        let mut r = rig();
        r.run(1_000.0);
        r.play(2, "b");
        r.rb.decks[1].position_ms = r.rb.decks[0].position_ms;
        r.run(2_000.0);
        r.rb.decks[1].fader = 0.0;
        r.run(1_000.0);
        r.rb.decks[0].fader = 0.2;
        r.run(10_000.0);
        r.rb.decks[0].fader = 1.0;
        r.run(1_000.0);
        assert_eq!(
            told(&r.verdict()),
            [
                "21:00:01.005 [the party] volume jump: the master went from 1.00 to 2.00 within 100 ms",
                "21:00:01.005 [the party] too loud: the master at 2.00 for 2.0 s",
                "21:00:03.005 [the party] volume jump: the master went from 2.00 to 1.00 within 100 ms",
                "21:00:04.005 [the party] volume jump: the master went from 1.00 to 0.20 within 100 ms",
                "21:00:04.005 [the party] too quiet: the master down at 0.20 for 10.0 s",
                "21:00:14.005 [the party] volume jump: the master went from 0.20 to 1.00 within 100 ms",
            ]
        );
    }
}
