//! When each track comes in: a deck started under another heard starts on
//! that one's bar and at one of its phrases' starts, or a four-bar phrase
//! into one — or, let in unheard, is first heard at one — and the two are
//! heard together no longer than a long blend.

use std::mem::take;

use super::episode::Episode;
use super::failure::{Failure, Rule};
use super::moment::{in_time, octave, Moment, Seen};
use super::Check;

/// How far off the playing track's bar, in beats, a start may land.
pub const BAR_SLACK: f64 = 0.25;
/// How far from an octave of each other two tempos may be and be counted by it,
/// as a share of the tempo.
const OCTAVE_SLACK: f32 = 0.08;
/// How far from a phrase's start of the playing track, in beats.
pub const PHRASE_SLACK: f64 = 1.0;
/// The least a phrase is, in beats: four bars.
pub const PHRASE: f64 = 16.0;
/// How far ahead of a start the change it counts down to may be, in beats.
pub const RUN_IN: f64 = 96.0;
/// Bars two tracks may be heard together.
pub const BLEND_BARS: f64 = 64.0;

#[derive(Default)]
pub struct Blend {
    together: Episode,
    pair: (u8, u8),
    /// Decks started off a phrase and not heard yet, each with the deck it was
    /// started under: one heard first on a phrase was let in unheard before it.
    early: Vec<(u8, u8, Failure)>,
}

/// How far apart two beats stand within `bar` beats: a bar, or the loop one of
/// them goes round when that is shorter.
fn bar_apart(a: f64, b: f64, bar: f64) -> f64 {
    let d = (a - b).rem_euclid(bar);
    d.min(bar - d)
}

/// How far a song let in on its beat `own` stands off the bar of one on `beat`,
/// that it counts `times` over, within `bar` beats. In half time two bars are
/// one, and a phrase may start on the second of a pair: the bars are counted
/// from the start of the phrase it is in, `bounds` being the starts, or back from
/// one within [`RUN_IN`], where the two change together ([`phrase_apart`]).
fn off_bar(own: f64, bounds: &[u32], beat: f64, times: f64, bar: f64) -> f64 {
    let off = |from: f64| bar_apart(own, (beat - from) * times, bar);
    if times >= 1.0 {
        return off(0.0);
    }
    let starts = bounds.iter().map(|&b| f64::from(b));
    let since = starts.clone().filter(|&b| b <= beat).fold(0.0, f64::max);
    starts
        .filter(|b| (0.0..=RUN_IN).contains(&(b - beat)))
        .map(off)
        .fold(off(since), f64::min)
}

/// How far `beat` stands from a phrase's start, `bounds` being the starts,
/// or from a four-bar phrase within one, counted from its start — or, let in
/// under a phrase of another length, from a whole number of four-bar phrases
/// before a start within [`RUN_IN`]: the two then change on it together.
fn phrase_apart(bounds: &[u32], beat: f64) -> f64 {
    let near = bounds
        .iter()
        .map(|&b| (beat - f64::from(b)).abs())
        .fold(f64::MAX, f64::min);
    let within = bounds
        .iter()
        .map(|&b| beat - f64::from(b))
        .filter(|&since| since >= 0.0)
        .fold(f64::MAX, f64::min)
        .rem_euclid(PHRASE);
    let ahead = bounds
        .iter()
        .map(|&b| f64::from(b) - beat)
        .filter(|to| (0.0..=RUN_IN).contains(to))
        .map(|to| (to % PHRASE).min(PHRASE - to % PHRASE))
        .fold(f64::MAX, f64::min);
    near.min(within).min(PHRASE - within).min(ahead)
}

impl Blend {
    /// Each deck let in unheard off a phrase, once it is heard or stopped:
    /// told unless the deck it came in under is on a phrase then.
    fn tell_early(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        let (settled, waiting) = take(&mut self.early)
            .into_iter()
            .partition::<Vec<_>, _>(|(n, _, _)| m.deck(*n).heard() || !m.deck(*n).playing);
        self.early = waiting;
        for (n, under, off) in settled {
            let o = m.deck(under);
            let on = m
                .profile(o)
                .is_some_and(|q| phrase_apart(&q.boundaries(), o.beat) <= PHRASE_SLACK);
            if !(on && m.deck(n).heard()) {
                out.push(off);
            }
        }
    }

    fn tell_long(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>, close: bool) {
        let bar_ms = 4.0 * m.beat_ms();
        let s = match close {
            true => self.together.close(BLEND_BARS * bar_ms),
            false => None,
        };
        if let Some(s) = s {
            out.push(Failure {
                at: s.from,
                phase: s.phase,
                rule: Rule::LongBlend,
                what: format!(
                    "decks {} and {} heard together for {:.0} bars",
                    self.pair.0,
                    self.pair.1,
                    s.ms / bar_ms
                ),
            });
        }
    }
}

impl Check for Blend {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for &n in &m.started {
            let d = m.deck(n);
            let Some(o) = m
                .heard()
                .filter(|o| o.number != n)
                .max_by(|a, b| a.level.total_cmp(&b.level))
            else {
                continue;
            };
            let (Some(p), Some(q)) = (m.profile(d), m.profile(o)) else {
                continue;
            };
            let bar = o.round.map_or(4.0, |r| r.min(4.0));
            // Two tempos that are no octave of each other each keep their own bars.
            let (apart, _) = in_time(o, d);
            let times = match apart <= d.bpm * OCTAVE_SLACK {
                true => octave(o, d),
                false => 1.0,
            };
            let off = off_bar(d.beat, &q.boundaries(), o.beat, times, bar);
            if off > BAR_SLACK {
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::OffBar,
                    what: format!(
                        "{} started {off:.2} beats off the bar of {}",
                        p.title, q.title
                    ),
                });
            }
            let near = phrase_apart(&q.boundaries(), o.beat);
            if near > PHRASE_SLACK {
                let off = Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::OffPhrase,
                    what: format!(
                        "{} started on beat {:.1} of {}, {near:.1} beats from a phrase",
                        p.title, o.beat, q.title
                    ),
                };
                match d.heard() {
                    true => out.push(off),
                    false => self.early.push((n, o.number, off)),
                }
            }
        }
        self.tell_early(m, out);

        let pair = m
            .pair()
            .map(|(a, b): (&Seen, &Seen)| (a.number.min(b.number), a.number.max(b.number)));
        if pair.is_some_and(|p| p != self.pair) || pair.is_none() {
            self.tell_long(m, out, true);
        }
        if let Some(p) = pair {
            self.pair = p;
            let bar_ms = 4.0 * m.beat_ms();
            self.together
                .step(true, m.at, m.phase, m.step_ms, BLEND_BARS * bar_ms);
        }
    }

    fn finish(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        out.extend(self.early.drain(..).map(|(_, _, off)| off));
        self.tell_long(m, out, true);
    }
}

#[cfg(test)]
mod tests {
    use super::super::failure::Rule;
    use super::{off_bar, phrase_apart};
    use crate::music::track::fixture::{club, track};
    use crate::sim::judge::tests::{at, Rig};

    /// **A phrase's start, and every four bars from it, is on the phrase**,
    /// phrases that are not whole fours of bars included; and so is every four
    /// bars back from the next.
    #[test]
    fn four_bars_into_a_phrase_is_on_it() {
        let apart = |beat| phrase_apart(&[0, 52, 116], beat);
        assert_eq!(
            [0.0, 16.0, 36.0, 40.0, 52.0, 68.0, 76.0, 140.0].map(apart),
            [0.0, 0.0, 0.0, 4.0, 0.0, 0.0, 8.0, 8.0]
        );
    }

    /// **In half time the bars are counted from the phrase**: 452 on, where one
    /// starts, is on the bar of a song at half the tempo and 456 is not, unless a
    /// phrase to change on lies whole bars of it ahead; at the same tempo beats
    /// are counted from the first.
    #[test]
    fn half_time_is_counted_from_the_phrase() {
        let off = |bounds: &[u32], beat, times| off_bar(0.0, bounds, beat, times, 4.0);
        let one = [0, 64, 452];
        assert_eq!(
            [452.0, 456.0, 460.0].map(|b| off(&one, b, 0.5)),
            [0.0, 2.0, 0.0]
        );
        assert_eq!([452.0, 454.0].map(|b| off(&one, b, 1.0)), [0.0, 2.0]);
        assert_eq!(off(&[432, 456], 452.0, 0.5), 2.0);
        assert_eq!(
            off(&[432, 456, 516], 452.0, 0.5),
            0.0,
            "64 before the outro"
        );
    }

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .failures
            .iter()
            .filter(|f| matches!(f.rule, Rule::OffBar | Rule::OffPhrase | Rule::LongBlend))
            .map(|f| f.to_string())
            .collect()
    }

    fn rig() -> Rig {
        let mut r = Rig::new(
            vec![club("a", 120.0, "8A", 0.5), club("b", 120.0, "8A", 0.5)],
            at(22, 0),
        );
        r.play(1, "a");
        r
    }

    /// **Started at the outgoing's phrase, on its bar, for 16 bars: clean.**
    /// Beat 64 of a 120 BPM track is 32 s in.
    #[test]
    fn on_the_phrase_and_the_bar() {
        let mut r = rig();
        r.run(31_995.0);
        r.play(2, "b");
        r.run(32_000.0);
        r.rb.decks[0].playing = false;
        r.run(1_000.0);
        assert!(told(r).is_empty());
    }

    /// **Started a beat and a half off the bar and mid-phrase, then held
    /// together for 70 bars.** Tracks of 512 beats with no phrases, so a
    /// phrase starts every 32 beats.
    #[test]
    fn off_the_bar_off_the_phrase_and_too_long() {
        let mut r = Rig::new(
            vec![
                track("a", 120.0, "8A", 0.5, 512, &[]),
                track("b", 120.0, "8A", 0.5, 512, &[]),
            ],
            at(22, 0),
        );
        r.play(1, "a");
        r.run(20_745.0);
        r.play(2, "b");
        r.run(140_000.0);
        assert_eq!(
            told(r),
            [
                "22:00:20.750 [the party] off the bar: b title started 1.49 beats off the bar of a title",
                "22:00:20.750 [the party] off the phrase: b title started on beat 41.5 of a title, 6.5 beats from a phrase",
                "22:00:20.750 [the party] long blend: decks 1 and 2 heard together for 70 bars",
            ]
        );
    }

    /// **Two tempos no octave apart each count their own bars**: 94 under 134 is
    /// nearer its half than its like and is neither, so a start on beat 36, a
    /// bar, is a start on a bar.
    #[test]
    fn tempos_that_are_no_octave_are_not_counted_by_one() {
        let mut r = Rig::new(
            vec![
                track("a", 134.0, "8A", 0.5, 512, &[]),
                track("b", 94.0, "8A", 0.5, 512, &[]),
            ],
            at(22, 0),
        );
        r.play(1, "a");
        r.run(36.0 * 60_000.0 / 134.0 - 5.0);
        r.play(2, "b");
        r.run(1_000.0);
        assert!(told(r).iter().all(|f| !f.contains("off the bar")));
    }

    /// **Started a bar early with its fader down and brought up on the
    /// phrase: clean; brought up two bars past it: told.**
    #[test]
    fn let_in_unheard_it_is_judged_where_it_is_heard() {
        let heard_at = |ms: f64| {
            let mut r = rig();
            r.run(29_995.0);
            r.play(2, "b");
            r.rb.decks[1].fader = 0.0;
            r.run(ms);
            r.rb.decks[1].fader = 1.0;
            r.run(100.0);
            r.rb.decks[0].playing = false;
            r.run(1_000.0);
            told(r)
        };
        assert!(heard_at(2_005.0).is_empty());
        assert_eq!(
            heard_at(6_005.0),
            ["22:00:30.000 [the party] off the phrase: b title started on beat 60.0 of a title, 4.0 beats from a phrase"]
        );
    }

    /// **Two decks are on one bar when they stand together in the shorter of
    /// the bar and the loop one goes round.**
    #[test]
    fn a_bar_is_as_long_as_the_loop() {
        assert_eq!(super::bar_apart(12.0, 9.0, 4.0), 1.0);
        assert_eq!(super::bar_apart(12.0, 9.0, 1.0), 0.0);
        assert_eq!(super::bar_apart(12.0, 9.25, 0.5), 0.25);
    }
}
