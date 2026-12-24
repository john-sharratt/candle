//! Decks running to idle: no deck heard played out to its track's end
//! before the set's last; the deck on air never near its end with nothing
//! ready on another; no loop held on air for long; no deck left alone with a
//! stem muted; and after the set's end
//! nothing new started, the last track let ring out.

use std::collections::HashSet;

use chrono::{DateTime, Duration, Local};

use super::episode::{Episode, Span};
use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::phase::Phase;
use super::Check;
use crate::music::TrackId;

/// Bars left on air under which the next must be on a deck.
pub const READY_BARS: f64 = 16.0;
/// Bars a loop may hold on air.
pub const LOOP_BARS: f64 = 64.0;
/// How long after the set's end music may still be heard: the last
/// track's tail.
pub const RING_OUT: i64 = 15;
/// Bars a deck may be heard alone with a stem muted: the moment before the
/// next is up, or after the playing one is gone.
pub const MUTED_BARS: f64 = 4.0;

pub struct Idle {
    muted: [Episode; 4],
    end: DateTime<Local>,
    was_heard: [bool; 4],
    /// Every track heard.
    heard: HashSet<TrackId>,
    /// The tracks on air that were told as not followed.
    unready: HashSet<TrackId>,
    looping: [Episode; 4],
    told_ringing: bool,
}

impl Idle {
    pub fn new(end: DateTime<Local>) -> Idle {
        Idle {
            muted: Default::default(),
            end,
            was_heard: [false; 4],
            heard: HashSet::new(),
            unready: HashSet::new(),
            looping: Default::default(),
            told_ringing: false,
        }
    }
}

impl Check for Idle {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for d in m.decks.iter().take(4) {
            let i = usize::from(d.number) - 1;
            let title = m.profile(d).map_or("?", |p| p.title.as_str());
            // Ran out: heard a step ago, at its end and stopped now — the set's
            // last track excepted, which rings out.
            if self.was_heard[i] && !d.playing && d.at_end() && m.phase != Phase::End {
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::RanOut,
                    what: format!("deck {} played {title} to its end", d.number),
                });
            }
            self.was_heard[i] = d.heard();
            if d.heard() {
                if let Some(t) = &d.track {
                    self.heard.insert(t.clone());
                }
            }
            let bar_ms = 4.0 * d.ms_per_beat();
            if let Some(s) = self.looping[i].step(
                d.heard() && d.looping,
                m.at,
                m.phase,
                m.step_ms,
                LOOP_BARS * bar_ms,
            ) {
                out.push(Failure {
                    at: s.from,
                    phase: s.phase,
                    rule: Rule::StuckLoop,
                    what: format!(
                        "deck {} held a loop on air for {:.0} bars",
                        d.number,
                        s.ms / bar_ms
                    ),
                });
            }
            let alone = d.heard() && m.heard().count() == 1;
            if let Some(s) = self.muted[i].step(
                alone && d.muted,
                m.at,
                m.phase,
                m.step_ms,
                MUTED_BARS * bar_ms,
            ) {
                out.push(left_muted(d.number, s, bar_ms));
            }
        }

        // Nothing ready: the deck on air inside its last bars, its end
        // before the set's, and no other deck playing or holding a track not
        // yet heard.
        if let Some(d) = m.loudest().filter(|_| m.phase != Phase::End) {
            let left_bars = d.left_ms() / d.ms_per_beat() / 4.0;
            let ends = m.at + Duration::milliseconds(d.left_ms() as i64);
            let ready = m.decks.iter().any(|o| {
                o.number != d.number
                    && (o.playing || o.track.as_ref().is_some_and(|t| !self.heard.contains(t)))
            });
            if let Some(t) = &d.track {
                if left_bars < READY_BARS
                    && ends < self.end
                    && !ready
                    && self.unready.insert(t.clone())
                {
                    let title = m.profile(d).map_or("?", |p| p.title.as_str());
                    out.push(Failure {
                        at: m.at,
                        phase: m.phase,
                        rule: Rule::Unready,
                        what: format!(
                            "deck {} has {left_bars:.0} bars of {title} left and nothing is ready to follow it",
                            d.number
                        ),
                    });
                }
            }
        }

        if m.phase == Phase::End {
            for &n in &m.entered {
                let title = m.profile(m.deck(n)).map_or("?", |p| p.title.as_str());
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::AfterEnd,
                    what: format!("{title} started on deck {n} after the set's end"),
                });
            }
            if m.at >= self.end + Duration::minutes(RING_OUT)
                && m.heard().next().is_some()
                && !self.told_ringing
            {
                self.told_ringing = true;
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule: Rule::AfterEnd,
                    what: format!("music still heard {RING_OUT} minutes after the set's end"),
                });
            }
        }
    }

    fn finish(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for (i, e) in self.looping.iter_mut().enumerate() {
            let bar_ms = 4.0 * m.decks[i].ms_per_beat();
            if let Some(s) = e.close(LOOP_BARS * bar_ms) {
                out.push(Failure {
                    at: s.from,
                    phase: s.phase,
                    rule: Rule::StuckLoop,
                    what: format!(
                        "deck {} held a loop on air for {:.0} bars",
                        i + 1,
                        s.ms / bar_ms
                    ),
                });
            }
        }
        for (i, e) in self.muted.iter_mut().enumerate() {
            let bar_ms = 4.0 * m.decks[i].ms_per_beat();
            if let Some(s) = e.close(MUTED_BARS * bar_ms) {
                out.push(left_muted(i as u8 + 1, s, bar_ms));
            }
        }
    }
}

/// Deck `n` heard alone with a stem muted over `s`.
fn left_muted(n: u8, s: Span, bar_ms: f64) -> Failure {
    Failure {
        at: s.from,
        phase: s.phase,
        rule: Rule::LeftMuted,
        what: format!(
            "deck {n} played alone with a stem muted for {:.0} bars",
            s.ms / bar_ms
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::failure::Rule;
    use crate::music::track::fixture::club;
    use crate::sim::judge::tests::{at, Rig};

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .failures
            .iter()
            .filter(|f| {
                matches!(
                    f.rule,
                    Rule::RanOut
                        | Rule::Unready
                        | Rule::StuckLoop
                        | Rule::AfterEnd
                        | Rule::LeftMuted
                )
            })
            .map(|f| f.to_string())
            .collect()
    }

    /// **A track left to play out with nothing ready: nothing ready inside
    /// its last 16 bars, then run out.** A 256-beat track at 120 BPM lasts
    /// 128 s; 16 bars are 32 s.
    #[test]
    fn a_track_played_out_with_nothing_ready() {
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.5)], at(22, 0));
        r.play(1, "a");
        r.run(130_000.0);
        assert_eq!(
            told(r),
            [
                "22:01:36.005 [the party] nothing ready: deck 1 has 16 bars of a title left and nothing is ready to follow it",
                "22:02:08.000 [the party] ran out: deck 1 played a title to its end",
            ]
        );
    }

    /// **A stem still muted on the deck alone on air is told**, once past
    /// four bars (8 s at 120 BPM); three bars of it is a mix's tail.
    #[test]
    fn a_stem_left_muted() {
        let mut r = Rig::new(vec![club("a", 120.0, "8A", 0.5)], at(22, 0));
        r.play(1, "a");
        r.run(4_000.0);
        r.rb.decks[0].muted = [true, false];
        r.run(6_000.0);
        r.rb.decks[0].muted = [false; 2];
        r.run(2_000.0);
        r.rb.decks[0].muted = [true, false];
        r.run(10_000.0);
        r.rb.decks[0].muted = [false; 2];
        r.run(1_000.0);
        assert_eq!(
            told(r),
            ["22:00:12.005 [the party] left muted: deck 1 played alone with a stem muted for 5 bars"]
        );
    }

    /// **The next on a deck in time is clean, and so is the set's last
    /// track ringing out after the end; a track started after the end, a
    /// loop held for 64 bars, are not.**
    #[test]
    fn ready_in_time_the_last_track_and_after_the_end() {
        let mut r = Rig::new(
            vec![
                club("a", 120.0, "8A", 0.5),
                club("b", 120.0, "8A", 0.5),
                club("c", 120.0, "8A", 0.5),
            ],
            at(2, 58),
        );
        r.play(1, "a");
        r.rb.load(2, &crate::music::TrackId("b".into()));
        r.run(130_000.0);
        r.play(3, "c");
        r.rb.decks[2].auto_loop();
        r.run(140_000.0);
        assert_eq!(
            told(r),
            [
                "03:00:10.005 [the end] after the end: c title started on deck 3 after the set's end",
                "03:00:10.005 [the end] stuck loop: deck 3 held a loop on air for 70 bars",
            ]
        );
    }
}
