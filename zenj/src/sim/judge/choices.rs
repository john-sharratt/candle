//! The songs chosen, judged as each comes in: never a track twice, nor the
//! same song under another id; no artist again within three tracks; the
//! energy near what the curve asks, the mood and the tempo moving by steps
//! from the track before; nothing peak-time before the party, and the
//! energy never rising through the wind-down.

use chrono::{DateTime, Local};

use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::phase::Phase;
use super::Check;
use crate::brain::transition::tempo_gap;
use crate::library::matching::same_song;
use crate::music::Profile;

/// How far a track's energy may stand from the curve's.
pub const CURVE: f32 = 0.3;
/// The widest step in energy from one track to the next.
pub const MOOD_STEP: f32 = 0.25;
/// The widest step in tempo from one track to the next, as a share, half
/// and double time allowed.
pub const TEMPO_STEP: f32 = 0.08;
/// The tracks back an artist may not come again within.
pub const ARTIST_GAP: usize = 2;
/// Energy over which a track is peak-time.
pub const PEAK: f32 = 0.65;
/// How far the energy may rise from one track to the next in the wind-down.
pub const WIND_DOWN_RISE: f32 = 0.05;

#[derive(Default)]
pub struct Choices {
    played: Vec<(Profile, DateTime<Local>)>,
}

impl Check for Choices {
    fn see(&mut self, m: &Moment<'_>, out: &mut Vec<Failure>) {
        for &n in &m.entered {
            let Some(p) = m.profile(m.deck(n)) else {
                continue;
            };
            let mut fail = |rule, what: String| {
                out.push(Failure {
                    at: m.at,
                    phase: m.phase,
                    rule,
                    what,
                })
            };
            let t = &p.title;
            if let Some((_, when)) = self.played.iter().find(|(q, _)| q.id == p.id) {
                fail(
                    Rule::Repeat,
                    format!("{t} again, first heard at {}", when.format("%H:%M")),
                );
            } else if let Some((q, _)) = self
                .played
                .iter()
                .find(|(q, _)| same_song(&q.title, &q.artist_line(), &p.title, &p.artists))
            {
                fail(
                    Rule::SameSong,
                    format!("{t} is {} again under another id", q.title),
                );
            }
            if let Some(a) = self
                .played
                .iter()
                .rev()
                .take(ARTIST_GAP)
                .flat_map(|(q, _)| &q.artists)
                .find(|a| p.artists.contains(a))
            {
                fail(
                    Rule::SameArtist,
                    format!("{a} again within {} tracks", ARTIST_GAP + 1),
                );
            }
            if (p.energy - m.target).abs() > CURVE {
                fail(
                    Rule::OffCurve,
                    format!(
                        "{t} at energy {:.2} where the curve asks {:.2}",
                        p.energy, m.target
                    ),
                );
            }
            if m.phase == Phase::BeforeParty && p.energy > PEAK {
                fail(
                    Rule::EarlyPeak,
                    format!("{t} at energy {:.2} before the doors", p.energy),
                );
            }
            if let Some((q, _)) = self.played.last() {
                if (p.energy - q.energy).abs() > MOOD_STEP {
                    fail(
                        Rule::MoodSwing,
                        format!("energy {:.2} to {:.2} into {t}", q.energy, p.energy),
                    );
                }
                if tempo_gap(q.grid.bpm, p.grid.bpm) > TEMPO_STEP {
                    fail(
                        Rule::TempoLeap,
                        format!("{:.1} to {:.1} BPM into {t}", q.grid.bpm, p.grid.bpm),
                    );
                }
                if m.phase == Phase::WindDown && p.energy > q.energy + WIND_DOWN_RISE {
                    fail(
                        Rule::WindDownRise,
                        format!("energy {:.2} up to {:.2} into {t}", q.energy, p.energy),
                    );
                }
            }
            self.played.push((p.clone(), m.at));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::super::failure::Rule;
    use crate::music::track::fixture::club;
    use crate::music::Profile;
    use crate::sim::judge::tests::{at, Rig};

    fn told(r: Rig) -> Vec<String> {
        r.verdict()
            .failures
            .iter()
            .filter(|f| {
                matches!(
                    f.rule,
                    Rule::Repeat
                        | Rule::SameSong
                        | Rule::SameArtist
                        | Rule::OffCurve
                        | Rule::MoodSwing
                        | Rule::TempoLeap
                        | Rule::EarlyPeak
                        | Rule::WindDownRise
                )
            })
            .map(|f| f.to_string())
            .collect()
    }

    fn by(mut p: Profile, title: &str, artist: &str) -> Profile {
        p.title = title.into();
        p.artists = vec![artist.into()];
        p
    }

    /// Each of `ids` played on decks 1 and 2 in turn, a cut every 10 s.
    fn set(r: &mut Rig, ids: &[&str]) {
        for (i, id) in ids.iter().enumerate() {
            let (on, off) = if i % 2 == 0 { (1, 2) } else { (2, 1) };
            r.rb.decks[off - 1].playing = false;
            r.play(on as u8, id);
            r.run(10_000.0);
        }
    }

    /// **A set that steps through its moods, tempos and artists is clean.**
    #[test]
    fn a_set_by_steps_is_clean() {
        let mut r = Rig::new(
            vec![
                by(club("a", 120.0, "8A", 0.45), "One", "Ana"),
                by(club("b", 122.0, "8A", 0.55), "Two", "Ben"),
                by(club("c", 124.0, "8A", 0.6), "Three", "Cy"),
                by(club("d", 124.0, "8A", 0.5), "Four", "Ana"),
            ],
            at(22, 0),
        );
        set(&mut r, &["a", "b", "c", "d"]);
        assert!(told(r).is_empty());
    }

    /// **A track twice, a song again under another id, an artist back
    /// within three, a swing in mood, a leap in tempo, off the curve.**
    #[test]
    fn the_choices_a_set_must_not_make() {
        let mut r = Rig::new(
            vec![
                by(club("a", 120.0, "8A", 0.5), "One", "Ana"),
                by(club("b", 120.0, "8A", 0.5), "Two", "Ben"),
                by(club("a2", 120.0, "8A", 0.5), "One (Remastered)", "Ana"),
                by(club("c", 135.0, "8A", 0.9), "Three", "Cy"),
            ],
            at(22, 0),
        );
        set(&mut r, &["a", "b", "a", "a2", "c"]);
        assert_eq!(
            told(r),
            [
                "22:00:20.005 [the party] repeat: One again, first heard at 22:00",
                "22:00:20.005 [the party] same artist: Ana again within 3 tracks",
                "22:00:30.005 [the party] same song: One (Remastered) is One again under another id",
                "22:00:30.005 [the party] same artist: Ana again within 3 tracks",
                "22:00:40.005 [the party] off the curve: Three at energy 0.90 where the curve asks 0.50",
                "22:00:40.005 [the party] mood swing: energy 0.50 to 0.90 into Three",
                "22:00:40.005 [the party] tempo leap: 120.0 to 135.0 BPM into Three",
            ]
        );
    }

    /// **A peak-time track before the doors, the energy rising in the
    /// wind-down.**
    #[test]
    fn early_peaks_and_a_rising_wind_down() {
        let mut r = Rig::new(
            vec![
                by(club("a", 120.0, "8A", 0.66), "Peak", "Ana"),
                by(club("b", 120.0, "8A", 0.45), "Low", "Ben"),
                by(club("c", 120.0, "8A", 0.55), "Up", "Cy"),
            ],
            at(19, 0),
        );
        r.target = 0.6;
        set(&mut r, &["a"]);
        r.at = at(2, 0);
        r.target = 0.45;
        set(&mut r, &["b", "c"]);
        assert_eq!(
            told(r),
            [
                "19:00:00.005 [before the party] early peak: Peak at energy 0.66 before the doors",
                "02:00:10.005 [the wind-down] wind-down rise: energy 0.45 up to 0.55 into Up",
            ]
        );
    }
}
