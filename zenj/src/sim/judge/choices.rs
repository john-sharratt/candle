//! The songs chosen, judged as each comes in: never a track twice, nor the
//! same song under another id; no artist again within three tracks; the
//! energy near what the curve asks, the mood and the tempo moving by steps
//! from the track before; nothing peak-time before the party, and the
//! energy never rising through the wind-down.
//!
//! A night that walks a ranking is shaped by it, not by the curve: a track
//! the ranking holds is judged by its step along it — never far the wrong
//! way, up before midnight, held through the hour after, down from 01:00 —
//! instead of by the curve; and since its stages lie at their own tempos, a
//! leap into a ranked track is cut in, and a failure only when the track
//! before also came in on one.

use std::sync::Arc;

use chrono::{DateTime, Duration, Local};

use super::failure::{Failure, Rule};
use super::moment::Moment;
use super::phase::Phase;
use super::Check;
use crate::ascent::spice::Colour;
use crate::ascent::{stands, Ranking};
use crate::brain::night::{FORGOTTEN, FORGOTTEN_HOME};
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
/// The same into a ranked song: the ranks bring the night down there, which
/// [`WRONG_WAY`] judges, and neighbours differ by a tenth.
pub const RANKED_RISE: f32 = 0.15;
/// How many ranks a step along the ranking may go the wrong way.
pub const WRONG_WAY: u32 = 20;
/// The same by day once the night is past the day's last song: it holds there
/// until the doors, and has no way but nearness, so a step back is judged only
/// past where the pace's fit is at its least (twice `shortlist::PACE_SPAN`).
pub const HELD_WAY: u32 = 40;
/// The last of the climb before midnight: only a song that ends in time for
/// the midnight track may start in it, and few near the pace do.
pub const RUN_UP: Duration = Duration::minutes(10);

/// The ranking a night walks, and its midnight: up to it, held for the
/// hour after, down from there.
pub struct Walked {
    pub ranking: Arc<Ranking>,
    pub midnight: DateTime<Local>,
}

#[derive(Default)]
pub struct Choices {
    played: Vec<(Profile, DateTime<Local>)>,
    walked: Option<Walked>,
    /// Whether the last track came in on a tempo leap.
    leapt: bool,
}

impl Choices {
    /// The choices of a night walking `walked`, when it walks one.
    pub fn new(walked: Option<Walked>) -> Choices {
        Choices {
            walked,
            ..Choices::default()
        }
    }

    /// `p`'s rank, when the night walks a ranking that holds it.
    fn rank(&self, p: &Profile) -> Option<u32> {
        self.walked.as_ref()?.ranking.rank_of(p)
    }

    /// Whether `p` is too much for before the doors: club music, where a
    /// ranking says what the day plays; above [`PEAK`] where none does.
    fn early(&self, p: &Profile) -> bool {
        match &self.walked {
            Some(w) => {
                let song = w.ranking.rank_of(p).and_then(|x| w.ranking.get(x));
                song.is_some_and(|t| Colour::of(t) == Colour::Club)
            }
            None => p.energy > PEAK,
        }
    }

    /// The step the night takes along its ranking into a song at `rank`, from
    /// where what has played leaves it; none when it is a change of colour.
    fn step(&self, rank: Option<u32>) -> Option<(u32, u32)> {
        let r = &self.walked.as_ref()?.ranking;
        let mut played: Vec<u32> = self
            .played
            .iter()
            .filter_map(|(p, _)| r.rank_of(p))
            .collect();
        let from = stands(r, &played)?;
        let to = rank?;
        played.push(to);
        (stands(r, &played)? == to).then_some((from, to))
    }

    /// How far the step from rank `from` to `to` at `at` goes against the
    /// night's way, in ranks. It has none in the [`RUN_UP`], when a song is
    /// taken for the time it lasts, nor by `day` among the day's own songs,
    /// most of which it plays, in the order they mix in, nor within
    /// [`HELD_WAY`] of where it holds past them.
    fn wrong_way(&self, from: u32, to: u32, at: DateTime<Local>, day: bool) -> u32 {
        let Some(w) = &self.walked else { return 0 };
        let doors = w.ranking.shape().doors;
        let near = from > doors && from.saturating_sub(to) <= HELD_WAY;
        if day && (from.max(to) <= doors || near) {
            0
        } else if at < w.midnight - RUN_UP {
            from.saturating_sub(to)
        } else if at < w.midnight + Duration::hours(1) {
            0
        } else {
            to.saturating_sub(from)
        }
    }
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
            // One heard long before may come again.
            let since = m.at
                - match m.phase {
                    Phase::WindDown => FORGOTTEN_HOME,
                    _ => FORGOTTEN,
                };
            let mut lately = self.played.iter().filter(|(_, at)| *at > since);
            if let Some((_, when)) = lately.clone().find(|(q, _)| q.id == p.id) {
                fail(
                    Rule::Repeat,
                    format!("{t} again, first heard at {}", when.format("%H:%M")),
                );
            } else if let Some((q, _)) =
                lately.find(|(q, _)| same_song(&q.title, &q.artist_line(), &p.title, &p.artists))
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
            let rank = self.rank(p);
            if rank.is_none() && (p.energy - m.target).abs() > CURVE {
                fail(
                    Rule::OffCurve,
                    format!(
                        "{t} at energy {:.2} where the curve asks {:.2}",
                        p.energy, m.target
                    ),
                );
            }
            if m.phase == Phase::BeforeParty && self.early(p) {
                fail(
                    Rule::EarlyPeak,
                    format!("{t} at energy {:.2} before the doors", p.energy),
                );
            }
            let mut leapt = false;
            if let Some((q, _)) = self.played.last() {
                if (p.energy - q.energy).abs() > MOOD_STEP {
                    fail(
                        Rule::MoodSwing,
                        format!("energy {:.2} to {:.2} into {t}", q.energy, p.energy),
                    );
                }

                let leap = tempo_gap(q.grid.bpm, p.grid.bpm) > TEMPO_STEP;
                let walking = rank.is_some();
                if leap && (!walking || self.leapt) {
                    let again = match walking {
                        true => ", a leap again",
                        false => "",
                    };
                    fail(
                        Rule::TempoLeap,
                        format!("{:.1} to {:.1} BPM into {t}{again}", q.grid.bpm, p.grid.bpm),
                    );
                }
                leapt = leap;
                // A change of colour is no step along the ranking: the walk
                // goes on from where it stood.
                if let Some((from, to)) = self.step(rank) {
                    let back = self.wrong_way(from, to, m.at, m.phase == Phase::BeforeParty);
                    if back > WRONG_WAY {
                        fail(
                            Rule::WrongWay,
                            format!("#{from} to #{to} into {t}, {back} ranks the wrong way"),
                        );
                    }
                }
                let rise = match walking {
                    true => RANKED_RISE,
                    false => WIND_DOWN_RISE,
                };
                if m.phase == Phase::WindDown && p.energy > q.energy + rise {
                    fail(
                        Rule::WindDownRise,
                        format!("energy {:.2} up to {:.2} into {t}", q.energy, p.energy),
                    );
                }
            }
            self.leapt = leapt;
            self.played.push((p.clone(), m.at));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::music::track::fixture::club;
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

    /// **A song heard before the party may come again as the night ends**,
    /// eight hours after, and no sooner.
    #[test]
    fn a_song_of_the_afternoon_may_come_again() {
        let again = |hour, minute| {
            let mut r = Rig::new(
                vec![
                    by(club("a", 120.0, "8A", 0.5), "One", "Ana"),
                    by(club("b", 120.0, "8A", 0.5), "Two", "Ben"),
                    by(club("c", 120.0, "8A", 0.5), "Three", "Cy"),
                ],
                at(18, 0),
            );
            set(&mut r, &["a", "b", "c"]);
            r.at = at(hour, minute);
            set(&mut r, &["a"]);
            told(r).iter().filter(|f| f.contains("repeat")).count()
        };
        assert_eq!([again(1, 50), again(2, 10)], [1, 0]);
    }

    /// **By day the day's own songs come in any order**, and past them those
    /// about where it holds; far back from there, and from the doors on, the
    /// climb has its way.
    #[test]
    fn the_day_plays_its_songs_in_any_order() {
        let ranking = Arc::new(nye());
        let doors = ranking.shape().doors;
        let c = Choices::new(Some(Walked {
            ranking,
            midnight: at(0, 0),
        }));
        assert_eq!(c.wrong_way(66, 40, at(18, 0), true), 0);
        assert_eq!(c.wrong_way(doors + 30, 40, at(18, 0), true), doors - 10);
        let held = |back| c.wrong_way(doors + 45, doors + 45 - back, at(19, 0), true);
        assert_eq!([held(40), held(41)], [0, 41], "it holds past them");
        assert_eq!(c.wrong_way(66, 40, at(20, 30), false), 26);
    }

    /// **Walking a ranking, the day is spoiled by club music**, not by an R&B
    /// song with some life in it.
    #[test]
    fn the_days_ranking_may_be_lively() {
        let ranking = Arc::new(nye());
        let of = |stage: &str| {
            let t = ranking.tracks().iter().find(|t| t.stage == stage).unwrap();
            let (artist, title) = t.song.split_once(" – ").unwrap();
            by(club("x", 120.0, "8A", 0.8), title, artist)
        };
        let (rnb, house) = (of("r&b / soul"), of("house"));
        let walked = Walked {
            ranking: ranking.clone(),
            midnight: at(0, 0),
        };
        let c = Choices::new(Some(walked));
        assert!(ranking.rank_of(&rnb).is_some() && ranking.rank_of(&house).is_some());
        assert_eq!([c.early(&rnb), c.early(&house)], [false, true]);
        assert!(Choices::new(None).early(&rnb));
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
