//! The shortlist (§5.2): every candidate scored against this moment, in
//! milliseconds and with no model, so a hard rule can never pick a clash.
//! Out first — played tonight, an artist heard too recently, a tempo too far,
//! a key that clashes (both only while the night follows its curve: walking
//! a ranking crosses its stages' tempos and keys, cutting in), a swing in
//! mood, a climb while the curve falls or a sink under it, a track not of
//! the ambience before the doors, a track the night's ranking does not hold
//! while the night walks it — then the rest scored on tempo and key fit, distance from the curve's target or, while
//! the night walks its ranking, from the rank its pace wants, taste and
//! balance, requests, and likeness to what is landing now. The top entries
//! go to Zen.

use std::collections::{HashMap, HashSet};

use serde::Serialize;

use super::ambience::tagged;
use super::budget::Budget;
use super::transition::tempo_gap;
use crate::ascent::Ranking;
use crate::music::{Profile, TrackId};

/// The widest tempo gap a candidate may have, allowing half and double time.
pub const TEMPO_MAX: f32 = 0.06;
/// The widest step in energy from the playing track: the mood moves by
/// steps, never swings.
pub const MOOD_STEP: f32 = 0.2;
/// How far over the playing track's energy a candidate may be while the
/// curve falls: the wind-down never climbs.
pub const FALLING_RISE: f32 = 0.02;
/// How far under the curve a candidate may be while it falls: the
/// wind-down follows the curve down, never sinks past it, since it cannot
/// climb back.
pub const FALLING_BELOW: f32 = 0.1;
/// How many recent tracks an artist must be absent from.
pub const ARTIST_GAP: usize = 6;
/// How many go to Zen.
pub const SHORTLIST: usize = 8;

/// How many ranks from the pace's want a candidate's pace fit falls to 0.
pub const PACE_SPAN: f32 = 20.0;

const W_TEMPO: f32 = 0.15;
const W_KEY: f32 = 0.15;
const W_ENERGY: f32 = 0.30;
/// The pace's weight, in the energy's place: the ranking is the night's
/// shape, so it leads the taste and the balance.
const W_PACE: f32 = 0.60;
const W_TASTE: f32 = 0.20;
const W_REQUEST: f32 = 0.35;
const W_OWED: f32 = 0.30;
const W_LIKE_NOW: f32 = 0.10;
/// The bonus for a track every person likes.
const BOTH: f32 = 0.08;

/// What the shortlist is scored against.
pub struct Moment<'a> {
    /// The track the candidate follows.
    pub after: Option<&'a Profile>,
    /// The curve's target energy when the candidate will play.
    pub target: f32,
    /// Whether the curve falls then.
    pub falling: bool,
    /// The tags a candidate must have one of then: the ambience's before the
    /// doors, none after.
    pub tags: &'a [String],
    pub played: &'a HashSet<TrackId>,
    /// The artists of the last tracks, newest first.
    pub recent_artists: &'a [String],
    /// Requested tracks and their urgency, `0..=1`.
    pub requests: &'a HashMap<TrackId, f32>,
    pub budget: &'a Budget,
    /// How well the room takes what is playing now, `0..=1`
    /// (`room::Room::landing`).
    pub landing: f32,
    /// The ranking the night walks now, and the rank its pace wants; none
    /// while the night follows the curve.
    pub pace: Option<Paced<'a>>,
    /// Whether the playing track came in on a tempo leap from the one
    /// before it.
    pub leapt: bool,
}

/// The night walking its ranking: the rank the next should be near.
#[derive(Clone, Copy)]
pub struct Paced<'a> {
    pub ranking: &'a Ranking,
    pub want: u32,
}

impl Paced<'_> {
    /// How near `c` is to the pace's want, `0..=1`; `None` when the ranking
    /// does not hold it.
    pub fn fit(&self, c: &Profile) -> Option<f32> {
        let rank = self.ranking.rank_of(c)?;
        let off = rank.abs_diff(self.want) as f32;
        Some(1.0 - off.min(PACE_SPAN) / PACE_SPAN)
    }
}

/// One candidate's score, with its parts.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Scored {
    pub id: TrackId,
    pub score: f32,
    pub tempo: f32,
    pub key: f32,
    pub energy: f32,
    /// Nearness to the pace's want, while the night walks its ranking.
    pub pace: f32,
    pub taste: f32,
    pub request: f32,
    pub owed: f32,
    pub like_now: f32,
}

/// Why a candidate is out.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Out {
    Played,
    Artist,
    Tempo,
    Key,
    /// Too far in energy from the playing track.
    Mood,
    /// Above the playing track while the curve falls.
    Rise,
    /// Under the falling curve, past holding level.
    Sink,
    /// Not of the ambience's tags before the doors.
    Genre,
    /// Not in the ranking the night walks.
    Unranked,
}

/// The hard rules: why `c` cannot follow now, if it cannot.
pub fn out(c: &Profile, m: &Moment<'_>) -> Option<Out> {
    if m.played.contains(&c.id) || m.after.is_some_and(|a| a.id == c.id) {
        return Some(Out::Played);
    }
    if !tagged(c, m.tags) {
        return Some(Out::Genre);
    }
    if m.pace.is_some_and(|p| p.ranking.rank_of(c).is_none()) {
        return Some(Out::Unranked);
    }
    let recent = &m.recent_artists[..m.recent_artists.len().min(ARTIST_GAP)];
    if c.artists
        .iter()
        .any(|a| recent.iter().any(|r| r.eq_ignore_ascii_case(a)))
    {
        return Some(Out::Artist);
    }
    let after = m.after?;
    // A ranking's stages lie at their own tempos and keys, and the walk
    // crosses them: there a step too far to blend, or a clash, is cut in on
    // a phrase (`transition::plan`) and scored down rather than put out.
    if m.pace.is_none() {
        if tempo_gap(after.grid.bpm, c.grid.bpm) > TEMPO_MAX {
            return Some(Out::Tempo);
        }
        if let (Some(x), Some(y)) = (after.key, c.key) {
            if !x.fit(y).mixes() {
                return Some(Out::Key);
            }
        }
    }
    if (c.energy - after.energy).abs() > MOOD_STEP {
        return Some(Out::Mood);
    }
    if m.falling {
        if c.energy > after.energy + FALLING_RISE {
            return Some(Out::Rise);
        }
        // Holding level is always in, when the set already stands under.
        let floor = (m.target - FALLING_BELOW).min(after.energy - FALLING_RISE);
        if c.energy < floor {
            return Some(Out::Sink);
        }
    }
    None
}

/// Likeness to the playing track, `0..=1`: tags in common, the same crate,
/// years close.
fn likeness(a: &Profile, b: &Profile) -> f32 {
    let tags = if a.tags.is_empty() || b.tags.is_empty() {
        0.0
    } else {
        let shared = a.tags.iter().filter(|t| b.tags.contains(t)).count();
        shared as f32 / a.tags.len().max(b.tags.len()) as f32
    };
    let same_crate = (a.crate_name.is_some() && a.crate_name == b.crate_name) as u8 as f32;
    let years = match (a.year, b.year) {
        (Some(x), Some(y)) => (1.0 - (x.abs_diff(y) as f32 / 10.0)).max(0.0),
        _ => 0.0,
    };
    (tags + same_crate + years) / 3.0
}

/// `c`'s score now; `None` when a hard rule puts it out.
pub fn score(c: &Profile, m: &Moment<'_>) -> Option<Scored> {
    if out(c, m).is_some() {
        return None;
    }
    let (tempo, key, like_now) = match m.after {
        Some(a) => (
            (1.0 - tempo_gap(a.grid.bpm, c.grid.bpm) / TEMPO_MAX).max(0.0),
            match (a.key, c.key) {
                (Some(x), Some(y)) => x.fit(y).score(),
                _ => 0.5,
            },
            likeness(a, c) * m.landing,
        ),
        None => (1.0, 1.0, 0.0),
    };
    let energy = 1.0 - (c.energy - m.target).abs();
    let (pace, w_mood) = match m.pace.and_then(|p| p.fit(c)) {
        Some(fit) => (fit, W_PACE * fit),
        None => (0.0, W_ENERGY * energy),
    };
    let people: Vec<&String> = m.budget.people().collect();
    let liked: Vec<f32> = people.iter().map(|p| c.liked_by(p)).collect();
    let mut taste = liked.iter().copied().fold(0.0, f32::max);
    if !liked.is_empty() && liked.iter().all(|w| *w > 0.0) {
        taste += BOTH;
    }
    let owed = people
        .iter()
        .zip(&liked)
        .map(|(p, w)| m.budget.owed(p) * w)
        .fold(0.0, f32::max);
    let request = m
        .requests
        .get(&c.id)
        .map_or(0.0, |u| 0.5 + 0.5 * u + m.budget.requests_owed());
    let score = W_TEMPO * tempo
        + W_KEY * key
        + w_mood
        + W_TASTE * taste
        + W_REQUEST * request
        + W_OWED * owed
        + W_LIKE_NOW * like_now;
    Some(Scored {
        id: c.id.clone(),
        score,
        tempo,
        key,
        energy,
        pace,
        taste,
        request,
        owed,
        like_now,
    })
}

/// The best `n` of `candidates` now, best first; ties go to the id, so one
/// moment has one shortlist. Walking a ranking, a leap in tempo is taken
/// now and then, never twice running: after one, only steps that ride and
/// keep near the pace are offered while any does — a step that rides is
/// never worth leaving the walk for.
pub fn shortlist(candidates: &[Profile], m: &Moment<'_>, n: usize) -> Vec<Scored> {
    let mut scored: Vec<Scored> = candidates.iter().filter_map(|c| score(c, m)).collect();
    let rides = |s: &Scored| s.tempo > 0.0 && s.pace > 0.0;
    if m.pace.is_some() && m.leapt && scored.iter().any(rides) {
        scored.retain(rides);
    }
    scored.sort_by(|a, b| b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id)));
    scored.truncate(n);
    scored
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use crate::music::Liked;

    fn by(mut t: Profile, who: &[(&str, f32)]) -> Profile {
        t.liked = who
            .iter()
            .map(|(p, w)| Liked {
                person: p.to_string(),
                weight: *w,
            })
            .collect();
        t
    }

    fn budget() -> Budget {
        Budget::new(
            [("john".to_string(), 0.4), ("yen".to_string(), 0.4)].into(),
            0.2,
        )
    }

    struct World {
        played: HashSet<TrackId>,
        recent: Vec<String>,
        requests: HashMap<TrackId, f32>,
        budget: Budget,
    }

    impl World {
        fn new() -> World {
            World {
                played: HashSet::new(),
                recent: Vec::new(),
                requests: HashMap::new(),
                budget: budget(),
            }
        }

        fn moment<'a>(&'a self, after: &'a Profile, target: f32) -> Moment<'a> {
            Moment {
                after: Some(after),
                target,
                falling: false,
                tags: &[],
                played: &self.played,
                recent_artists: &self.recent,
                requests: &self.requests,
                budget: &self.budget,
                landing: 0.5,
                pace: None,
                leapt: false,
            }
        }
    }

    /// The ranked track `rank` of the checked-in ranking as a library
    /// track.
    fn ranked(r: &Ranking, rank: u32, bpm: f32, key: &str, energy: f32) -> Profile {
        let song = &r.get(rank).unwrap().song;
        let (artists, title) = song.split_once(" – ").unwrap();
        let mut t = club(&format!("r{rank}"), bpm, key, energy);
        t.artists = artists.split(", ").map(str::to_string).collect();
        t.title = title.to_string();
        t
    }

    /// **While the night walks its ranking, the pace leads**: a track it
    /// does not hold is out, and of the rest the one nearest the rank the
    /// pace wants scores best, its fit falling to nothing 20 ranks off.
    #[test]
    fn the_pace_leads_while_the_night_walks_its_ranking() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 216, 134.0, "8A", 0.8);
        let near = ranked(&r, 220, 134.0, "8A", 0.8);
        let far = ranked(&r, 245, 134.0, "8A", 0.8);
        let unranked = club("u", 134.0, "8A", 0.8);
        let w = World::new();
        let paced = Moment {
            pace: Some(Paced {
                ranking: &r,
                want: 220,
            }),
            ..w.moment(&now, 0.8)
        };
        assert_eq!(out(&unranked, &paced), Some(Out::Unranked));
        assert_eq!(out(&unranked, &w.moment(&now, 0.8)), None, "on the curve");
        let (n, f) = (score(&near, &paced).unwrap(), score(&far, &paced).unwrap());
        assert_eq!((n.pace, f.pace), (1.0, 0.0));
        assert!(
            (n.score - f.score - W_PACE).abs() < 1e-6,
            "{} {}",
            n.score,
            f.score
        );
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(
            ids(shortlist(&[far, unranked, near], &paced, 8)),
            ["r220", "r245"]
        );
    }

    /// **Walking a ranking, a tempo leap is never taken twice running**:
    /// the step too far to blend is offered, scored down; after a leap it is
    /// not, while a step that rides is — and when none rides, it is.
    #[test]
    fn walking_a_ranking_never_leaps_twice_running() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 216, 134.0, "8A", 0.8);
        let rides = ranked(&r, 212, 134.0, "8A", 0.8);
        let leaps = ranked(&r, 220, 120.0, "8A", 0.8);
        let w = World::new();
        let paced = Moment {
            pace: Some(Paced {
                ranking: &r,
                want: 220,
            }),
            ..w.moment(&now, 0.8)
        };
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        let both = [rides.clone(), leaps.clone()];
        assert_eq!(ids(shortlist(&both, &paced, 8)), ["r220", "r212"]);
        let after = Moment {
            leapt: true,
            ..paced
        };
        assert_eq!(ids(shortlist(&both, &after, 8)), ["r212"]);
        assert_eq!(
            ids(shortlist(&both[1..], &after, 8)),
            ["r220"],
            "none rides"
        );
        // A step that rides but leaves the walk is no reason to skip ahead:
        // #300, 80 ranks past the want, is not kept alone after a leap.
        let off = ranked(&r, 300, 134.0, "8A", 0.8);
        assert_eq!(
            ids(shortlist(&[off, leaps], &after, 8)),
            ["r220", "r300"],
            "none rides near the pace"
        );
    }

    /// **The hard rules put a clash out whatever else it has**: played
    /// tonight, an artist heard within six tracks, a tempo gap past 6%, a
    /// clashing key — even a request; an energy 0.2 from the playing
    /// track's, or over it while the curve falls, or more than 0.1 under the
    /// falling curve when that is not holding level.
    #[test]
    fn hard_rules_put_clashes_out() {
        let now = club("now", 128.0, "8A", 0.6);
        let mut w = World::new();
        let played = club("played", 128.0, "8A", 0.6);
        w.played.insert(played.id.clone());
        let mut artist = club("artist", 128.0, "8A", 0.6);
        artist.artists = vec!["Daft Punk".into()];
        w.recent = vec!["x".into(), "daft punk".into()];
        let fast = club("fast", 140.0, "8A", 0.6);
        let double = club("double", 64.5, "8A", 0.6);
        let clash = club("clash", 128.0, "2B", 0.6);
        w.requests.insert(clash.id.clone(), 1.0);
        let m = w.moment(&now, 0.6);
        assert_eq!(out(&now, &m), Some(Out::Played), "the playing track");
        assert_eq!(out(&played, &m), Some(Out::Played));
        assert_eq!(out(&artist, &m), Some(Out::Artist));
        assert_eq!(out(&fast, &m), Some(Out::Tempo));
        assert_eq!(out(&double, &m), None, "half time is in");
        assert_eq!(out(&clash, &m), Some(Out::Key), "a request too");
        let swing = club("swing", 128.0, "8A", 0.85);
        let lift = club("lift", 128.0, "8A", 0.65);
        assert_eq!(out(&swing, &m), Some(Out::Mood), "0.25 over");
        assert_eq!(out(&lift, &m), None, "a step up");
        let falling = Moment { falling: true, ..m };
        assert_eq!(
            out(&lift, &falling),
            Some(Out::Rise),
            "not as the curve falls"
        );
        let level = club("level", 128.0, "8A", 0.61);
        assert_eq!(out(&level, &falling), None);
        let step = club("step", 128.0, "8A", 0.51);
        let sink = club("sink", 128.0, "8A", 0.49);
        assert_eq!(out(&step, &falling), None, "down with the curve at 0.6");
        assert_eq!(out(&sink, &falling), Some(Out::Sink), "under it by 0.11");
        let under = club("under", 128.0, "8A", 0.3);
        let low = Moment {
            after: Some(&under),
            falling: true,
            ..w.moment(&now, 0.6)
        };
        let hold = club("hold", 128.0, "8A", 0.29);
        assert_eq!(out(&hold, &low), None, "holding level, under the curve");
        let lower = club("lower", 128.0, "8A", 0.27);
        assert_eq!(out(&lower, &low), Some(Out::Sink));
        let rnb = ["r&b".to_string()];
        let afternoon = Moment {
            tags: &rnb,
            ..w.moment(&now, 0.6)
        };
        assert_eq!(out(&lift, &afternoon), Some(Out::Genre), "before the doors");
        let mut slow = club("slow", 64.0, "8A", 0.6);
        slow.tags = vec!["R&B".into()];
        assert_eq!(out(&slow, &afternoon), None, "R&B in half time");
    }

    /// **The score is its parts, exactly**: a candidate on tempo, key and
    /// target, liked by both.
    #[test]
    fn a_score_is_the_sum_of_its_weighted_parts() {
        let now = club("now", 128.0, "8A", 0.6);
        let c = by(club("c", 128.0, "8A", 0.7), &[("john", 0.5), ("yen", 0.25)]);
        let w = World::new();
        let s = score(&c, &w.moment(&now, 0.6)).unwrap();
        assert_eq!((s.tempo, s.key), (1.0, 1.0));
        assert!((s.energy - 0.9).abs() < 1e-6);
        assert!((s.taste - 0.58).abs() < 1e-6, "the most liked, and both");
        assert_eq!((s.request, s.owed), (0.0, 0.0));
        let want = W_TEMPO + W_KEY + W_ENERGY * 0.9 + W_TASTE * 0.58 + W_LIKE_NOW * s.like_now;
        assert!((s.score - want).abs() < 1e-6);
    }

    /// **The shortlist leans to whoever is owed and to requests**, and is
    /// ordered best first, ties by id.
    #[test]
    fn the_shortlist_leans_to_the_owed_and_the_requested() {
        let now = club("now", 128.0, "8A", 0.6);
        let johns = by(club("j", 128.0, "8A", 0.6), &[("john", 1.0)]);
        let yens = by(club("y", 128.0, "8A", 0.6), &[("yen", 1.0)]);
        let plain = club("p", 128.0, "8A", 0.6);
        let twin = club("q", 128.0, "8A", 0.6);
        let mut w = World::new();
        for i in 0..3 {
            w.budget.count(
                &by(club(&format!("h{i}"), 128.0, "8A", 0.6), &[("john", 1.0)]),
                false,
            );
        }
        let all = [johns.clone(), yens.clone(), plain.clone(), twin.clone()];
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(
            ids(shortlist(&all, &w.moment(&now, 0.6), 8)),
            ["y", "j", "p", "q"]
        );
        w.requests.insert(plain.id.clone(), 0.5);
        assert_eq!(ids(shortlist(&all, &w.moment(&now, 0.6), 2)), ["p", "y"]);
    }
}
