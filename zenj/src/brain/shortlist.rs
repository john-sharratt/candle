//! The shortlist (§5.2): every candidate scored against this moment, in
//! milliseconds and with no model, so a hard rule can never pick a clash.
//! Out first — played tonight, an artist heard too recently, a tempo too far,
//! a key that clashes (both only while the night follows its curve: walking
//! a ranking crosses its stages' tempos and keys, cutting in), a swing in
//! mood, a climb while the curve falls or a sink under it, a track not of
//! the ambience before the doors, a track the night's ranking does not hold
//! while the night walks it — then the rest scored on tempo and key fit, distance from the curve's target or, while
//! the night walks its ranking, from the rank its pace wants, taste and
//! balance, requests, the priority `songs.yaml` gives it, how many published
//! NYE sets played it, and likeness to
//! what is landing now; and a song of another colour is let in off the pace
//! once the night has played one colour for long ([`Spice`]). A ballad is out
//! but where one is due ([`Ballads`]). The top entries go to Zen.

use std::cmp::Ordering;
use std::collections::{HashMap, HashSet};

use serde::Serialize;

use super::ambience::tagged;
use super::budget::Budget;
use super::transition::tempo_gap;
use super::votes::{Vote, Votes};
use crate::ascent::spice::Colour;
use crate::ascent::{Ballads, Priority, Ranked, Ranking, Spice};
use crate::music::{Profile, TrackId};
use crate::plan::Style;

/// The widest tempo gap a candidate may have, allowing half and double time.
pub const TEMPO_MAX: f32 = 0.06;
/// The widest step in energy from the playing track: the mood moves by
/// steps, never swings.
pub const MOOD_STEP: f32 = 0.2;
/// How far from the curve's target a candidate may be while the night follows
/// it, unless it is a step back toward it.
pub const CURVE_OFF: f32 = 0.25;
/// How far over the playing track's energy a candidate may be while the
/// curve falls: the wind-down never climbs.
pub const FALLING_RISE: f32 = 0.02;
/// The same, walking a ranking: there the ranks bring the night down, and
/// neighbours differ by a tenth. Held any closer, the energy could only
/// ratchet down, and one quiet song would shut the night out of every
/// louder rank still to come.
pub const RANKED_RISE: f32 = 0.12;
/// How far under the curve a candidate may be while it falls: the
/// wind-down follows the curve down, never sinks past it, since it cannot
/// climb back.
pub const FALLING_BELOW: f32 = 0.1;
/// How many recent tracks an artist must be absent from.
pub const ARTIST_GAP: usize = 6;
/// How many go to Zen.
pub const SHORTLIST: usize = 8;
/// How many tracks must be able to follow one for it to lead on.
pub const WAYS_ON: usize = 3;

/// How many ranks from the pace's want a candidate's pace fit falls to 0;
/// from twice as many it is −1.
pub const PACE_SPAN: f32 = 20.0;

/// The mix: a tempo that rides and a key that blends, each worth more than
/// a high priority.
const W_TEMPO: f32 = 0.25;
const W_KEY: f32 = 0.25;
const W_ENERGY: f32 = 0.30;
/// The pace's weight, in the energy's place: the ranking is the night's
/// shape, so it leads the taste and the balance.
const W_PACE: f32 = 0.60;
/// What a step in energy costs beside the pace, at [`MOOD_STEP`]: neighbours
/// in the ranking differ by a tenth and more, and the walk alone would take
/// them down and up again. Less than a high priority is worth
/// ([`W_WANTED`]), so a song wanted is not passed over for a small step.
const W_STEP: f32 = 0.20;
/// The step in energy that costs nothing: the night climbs by these.
const STEP_FREE: f32 = 0.05;
/// The tempo gap at which a candidate's tempo fit is −1, from 0 at
/// [`TEMPO_MAX`]: of two songs too far apart to blend, the nearer is taken.
const TEMPO_FAR: f32 = 0.24;
const W_TASTE: f32 = 0.20;
const W_REQUEST: f32 = 0.35;
const W_OWED: f32 = 0.30;
const W_LIKE_NOW: f32 = 0.10;
/// What a high priority is worth: eight ranks of the pace — enough to
/// be taken over its neighbours that mix as well, never over a request, nor
/// over one that mixes when it does not.
const W_WANTED: f32 = 0.24;
/// What a thumbs up is worth, in high priorities: the room has said it wants
/// the song, which is more than the list's own mark.
const LIKED: f32 = 1.5;
/// What being an anthem is worth, at [`ANTHEM_SETS`] while the night walks
/// its ranking: six ranks of the pace, so of the songs about the pace that
/// mix alike the one DJs play is taken. It and [`W_WANTED`] do not add up:
/// the greater counts, so a great mix still comes before a favourite anthem.
const W_KNOWN: f32 = 0.18;
/// The published NYE sets a song is an anthem from; one in fewer is worth
/// its share.
const ANTHEM_SETS: u32 = 6;
/// What opening a special method on the playing track is worth at its best
/// (`Night::shortlist`): it settles between songs that fit alike.
pub const W_TRICK: f32 = 0.08;
/// What a change of colour is worth beyond standing on the pace, once it is
/// wholly due: with it one that mixes leads the list by the fifth song of a
/// colour.
const W_SPICE: f32 = 0.15;
/// What club music loses by day, before the doors: more than all else could
/// gain it, so it plays only when nothing else is left to.
const TOO_EARLY: f32 = 5.0;
/// What a leap to a song that nothing can follow loses, while another can be
/// followed: more than all else could gain it, and less than [`TOO_EARLY`].
const TWICE: f32 = 3.0;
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
    /// The artists of the last [`ARTIST_GAP`] tracks, newest first.
    pub recent_artists: &'a [String],
    /// Requested tracks and their urgency, `0..=1`.
    pub requests: &'a HashMap<TrackId, f32>,
    pub budget: &'a Budget,
    /// How well the room takes what is playing now, `0..=1`
    /// (`room::Room::landing`).
    pub landing: f32,
    /// The ranking whose songs' priorities count, all day: before the doors
    /// too, when the night does not walk it.
    pub wishes: Option<&'a Ranking>,
    /// The votes on songs: one voted up is wanted ([`LIKED`]).
    pub votes: &'a Votes,
    /// The ranking the night walks now, and the rank its pace wants; none
    /// while the night follows the curve.
    pub pace: Option<Paced<'a>>,
    /// How the night's colours have run, while a change is allowed.
    pub spice: Option<Spice>,
    /// How long it is since a ballad, in a calm hour; none in any other.
    pub ballads: Option<Ballads>,
    /// Whether it is before the doors.
    pub day: bool,
    /// Whether the playing track came in on a tempo leap from the one
    /// before it.
    pub leapt: bool,
    /// Whether the rules that keep the mix smooth give way: a step too far
    /// in tempo or key to blend is cut in though the night follows its
    /// curve, and a track may lie under a falling curve. What is left when
    /// nothing else can play, since the music never stops.
    pub cut: bool,
}

/// The night walking its ranking: the rank the next should be near.
#[derive(Clone, Copy)]
pub struct Paced<'a> {
    pub ranking: &'a Ranking,
    pub want: u32,
    /// The energy of this part of the night: the middle one of the songs
    /// within [`PACE_SPAN`] of the want; none when there are none.
    level: Option<f32>,
    /// The lowest rank the night holds to, in the hour it holds the trance end.
    floor: Option<u32>,
}

impl<'a> Paced<'a> {
    /// The walk of `ranking` at `want`, with `candidates` left to play.
    pub fn new(ranking: &'a Ranking, want: u32, candidates: &[Profile]) -> Paced<'a> {
        let mut near: Vec<f32> = candidates
            .iter()
            .filter(|c| {
                ranking
                    .rank_of(c)
                    .is_some_and(|r| r.abs_diff(want) as f32 <= PACE_SPAN)
            })
            .map(|c| c.energy)
            .collect();
        near.sort_by(f32::total_cmp);
        Paced {
            ranking,
            want,
            level: near.get(near.len() / 2).copied(),
            floor: None,
        }
    }

    /// The walk while the night holds to `floor` and the ranks above it.
    pub fn over(self, floor: Option<u32>) -> Paced<'a> {
        Paced { floor, ..self }
    }

    /// What the energy of `c` costs after `after`: nothing up to
    /// [`STEP_FREE`], [`W_STEP`] at [`MOOD_STEP`]. A step back to the
    /// [`level`](Self::level) of this part of the night is no jump, or one
    /// loud song would carry the night away with it.
    fn step(&self, c: &Profile, after: Option<&Profile>) -> f32 {
        let from = |e: f32| (c.energy - e).abs();
        let step = after.map_or(0.0, |a| from(a.energy));
        let step = self.level.map_or(step, |l| step.min(from(l)));
        W_STEP * (step - STEP_FREE).max(0.0) / (MOOD_STEP - STEP_FREE)
    }

    /// Whether the night goes on from `c` as from a song of its own part:
    /// its energy is within a step of the [`level`](Self::level) there. From
    /// a softer one no song of that part could follow.
    /// A ballad is softer than its part of the night, and may be by a whole
    /// step of the mood: the song after it is that part's again.
    fn holds(&self, c: &Profile) -> bool {
        let most = match self.ballad(c) {
            true => MOOD_STEP,
            false => RANKED_RISE,
        };
        self.level.is_none_or(|l| (c.energy - l).abs() <= most)
    }

    fn ranked(&self, c: &Profile) -> Option<&'a Ranked> {
        self.ranking.get(self.ranking.rank_of(c)?)
    }

    fn ballad(&self, c: &Profile) -> bool {
        self.ranked(c).is_some_and(Ranked::ballad)
    }

    /// Whether `c` is ranked under the [`floor`](Self::floor) the night holds to.
    fn under(&self, c: &Profile) -> bool {
        let rank = self.ranking.rank_of(c);
        self.floor
            .zip(rank)
            .is_some_and(|(floor, rank)| rank < floor)
    }

    /// How near `c` is to the pace's want: 1 on it, 0 [`PACE_SPAN`] ranks
    /// off, −1 from twice that, so no song however well it mixes is taken
    /// from far along the night; 0 at the most under the [`floor`](Self::floor) it
    /// holds to; `None` when the ranking does not hold it.
    pub fn fit(&self, c: &Profile) -> Option<f32> {
        let rank = self.ranking.rank_of(c)?;
        let off = rank.abs_diff(self.want) as f32;
        let fit = 1.0 - off.min(2.0 * PACE_SPAN) / PACE_SPAN;
        Some(match self.under(c) {
            true => fit.min(0.0),
            false => fit,
        })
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
    /// How much it is wanted: 1 for a high priority, [`LIKED`] for a thumbs up.
    pub wanted: f32,
    /// How well known it is, `0..=1`, while the night walks its ranking.
    pub known: f32,
    /// How welcome it is as a change of colour, `0..=1`; 0 when it is none.
    pub spice: f32,
    /// The special method it opens on the playing track (`method`), if one.
    pub trick: Option<Style>,
    /// The way it would be mixed in: that special method, or the ordinary one
    /// that suits the pair best.
    pub mix: Option<Style>,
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
    /// Far from the curve, and farther than the playing track.
    Curve,
    /// Above the playing track while the curve falls.
    Rise,
    /// Under the falling curve, past holding level.
    Sink,
    /// Not of the ambience's tags before the doors.
    Genre,
    /// Not in the ranking the night walks.
    Unranked,
    /// A ballad where none is due, that nobody asked for.
    Ballad,
}

/// The hard rules: why `c` cannot follow now, if it cannot.
pub fn out(c: &Profile, m: &Moment<'_>) -> Option<Out> {
    barred(c, m).or_else(|| stepped(c, m.after?, m))
}

/// The hard rules on `c` alone, whatever it follows.
fn barred(c: &Profile, m: &Moment<'_>) -> Option<Out> {
    if m.played.contains(&c.id) || m.after.is_some_and(|a| a.id == c.id) {
        return Some(Out::Played);
    }
    if !tagged(c, m.tags) {
        return Some(Out::Genre);
    }
    if m.pace.is_some_and(|p| p.ranking.rank_of(c).is_none()) {
        return Some(Out::Unranked);
    }
    let due = m.ballads.is_some_and(|b| b.welcome() > 0.0);
    if !due && !m.requests.contains_key(&c.id) && m.pace.is_some_and(|p| p.ballad(c)) {
        return Some(Out::Ballad);
    }
    let recent = m.recent_artists;
    if c.artists
        .iter()
        .any(|a| recent.iter().any(|r| r.eq_ignore_ascii_case(a)))
    {
        return Some(Out::Artist);
    }
    None
}

/// The hard rules on the step from `after` to `c`.
fn stepped(c: &Profile, after: &Profile, m: &Moment<'_>) -> Option<Out> {
    // A ranking's stages lie at their own tempos and keys, and the walk
    // crosses them: there a step too far to blend is swept in, a clash mixed
    // on its drums (`transition::plan`), and both scored down rather than put
    // out.
    if m.pace.is_none() && !m.cut {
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
        let rise = match m.pace {
            Some(_) => RANKED_RISE,
            None => FALLING_RISE,
        };
        if c.energy > after.energy + rise {
            return Some(Out::Rise);
        }
        // Holding level is always in, when the set already stands under.
        let floor = (m.target - FALLING_BELOW).min(after.energy - FALLING_RISE);
        if c.energy < floor && !m.cut {
            return Some(Out::Sink);
        }
    }
    if m.pace.is_none() && !m.cut {
        let off = (c.energy - m.target).abs();
        if off > CURVE_OFF && off > (after.energy - m.target).abs() + FALLING_RISE {
            return Some(Out::Curve);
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

/// How well a tempo `gap` mixes: 1 at none, 0 at [`TEMPO_MAX`], where it no
/// longer rides, and −1 from [`TEMPO_FAR`].
fn tempo_fit(gap: f32) -> f32 {
    if gap <= TEMPO_MAX {
        return 1.0 - gap / TEMPO_MAX;
    }
    -((gap - TEMPO_MAX) / (TEMPO_FAR - TEMPO_MAX)).min(1.0)
}

/// Whether `c` is club music before the doors that nobody asked for.
fn early(c: &Profile, m: &Moment<'_>) -> bool {
    let club = |t: &Ranked| Colour::of(t) == Colour::Club;
    m.day && !m.requests.contains_key(&c.id) && m.pace.and_then(|p| p.ranked(c)).is_some_and(club)
}

/// `c`'s score now; `None` when a hard rule puts it out.
pub fn score(c: &Profile, m: &Moment<'_>) -> Option<Scored> {
    if out(c, m).is_some() {
        return None;
    }
    let (tempo, key, like_now) = match m.after {
        Some(a) => (
            tempo_fit(tempo_gap(a.grid.bpm, c.grid.bpm)),
            match (a.key, c.key) {
                (Some(x), Some(y)) => x.fit(y).score(),
                _ => 0.5,
            },
            likeness(a, c) * m.landing,
        ),
        None => (1.0, 1.0, 0.0),
    };
    let energy = 1.0 - (c.energy - m.target).abs();
    // A change of colour must still ride, a great mix coming first, and
    // leave the night where it was; a ballad long due need not.
    let spice = m
        .pace
        .filter(|p| p.holds(c))
        .and_then(|p| {
            let t = p.ranked(c)?;
            match t.ballad() {
                true => {
                    let b = m.ballads.filter(|b| tempo > 0.0 || b.overdue())?;
                    Some(b.welcome())
                }
                false => m.spice.filter(|_| tempo > 0.0).map(|s| s.welcome(t)),
            }
        })
        .unwrap_or(0.0);
    // A song asked for is not held against the pace: the room outweighs it.
    let asked = m.requests.contains_key(&c.id);
    let fit = m.pace.and_then(|p| p.fit(c));
    let (pace, w_mood) = match fit.map(|f| if asked { f.max(0.0) } else { f }) {
        // A change is as good as on the pace, and its step in energy is part
        // of the change.
        Some(fit) if spice > fit.max(0.0) => (spice, W_PACE * spice),
        Some(fit) => {
            let step = m.pace.map_or(0.0, |p| p.step(c, m.after));
            (fit, W_PACE * fit - step)
        }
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
    let priority = m
        .wishes
        .and_then(|r| r.get(r.rank_of(c)?))
        .map_or(Priority::Normal, |t| t.priority);
    let wanted = match (m.votes.of(c), priority) {
        (Some(Vote::Up), _) => LIKED,
        (_, Priority::High) => 1.0,
        _ => 0.0,
    };
    let known = m
        .pace
        .and_then(|p| p.ranking.get(p.ranking.rank_of(c)?))
        .map_or(0.0, |t| t.sets.min(ANTHEM_SETS) as f32 / ANTHEM_SETS as f32);
    let score = W_TEMPO * tempo
        + W_KEY * key
        + w_mood
        + W_TASTE * taste
        + W_REQUEST * request
        + W_OWED * owed
        + W_LIKE_NOW * like_now
        + W_SPICE * spice
        + (W_WANTED * wanted).max(W_KNOWN * known)
        - if early(c, m) { TOO_EARLY } else { 0.0 };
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
        wanted,
        known,
        spice,
        trick: None,
        mix: None,
    })
}

/// How many ways on `c` leaves the night, [`WAYS_ON`] being enough: those of
/// `followers` that could follow it on a blend. A song alone at its tempo has
/// none, and playing it takes a leap out again or, on the curve, leaves
/// nothing that can follow.
fn ways_on(c: &Profile, followers: &[&Profile], m: &Moment<'_>) -> usize {
    followers
        .iter()
        .filter(|d| {
            d.id != c.id
                && tempo_gap(c.grid.bpm, d.grid.bpm) <= TEMPO_MAX
                && !d.artists.iter().any(|a| c.artists.contains(a))
                && stepped(d, c, m).is_none()
        })
        .take(WAYS_ON)
        .count()
}

/// The best `n` of `candidates` now, best first; ties go to the id, so one
/// moment has one shortlist. A track that leads nowhere ([`ways_on`]) is
/// not offered while one that does is, unless it was asked for; and when none leads
/// on, a leap to one that nothing can follow, which is two leaps running, comes
/// after all the others while one of them can be followed. When the
/// rules leave nothing — or, walking a ranking, nothing that blends and leads
/// on — they
/// give way ([`Moment::cut`]), so the list is empty only when every track is
/// out for another reason.
pub fn shortlist(candidates: &[Profile], m: &Moment<'_>, n: usize) -> Vec<Scored> {
    let (list, on) = listed(candidates, m, n);
    if on || m.cut || (m.pace.is_none() && !list.is_empty()) {
        return list;
    }
    let (wider, on) = listed(candidates, &Moment { cut: true, ..*m }, n);
    match on || list.is_empty() {
        true => wider,
        false => list,
    }
}

/// The order a list is in: the best score first, and ties by the id.
pub fn best_first(a: &Scored, b: &Scored) -> Ordering {
    b.score.total_cmp(&a.score).then_with(|| a.id.cmp(&b.id))
}

/// The best `n` under `m`'s rules, and whether they lead on. Walking a
/// ranking, a leap in tempo is taken now and then, never twice running:
/// after one, only steps that ride and keep near the pace are offered while
/// any does, then those that ride within reach of it (a pace fit over −1): a
/// step that rides is never worth leaving the walk for.
fn listed(candidates: &[Profile], m: &Moment<'_>, n: usize) -> (Vec<Scored>, bool) {
    let mut scored: Vec<Scored> = candidates.iter().filter_map(|c| score(c, m)).collect();
    if m.pace.is_some() && m.leapt {
        let rides = |s: &Scored, over: f32| s.tempo > 0.0 && s.pace > over;
        let near = [0.0, -1.0];
        if let Some(over) = near
            .into_iter()
            .find(|o| scored.iter().any(|s| rides(s, *o)))
        {
            scored.retain(|s| rides(s, over));
        }
    }
    scored.sort_by(best_first);
    let by_id: HashMap<&TrackId, &Profile> = candidates.iter().map(|c| (&c.id, c)).collect();
    // What could come after the next: not barred and, walking a ranking,
    // near the pace. Ranked once here, not for every pair.
    let followers: Vec<&Profile> = candidates
        .iter()
        .filter(|d| {
            barred(d, m).is_none() && m.pace.is_none_or(|p| p.fit(d).is_some_and(|fit| fit > 0.0))
        })
        .collect();
    let ways: HashMap<TrackId, usize> = scored
        .iter()
        .filter_map(|s| Some((s.id.clone(), ways_on(by_id.get(&s.id)?, &followers, m))))
        .collect();
    let mut found = false;
    let on: Vec<Scored> = scored
        .iter()
        .filter(|s| {
            // By day club music is no way on, however much could follow it.
            let on = by_id
                .get(&s.id)
                .is_some_and(|c| !early(c, m) && ways[&s.id] == WAYS_ON);
            // A song too far in tempo to blend is no way on while the rules
            // can still give way to one that is. One under the trance end
            // held is offered, but it alone is no way on.
            let under = by_id
                .get(&s.id)
                .is_some_and(|c| m.pace.is_some_and(|p| p.under(c)));
            found |= on && !under && (m.cut || m.pace.is_none() || s.tempo > 0.0);
            on || m.requests.contains_key(&s.id)
        })
        .take(n)
        .cloned()
        .collect();
    if found {
        return (on, true);
    }
    // Off a song leapt to that nothing can follow the night must leap again.
    let twice = |s: &Scored| s.tempo <= 0.0 && ways[&s.id] == 0 && !m.requests.contains_key(&s.id);
    let goes_on = |s: &Scored| ways[&s.id] > 0 && by_id.get(&s.id).is_some_and(|c| !early(c, m));
    if m.pace.is_some() && scored.iter().any(goes_on) {
        for s in scored.iter_mut().filter(|s| twice(s)) {
            s.score -= TWICE;
        }
        scored.sort_by(best_first);
    }
    scored.truncate(n);
    (scored, false)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::votes::Voted;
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
        votes: Votes,
    }

    impl World {
        fn new() -> World {
            World {
                played: HashSet::new(),
                recent: Vec::new(),
                requests: HashMap::new(),
                budget: budget(),
                votes: Votes::default(),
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
                wishes: None,
                votes: &self.votes,
                pace: None,
                spice: None,
                ballads: None,
                day: false,
                leapt: false,
                cut: false,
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

    /// **A step is never taken further off the curve**: at 0.41 under a target
    /// of 0.6, a track at 0.27 is out though it blends, one at 0.5 is in; and
    /// from 0.21 a step up to 0.3 is in, still far under but nearer.
    #[test]
    fn a_step_is_never_taken_further_off_the_curve() {
        let w = World::new();
        let low = club("low", 128.0, "8A", 0.41);
        let m = w.moment(&low, 0.6);
        assert_eq!(out(&club("a", 128.0, "8A", 0.27), &m), Some(Out::Curve));
        assert_eq!(out(&club("b", 128.0, "8A", 0.5), &m), None);
        let lower = club("lower", 128.0, "8A", 0.21);
        assert_eq!(
            out(&club("c", 128.0, "8A", 0.3), &w.moment(&lower, 0.6)),
            None
        );
    }

    /// **While the night walks its ranking, the pace leads**: a track it
    /// does not hold is out, and of the rest the one nearest the rank the
    /// pace wants scores best, its fit falling to nothing 20 ranks off.
    #[test]
    fn the_pace_leads_while_the_night_walks_its_ranking() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 346, 134.0, "8A", 0.8);
        let near = ranked(&r, 350, 134.0, "8A", 0.8);
        let far = ranked(&r, 377, 134.0, "8A", 0.8);
        let unranked = club("u", 134.0, "8A", 0.8);
        let w = World::new();
        let paced = Moment {
            pace: Some(Paced::new(&r, 350, &[])),
            ..w.moment(&now, 0.8)
        };
        assert_eq!(out(&unranked, &paced), Some(Out::Unranked));
        assert_eq!(out(&unranked, &w.moment(&now, 0.8)), None, "on the curve");
        let (n, f) = (score(&near, &paced).unwrap(), score(&far, &paced).unwrap());
        assert!((n.pace - 1.0).abs() < 1e-6 && (f.pace + 0.35).abs() < 1e-6);
        assert!(
            (n.score - f.score - 1.35 * W_PACE - W_KNOWN * (n.known - f.known)).abs() < 1e-6,
            "{} {}",
            n.score,
            f.score
        );
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(
            ids(shortlist(&[far, unranked, near], &paced, 8)),
            ["r350", "r377"]
        );
    }

    /// **After a run of trance a song of another colour that rides leads the
    /// list**, far from the pace as it is; one too far in tempo does not, nor
    /// does any before the run is long.
    #[test]
    fn a_change_of_colour_leads_after_a_run() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 412, 130.0, "9A", 0.8);
        let next = ranked(&r, 414, 130.0, "9A", 0.8);
        let rnb = ranked(&r, 52, 130.0, "9A", 0.65);
        let slow = ranked(&r, 53, 96.0, "9A", 0.65);
        let w = World::new();
        let after = |played: &[u32]| {
            let m = Moment {
                pace: Some(Paced::new(&r, 414, &[])),
                spice: Spice::after(&r, played),
                ..w.moment(&now, 0.8)
            };
            let list = shortlist(&[next.clone(), rnb.clone(), slow.clone()], &m, 8);
            list.into_iter().map(|s| s.id.0).collect::<Vec<_>>()
        };
        assert_eq!(after(&[411, 412])[0], "r414");
        assert_eq!(after(&[408, 409, 410, 411, 412]), ["r52", "r414", "r53"]);
    }

    /// **By day club music comes after everything else**, on the pace as it
    /// may be, and is still there when nothing else is.
    #[test]
    fn club_music_waits_for_the_doors() {
        let r = crate::ascent::ranking::fixture::nye();
        let club = r.tracks().iter().find(|t| t.stage == "house").unwrap().rank;
        let now = ranked(&r, 60, 96.0, "9A", 0.6);
        let house = ranked(&r, club, 96.0, "9A", 0.6);
        let left = ranked(&r, 61, 140.0, "2B", 0.6);
        let w = World::new();
        let ids = |day: bool, of: &[Profile]| {
            let m = Moment {
                pace: Some(Paced::new(&r, club, &[])),
                day,
                ..w.moment(&now, 0.6)
            };
            let l = shortlist(of, &m, 8);
            l.into_iter().map(|s| s.id).collect::<Vec<_>>()
        };
        let both = [house.clone(), left.clone()];
        assert_eq!(ids(false, &both)[0], house.id);
        assert_eq!(ids(true, &both)[0], left.id);
        assert_eq!(ids(true, &both[..1]), [house.id]);
    }

    /// **A ballad is offered only where one is due**: not in the party's
    /// hours, nor soon after another, unless somebody asked for it; and once
    /// due it leads the list from the bottom of the ranking, though softer
    /// than its part of the night.
    #[test]
    fn a_ballad_is_offered_only_where_one_is_due() {
        let r = crate::ascent::ranking::fixture::nye();
        let slow = r.tracks().iter().find(|t| t.ballad()).unwrap().rank;
        let now = ranked(&r, 60, 96.0, "9A", 0.5);
        let next = ranked(&r, 61, 96.0, "9A", 0.5);
        let ballad = ranked(&r, slow, 96.0, "9A", 0.32);
        let near = [next.clone()];
        let w = World::new();
        let after = |since: Option<usize>| Moment {
            pace: Some(Paced::new(&r, 61, &near)),
            ballads: since.map(|since| Ballads { since }),
            ..w.moment(&now, 0.5)
        };
        assert_eq!(out(&ballad, &after(None)), Some(Out::Ballad), "the party");
        assert_eq!(out(&ballad, &after(Some(6))), Some(Out::Ballad), "too soon");
        let both = [next.clone(), ballad.clone()];
        let list = shortlist(&both, &after(Some(9)), 8);
        assert_eq!(list[0].id, ballad.id);
        let asked = HashMap::from([(ballad.id.clone(), 1.0)]);
        let m = Moment {
            requests: &asked,
            ..after(None)
        };
        assert_eq!(out(&ballad, &m), None, "asked for");
    }

    /// **A thumbs up is worth one and a half high priorities.**
    #[test]
    fn a_thumbs_up_is_wanted() {
        let mut w = World::new();
        let (now, a) = (club("n", 128.0, "8A", 0.7), club("a", 128.0, "8A", 0.7));
        let before = score(&a, &w.moment(&now, 0.7)).unwrap();
        w.votes.give(Voted {
            track: a.id.clone(),
            title: a.title.clone(),
            artist: a.artist_line(),
            vote: Vote::Up,
            by: "Yen".into(),
        });
        let after = score(&a, &w.moment(&now, 0.7)).unwrap();
        assert_eq!((before.wanted, after.wanted), (0.0, 1.5));
        assert!((after.score - before.score - 1.5 * W_WANTED).abs() < 1e-6);
    }

    /// **A high-priority song leads its neighbours, but not the walk**: it
    /// is worth seven ranks of the pace, so it is taken over one a rank
    /// nearer, and not over one on the pace when it is 20 ranks off; and it
    /// counts before the doors, when the night does not walk the ranking.
    #[test]
    fn a_high_priority_song_leads_its_neighbours() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 409, 136.0, "8A", 0.8);
        let adagio = ranked(&r, 413, 136.0, "8A", 0.8);
        let plain = ranked(&r, 414, 136.0, "8A", 0.8);
        let w = World::new();
        let at = |want| Moment {
            wishes: Some(&r),
            pace: Some(Paced::new(&r, want, &[])),
            ..w.moment(&now, 0.8)
        };
        let both = [plain.clone(), adagio.clone()];
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(ids(shortlist(&both, &at(414), 8)), ["r413", "r414"]);
        let far = ranked(&r, 392, 136.0, "8A", 0.8);
        assert_eq!(
            ids(shortlist(&[far, adagio.clone()], &at(392), 8)),
            ["r392", "r413"]
        );
        let (s, p) = (
            score(&adagio, &at(413)).unwrap(),
            score(&plain, &at(414)).unwrap(),
        );
        assert_eq!((s.wanted, p.wanted), (1.0, 0.0));
        assert!((s.score - p.score - W_WANTED + W_KNOWN * p.known).abs() < 1e-6);
        let before = Moment {
            wishes: Some(&r),
            ..w.moment(&now, 0.8)
        };
        assert_eq!(ids(shortlist(&both, &before, 8)), ["r413", "r414"]);
    }

    /// **An anthem leads its neighbours**: played in ten published NYE sets,
    /// a song is taken over one DJs do not play that is five ranks nearer the
    /// pace, and not over one seven ranks nearer, nor over one that mixes when
    /// it does not.
    #[test]
    fn an_anthem_leads_its_neighbours() {
        let r = crate::ascent::ranking::fixture::nye();
        let friends = r
            .tracks()
            .iter()
            .find(|t| t.song.starts_with("Justice, Simian – We Are"))
            .unwrap();
        assert_eq!(friends.sets, 10);
        let x = friends.rank;
        let w = World::new();
        let now = ranked(&r, x - 12, 128.0, "8A", 0.8);
        let ids = |off: u32, key: &str| {
            let plain = r.get(x + off).unwrap();
            let mut plain = ranked(&r, plain.rank, 128.0, "8A", 0.8);
            plain.id = TrackId("plain".into());
            let m = Moment {
                pace: Some(Paced::new(&r, x + off, &[])),
                ..w.moment(&now, 0.8)
            };
            let sets = r.get(x + off).unwrap().sets.min(ANTHEM_SETS) as f32;
            let anthem = ranked(&r, x, 128.0, key, 0.8);
            let (a, p) = (score(&anthem, &m).unwrap(), score(&plain, &m).unwrap());
            assert_eq!((a.known, p.known), (1.0, sets / ANTHEM_SETS as f32));
            a.score - p.score + W_KNOWN * p.known
        };
        assert!((ids(5, "8A") - 0.03).abs() < 1e-5);
        assert!((ids(7, "8A") + 0.03).abs() < 1e-5);
        assert!(ids(1, "2B") < 0.0, "a clash");
    }

    /// **A great mix comes before a high priority**: beside a song in key
    /// and in tempo, a high-priority one that clashes, or is too far in
    /// tempo to blend, comes second.
    #[test]
    fn a_great_mix_comes_before_a_high_priority() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 412, 136.0, "8A", 0.8);
        let mixes = ranked(&r, 417, 136.0, "8A", 0.8);
        let w = World::new();
        let m = Moment {
            wishes: Some(&r),
            pace: Some(Paced::new(&r, 417, &[])),
            ..w.moment(&now, 0.8)
        };
        for (bpm, key) in [(136.0, "2B"), (120.0, "8A")] {
            let adagio = ranked(&r, 416, bpm, key, 0.8);
            let l = shortlist(&[adagio, mixes.clone()], &m, 8);
            let ids: Vec<&str> = l.iter().map(|s| s.id.as_str()).collect();
            assert_eq!(ids, ["r417", "r416"], "{bpm} BPM in {key}");
        }
    }

    /// **A step back to the energy of this part of the night costs nothing**:
    /// after a song at 0.64 among songs at 0.46, one at 0.46 is free and one
    /// further up, at 0.76, is not.
    #[test]
    fn a_step_back_to_the_level_costs_nothing() {
        let r = crate::ascent::ranking::fixture::nye();
        let left = [40, 45, 50].map(|n| ranked(&r, n, 92.0, "8A", 0.46));
        let p = Paced::new(&r, 45, &left);
        let loud = ranked(&r, 46, 92.0, "8A", 0.64);
        assert_eq!(p.step(&left[0], Some(&loud)), 0.0);
        let louder = ranked(&r, 47, 92.0, "8A", 0.76);
        assert!((p.step(&louder, Some(&loud)) - 0.20 * 0.07 / 0.15).abs() < 1e-6);
        assert!((p.step(&loud, Some(&left[0])) - 0.20 * 0.13 / 0.15).abs() < 1e-6);
    }

    /// **The further a tempo is from riding, the worse it fits.**
    #[test]
    fn a_far_tempo_fits_worse_than_a_near_one() {
        assert_eq!(tempo_fit(0.0), 1.0);
        assert_eq!(tempo_fit(0.06), 0.0);
        assert!((tempo_fit(0.15) + 0.5).abs() < 1e-6);
        assert_eq!(tempo_fit(0.24), -1.0);
        assert_eq!(tempo_fit(0.44), -1.0);
    }

    /// **Walking a ranking, the energy moves by small steps**: of two songs
    /// that mix as well, the one level with the playing track is taken over
    /// one 0.16 under it, though that lies four ranks nearer the pace's want;
    /// ten ranks nearer, the walk comes first.
    #[test]
    fn walking_a_ranking_the_energy_moves_by_small_steps() {
        let r = crate::ascent::ranking::fixture::nye();
        // Songs as well known as one another, so the step alone tells.
        let now = ranked(&r, 390, 136.0, "8A", 0.8);
        let w = World::new();
        let m = Moment {
            pace: Some(Paced::new(&r, 392, &[])),
            ..w.moment(&now, 0.8)
        };
        let drops = ranked(&r, 392, 136.0, "8A", 0.64);
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        let near = [drops.clone(), ranked(&r, 396, 136.0, "8A", 0.8)];
        assert_eq!(ids(shortlist(&near, &m, 8)), ["r396", "r392"]);
        let far = [drops, ranked(&r, 402, 136.0, "8A", 0.8)];
        assert_eq!(ids(shortlist(&far, &m, 8)), ["r392", "r402"]);
    }

    /// **Held at the trance end, a song under it is off the pace**, however near:
    /// one 12 ranks up is taken over one 4 down.
    #[test]
    fn the_hold_is_not_left_downward() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 396, 136.0, "8A", 0.8);
        let w = World::new();
        let held = |floor| Moment {
            pace: Some(Paced::new(&r, 396, &[]).over(floor)),
            ..w.moment(&now, 0.8)
        };
        let near = [
            ranked(&r, 392, 136.0, "8A", 0.8),
            ranked(&r, 408, 136.0, "8A", 0.8),
        ];
        let first = |m: &Moment<'_>| shortlist(&near, m, 8)[0].id.0.clone();
        assert_eq!(first(&held(Some(394))), "r408");
        assert_eq!(first(&held(None)), "r392");
    }

    /// **Held at the trance end, a song under it is no way on**: one above it
    /// that nothing near could follow is offered all the same, and first.
    #[test]
    fn a_song_under_the_hold_is_no_way_on() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 396, 138.0, "8A", 0.8);
        let w = World::new();
        let held = |floor| Moment {
            pace: Some(Paced::new(&r, 396, &[]).over(floor)),
            ..w.moment(&now, 0.8)
        };
        let songs = [
            ranked(&r, 386, 130.0, "8A", 0.8),
            ranked(&r, 399, 123.0, "8A", 0.8),
            ranked(&r, 402, 137.0, "8A", 0.8),
            ranked(&r, 405, 137.0, "8A", 0.8),
        ];
        let ids = |m: &Moment<'_>| -> Vec<String> {
            shortlist(&songs, m, 8)
                .into_iter()
                .map(|s| s.id.0)
                .collect()
        };
        assert_eq!(ids(&held(None)), ["r386"]);
        assert_eq!(ids(&held(Some(394)))[0], "r402");
    }

    /// **Walking a ranking, a tempo leap is never taken twice running**:
    /// the step too far to blend is offered, scored down; after a leap it is
    /// not, while a step that rides is — and when none rides, it is.
    #[test]
    fn walking_a_ranking_never_leaps_twice_running() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 346, 134.0, "8A", 0.8);
        let rides = ranked(&r, 338, 134.0, "8A", 0.8);
        let leaps = ranked(&r, 350, 120.0, "8A", 0.8);
        let w = World::new();
        let paced = Moment {
            pace: Some(Paced::new(&r, 350, &[])),
            ..w.moment(&now, 0.8)
        };
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        let both = [rides.clone(), leaps.clone()];
        assert_eq!(ids(shortlist(&both, &paced, 8)), ["r350", "r338"]);
        let after = Moment {
            leapt: true,
            ..paced
        };
        assert_eq!(ids(shortlist(&both, &after, 8)), ["r338"]);
        assert_eq!(
            ids(shortlist(&both[1..], &after, 8)),
            ["r350"],
            "none rides"
        );
        // A step that rides but leaves the walk is no reason to skip ahead:
        // #436, 86 ranks past the want, is not kept alone after a leap.
        let off = ranked(&r, 436, 134.0, "8A", 0.8);
        assert_eq!(
            ids(shortlist(&[off, leaps], &after, 8)),
            ["r350", "r436"],
            "none rides near the pace"
        );
    }

    /// **Where nothing leads on, a leap to a dead end is the last choice**:
    /// walking a ranking, a song that rides comes first, though off the pace, before
    /// one on it that is leapt to and could only be left on another leap.
    #[test]
    fn a_leap_to_a_dead_end_is_the_last_choice() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 346, 134.0, "8A", 0.8);
        let dead = ranked(&r, 350, 160.0, "8A", 0.8);
        let on = ranked(&r, 344, 126.0, "8A", 0.8);
        let after = ranked(&r, 342, 119.0, "8A", 0.8);
        let w = World::new();
        let m = Moment {
            pace: Some(Paced::new(&r, 350, &[])),
            ..w.moment(&now, 0.8)
        };
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(ids(shortlist(&[dead.clone(), on, after], &m, 8))[0], "r344");
        assert_eq!(ids(shortlist(&[dead], &m, 8)), ["r350"], "nothing else");
    }

    /// **After a leap a song that rides is reached for a little off the pace**
    /// before another leap is taken: #381, 31 ranks past the want.
    #[test]
    fn after_a_leap_a_ride_is_reached_for() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 346, 134.0, "8A", 0.8);
        let off = ranked(&r, 381, 134.0, "8A", 0.8);
        let leaps = ranked(&r, 350, 120.0, "8A", 0.8);
        let w = World::new();
        let m = Moment {
            pace: Some(Paced::new(&r, 350, &[])),
            leapt: true,
            ..w.moment(&now, 0.8)
        };
        let l = shortlist(&[off, leaps], &m, 8);
        assert_eq!(
            l.iter().map(|s| s.id.as_str()).collect::<Vec<_>>(),
            ["r381"]
        );
    }

    /// **A track that leads nowhere is not offered while one that does
    /// is**, unless it was asked for: 135 BPM rides from 128, and only one
    /// other could follow it.
    #[test]
    fn a_track_that_leads_nowhere_is_not_offered() {
        let now = club("now", 128.0, "8A", 0.6);
        let mut all: Vec<Profile> = [("a", 127.0), ("b", 126.0), ("c", 125.0), ("d", 124.0)]
            .iter()
            .map(|(id, bpm)| club(id, *bpm, "8A", 0.6))
            .collect();
        all.push(club("far", 135.0, "8A", 0.6));
        for (i, t) in all.iter_mut().enumerate() {
            t.artists = vec![format!("artist {i}")];
        }
        let mut w = World::new();
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert_eq!(
            ids(shortlist(&all, &w.moment(&now, 0.6), 8)),
            ["a", "b", "c", "d"]
        );
        w.requests.insert(TrackId("far".into()), 1.0);
        assert_eq!(ids(shortlist(&all, &w.moment(&now, 0.6), 8))[0], "far");
    }

    /// **The music never stops**: when nothing blends with the playing
    /// track, what must be cut in is offered, the other rules standing.
    #[test]
    fn when_nothing_blends_a_cut_is_offered() {
        let now = club("now", 144.0, "8A", 0.4);
        let far = club("far", 95.0, "3B", 0.4);
        let swing = club("swing", 95.0, "3B", 0.9);
        let w = World::new();
        let m = w.moment(&now, 0.4);
        assert_eq!(out(&far, &m), Some(Out::Tempo));
        let l = shortlist(&[far, swing], &m, 8);
        let ids: Vec<&str> = l.iter().map(|s| s.id.as_str()).collect();
        assert_eq!(ids, ["far"]);
    }

    /// **Walking a ranking, a loud track under a falling curve is no
    /// corner**: when the curve's floor leaves only a song alone at its
    /// tempo, the floor gives way to the tracks that lead on.
    #[test]
    fn a_falling_curve_leaves_a_way_on() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 432, 134.0, "8A", 0.9);
        let mut all: Vec<Profile> = [427, 428, 430, 431, 433]
            .iter()
            .map(|x| ranked(&r, *x, 134.0, "8A", 0.8))
            .collect();
        all.push(ranked(&r, 416, 160.0, "8A", 0.9));
        let w = World::new();
        let m = Moment {
            falling: true,
            pace: Some(Paced::new(&r, 432, &[])),
            ..w.moment(&now, 0.95)
        };
        assert_eq!(out(&all[0], &m), Some(Out::Sink));
        assert_eq!(out(&all[5], &m), None);
        let ids: Vec<String> = shortlist(&all, &m, 8).into_iter().map(|s| s.id.0).collect();
        assert_eq!(ids, ["r431", "r430", "r433", "r428", "r427"]);
    }

    /// **Songs far off the tempo that only follow one another are no way
    /// on**: four at 160 BPM lead on to each other, and the floor still gives
    /// way to the ones that blend.
    #[test]
    fn a_leap_is_no_way_on_while_a_blend_is() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 432, 134.0, "8A", 0.9);
        let mut all: Vec<Profile> = [427, 428, 430, 431, 433]
            .iter()
            .map(|x| ranked(&r, *x, 134.0, "8A", 0.8))
            .collect();
        all.extend([416, 417, 418, 419].map(|x| ranked(&r, x, 160.0, "8A", 0.9)));
        let w = World::new();
        let m = Moment {
            falling: true,
            pace: Some(Paced::new(&r, 432, &[])),
            ..w.moment(&now, 0.95)
        };
        let ids: Vec<String> = shortlist(&all, &m, 5).into_iter().map(|s| s.id.0).collect();
        assert_eq!(ids, ["r431", "r430", "r433", "r428", "r427"]);
    }

    /// **Walking a ranking, the energy may step back up a tenth while the
    /// curve falls**, never two; off a ranking it holds or falls.
    #[test]
    fn a_ranked_wind_down_may_step_back_up() {
        let r = crate::ascent::ranking::fixture::nye();
        let now = ranked(&r, 432, 134.0, "8A", 0.75);
        let louder = ranked(&r, 431, 134.0, "8A", 0.85);
        let loudest = ranked(&r, 430, 134.0, "8A", 0.9);
        let w = World::new();
        let curve = Moment {
            falling: true,
            ..w.moment(&now, 0.8)
        };
        assert_eq!(out(&louder, &curve), Some(Out::Rise));
        let walking = Moment {
            pace: Some(Paced::new(&r, 431, &[])),
            ..curve
        };
        assert_eq!(out(&louder, &walking), None);
        assert_eq!(out(&loudest, &walking), Some(Out::Rise));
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
