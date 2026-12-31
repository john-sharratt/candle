//! The night as the brain keeps it: what has played and whose it was, what
//! is next and why, the requests waiting and where each was placed, the
//! moments booked, the conversation's last lines, and the midnight track.
//! Everything here is decided from what it is given — the clock, a deck
//! snapshot, Zen's answer — so a night replays in a test.

use std::collections::{HashMap, HashSet, VecDeque};
use std::mem::take;
use std::sync::Arc;

use chrono::{DateTime, Duration, Local, Timelike};
use serde::Serialize;

use super::ambience::Ambience;
use super::budget::Budget;
use super::choose::played_ranks;
use super::curve::Curve;
use super::landing::land;
use super::method::bars::Bars;
use super::method::used::Used;
use super::method::{allowed, contest, ordinary, planned, Form, SPECIAL};
use super::midnight::locked;
use super::mixing::sheet::sheet;
use super::mixing::turn::Question as Asked;
use super::mixing::ways::{told, ways, Way};
use super::mixing::Sheets;
use super::shortlist::{
    best_first, shortlist, Moment, Paced, Scored, ARTIST_GAP, SHORTLIST, TEMPO_MAX, W_TRICK,
};
use super::stay::Stay;
use super::transition::{early_out, outro_in, tempo_gap, Pair, LAY_IN, LEAD};
use super::votes::{Vote, Votes};
use crate::ascent::pace::{minutes, Pace};
use crate::ascent::saved::saved;
use crate::ascent::{due, pace, stands, Ballads, Priority, Ranked, Ranking, Spice};
use crate::deck::players::Song;
use crate::deck::Snapshot;
use crate::library::matching::{normal, same_song};
use crate::library::Library;
use crate::music::{PhraseKind, Profile, Sound, TrackId};
use crate::plan::Plan;

/// The beat the midnight track's drop is on: the chorus that ends its
/// longest break — a stretch of [`BREAK`] beats or more with no chorus and a
/// down phrase in it, past its first chorus, so its intro is none — else its
/// first chorus, else beat 64.
pub fn drop_beat(t: &Profile) -> u32 {
    let first = t.phrase_from(PhraseKind::Chorus, 0).map(|p| p.start);
    // The beat the last chorus was over, and whether one down phrase came
    // since.
    let (mut over, mut down) = (None, false);
    let mut best: Option<(u32, u32)> = None;
    for p in &t.phrases {
        match p.kind {
            PhraseKind::Chorus => {
                if let Some(since) = over.filter(|_| down) {
                    let long = p.start.saturating_sub(since);
                    if long >= BREAK && best.is_none_or(|(b, _)| long > b) {
                        best = Some((long, p.start));
                    }
                }
                (over, down) = (Some(p.end), false);
            }
            PhraseKind::Down => down = true,
            _ => {}
        }
    }
    best.map(|(_, start)| start).or(first).unwrap_or(64)
}

/// The shortest a break is, in beats: under 16 bars the floor hardly rests.
const BREAK: u32 = 64;

/// The most of the midnight track heard before its drop, in beats, when the
/// track before it lasts: the end of its break and its build.
pub const RUN_IN: u32 = 256;

/// How long past the midnight track's start the track before it must still
/// play, for the handover to be made out of it.
pub const HANDOVER: Duration = Duration::minutes(1);

/// How long past the midnight track's start the playing track must last to
/// be the one before it: the length of an outro, whose phrase the handover
/// starts on.
const LASTS: Duration = Duration::seconds(30);

/// When `t` must start, [`RUN_IN`] beats before its drop or at its first,
/// for the drop to land on `midnight`.
fn starts_for(t: &Profile, midnight: DateTime<Local>) -> DateTime<Local> {
    let run = f64::from(drop_beat(t).min(RUN_IN));
    midnight - Duration::milliseconds((run * t.grid.ms_per_beat()) as i64)
}

/// How long either side of midnight the night takes no change of colour.
const SPICE_STOPS: Duration = Duration::minutes(15);
/// How long with no song coming on air is a long stop: the music that follows
/// begins where the clock says, not where the night was left.
const LONG_STOP: Duration = Duration::minutes(30);
/// How long after it was heard a song may be played again: a day of music
/// plays nearly all the R&B and hip hop there is, and the night ends in it.
pub const FORGOTTEN: Duration = Duration::hours(12);
/// The same while the night winds down ([`WINDING_DOWN`]): what was heard
/// before the party is what there is to go home to.
pub const FORGOTTEN_HOME: Duration = Duration::hours(8);
/// A song on air again within this of coming on is still the same playing of
/// it: a hand on the faders takes the air from a song and gives it back.
const ONE_PLAYING: Duration = Duration::hours(1);
/// How long before the night's end ballads are let in again.
const WINDING_DOWN: Duration = Duration::minutes(60);
/// How long before its end it takes none: a change holds the walk where it
/// is, and the last of it is the way back to the music it opened with.
const LAST_WALK: Duration = Duration::minutes(45);

/// How many of the conversation's lines Zen is shown.
pub const SAID_KEPT: usize = 8;

/// A request, placed.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Request {
    pub track: TrackId,
    pub by: String,
    pub note: String,
    /// `0..=1`.
    pub urgency: f32,
    /// "Play it now": mixed in at the next phrase, past the shortlist.
    pub now: bool,
}

/// What is booked for a time.
#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Booked {
    Track(TrackId),
    Dedication(String),
    Sample(u8),
}

#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Booking {
    pub at: DateTime<Local>,
    pub what: Booked,
    pub done: bool,
}

/// The next track, chosen.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Next {
    pub track: TrackId,
    pub why: String,
    /// Zen's line for the room as it comes in; empty when Zen gave none.
    pub screen: String,
    /// Who asked for it, when it is a request.
    pub requested_by: Option<String>,
}

/// What changed when a snapshot was seen.
#[derive(Debug, Clone, PartialEq)]
pub enum Seen {
    /// A new track is on air, on deck `deck`.
    OnAir { deck: u8, track: TrackId },
}

/// How long Zen is given to answer before any of the ways it is offered
/// begins, in beats: half a minute at a walking tempo, less at a club's.
const ANSWER_BEATS: f64 = 48.0;

/// The ways a pair can be mixed as Zen is asked to choose, and each one's plan.
pub struct Mixes {
    pub question: Asked,
    pub plans: Vec<Plan>,
}

pub struct Night {
    pub library: Library,
    pub curve: Curve,
    pub budget: Budget,
    pub midnight: DateTime<Local>,
    /// The set's end: no track is chosen to start after it.
    pub end: DateTime<Local>,
    /// The afternoon before the doors.
    pub ambience: Ambience,
    /// The night's ranking (`ascent`), which the party walks from the doors;
    /// none when the night has none, and the shortlist follows the curve.
    pub ranking: Option<Arc<Ranking>>,
    pub midnight_track: Option<TrackId>,
    pub played: Vec<(TrackId, DateTime<Local>)>,
    played_set: HashSet<TrackId>,
    /// Tracks given up on: a next that was not on its deck in time (§7.3),
    /// never offered again.
    refused: HashSet<TrackId>,
    /// What people have voted on songs: one voted down is never offered.
    pub votes: Votes,
    requested_ids: HashSet<TrackId>,
    /// The beat of its own each track was let in on by the last plan armed
    /// for it.
    entered: HashMap<TrackId, u32>,
    /// The special ways of mixing used tonight, and how good a pair each
    /// takes (`method`).
    used: Used,
    /// The next the last plan armed is into.
    arming: Option<TrackId>,
    bars: Bars,
    /// The playing track's beat, as last seen.
    beat: f64,
    pub on_air: Option<(u8, TrackId)>,
    /// The tracks a person brought that the library does not hold, as
    /// rekordbox knows them: mixed from and into like any other.
    guests: HashMap<TrackId, Profile>,
    pub next: Option<Next>,
    pub requests: Vec<Request>,
    pub bookings: Vec<Booking>,
    pub said: VecDeque<String>,
}

impl Night {
    pub fn new(
        library: Library,
        curve: Curve,
        budget: Budget,
        midnight: DateTime<Local>,
        end: DateTime<Local>,
        ambience: Ambience,
    ) -> Night {
        Night {
            library,
            curve,
            budget,
            midnight,
            end,
            ambience,
            ranking: None,
            midnight_track: None,
            played: Vec::new(),
            played_set: HashSet::new(),
            refused: HashSet::new(),
            votes: Votes::default(),
            requested_ids: HashSet::new(),
            entered: HashMap::new(),
            used: Used::default(),
            arming: None,
            bars: Bars::default(),
            beat: 0.0,
            on_air: None,
            guests: HashMap::new(),
            next: None,
            requests: Vec::new(),
            bookings: Vec::new(),
            said: VecDeque::new(),
        }
    }

    /// `ranking` walked from the doors, and how good a pair each special way
    /// of mixing takes read from its songs.
    pub fn walk(&mut self, ranking: Option<Arc<Ranking>>) {
        self.ranking = ranking;
        self.raise_bars();
    }

    /// The bars set again from every ranked song there is to play whose sound
    /// is known, in the night's order.
    fn raise_bars(&mut self) {
        let mut songs: Vec<(u32, Profile)> = Vec::new();
        if let Some(r) = &self.ranking {
            for p in self.library.playable() {
                if let Some(rank) = r.rank_of(&p) {
                    songs.push((rank, self.voiced(p)));
                }
            }
        }
        songs.sort_by_key(|(rank, _)| *rank);
        let songs: Vec<(Profile, bool)> = songs
            .into_iter()
            .filter(|(_, p)| !p.sound.is_empty())
            .map(|(_, p)| {
                let urban = self.urban(&p);
                (p, urban)
            })
            .collect();
        self.bars = Bars::over(&songs);
    }

    /// Whether the ranking has `p` among its R&B or its hip hop.
    fn urban(&self, p: &Profile) -> bool {
        self.ranking
            .as_ref()
            .and_then(|r| r.get(r.rank_of(p)?))
            .is_some_and(Ranked::urban)
    }

    /// What the special ways of mixing are held to at `now`.
    fn form(&self, now: DateTime<Local>) -> Form<'_> {
        Form {
            bars: &self.bars,
            used: &self.used,
            now,
        }
    }

    /// The beat of its own `p` was let in on.
    fn entered_at(&self, p: &Profile) -> u32 {
        self.entered.get(&p.id).copied().unwrap_or(0)
    }

    /// The night begun afresh, before a rehearsal and after it: nothing
    /// played, refused or chosen, no midnight track, and whose turn it is
    /// forgotten. What people asked for and booked stays.
    pub fn start_over(&mut self) {
        self.midnight_track = None;
        self.played.clear();
        self.played_set.clear();
        self.refused.clear();
        self.entered.clear();
        self.used.clear();
        self.arming = None;
        self.on_air = None;
        self.next = None;
        self.budget = self.budget.fresh();
        for b in &mut self.bookings {
            b.done = false;
        }
    }

    /// `library` played from now on: a next or a midnight track it cannot
    /// play is let go, to be chosen again, and what would not load from the
    /// other service may from this one.
    pub fn serve_from(&mut self, library: Library) {
        self.library = library;
        let plays = |t: &TrackId| self.library.get(t).is_some_and(|p| p.anlz.is_some());
        self.next = self.next.take().filter(|n| plays(&n.track));
        self.midnight_track = self.midnight_track.take().filter(plays);
        self.refused.clear();
        self.raise_bars();
    }

    /// `id`, the library's or a person's own.
    pub fn track(&self, id: &TrackId) -> Option<&Profile> {
        self.library.get(id).or_else(|| self.guests.get(id))
    }

    /// What `s` changes: a new track on air is played, counted to whoever's
    /// it is, and the next cleared if it was the next.
    pub fn see(&mut self, s: &Snapshot, now: DateTime<Local>) -> Option<Seen> {
        let d = s.on_air()?;
        let track = d.track.clone()?;
        self.beat = d.beat.unwrap_or(0.0);
        if self.on_air.as_ref().is_some_and(|(_, t)| *t == track) {
            return None;
        }
        self.on_air = Some((d.number, track.clone()));
        let same = |(t, at): &(TrackId, DateTime<Local>)| *t == track && now - *at < ONE_PLAYING;
        if !self.played.iter().any(same) {
            self.played_set.insert(track.clone());
            self.played.push((track.clone(), now));
            let requested = self.requested_ids.contains(&track);
            if let Some(p) = self.library.get(&track).cloned() {
                self.budget.count(&p, requested);
            }
        }
        self.requests.retain(|r| r.track != track);
        if self.next.as_ref().is_some_and(|n| n.track == track) {
            self.next = None;
        }
        Some(Seen::OnAir {
            deck: d.number,
            track,
        })
    }

    /// The playing track, when the reader names one the library holds.
    pub fn playing(&self) -> Option<&Profile> {
        let (_, t) = self.on_air.as_ref()?;
        self.track(t)
    }

    /// Whether the track on air is one nothing is known of.
    pub fn strange(&self) -> bool {
        self.on_air.is_some() && self.playing().is_none()
    }

    /// A person left deck `deck` playing a song no library names, but by what
    /// rekordbox shows of it: it is on air, and nothing can be planned from it.
    pub fn stranger(&mut self, deck: u8, song: Option<&Song>) {
        let name = song.map_or("a song unnamed".into(), |s| {
            format!("{} – {}", s.artist, s.title)
        });
        self.on_air = Some((deck, TrackId(name)));
    }

    /// `profile` is a person's own, which the library does not hold.
    pub fn host(&mut self, profile: Profile) {
        self.guests.insert(profile.id.clone(), profile);
    }

    /// `track`, cued by a person on the deck that is not on air, taken as the
    /// next where they left off: a song the night can mix, but the one kept
    /// for midnight. One they put there themselves is their word on it,
    /// though it was played or given up on; one found there is not, which may
    /// be what was mixed out of before. Whether it was taken.
    pub fn adopt(&mut self, track: &TrackId, put: bool) -> bool {
        let spent = self.played_set.contains(track) || self.refused.contains(track);
        let theirs = self.track(track).is_some()
            && (put || !spent)
            && self.midnight_track.as_ref() != Some(track)
            && self.next.as_ref().map(|n| &n.track) != Some(track);
        if theirs {
            self.choose(track.clone(), "cued by hand".into());
        }
        theirs
    }

    /// `plan` is armed at `now`: the beat its next is let in on is
    /// remembered, and how it is mixed. One armed in place of
    /// another into the same next is the only one of the two that counts.
    pub fn armed(&mut self, plan: &Plan, now: DateTime<Local>) {
        self.entered.insert(plan.to.clone(), plan.entered());
        match self.arming.replace(plan.to.clone()).as_ref() == Some(&plan.to) {
            true => self.used.instead(plan.style, now),
            false => self.used.push(plan.style, now),
        }
    }

    /// When the playing track ends, from where its deck is.
    pub fn ends_at(&self, s: &Snapshot, now: DateTime<Local>) -> Option<DateTime<Local>> {
        let (deck, _) = self.on_air.as_ref()?;
        let d = s.deck(*deck)?;
        let t = self.playing()?;
        let rate = (d.bpm / t.grid.bpm).max(0.01) as f64;
        let left = (t.duration_ms as f64 - d.position_ms).max(0.0) / rate;
        Some(now + Duration::milliseconds(left as i64))
    }

    /// Whether the playing track may be left before its outro: from the
    /// doors, when the floor is danced on, and never the midnight track,
    /// which plays out.
    fn leaves_early(&self, now: DateTime<Local>) -> bool {
        !self.ambience.holds(now)
            && self.on_air.as_ref().map(|(_, t)| t) != self.midnight_track.as_ref()
    }

    /// When the next track would come in under the playing one if they
    /// beat-mix: [`LAY_IN`] before where it may be left early, else its end.
    pub fn leaves_at(&self, s: &Snapshot, now: DateTime<Local>) -> Option<DateTime<Local>> {
        let ends = self.ends_at(s, now)?;
        let (deck, _) = self.on_air.as_ref()?;
        let d = s.deck(*deck)?;
        // With its voice, as the plan will have it, so both leave it at once.
        let t = self.voiced(self.playing()?.clone());
        let beat = t.grid.beat_at(d.position_ms);
        let stay = Stay::at(self.curve.target(now));
        let out = early_out(&t, beat + LEAD, self.entered_at(&t), stay);
        match out.filter(|_| self.leaves_early(now)) {
            Some(out) => {
                let comes_in = (f64::from(out) - f64::from(LAY_IN)).max(beat + LEAD);
                let ms = (comes_in - beat) * 60_000.0 / f64::from(d.bpm.max(1.0));
                Some(ends.min(now + Duration::milliseconds(ms as i64)))
            }
            None => Some(ends),
        }
    }

    /// The artists of the last [`ARTIST_GAP`] tracks.
    fn recent_artists(&self) -> Vec<String> {
        self.played
            .iter()
            .rev()
            .take(ARTIST_GAP)
            .filter_map(|(id, _)| self.library.get(id))
            .flat_map(|p| p.artists.clone())
            .collect()
    }

    /// The rank the track after the playing one should be near, when it
    /// plays at `when` and the night walks its ranking then: from the doors,
    /// the night where what has played leaves it ([`stands`]), a change of
    /// colour aside, or, with none played, where an even walk from the doors
    /// would be by then.
    fn pace(&self, when: DateTime<Local>) -> Option<Pace> {
        let r = self.ranking.as_deref()?;
        let here = self.stands_at(r, when);
        let done: HashSet<u32> = played_ranks(self, r, when)
            .into_iter()
            .chain([here])
            .collect();
        let now = minutes(when.hour(), when.minute());
        Some(pace(now, here, &done, r.shape()))
    }

    /// The rank the night is at, at `when`: where what has played since the
    /// music last began leaves it ([`stands`]), or, with nothing played since,
    /// where the clock says ([`due`]).
    pub fn stands_at(&self, r: &Ranking, when: DateTime<Local>) -> u32 {
        let clock = || due(minutes(when.hour(), when.minute()), r.shape());
        stands(r, &self.sitting(r, when)).unwrap_or_else(clock)
    }

    /// The ranks played since the music last began, in order: since the last
    /// time no song came on air for [`LONG_STOP`].
    fn sitting(&self, r: &Ranking, when: DateTime<Local>) -> Vec<u32> {
        let mut next = when;
        let mut out = Vec::new();
        for (id, at) in self.played.iter().rev() {
            if next - *at >= LONG_STOP {
                break;
            }
            next = *at;
            out.extend(self.library.get(id).and_then(|p| r.rank_of(p)));
        }
        out.reverse();
        out
    }

    /// Whether `at` is one of the calm hours a ballad may come in: before the
    /// doors, or on the last of the way home.
    fn calm(&self, at: DateTime<Local>) -> bool {
        self.ambience.holds(at) || at >= self.end - WINDING_DOWN
    }

    /// The tracks a song may not be played again at `when` for: those heard
    /// too short a while before ([`Self::recent`]).
    fn lately(&self, when: DateTime<Local>) -> HashSet<TrackId> {
        self.recent(when).cloned().collect()
    }

    /// What has played in the [`FORGOTTEN`] before `when`, or the
    /// [`FORGOTTEN_HOME`] as the night winds down, in order.
    pub fn recent(&self, when: DateTime<Local>) -> impl Iterator<Item = &TrackId> {
        let since = when
            - match when >= self.end - WINDING_DOWN {
                true => FORGOTTEN_HOME,
                false => FORGOTTEN,
            };
        self.played
            .iter()
            .filter(move |(_, at)| *at > since)
            .map(|(id, _)| id)
    }

    /// How the night's colours have run, for a change of colour at `when`:
    /// none around midnight, which belongs to the climb, the countdown and
    /// its anthem, nor on the last walk home.
    fn spice(&self, when: DateTime<Local>) -> Option<Spice> {
        let r = self.ranking.as_deref()?;
        let midnight = self.midnight - SPICE_STOPS..self.midnight + SPICE_STOPS;
        if midnight.contains(&when) || when >= self.end - LAST_WALK {
            return None;
        }
        Spice::after(r, &self.sitting(r, when))
    }

    /// Whether a track's song was heard lately, at `when`, under another id:
    /// another file of it, or another mix the ranking holds at a rank of its
    /// own. The titles heard are read once, for every track asked of.
    fn sung(&self, when: DateTime<Local>) -> impl Fn(&Profile) -> bool + '_ {
        let mut heard: HashMap<String, Vec<&Profile>> = HashMap::new();
        for p in self.recent(when).filter_map(|id| self.library.get(id)) {
            heard.entry(normal(&p.title)).or_default().push(p);
        }
        move |c| {
            heard.get(&normal(&c.title)).is_some_and(|l| {
                l.iter().any(|p| {
                    p.id != c.id && same_song(&p.title, &p.artist_line(), &c.title, &c.artists)
                })
            })
        }
    }

    /// When the next is first heard, laid into the outro of the playing track,
    /// which ends at `ends`: what plays then is held to the hour's own rules,
    /// though most of it plays after.
    fn laid_in_outro(&self, ends: DateTime<Local>) -> DateTime<Local> {
        let Some(t) = self.playing().cloned().map(|p| self.voiced(p)) else {
            return ends;
        };
        let comes_in = outro_in(&t, self.beat);
        let ms = f64::from(t.beats().saturating_sub(comes_in)) * 60_000.0
            / f64::from(t.grid.bpm.max(1.0));
        ends - Duration::milliseconds(ms as i64)
    }

    /// The shortlist for the track after the playing one, which plays at
    /// `when` if they beat-mix and at `ends` if not. The midnight track, once
    /// chosen, waits for its run-in, and a track that would leave it stranded
    /// from either is not offered; a song heard tonight is not offered again
    /// under another id, nor any mix of the one kept for midnight, nor an anthem
    /// saved for midnight before its hour, unless it was asked for.
    pub fn shortlist(
        &self,
        when: DateTime<Local>,
        ends: DateTime<Local>,
        landing: f32,
    ) -> Vec<Scored> {
        let sung = self.sung(when);
        let played = self.lately(when);
        let kept = self.kept_for_midnight(when);
        let saved = self.saved_anthems(when);
        let is_kept = |c: &Profile| {
            kept.as_ref().is_some_and(|m| {
                (m.id == c.id || same_song(&m.title, &m.artist_line(), &c.title, &c.artists))
                    && !self.requests.iter().any(|r| r.track == c.id)
            })
        };
        let candidates: Vec<Profile> = self
            .library
            .playable()
            .into_iter()
            .filter(|c| {
                !self.refused.contains(&c.id)
                    && !self.unwanted(c)
                    && !(when < self.midnight && self.midnight_track.as_ref() == Some(&c.id))
                    && !sung(c)
                    && !is_kept(c)
                    && !saved(c)
                    && !self.strands_midnight(c, when)
                    && !self.strands_midnight(c, ends)
            })
            .collect();
        let requests: HashMap<TrackId, f32> = self
            .requests
            .iter()
            .map(|r| (r.track.clone(), r.urgency))
            .collect();
        let artists = self.recent_artists();
        let mut last_two = self
            .played
            .iter()
            .rev()
            .take(2)
            .filter_map(|(id, _)| self.library.get(id));
        let leapt = match (last_two.next(), last_two.next()) {
            (Some(now), Some(before)) => tempo_gap(before.grid.bpm, now.grid.bpm) > TEMPO_MAX,
            _ => false,
        };
        let after = self.playing().cloned();
        let comes_in = when.min(self.laid_in_outro(ends));
        let m = Moment {
            after: after.as_ref(),
            target: self.curve.target(when),
            falling: self.curve.target(when) < self.curve.target(when - Duration::minutes(10)),
            // A ranking says what the day plays; its tags are for a night
            // without one.
            tags: match self.ranking {
                Some(_) => &[],
                None => self.ambience.tags_at(comes_in),
            },
            played: &played,
            recent_artists: &artists,
            requests: &requests,
            budget: &self.budget,
            landing,
            wishes: self.ranking.as_deref(),
            votes: &self.votes,
            pace: self
                .ranking
                .as_deref()
                .zip(self.pace(when))
                .map(|(ranking, p)| Paced::new(ranking, p.want, &candidates).over(p.floor)),
            spice: self.spice(when),
            day: self.ambience.holds(comes_in),
            ballads: self
                .ranking
                .as_deref()
                .filter(|_| self.calm(when))
                .map(|r| Ballads::after(r, &self.sitting(r, when))),
            leapt,
            cut: false,
        };
        self.with_tricks(shortlist(&candidates, &m, SHORTLIST), when)
    }

    /// `list`, for a track that plays at `when`, with the special way of
    /// mixing each would be brought in by over the playing one, and scored for
    /// it: the song that opens one is taken over another that fits as well.
    fn with_tricks(&self, mut list: Vec<Scored>, when: DateTime<Local>) -> Vec<Scored> {
        let Some(from) = self.playing().cloned().map(|p| self.voiced(p)) else {
            return list;
        };
        let form = self.form(when);
        for s in &mut list {
            let Some(to) = self.library.get(&s.id).cloned().map(|p| self.voiced(p)) else {
                continue;
            };
            let pair = Pair {
                from: &from,
                from_deck: 1,
                to: &to,
                to_deck: 2,
                now: self.beat,
                night: self.curve.target(when),
                level: self.ambience.level_at(when),
                early: self.leaves_early(when),
                entered: self.entered_at(&from),
                urban: self.urban(&from) && self.urban(&to),
            };
            s.mix = Some(ordinary(&pair));
            if let Some((style, score)) = form.best(&pair) {
                s.mix = Some(style);
                s.trick = Some(style);
                s.score += W_TRICK * score;
            }
        }
        list.sort_by(best_first);
        list
    }

    /// Choose `track` as next, for `why`.
    pub fn choose(&mut self, track: TrackId, why: String) {
        self.choose_said(track, why, String::new());
    }

    /// Choose `track` as next, for `why`, with Zen's line for the room.
    pub fn choose_said(&mut self, track: TrackId, why: String, screen: String) {
        let requested_by = self
            .requests
            .iter()
            .find(|r| r.track == track)
            .map(|r| r.by.clone());
        self.next = Some(Next {
            track,
            why,
            screen,
            requested_by,
        });
    }

    /// The next given up on, when it is `track`: never offered again, and
    /// no longer the next. Whether it was.
    pub fn refuse(&mut self, track: &TrackId) -> bool {
        if self.next.as_ref().map(|n| &n.track) != Some(track) {
            return false;
        }
        self.refused.insert(track.clone());
        self.requests.retain(|r| r.track != *track);
        self.next = None;
        true
    }

    /// Place a request; a "now" one is next at once, past the shortlist.
    pub fn request(&mut self, r: Request) {
        self.requested_ids.insert(r.track.clone());
        if r.now {
            let why = format!("{}'s request, now", r.by);
            self.requests.retain(|x| x.track != r.track);
            self.requests.push(r.clone());
            self.choose(r.track, why);
            return;
        }
        self.requests.retain(|x| x.track != r.track);
        self.requests.push(r);
    }

    /// The request for `track` let go: it is a song like any other again.
    /// Whether one was waiting.
    pub fn withdraw(&mut self, track: &TrackId) -> bool {
        let waiting = self.requests.len();
        self.requests.retain(|r| r.track != *track);
        self.requested_ids.remove(track);
        self.requests.len() < waiting
    }

    /// Whether somebody's request for `track` is waiting.
    pub fn requested(&self, track: &TrackId) -> bool {
        self.requests.iter().any(|r| r.track == *track)
    }

    /// Whether `track` has played tonight.
    pub fn has_played(&self, track: &TrackId) -> bool {
        self.played_set.contains(track)
    }

    /// How big an anthem `c` is for midnight: with a ranking, the number of
    /// published NYE sets that played it when it is at the trance end, and
    /// nothing elsewhere; without one, all tracks are alike.
    fn anthem(&self, c: &Profile) -> u32 {
        let Some(r) = self.ranking.as_deref() else {
            return 0;
        };
        r.rank_of(c)
            .filter(|x| *x >= r.shape().peak_lo)
            .and_then(|x| r.get(x))
            .map_or(0, |t| t.sets + 1)
    }

    /// The midnight track, chosen at the run-in's lock when no one has
    /// chosen it: of the unplayed tracks with a chorus to drop on whose song
    /// has not played, the biggest anthem at the trance end when the night
    /// walks a ranking — its walk reaches the anthem's stage by midnight —
    /// else one whose tempo and key mix with the one playing; then the one
    /// nearest midnight's energy.
    pub fn choose_midnight(&mut self, now: DateTime<Local>) -> Option<TrackId> {
        if self.midnight_track.is_some() || !locked(now, self.midnight) || now >= self.midnight {
            return None;
        }
        let pick = self.midnight_pick()?.id;
        self.midnight_track = Some(pick.clone());
        Some(pick)
    }

    /// Whether a track is one of the anthems the ranking saves for midnight
    /// (`ascent::saved`) at `when`: played or asked for, it is not.
    fn saved_anthems(&self, when: DateTime<Local>) -> impl Fn(&Profile) -> bool + '_ {
        let ranks: HashSet<u32> = self.ranking.as_deref().map_or_else(HashSet::new, |r| {
            let asked = self
                .requests
                .iter()
                .filter_map(|q| self.library.get(&q.track));
            let gone = played_ranks(self, r, when)
                .into_iter()
                .chain(asked.filter_map(|p| r.rank_of(p)))
                .collect();
            saved(r, &gone, minutes(when.hour(), when.minute()))
                .into_iter()
                .collect()
        });
        move |c| {
            let rank = || self.ranking.as_deref()?.rank_of(c);
            !ranks.is_empty() && rank().is_some_and(|x| ranks.contains(&x))
        }
    }

    /// The song kept for midnight while the night walks its ranking up to
    /// it: the midnight track, or the one that would be chosen now.
    fn kept_for_midnight(&self, when: DateTime<Local>) -> Option<Profile> {
        self.ranking.as_ref().filter(|_| when < self.midnight)?;
        match &self.midnight_track {
            Some(m) => self.library.get(m).cloned(),
            None => self.midnight_pick(),
        }
    }

    /// Whether `c` is never mixed: voted down, or out by `songs.yaml`.
    fn unwanted(&self, c: &Profile) -> bool {
        let never = |r: &Arc<Ranking>| {
            let t = r.rank_of(c).and_then(|n| r.get(n));
            t.is_some_and(|t| t.priority == Priority::Never)
        };
        self.votes.of(c) == Some(Vote::Down) || self.ranking.as_ref().is_some_and(never)
    }

    /// The track the run-in's lock would take for midnight now.
    fn midnight_pick(&self) -> Option<Profile> {
        let after = self.playing().cloned()?;
        let target = self.curve.target(self.midnight);
        let next = self.next.as_ref().map(|n| &n.track);
        let walking = self.ranking.is_some();
        let sung = self.sung(self.midnight);
        self.library
            .playable()
            .into_iter()
            .filter(|c| {
                !self.played_set.contains(&c.id)
                    && !sung(c)
                    && !self.refused.contains(&c.id)
                    && !self.unwanted(c)
                    && c.id != after.id
                    && Some(&c.id) != next
                    && c.phrase_from(PhraseKind::Chorus, 0).is_some()
                    && (walking
                        || tempo_gap(after.grid.bpm, c.grid.bpm) <= TEMPO_MAX
                            && match (after.key, c.key) {
                                (Some(x), Some(y)) => x.fit(y).mixes(),
                                _ => true,
                            })
            })
            .min_by(|a, b| {
                self.anthem(b)
                    .cmp(&self.anthem(a))
                    .then_with(|| {
                        (a.energy - target)
                            .abs()
                            .total_cmp(&(b.energy - target).abs())
                    })
                    .then_with(|| a.id.cmp(&b.id))
            })
    }

    /// The midnight track while it is still to play, and when it must start
    /// for its drop to land on midnight.
    fn midnight_due(&self) -> Option<(TrackId, DateTime<Local>)> {
        let m = self.midnight_track.as_ref()?;
        if self.played_set.contains(m) || self.refused.contains(m) {
            return None;
        }
        let t = self.library.get(m)?;
        Some((m.clone(), starts_for(t, self.midnight)))
    }

    /// Whether `c`, played from `when`, would end in the run-in's dead
    /// zone: too late to leave another a handover's time on air before the
    /// midnight track starts, too soon to hand over to it itself; or would be
    /// the one to hand over to it, unasked for, at a tempo too far to blend.
    fn strands_midnight(&self, c: &Profile, when: DateTime<Local>) -> bool {
        let Some((m, starts)) = self.midnight_due() else {
            return false;
        };
        let ends = when + Duration::milliseconds(c.duration_ms as i64);
        let leaps = || {
            let own = self.library.get(&m).map_or(c.grid.bpm, |t| t.grid.bpm);
            !self.requests.iter().any(|r| r.track == c.id) && tempo_gap(c.grid.bpm, own) > TEMPO_MAX
        };
        c.id != m
            && when < starts
            && ends + HANDOVER > starts
            && (ends < starts + HANDOVER || leaps())
    }

    /// The forced next, ahead of any choice, the playing track left at
    /// `leaves` at the soonest and at `ends` at the latest: the midnight
    /// track when its run-in is due, a track booked for now, or a "now"
    /// request.
    pub fn forced(
        &self,
        now: DateTime<Local>,
        leaves: Option<DateTime<Local>>,
        ends: Option<DateTime<Local>>,
    ) -> Option<(TrackId, String)> {
        if let (Some((m, starts)), Some(ends)) = (self.midnight_due(), ends) {
            // The track before it hands over at `starts`: the playing one,
            // when it lasts till then. One that does not would drop midnight
            // early, so another comes between — unless none is chosen and it
            // would not have a handover's time on air.
            let lasts = ends >= starts + LASTS;
            let too_late = self.next.is_none() && leaves.unwrap_or(ends) + HANDOVER > starts;
            if (lasts || too_late) && now < self.midnight {
                return Some((m, "the midnight track".into()));
            }
        }
        self.bookings
            .iter()
            .filter(|b| !b.done && b.at <= now)
            .find_map(|b| match &b.what {
                Booked::Track(t) if self.refused.contains(t) => None,
                Booked::Track(t) => Some((t.clone(), "booked for now".into())),
                _ => None,
            })
    }

    /// `p` as the ranking knows it to sound: bar by bar when its own analysis
    /// is not read, and with its voice where it is — rekordbox's hearing and
    /// the song's timed words together (`ascent::agree`) say more than the
    /// analysis alone.
    pub fn voiced(&self, mut p: Profile) -> Profile {
        if p.sound.is_empty() {
            if let Some(sound) = self.ranking.as_ref().and_then(|r| r.sound(&p)) {
                p.sound = sound.clone();
            }
        }
        if let Some(sung) = self.ranking.as_ref().and_then(|r| r.sung(&p)) {
            p.sound = take(&mut p.sound).sung(sung, &p.grid);
        }
        p
    }

    /// How late the midnight track's drop comes, in seconds, early when
    /// negative, as it plays on `snap` at `now`; none when it does not play.
    pub fn drop_late(&self, snap: &Snapshot, now: DateTime<Local>) -> Option<f64> {
        let m = self.midnight_track.as_ref()?;
        let drop = f64::from(drop_beat(self.library.get(m)?));
        let deck = snap
            .decks
            .iter()
            .find(|d| d.playing && d.track.as_ref() == Some(m))?;
        let left = (drop - deck.beat?) * 60.0 / f64::from(deck.bpm.max(1.0));
        Some((now - self.midnight).num_milliseconds() as f64 / 1000.0 + left)
    }

    /// Whether `track` is the midnight track with midnight still to come: its
    /// plan is the leg that lands the drop.
    pub fn lands(&self, track: &TrackId, now: DateTime<Local>) -> bool {
        self.midnight_track.as_ref() == Some(track) && now < self.midnight
    }

    /// The plan from the playing track to the next, on `next_deck`, at the
    /// playing deck's `beat` now, by the method that suits the pair best
    /// (`method`), each sounding as `sound` says (read from
    /// its analysis, which the library does not keep). For the midnight
    /// track, the start is moved so its drop lands on midnight.
    pub fn plan_next(
        &self,
        next_deck: u8,
        beat: f64,
        bpm: f32,
        now: DateTime<Local>,
        sound: impl Fn(&TrackId) -> Sound,
    ) -> Option<Plan> {
        let next = self.next.as_ref()?;
        let form = self.form(now);
        self.paired(next_deck, beat, now, sound, |mut pair| {
            let p = contest(&pair, &form);
            // The incoming's level is the one the hour asks for when it comes
            // in: a blend planned before the doors that starts after them brings
            // the party in at full.
            let level = self.level_by(p.start, beat, bpm, now);
            let p = match level == pair.level {
                true => p,
                false => {
                    pair.level = level;
                    contest(&pair, &form)
                }
            };
            if !self.lands(&next.track, now) {
                return Some(p);
            }
            let secs = (self.midnight - now).num_microseconds()? as f64 / 1e6;
            Some(match land(&pair, bpm, secs, drop_beat(pair.to)) {
                Some(l) => l.plan,
                None => Plan {
                    why: format!("{}; no phrase left to land the drop on", p.why),
                    ..p
                },
            })
        })?
    }

    /// The channel level the hour asks for when the playing deck, on `beat` at
    /// `bpm` now, gets to `start`.
    fn level_by(&self, start: f64, beat: f64, bpm: f32, now: DateTime<Local>) -> f32 {
        let ms = (start - beat).max(0.0) * 60_000.0 / f64::from(bpm.max(1.0));
        self.ambience
            .level_at(now + Duration::milliseconds(ms as i64))
    }

    /// The other ways the pair `first` is armed for can be mixed, put to Zen as
    /// a question, with the plan of each: laid together every way that is worth
    /// hearing, and by a special method when `first` is one. None when `first`
    /// lands midnight or is a cut or a trick that is not laid together, whose
    /// moment is worked out whole; and none with nothing to choose between.
    #[allow(clippy::too_many_arguments)]
    pub fn mixes(
        &self,
        first: &Plan,
        next_deck: u8,
        beat: f64,
        bpm: f32,
        now: DateTime<Local>,
        sound: impl Fn(&TrackId) -> Sound,
        sheets: &Sheets,
    ) -> Option<Mixes> {
        if self.lands(&first.to, now) || !first.style.lays() {
            return None;
        }
        let guide = sheets.guide().ok()?;
        let ranking = self.ranking.as_ref()?;
        let form = self.form(now);
        self.paired(next_deck, beat, now, sound, |mut pair| {
            pair.level = self.level_by(first.start, beat, bpm, now);
            let mut all = ways(&pair, ANSWER_BEATS);
            let trick = allowed(first.style, &pair, &form).and_then(|o| {
                let told = told(&pair, o.style, o.lay, &o.enter)?;
                Some(Way { offer: o, told })
            });
            if SPECIAL.contains(&first.style) {
                all.push(trick?);
            }
            if all.len() < 2 {
                return None;
            }
            let words = |p: &Profile| sheets.words.of(ranking, p);
            let user = sheet(&pair, &all, words(pair.from), words(pair.to));
            Some(Mixes {
                question: Asked::new(&guide, &user, all.len()),
                plans: all.into_iter().map(|w| planned(&pair, w.offer)).collect(),
            })
        })?
    }

    /// What `f` makes of the playing track and the next, on `next_deck`, at the
    /// playing deck's `beat` now, each sounding as `sound` says.
    fn paired<T>(
        &self,
        next_deck: u8,
        beat: f64,
        now: DateTime<Local>,
        sound: impl Fn(&TrackId) -> Sound,
        f: impl FnOnce(Pair<'_>) -> T,
    ) -> Option<T> {
        let (deck, _) = self.on_air.as_ref()?;
        let from = self.playing().cloned()?;
        let from = self.voiced(Profile {
            sound: sound(&from.id),
            ..from
        });
        let next = self.next.as_ref()?;
        let to = self.voiced(Profile {
            sound: sound(&next.track),
            ..self.track(&next.track)?.clone()
        });
        Some(f(Pair {
            from: &from,
            from_deck: *deck,
            to: &to,
            to_deck: next_deck,
            now: beat,
            night: self.curve.target(now),
            level: self.ambience.level_at(now),
            early: self.leaves_early(now),
            entered: self.entered_at(&from),
            urban: self.urban(&from) && self.urban(&to),
        }))
    }

    /// The bookings due at `now`, marked done.
    pub fn due(&mut self, now: DateTime<Local>) -> Vec<Booked> {
        let mut out = Vec::new();
        for b in self.bookings.iter_mut().filter(|b| !b.done && b.at <= now) {
            if !matches!(b.what, Booked::Track(_)) {
                out.push(b.what.clone());
            }
            b.done = true;
        }
        out
    }

    /// A line the room said.
    pub fn heard(&mut self, who: &str, text: &str) {
        self.said.push_back(format!("{who}: {text}"));
        while self.said.len() > SAID_KEPT {
            self.said.pop_front();
        }
    }
}

#[cfg(test)]
mod tests {
    use crate::brain::votes::Voted;
    use chrono::{NaiveDate, TimeZone};

    use super::*;
    use crate::ascent::ranking::fixture::{live, nye};
    use crate::brain::curve::PointCfg;
    use crate::brain::method::fixture::dropper;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::music::track::fixture::{club, track};
    use crate::music::{Phrase, PhraseKind};
    use crate::plan::{Move, Style};

    fn at(h: u32, m: u32) -> DateTime<Local> {
        let d = if h < 12 {
            NaiveDate::from_ymd_opt(2027, 1, 1).unwrap()
        } else {
            NaiveDate::from_ymd_opt(2026, 12, 31).unwrap()
        };
        Local
            .from_local_datetime(&d.and_hms_opt(h, m, 0).unwrap())
            .earliest()
            .unwrap()
    }

    fn analysed(id: &str, bpm: f32, key: &str, energy: f32) -> Profile {
        let mut p = club(id, bpm, key, energy);
        p.anlz = Some(format!("/PIONEER/USBANLZ/{id}/ANLZ0000.DAT"));
        p.artists = vec![format!("{id} artist")];
        p
    }

    fn night() -> Night {
        let curve = Curve::of(
            NaiveDate::from_ymd_opt(2026, 12, 31).unwrap(),
            &[
                PointCfg {
                    at: "20:00".into(),
                    energy: 0.5,
                },
                PointCfg {
                    at: "00:00".into(),
                    energy: 0.9,
                },
            ],
        )
        .unwrap();
        let lib = Library::new(vec![
            analysed("a", 128.0, "8A", 0.6),
            analysed("b", 127.0, "9A", 0.7),
            analysed("c", 128.0, "8A", 0.5),
            analysed("m", 128.0, "8A", 1.0),
        ]);
        Night::new(
            lib,
            curve,
            Budget::new(
                [("john".to_string(), 0.5), ("yen".to_string(), 0.5)].into(),
                0.2,
            ),
            at(0, 0),
            at(3, 0),
            Ambience {
                until: at(20, 0),
                tags: vec!["r&b".into()],
                level: 0.4,
            },
        )
    }

    fn on(track: &str, position_ms: f64) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 1,
                loaded: true,
                song: None,
                track: Some(TrackId(track.into())),
                bpm: 128.0,
                position_ms,
                beat: Some(position_ms / 468.75),
                playing: true,
                looping: None,
                lamps: Lamps::default(),
            }],
            master: Some(1),
            blind: None,
        }
    }

    /// **Music begun late, or again after a long stop, goes on from the
    /// clock**: the night is where the hour has it, not where it was left,
    /// though the song left on the deck is the one started again; and from
    /// then on where the songs since have it.
    #[test]
    fn music_begun_again_goes_on_from_the_clock() {
        let r = nye();
        let shape = *r.shape();
        let mut n = night();
        let songs = [70, 72, 100].map(|rank| {
            let (artists, title) = r.get(rank).unwrap().song.split_once(" – ").unwrap();
            let mut p = analysed(&format!("r{rank}"), 100.0, "8A", 0.5);
            p.title = title.to_string();
            p.artists = artists.split(", ").map(str::to_string).collect();
            p
        });
        n.library = Library::new(songs.to_vec());
        let clock = |h, m| due(minutes(h, m), &shape);
        assert_eq!(n.stands_at(&r, at(17, 0)), clock(17, 0), "begun late");
        n.see(&on("r70", 0.0), at(15, 0));
        n.see(&on("r72", 0.0), at(15, 4));
        assert_eq!(n.stands_at(&r, at(15, 8)), 72);
        assert_eq!(n.stands_at(&r, at(19, 0)), clock(19, 0), "a long stop");
        n.see(&on("r100", 0.0), at(19, 3));
        assert_eq!(n.stands_at(&r, at(19, 7)), 100);
        assert_eq!(n.sitting(&r, at(19, 7)), [100]);
    }

    /// **A song `songs.yaml` has out is never mixed**, though the ranking still
    /// holds it and it would follow as well as its neighbours.
    #[test]
    fn a_song_out_of_the_set_is_never_mixed() {
        let r = live();
        let mut n = night();
        let songs = [216, 221, 222, 223].map(|rank| {
            let (artists, title) = r.get(rank).unwrap().song.split_once(" – ").unwrap();
            let mut p = analysed(&format!("r{rank}"), 125.0, "8A", 0.7);
            p.title = title.to_string();
            p.artists = artists.split(", ").map(str::to_string).collect();
            p
        });
        assert_eq!(songs[2].title, "Hung Up");
        n.library = Library::new(songs.to_vec());
        n.ranking = Some(Arc::new(r));
        n.see(&on("r216", 0.0), at(22, 40));
        let list = n.shortlist(at(22, 43), at(22, 43), 0.6);
        let has = |id: &str| list.iter().any(|s| s.id.0 == id);
        assert_eq!([has("r222"), has("r223")], [false, true]);
    }

    /// **A song heard at noon may be played again after midnight**, and is
    /// counted again; one heard in the evening may not.
    #[test]
    fn a_song_long_heard_comes_again() {
        let mut n = night();
        n.see(&on("a", 0.0), at(12, 0));
        n.see(&on("b", 0.0), at(20, 0));
        let heard = |n: &Night, t: DateTime<Local>| {
            let h = n.lately(t);
            ["a", "b"].map(|x| h.contains(&TrackId(x.into())))
        };
        assert_eq!(heard(&n, at(23, 30)), [true, true]);
        assert_eq!(heard(&n, at(0, 30)), [false, true]);
        assert_eq!(heard(&n, n.end - WINDING_DOWN), [false, true]);
        assert_eq!(heard(&n, at(20, 0) + FORGOTTEN_HOME), [false, false]);
        n.see(&on("a", 0.0), at(0, 40));
        assert_eq!(n.played.len(), 3);
        assert_eq!(heard(&n, at(1, 0)), [true, true]);
        // Back sooner than it may be chosen, it is counted all the same.
        n.see(&on("b", 0.0), at(1, 50));
        assert_eq!(n.played.len(), 4);
        assert_eq!(heard(&n, at(2, 30)), [true, true]);
    }

    /// **A song heard tonight is not offered again under another id**: c's
    /// remaster, its own file, is out once c has played, for the shortlist
    /// and for midnight alike.
    #[test]
    fn a_song_heard_is_not_offered_under_another_id() {
        let mut n = night();
        let mut remaster = analysed("c2", 128.0, "8A", 0.5);
        remaster.title = "c title (Remastered)".into();
        remaster.artists = vec!["c artist".into()];
        let mut tracks = n.library.playable();
        tracks.push(remaster);
        n.library = Library::new(tracks);
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        n.see(&on("a", 0.0), at(22, 0));
        assert!(ids(n.shortlist(at(22, 2), at(22, 2), 0.5)).contains(&"c2".to_string()));
        n.see(&on("c", 0.0), at(22, 5));
        n.see(&on("a", 0.0), at(22, 10));
        assert!(!ids(n.shortlist(at(22, 12), at(22, 12), 0.5)).contains(&"c2".to_string()));
    }

    /// **A song that would come in by a special way is taken over one that
    /// fits as well**, and says which; the night then remembers the way it was
    /// mixed and where it was let in.
    #[test]
    fn a_song_that_opens_a_trick_is_worth_more() {
        let mut n = night();
        let songs = ["d", "e"].map(|id| dropper(id, 128.0, "8A"));
        n.library = Library::new(
            songs
                .into_iter()
                .chain([analysed("b", 128.0, "8A", 0.8)])
                .collect(),
        );
        n.bars = Bars::of([(Style::DoubleDrop, vec![0.1; 99])]);
        n.see(&on("d", 0.0), at(23, 0));
        let scored = |id: &str| Scored {
            id: TrackId(id.into()),
            score: 1.0,
            tempo: 1.0,
            key: 1.0,
            energy: 1.0,
            pace: 0.0,
            taste: 0.0,
            request: 0.0,
            owed: 0.0,
            like_now: 0.0,
            wanted: 0.0,
            known: 0.0,
            spice: 0.0,
            trick: None,
            mix: None,
        };
        let list = n.with_tricks(vec![scored("b"), scored("e")], at(23, 0));
        let said: Vec<_> = list.iter().map(|s| (s.id.0.as_str(), s.trick)).collect();
        assert_eq!(said, [("e", Some(Style::DoubleDrop)), ("b", None)]);
        let ways: Vec<_> = list.iter().map(|s| s.mix).collect();
        assert_eq!(ways, [Some(Style::DoubleDrop), Some(Style::Blend)]);
        assert!((list[0].score - 1.0 - W_TRICK).abs() < 1e-6);
        n.next = Some(Next {
            track: TrackId("e".into()),
            why: String::new(),
            screen: String::new(),
            requested_by: None,
        });
        let p = n
            .plan_next(2, 0.0, 128.0, at(23, 0), |id| {
                n.library.get(id).unwrap().sound.clone()
            })
            .unwrap();
        assert_eq!((p.style, p.entered()), (Style::DoubleDrop, 64));
        n.armed(&p, at(23, 0));
        let e = n.library.get(&TrackId("e".into())).unwrap().clone();
        assert_eq!(n.entered_at(&e), 64);
        assert_eq!(n.used.rested(Style::DoubleDrop, at(23, 10)), 0.0);
    }

    /// **A song voted down is not mixed again**, though the night is started
    /// over, until the vote is taken back.
    #[test]
    fn a_song_voted_down_is_not_mixed_again() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        let offered = |n: &Night| {
            let list = n.shortlist(at(22, 2), at(22, 2), 0.5);
            list.iter().any(|s| s.id.0 == "c")
        };
        assert!(offered(&n));
        let c = n.library.get(&TrackId("c".into())).unwrap().clone();
        n.votes.give(Voted {
            track: c.id.clone(),
            title: c.title.clone(),
            artist: c.artist_line(),
            vote: Vote::Down,
            by: "John".into(),
        });
        assert!(!offered(&n));
        n.start_over();
        n.see(&on("a", 0.0), at(22, 0));
        assert!(!offered(&n));
        n.votes.take_back(&c.id);
        assert!(offered(&n));
    }

    /// **A night started over has played nothing**: a song heard before is
    /// offered again, and the one on air comes on air anew.
    #[test]
    fn a_night_started_over_has_played_nothing() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        n.midnight_track = Some(TrackId("m".into()));
        n.choose(TrackId("c".into()), "x".into());
        assert!(n.refuse(&TrackId("c".into())));
        n.start_over();
        assert_eq!((n.played.len(), n.midnight_track.clone()), (0, None));
        assert!(n.see(&on("b", 0.0), at(20, 0)).is_some());
        let ids: Vec<String> = n
            .shortlist(at(20, 2), at(20, 2), 0.5)
            .into_iter()
            .map(|s| s.id.0)
            .collect();
        assert!(ids.contains(&"a".to_string()) && ids.contains(&"c".to_string()));
    }

    /// **Another service's library is taken up mid-night**: a next it cannot
    /// play is let go and one it can stands, what was refused is offered
    /// again, and what has played stays played.
    #[test]
    fn another_services_library_is_taken_up() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        n.choose(TrackId("c".into()), "x".into());
        assert!(n.refuse(&TrackId("c".into())));
        n.choose(TrackId("b".into()), "x".into());
        n.midnight_track = Some(TrackId("m".into()));
        let mut tracks = n.library.playable();
        for t in tracks.iter_mut().filter(|t| t.id.0 == "m") {
            t.anlz = None;
        }
        n.serve_from(Library::new(tracks.clone()));
        let next = |n: &Night| n.next.as_ref().map(|x| x.track.0.clone());
        assert_eq!(
            (next(&n), n.midnight_track.clone()),
            (Some("b".into()), None)
        );
        assert_eq!(n.played.len(), 1);
        let ids: Vec<String> = n
            .shortlist(at(22, 2), at(22, 2), 0.5)
            .into_iter()
            .map(|s| s.id.0)
            .collect();
        assert!(ids.contains(&"c".to_string()));
        for t in tracks.iter_mut().filter(|t| t.id.0 == "b") {
            t.anlz = None;
        }
        n.serve_from(Library::new(tracks));
        assert_eq!(next(&n), None);
    }

    /// **A new track on air is played once, and clears the next if it was
    /// the next**; the same track seen again changes nothing.
    #[test]
    fn a_track_on_air_is_played_once() {
        let mut n = night();
        n.choose(TrackId("a".into()), "x".into());
        assert_eq!(
            n.see(&on("a", 0.0), at(22, 0)),
            Some(Seen::OnAir {
                deck: 1,
                track: TrackId("a".into())
            })
        );
        assert_eq!(n.next, None);
        assert_eq!(n.see(&on("a", 5000.0), at(22, 1)), None);
        assert_eq!(n.played.len(), 1);
        let ends = n.ends_at(&on("a", 60_000.0), at(22, 1)).unwrap();
        assert_eq!(
            (ends - at(22, 1)).num_milliseconds(),
            60_000,
            "120 s long, 60 s in"
        );
    }

    /// **The next is timed for where the playing song may be left**: a's
    /// second chorus ends at beat 288, 135 s in at 128 BPM, and the next is under it 30 s before Before the
    /// doors, and as the midnight track, it plays to its end.
    #[test]
    fn a_song_is_left_after_its_chorus_from_the_doors() {
        use PhraseKind::*;
        let mut n = night();
        let mut a = analysed("a", 128.0, "8A", 0.6);
        a.phrases = [
            (Intro, 0, 32),
            (Up, 32, 224),
            (Chorus, 224, 288),
            (Down, 288, 480),
        ]
        .into_iter()
        .map(|(kind, start, end)| Phrase { kind, start, end })
        .collect();
        a.duration_ms = 225_000;
        n.library = Library::new(vec![a]);
        let from = |t: DateTime<Local>, s| Some(t + Duration::seconds(s));
        n.see(&on("a", 0.0), at(19, 0));
        assert_eq!(n.leaves_at(&on("a", 0.0), at(19, 0)), from(at(19, 0), 225));
        let party = at(22, 0);
        assert_eq!(n.leaves_at(&on("a", 0.0), party), from(party, 105));
        assert_eq!(
            n.leaves_at(&on("a", 130_000.0), party),
            from(party, 95),
            "too late to arm by the chorus's end"
        );
        n.midnight_track = Some(TrackId("a".into()));
        assert_eq!(n.leaves_at(&on("a", 0.0), party), from(party, 225));
    }

    /// **A song heard before the doors is one for before them**, though its
    /// turn comes after: laid into the outro 45 s before the playing song ends.
    #[test]
    fn a_song_laid_in_before_the_doors_is_the_days() {
        let mut n = night();
        let mut day = analysed("day", 128.0, "8A", 0.6);
        day.tags = vec!["R&B".into()];
        n.library = Library::new(vec![
            analysed("a", 128.0, "8A", 0.6),
            day,
            analysed("late", 128.0, "8A", 0.6),
        ]);
        n.see(&on("a", 0.0), at(19, 58));
        let offered = |s| {
            let ends = at(20, 0) + Duration::seconds(s);
            let mut l: Vec<String> = n
                .shortlist(ends, ends, 0.5)
                .into_iter()
                .map(|s| s.id.0)
                .collect();
            l.sort();
            l
        };
        assert_eq!(offered(44), ["day"]);
        assert_eq!(offered(46), ["day", "late"]);
    }

    /// **No mix of the song kept for midnight plays before it**: with
    /// Silence (#405) the biggest anthem, its remix (#285) is not offered on
    /// the way up, unless someone asks for it.
    #[test]
    fn the_midnight_song_is_not_spent_on_a_remix() {
        let r = nye();
        let song = |rank: u32| {
            let (artists, title) = r.get(rank).unwrap().song.split_once(" – ").unwrap();
            let mut p = analysed(&format!("r{rank}"), 128.0, "8A", 0.8);
            p.title = title.to_string();
            p.artists = artists.split(", ").map(str::to_string).collect();
            p
        };
        let mut n = night();
        n.library = Library::new([282, 285, 286, 405].map(song).to_vec());
        n.ranking = Some(Arc::new(r));
        n.see(&on("r282", 0.0), at(22, 0));
        let ids = |n: &Night| -> Vec<String> {
            let list = n.shortlist(at(22, 2), at(22, 4), 0.5);
            list.into_iter().map(|s| s.id.0).collect()
        };
        assert_eq!(ids(&n), ["r286"]);
        n.request(Request {
            track: TrackId("r285".into()),
            by: "yen".into(),
            note: String::new(),
            urgency: 1.0,
            now: false,
        });
        assert!(ids(&n).contains(&"r285".to_string()));
    }

    /// **An anthem saved for midnight is not offered before 23:45** (As The
    /// Rush Comes, #380), unless someone asks for it.
    #[test]
    fn a_saved_anthem_waits_for_its_hour() {
        let mut n = night();
        let track = |rank: u32| analysed(&format!("r{rank}"), 135.0, "8A", 0.8);
        let r = nye();
        let named = |rank: u32| {
            let mut p = track(rank);
            let (artists, title) = r.get(rank).unwrap().song.split_once(" – ").unwrap();
            p.title = title.to_string();
            p.artists = artists.split(", ").map(str::to_string).collect();
            p
        };
        n.library = Library::new([367, 370, 380, 405].map(named).to_vec());
        n.ranking = Some(Arc::new(nye()));
        n.see(&on("r367", 0.0), at(23, 30));
        let offered = |n: &Night, m: u32| {
            let list = n.shortlist(at(23, m), at(23, m), 0.5);
            list.iter().any(|s| s.id.0 == "r380")
        };
        assert!(!offered(&n, 44));
        assert!(offered(&n, 45));
        n.request(Request {
            track: TrackId("r380".into()),
            by: "yen".into(),
            note: String::new(),
            urgency: 1.0,
            now: false,
        });
        assert!(offered(&n, 40));
    }

    /// **The shortlist leaves out what has played; a request leads it, and
    /// a "now" request is next at once.**
    #[test]
    fn requests_lead_and_now_is_now() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        let l = ids(n.shortlist(at(22, 2), at(22, 2), 0.5));
        assert!(!l.contains(&"a".to_string()));
        n.request(Request {
            track: TrackId("c".into()),
            by: "yen".into(),
            note: "for mum".into(),
            urgency: 1.0,
            now: false,
        });
        assert_eq!(ids(n.shortlist(at(22, 2), at(22, 2), 0.5))[0], "c");
        n.request(Request {
            track: TrackId("b".into()),
            by: "john".into(),
            note: String::new(),
            urgency: 1.0,
            now: true,
        });
        assert_eq!(n.next.as_ref().unwrap().track, TrackId("b".into()));
        assert_eq!(
            n.next.as_ref().unwrap().requested_by.as_deref(),
            Some("john")
        );
    }

    /// **A next given up on is never offered again**: it leaves the
    /// shortlist, is no longer forced as the midnight track, and a track
    /// that is not the next is not given up.
    #[test]
    fn a_next_given_up_on_is_not_offered_again() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        assert!(ids(n.shortlist(at(22, 2), at(22, 2), 0.5)).contains(&"c".to_string()));
        assert!(!n.refuse(&TrackId("c".into())), "c is not the next");
        n.choose(TrackId("c".into()), "x".into());
        assert!(n.refuse(&TrackId("c".into())));
        assert_eq!(n.next, None);
        assert!(!ids(n.shortlist(at(22, 2), at(22, 2), 0.5)).contains(&"c".to_string()));

        n.midnight_track = Some(TrackId("m".into()));
        let near = at(23, 58);
        let ends = Some(near + Duration::seconds(150));
        assert_eq!(
            n.forced(near, None, ends).map(|f| f.0),
            Some(TrackId("m".into()))
        );
        n.choose(TrackId("m".into()), "the midnight track".into());
        assert!(n.refuse(&TrackId("m".into())));
        assert_eq!(n.forced(near, None, ends), None);
    }

    /// **The drop is the chorus out of the longest break**: *Silence*'s, as
    /// rekordbox maps it, is beat 1024, not the 448 its first chorus starts
    /// on nor the 1248 a bar without one leads to; with no break, the first
    /// chorus; with none, beat 64.
    #[test]
    fn the_drop_is_out_of_the_longest_break() {
        use PhraseKind::*;
        let drop = |phrases: &[(PhraseKind, u32, u32)]| {
            drop_beat(&track("t", 138.0, "8A", 0.9, 1600, phrases))
        };
        let silence = [
            (Intro, 0, 96),
            (Up, 96, 448),
            (Chorus, 448, 832),
            (Down, 832, 864),
            (Up, 864, 960),
            (Down, 960, 992),
            (Up, 992, 1024),
            (Chorus, 1024, 1216),
            (Up, 1216, 1248),
            (Chorus, 1248, 1504),
            (Outro, 1504, 1600),
        ];
        assert_eq!(drop(&silence), 1024);
        assert_eq!(drop(&silence[..3]), 448);
        assert_eq!(drop(&[(Down, 0, 32), (Chorus, 32, 64)]), 32);
        assert_eq!(drop(&silence[..2]), 64);
    }

    /// **How late the drop comes is told**: 64 beats in at 128 BPM is m's
    /// drop; heard 4 beats short of it at midnight it is 1.9 s late.
    #[test]
    fn how_late_the_drop_comes_is_told() {
        let mut n = night();
        assert_eq!(n.drop_late(&on("m", 0.0), n.midnight), None);
        n.midnight_track = Some(TrackId("m".into()));
        let mut s = on("m", 0.0);
        s.decks[0].beat = Some(60.0);
        assert_eq!(n.drop_late(&s, n.midnight), Some(1.875));
        let after = n.midnight + Duration::milliseconds(1_875);
        s.decks[0].beat = Some(68.0);
        assert_eq!(n.drop_late(&s, after), Some(0.0));
        assert_eq!(n.drop_late(&on("a", 0.0), after), None);
    }

    /// **The song that hands over to midnight blends into it**: one long
    /// enough to, at a tempo too far, is not offered then, though it is with
    /// time for another between, and when it was asked for.
    #[test]
    fn the_song_before_midnight_blends_into_it() {
        let mut n = night();
        n.midnight_track = Some(TrackId("m".into()));
        let (_, starts) = n.midnight_due().unwrap();
        let near = starts - Duration::minutes(4);
        let long = |bpm| {
            let mut t = track("x", bpm, "8A", 0.7, 1600, &[]);
            t.duration_ms = 600_000;
            t
        };
        assert!(!n.strands_midnight(&long(128.0), near));
        assert!(n.strands_midnight(&long(106.0), near));
        assert!(!n.strands_midnight(&long(106.0), starts - Duration::minutes(20)));
    }

    /// **The midnight track is forced when the playing one would run past
    /// its start, and its plan is moved so its drop lands on midnight.**
    #[test]
    fn the_midnight_track_lands_its_drop_on_midnight() {
        let mut n = night();
        n.midnight_track = Some(TrackId("m".into()));
        n.see(&on("a", 0.0), at(23, 50));
        // m's drop is beat 64 at 128 BPM: it starts 30 s before midnight.
        let early = at(23, 50);
        assert_eq!(
            n.forced(early, None, Some(early + Duration::minutes(2))),
            None,
            "ten minutes out"
        );
        let near = at(23, 58);
        assert_eq!(
            n.forced(near, None, Some(near + Duration::seconds(20))),
            None,
            "the playing one ends 70 s before m's start: another has a handover's time"
        );
        assert_eq!(
            n.forced(near, None, Some(near + Duration::seconds(40)))
                .map(|f| f.0),
            Some(TrackId("m".into())),
            "it ends 50 s before m's start: no other has a handover's time"
        );
        let soon = Some(near + Duration::seconds(20));
        assert_eq!(
            n.forced(near, soon, Some(near + Duration::seconds(100))),
            None,
            "it ends 10 s past m's start, too soon to hand over, and may be left for another"
        );
        assert_eq!(
            n.forced(near, soon, Some(near + Duration::seconds(150)))
                .map(|f| f.0),
            Some(TrackId("m".into())),
            "it lasts till m's start"
        );
        // A track that would end in the run-in's dead zone is never offered.
        let c = n.library.get(&TrackId("c".into())).unwrap().clone();
        let starts = near + Duration::seconds(90);
        let when = |ends_before: i64| {
            starts - Duration::milliseconds(c.duration_ms as i64) - Duration::seconds(ends_before)
        };
        assert!(
            n.strands_midnight(&c, when(30)),
            "ends 30 s before m starts"
        );
        assert!(
            n.strands_midnight(&c, when(-30)),
            "ends 30 s after m starts"
        );
        assert!(
            !n.strands_midnight(&c, when(70)),
            "leaves a handover's time"
        );
        assert!(!n.strands_midnight(&c, when(-70)), "hands over to m itself");
        let m = n.library.get(&TrackId("m".into())).unwrap().clone();
        assert!(!n.strands_midnight(&m, when(30)), "m itself");
        n.choose(TrackId("m".into()), "the midnight track".into());
        // At 23:58:00 on beat 0, midnight is a's beat 256: m, cut in on a's
        // outro at beat 224, runs from its beat 32 to its drop there — no
        // nudge, no loop.
        let p = n
            .plan_next(2, 0.0, 128.0, near, |_| Sound::default())
            .unwrap();
        assert_eq!(p.start, 224.0);
        assert!(p
            .steps
            .iter()
            .any(|s| s.act == Move::Seek { deck: 2, beat: 32 }));
        assert!(p.why.ends_with("timed so the drop lands on midnight"));
        assert!(
            !p.steps
                .iter()
                .any(|s| matches!(s.act, Move::Ride { .. } | Move::Loop { .. })),
            "{:?}",
            p.steps
        );
        // From late in a, 90 s on is past its end: the plan stops short.
        let a = n.library.get(&TrackId("a".into())).unwrap().clone();
        let last = (a.duration_ms as f64 - a.grid.first_beat_ms) / a.grid.ms_per_beat();
        let from = (last - 100.0).floor();
        let p = n
            .plan_next(2, from, 128.0, near, |_| Sound::default())
            .unwrap();
        assert!(
            p.end <= last && p.start > from,
            "{} {} {last}",
            p.start,
            p.end
        );
        assert!(
            p.why.ends_with("as near midnight as the nudge allows"),
            "{}",
            p.why
        );
    }

    /// **The incoming comes in at the level of the hour it comes in at**: a
    /// blend that starts before the doors brings it in at the background's
    /// level, one planned before them that starts after brings it in full.
    #[test]
    fn the_incoming_takes_the_level_of_its_start() {
        use crate::control::Knob;
        use crate::plan::Move;
        let fader = |p: &Plan| {
            p.steps
                .iter()
                .find_map(|s| match s.act {
                    Move::Ramp {
                        knob: Knob::Fader(2),
                        to,
                        ..
                    }
                    | Move::Set {
                        knob: Knob::Fader(2),
                        to,
                    } if to > 0.0 => Some(to),
                    _ => None,
                })
                .unwrap()
        };
        let mut n = night();
        n.see(&on("a", 0.0), at(19, 0));
        n.choose(TrackId("c".into()), "x".into());
        let early = n
            .plan_next(2, 0.0, 128.0, at(19, 0), |_| Sound::default())
            .unwrap();
        let starts = early.start * 60.0 / 128.0;
        assert!(starts < 3600.0, "starts {starts} s on");
        assert_eq!(fader(&early), 0.4);
        let late = at(20, 0) - Duration::milliseconds((starts * 1000.0) as i64 / 2);
        let p = n
            .plan_next(2, 0.0, 128.0, late, |_| Sound::default())
            .unwrap();
        assert_eq!(fader(&p), 1.0);
    }

    /// **With no midnight track chosen by the lock, the brain chooses the
    /// one nearest midnight's energy that mixes; a person's choice stands.**
    #[test]
    fn the_brain_chooses_the_midnight_track_at_the_lock() {
        let mut n = night();
        n.see(&on("a", 0.0), at(23, 30));
        assert_eq!(n.choose_midnight(at(23, 39)), None, "before the lock");
        assert_eq!(n.choose_midnight(at(23, 41)), Some(TrackId("m".into())));
        assert_eq!(n.choose_midnight(at(23, 42)), None, "chosen once");
        let mut n = night();
        n.see(&on("a", 0.0), at(23, 30));
        n.midnight_track = Some(TrackId("c".into()));
        assert_eq!(n.choose_midnight(at(23, 41)), None);
        assert_eq!(n.midnight_track, Some(TrackId("c".into())));
    }

    #[test]
    fn bookings_fire_once_when_due() {
        let mut n = night();
        n.bookings.push(Booking {
            at: at(22, 30),
            what: Booked::Sample(3),
            done: false,
        });
        n.bookings.push(Booking {
            at: at(22, 30),
            what: Booked::Track(TrackId("c".into())),
            done: false,
        });
        assert!(n.due(at(22, 29)).is_empty());
        assert_eq!(
            n.forced(at(22, 31), None, None).map(|f| f.0),
            Some(TrackId("c".into()))
        );
        assert_eq!(n.due(at(22, 31)), vec![Booked::Sample(3)]);
        assert!(n.due(at(22, 32)).is_empty());
        for i in 0..10 {
            n.heard("yen", &i.to_string());
        }
        assert_eq!(n.said.len(), SAID_KEPT);
        assert_eq!(n.said.front().map(String::as_str), Some("yen: 2"));
    }
}
