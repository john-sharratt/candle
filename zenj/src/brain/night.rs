//! The night as the brain keeps it: what has played and whose it was, what
//! is next and why, the requests waiting and where each was placed, the
//! moments booked, the conversation's last lines, and the midnight track.
//! Everything here is decided from what it is given — the clock, a deck
//! snapshot, Zen's answer — so a night replays in a test.

use std::collections::{HashMap, HashSet, VecDeque};

use chrono::{DateTime, Duration, Local};
use serde::Serialize;

use super::ambience::Ambience;
use super::budget::Budget;
use super::choose::{Offer, Scene};
use super::curve::Curve;
use super::midnight::{locked, out_beat_for};
use super::shortlist::{shortlist, Moment, Scored, SHORTLIST, TEMPO_MAX};
use super::transition::{plan, tempo_gap, Pair};
use crate::deck::Snapshot;
use crate::library::Library;
use crate::music::{PhraseKind, Profile, Sound, TrackId};
use crate::plan::Plan;

/// The beat the midnight track's drop is on: its first chorus, else beat 64.
pub fn drop_beat(t: &Profile) -> u32 {
    t.phrase_from(PhraseKind::Chorus, 0).map_or(64, |p| p.start)
}

/// How long past the midnight track's start the track before it must still
/// play, for the handover to be made out of it.
pub const HANDOVER: Duration = Duration::minutes(1);

/// When `t` must start for its drop to land on `midnight`.
fn starts_for(t: &Profile, midnight: DateTime<Local>) -> DateTime<Local> {
    midnight - Duration::milliseconds((drop_beat(t) as f64 * t.grid.ms_per_beat()) as i64)
}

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
    /// Who asked for it, when it is a request.
    pub requested_by: Option<String>,
}

/// What changed when a snapshot was seen.
#[derive(Debug, Clone, PartialEq)]
pub enum Seen {
    /// A new track is on air, on deck `deck`.
    OnAir { deck: u8, track: TrackId },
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
    pub midnight_track: Option<TrackId>,
    pub played: Vec<(TrackId, DateTime<Local>)>,
    played_set: HashSet<TrackId>,
    /// Tracks given up on: a next that was not on its deck in time (§7.3),
    /// never offered again.
    refused: HashSet<TrackId>,
    requested_ids: HashSet<TrackId>,
    pub on_air: Option<(u8, TrackId)>,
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
            midnight_track: None,
            played: Vec::new(),
            played_set: HashSet::new(),
            refused: HashSet::new(),
            requested_ids: HashSet::new(),
            on_air: None,
            next: None,
            requests: Vec::new(),
            bookings: Vec::new(),
            said: VecDeque::new(),
        }
    }

    pub fn track(&self, id: &TrackId) -> Option<&Profile> {
        self.library.get(id)
    }

    /// What `s` changes: a new track on air is played, counted to whoever's
    /// it is, and the next cleared if it was the next.
    pub fn see(&mut self, s: &Snapshot, now: DateTime<Local>) -> Option<Seen> {
        let d = s.on_air()?;
        let track = d.track.clone()?;
        if self.on_air.as_ref().is_some_and(|(_, t)| *t == track) {
            return None;
        }
        self.on_air = Some((d.number, track.clone()));
        if self.played_set.insert(track.clone()) {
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
        self.on_air.as_ref().and_then(|(_, t)| self.library.get(t))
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

    fn recent_artists(&self) -> Vec<String> {
        self.played
            .iter()
            .rev()
            .filter_map(|(id, _)| self.library.get(id))
            .flat_map(|p| p.artists.clone())
            .collect()
    }

    /// The shortlist for the track after the playing one, which plays at
    /// `when`.
    pub fn shortlist(&self, when: DateTime<Local>, landing: f32) -> Vec<Scored> {
        let candidates: Vec<Profile> = self
            .library
            .playable()
            .into_iter()
            .filter(|c| !self.refused.contains(&c.id))
            .collect();
        let requests: HashMap<TrackId, f32> = self
            .requests
            .iter()
            .map(|r| (r.track.clone(), r.urgency))
            .collect();
        let artists = self.recent_artists();
        let m = Moment {
            after: self.playing(),
            target: self.curve.target(when),
            falling: self.curve.target(when) < self.curve.target(when - Duration::minutes(10)),
            tags: self.ambience.tags_at(when),
            played: &self.played_set,
            recent_artists: &artists,
            requests: &requests,
            budget: &self.budget,
            landing,
        };
        shortlist(&candidates, &m, SHORTLIST)
    }

    /// The scene and offers Zen is shown for `list`.
    pub fn offers<'a>(&'a self, list: &'a [Scored]) -> Vec<Offer<'a>> {
        list.iter()
            .filter_map(|s| {
                let track = self.library.get(&s.id)?;
                let request = self
                    .requests
                    .iter()
                    .find(|r| r.track == s.id)
                    .map(|r| (r.by.as_str(), r.note.as_str()));
                Some(Offer {
                    track,
                    scored: s,
                    request,
                })
            })
            .collect()
    }

    /// What is owed, for Zen to read.
    pub fn owed(&self) -> Vec<(String, f32)> {
        self.budget
            .people()
            .map(|p| (p.clone(), self.budget.owed(p)))
            .filter(|(_, o)| *o > 0.05)
            .collect()
    }

    pub fn scene<'a>(
        &'a self,
        clock: &'a str,
        now: DateTime<Local>,
        target: f32,
        said: &'a [String],
        owed: &'a [(String, f32)],
    ) -> Scene<'a> {
        Scene {
            clock,
            to_midnight_min: (self.midnight - now).num_minutes(),
            playing: self.playing(),
            target,
            said,
            owed,
        }
    }

    /// Choose `track` as next, for `why`.
    pub fn choose(&mut self, track: TrackId, why: String) {
        let requested_by = self
            .requests
            .iter()
            .find(|r| r.track == track)
            .map(|r| r.by.clone());
        self.next = Some(Next {
            track,
            why,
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

    /// The midnight track, chosen at the run-in's lock when no one has
    /// chosen it: the unplayed track nearest midnight's energy, with a chorus
    /// to drop on, whose tempo and key mix with the one playing.
    pub fn choose_midnight(&mut self, now: DateTime<Local>) -> Option<TrackId> {
        if self.midnight_track.is_some() || !locked(now, self.midnight) || now >= self.midnight {
            return None;
        }
        let after = self.playing()?;
        let target = self.curve.target(self.midnight);
        let next = self.next.as_ref().map(|n| &n.track);
        let pick = self
            .library
            .playable()
            .into_iter()
            .filter(|c| {
                !self.played_set.contains(&c.id)
                    && !self.refused.contains(&c.id)
                    && c.id != after.id
                    && Some(&c.id) != next
                    && c.phrase_from(PhraseKind::Chorus, 0).is_some()
                    && tempo_gap(after.grid.bpm, c.grid.bpm) <= TEMPO_MAX
                    && match (after.key, c.key) {
                        (Some(x), Some(y)) => x.fit(y).mixes(),
                        _ => true,
                    }
            })
            .min_by(|a, b| {
                (a.energy - target)
                    .abs()
                    .total_cmp(&(b.energy - target).abs())
                    .then_with(|| a.id.cmp(&b.id))
            })?;
        self.midnight_track = Some(pick.id.clone());
        Some(pick.id)
    }

    /// The forced next, ahead of any choice: the midnight track when its
    /// run-in is due, a track booked for now, or a "now" request.
    pub fn forced(
        &self,
        now: DateTime<Local>,
        ends: Option<DateTime<Local>>,
    ) -> Option<(TrackId, String)> {
        if let (Some(m), Some(ends)) = (&self.midnight_track, ends) {
            if !self.played_set.contains(m) && !self.refused.contains(m) {
                if let Some(t) = self.library.get(m) {
                    let starts = starts_for(t, self.midnight);
                    // The track before it must hand over at `starts`: when the
                    // playing one still plays a handover past that, it is
                    // next; when it ends sooner, another comes between.
                    if ends >= starts + HANDOVER && now < self.midnight {
                        return Some((m.clone(), "the midnight track".into()));
                    }
                }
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

    /// The plan from the playing track to the next, on `next_deck`, at the
    /// playing deck's `beat` now, the next one sounding as `sound` (read from
    /// its analysis, which the library does not keep). For the midnight
    /// track, the start is moved so its drop lands on midnight.
    pub fn plan_next(
        &self,
        next_deck: u8,
        beat: f64,
        bpm: f32,
        now: DateTime<Local>,
        sound: Sound,
    ) -> Option<Plan> {
        let (deck, _) = self.on_air.as_ref()?;
        let from = self.playing()?;
        let next = self.next.as_ref()?;
        let to = Profile {
            sound,
            ..self.library.get(&next.track)?.clone()
        };
        let mut pair = Pair {
            from,
            from_deck: *deck,
            to: &to,
            to_deck: next_deck,
            now: beat,
            night: self.curve.target(now),
            level: self.ambience.level_at(now),
        };
        let mut p = plan(&pair);
        // The incoming's level is the one the hour asks for when it comes
        // in: a blend planned before the doors that starts after them brings
        // the party in at full.
        let ms = (p.start - beat).max(0.0) * 60_000.0 / f64::from(bpm.max(1.0));
        let level = self
            .ambience
            .level_at(now + Duration::milliseconds(ms as i64));
        if level != pair.level {
            pair.level = level;
            p = plan(&pair);
        }
        if self.midnight_track.as_ref() == Some(&next.track) {
            if let Some(at) = out_beat_for(starts_for(&to, self.midnight), now, beat, bpm) {
                // Never past the playing track's last beat: a drop off
                // midnight is a miss, a plan past the end is silence.
                let last =
                    (from.duration_ms as f64 - from.grid.first_beat_ms) / from.grid.ms_per_beat();
                let room = ((last - (p.end - p.start)) / 4.0).floor() * 4.0;
                let shift = at.min(room) - p.start;
                for s in &mut p.steps {
                    s.at += shift;
                }
                p.start += shift;
                p.end += shift;
                p.why = match at <= room {
                    true => format!("{}; timed so the drop lands on midnight", p.why),
                    false => format!("{}; as late as the track allows, short of midnight", p.why),
                };
            }
        }
        Some(p)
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
    use chrono::{NaiveDate, TimeZone};

    use super::*;
    use crate::brain::curve::PointCfg;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::music::track::fixture::club;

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

    /// **The shortlist leaves out what has played; a request leads it, and
    /// a "now" request is next at once.**
    #[test]
    fn requests_lead_and_now_is_now() {
        let mut n = night();
        n.see(&on("a", 0.0), at(22, 0));
        let ids = |l: Vec<Scored>| l.into_iter().map(|s| s.id.0).collect::<Vec<_>>();
        let l = ids(n.shortlist(at(22, 2), 0.5));
        assert!(!l.contains(&"a".to_string()));
        n.request(Request {
            track: TrackId("c".into()),
            by: "yen".into(),
            note: "for mum".into(),
            urgency: 1.0,
            now: false,
        });
        assert_eq!(ids(n.shortlist(at(22, 2), 0.5))[0], "c");
        let list = n.shortlist(at(22, 2), 0.5);
        let offers = n.offers(&list);
        assert_eq!(offers[0].request, Some(("yen", "for mum")));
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
        assert!(ids(n.shortlist(at(22, 2), 0.5)).contains(&"c".to_string()));
        assert!(!n.refuse(&TrackId("c".into())), "c is not the next");
        n.choose(TrackId("c".into()), "x".into());
        assert!(n.refuse(&TrackId("c".into())));
        assert_eq!(n.next, None);
        assert!(!ids(n.shortlist(at(22, 2), 0.5)).contains(&"c".to_string()));

        n.midnight_track = Some(TrackId("m".into()));
        let near = at(23, 58);
        let ends = Some(near + Duration::seconds(150));
        assert_eq!(n.forced(near, ends).map(|f| f.0), Some(TrackId("m".into())));
        n.choose(TrackId("m".into()), "the midnight track".into());
        assert!(n.refuse(&TrackId("m".into())));
        assert_eq!(n.forced(near, ends), None);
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
            n.forced(early, Some(early + Duration::minutes(2))),
            None,
            "ten minutes out"
        );
        let near = at(23, 58);
        assert_eq!(
            n.forced(near, Some(near + Duration::seconds(120))),
            None,
            "the playing one ends 30 s after m's start, short of a handover"
        );
        assert_eq!(
            n.forced(near, Some(near + Duration::seconds(150)))
                .map(|f| f.0),
            Some(TrackId("m".into()))
        );
        n.choose(TrackId("m".into()), "the midnight track".into());
        // At 23:58:00 on beat 0, the start must be 90 s on: beat 192.
        let p = n.plan_next(2, 0.0, 128.0, near, Sound::default()).unwrap();
        assert_eq!(p.start, 192.0);
        assert!(p.why.ends_with("timed so the drop lands on midnight"));
        // From late in a, 90 s on is past its end: the plan stops short.
        let a = n.library.get(&TrackId("a".into())).unwrap().clone();
        let last = (a.duration_ms as f64 - a.grid.first_beat_ms) / a.grid.ms_per_beat();
        let from = (last - 100.0).floor();
        let p = n.plan_next(2, from, 128.0, near, Sound::default()).unwrap();
        assert!(
            p.end <= last && p.start > from,
            "{} {} {last}",
            p.start,
            p.end
        );
        assert!(p.why.ends_with("short of midnight"), "{}", p.why);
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
            .plan_next(2, 0.0, 128.0, at(19, 0), Sound::default())
            .unwrap();
        let starts = early.start * 60.0 / 128.0;
        assert!(starts < 3600.0, "starts {starts} s on");
        assert_eq!(fader(&early), 0.4);
        let late = at(20, 0) - Duration::milliseconds((starts * 1000.0) as i64 / 2);
        let p = n.plan_next(2, 0.0, 128.0, late, Sound::default()).unwrap();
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
            n.forced(at(22, 31), None).map(|f| f.0),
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
