//! The set worked by a person who is not at the decks, from the page
//! (§14.1): skipped on to the next song, another next chosen, begun again,
//! and stopped.

use chrono::{DateTime, Local, TimeDelta};

use super::run::{holds, locked, Brain, Hit};
use super::skip::{finish, swap};
use crate::clock;
use crate::conductor::Command;
use crate::deck::Deck;
use crate::events::Kind;
use crate::hands::Holder;
use crate::music::TrackId;

/// How soon a mix armed already is as soon as a skip would bring it, in
/// seconds.
const SOON: f64 = 2.5;

/// How long a skip waits for the next to be ready: long after it was asked
/// for, it would be a surprise.
const WAITS: TimeDelta = TimeDelta::seconds(90);

/// A skip asked for before the next was on its deck.
#[derive(Debug, Clone)]
pub struct Skipping {
    since: DateTime<Local>,
    /// The song it is to leave.
    leaves: Option<TrackId>,
}

impl Brain {
    /// The next, when a person may hurry it or change it: chosen by the
    /// night, not the midnight track, and not coming in already.
    fn movable(&self) -> Result<TrackId, String> {
        self.ours()?;
        let Some(next) = self.night.next.as_ref().map(|n| n.track.clone()) else {
            return Err("ZenJ is choosing the next song: try again in a moment.".into());
        };
        if self.night.midnight_track.as_ref() == Some(&next) {
            return Err(format!("{} waits for midnight.", self.title(&next)));
        }
        let snap = self.snapshot.load();
        let coming = |d: &Deck| d.playing && d.track.as_ref() == Some(&next);
        if snap.decks.iter().any(coming) {
            return Err(format!("{} is coming in already.", self.title(&next)));
        }
        Ok(next)
    }

    /// Whether the night is ZenJ's to work, playing what it chooses.
    fn ours(&self) -> Result<(), String> {
        if self.conductor.load().holder != Holder::Zenj {
            return Err("ZenJ does not have the decks.".into());
        }
        match locked(&self.through).is_some() {
            true => Err("A playlist is being played as it is listed.".into()),
            false => Ok(()),
        }
    }

    /// The song on air left for the next at once ([`super::skip`]): one
    /// coming in already has its mix finished, and one not on its deck yet
    /// comes in as soon as it is ([`Self::skip_on`]). One armed to come in
    /// within [`SOON`] is left to.
    pub(super) fn skip(&mut self, now: DateTime<Local>) -> Result<String, String> {
        self.ours()?;
        if let Some(said) = self.finished() {
            return Ok(said);
        }
        let waits = |b: &mut Brain| {
            b.skipping = Some(Skipping {
                since: now,
                leaves: b.night.on_air.as_ref().map(|(_, t)| t.clone()),
            });
        };
        if self.night.next.is_none() {
            waits(self);
            return Ok("ZenJ is choosing: the next comes in the moment it is ready.".into());
        }
        let next = self.movable()?;
        let title = self.title(&next);
        let (cond, snap) = (self.conductor.load_full(), self.snapshot.load_full());
        let ready = |n: u8| holds(&cond, &snap, n, &next);
        if !snap.decks.iter().any(|d| ready(d.number)) {
            waits(self);
            return Ok(format!(
                "{title} is loading: it comes in the moment it is ready."
            ));
        }
        self.skipping = None;
        let wait = |from: u8, start: f64| {
            let d = snap.deck(from)?;
            Some((start - d.beat?) * 60.0 / f64::from(d.bpm.max(1.0)))
        };
        let coming = cond.mix.as_ref().and_then(|m| wait(m.from, m.start));
        if let Some(s) = coming.filter(|s| (0.0..=SOON).contains(s)) {
            return Ok(format!("{title} comes in, in {s:.0} s."));
        }
        let (line, plan) = self.mix_now(swap)?;
        let wait = wait(plan.from_deck, plan.start);
        self.mixed(line, plan, now);
        Ok(match wait {
            Some(s) if s >= 1.0 => format!("{title} comes in, in {s:.0} s."),
            _ => format!("{title} comes in now."),
        })
    }

    /// The mix into the next finished at once, when it is under way; what is
    /// said of it.
    fn finished(&mut self) -> Option<String> {
        let next = self.night.next.as_ref()?.track.clone();
        let snap = self.snapshot.load_full();
        let plays = |d: &&Deck| d.playing;
        let coming = snap.decks.iter().filter(plays);
        let coming = coming.clone().find(|d| d.track.as_ref() == Some(&next))?;
        let left = snap.decks.iter().filter(plays);
        let left = left.clone().find(|d| d.number != coming.number)?;
        let from = self.known.profile(left.track.as_ref()?)?;
        let to = self.known.profile(&next)?;
        let level = self.night.ambience.level_at(clock::now());
        let p = finish((&from, left.number, left.beat?), &to, coming, level);
        let line = format!("skipped: the mix into {} finished at once", to.title);
        self.events.push(Kind::Transition, line);
        let _ = self.commands.send(Command::Arm(p));
        self.skipping = None;
        Some(format!("{} is in.", to.title))
    }

    /// A skip that waited for the next carried out once it is on its deck. Let
    /// go of when the song it was to leave has gone, or after [`WAITS`].
    pub(super) fn skip_on(&mut self, now: DateTime<Local>) {
        let Some(s) = self.skipping.clone() else {
            return;
        };
        let air = self.night.on_air.as_ref().map(|(_, t)| t);
        if air != s.leaves.as_ref() || now - s.since > WAITS {
            self.skipping = None;
            return;
        }
        let Some(next) = self.night.next.as_ref().map(|n| n.track.clone()) else {
            return;
        };
        let (cond, snap) = (self.conductor.load_full(), self.snapshot.load_full());
        let ready = |n: u8| holds(&cond, &snap, n, &next);
        if !snap.decks.iter().any(|d| ready(d.number)) {
            return;
        }
        self.skipping = None;
        if let Err(why) = self.skip(now) {
            self.events
                .push_at(now, Kind::Transition, format!("not skipped: {why}"));
        }
    }

    /// The next let go of for tonight and another chosen: the one let go.
    pub(super) fn another(&mut self, now: DateTime<Local>) -> Result<Hit, String> {
        let next = self.movable()?;
        let title = self.title(&next);
        let p = self
            .known
            .profile(&next)
            .ok_or_else(|| format!("{title} is not known."))?;
        let line = format!("{title} passed over by a person: another instead");
        self.events.push_at(now, Kind::Next, line);
        self.night.refuse(&next);
        self.afresh = true;
        Ok(Hit {
            artist: p.artist_line(),
            title: p.title,
            id: next.0,
            played: false,
        })
    }

    /// The set begun again: nothing has played yet, and a rehearsal is back
    /// at the time it began from. The song on air plays on, and is mixed into
    /// the set's first.
    pub(super) fn begin_set(&mut self) -> String {
        let from = clock::again();
        self.start_over();
        let line = match from {
            Some(at) => format!("the rehearsal begins again from {}", at.format("%H:%M")),
            None => "the set begins again: nothing has played yet".into(),
        };
        self.events.push(Kind::Moment, line.clone());
        line
    }

    /// The music stopped and the decks a person's; a rehearsal is over.
    pub(super) fn stop_set(&mut self) -> Result<String, String> {
        let _ = self.commands.send(Command::Stop);
        self.rehearsed();
        self.events.push(Kind::Hands, "the set stopped");
        match &self.snapshot.load().blind {
            Some(why) => Err(format!(
                "ZenJ has let go of the decks, but cannot see them to stop them: {why}"
            )),
            None => Ok("The music is stopped.".into()),
        }
    }

    /// The night as if nothing had played, and nothing half made ready.
    pub(super) fn start_over(&mut self) {
        self.night.start_over();
        self.afresh = true;
    }

    /// A rehearsal over, when one was under way: whether one was.
    pub(super) fn rehearsed(&mut self) -> bool {
        let was = clock::real();
        if was {
            self.start_over();
            self.events.push(
                Kind::Moment,
                "the rehearsal is over: the night's clock is right",
            );
        }
        was
    }
}
