//! What a follower is told: the decks as read, the mixer as it stands, what
//! the overlay says and the night's time, whole in each frame, so one lost is
//! made good by the next. What a track sounds like is long and does not
//! change, so it is told once, in the first frame that has it on a deck.

use std::net::SocketAddr;
use std::sync::Arc;

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};

use crate::deck::Snapshot;
use crate::hands::Holder;
use crate::live::{DeckView, Live, NextView};
use crate::mixer::Mixer;
use crate::music::TrackId;
use crate::rgb::glow::Glow;
use crate::visual::playing::Playing;

/// The part of the live view a screen says (`screens::overlay`).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Said {
    pub holder: Holder,
    pub back_in_s: Option<u64>,
    pub lent: bool,
    pub decks: Vec<DeckView>,
    pub next: Option<NextView>,
    pub banner: Option<String>,
}

impl Said {
    pub fn of(l: &Live) -> Said {
        Said {
            holder: l.holder,
            back_in_s: l.back_in_s,
            lent: l.lent,
            decks: l.decks.clone(),
            next: l.next.clone(),
            banner: l.banner.clone(),
        }
    }

    pub fn live(self) -> Live {
        Live {
            holder: self.holder,
            back_in_s: self.back_in_s,
            lent: self.lent,
            decks: self.decks,
            next: self.next,
            banner: self.banner,
            ..Live::default()
        }
    }
}

#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Frame {
    /// The connection it is of, and its place among its frames and pulses.
    pub run: u64,
    pub n: u64,
    /// Where this connection's pulses come from; none when none are sent.
    pub pulses: Option<SocketAddr>,
    /// The night's time as it was sent, a rehearsal's too.
    pub at: DateTime<Local>,
    /// Whether the followers' screens are to be up (§14.2).
    pub screens: bool,
    /// Whether the scenes are on the party's television, over what is behind
    /// them.
    pub tv: bool,
    pub snapshot: Snapshot,
    pub mixer: Mixer,
    /// What the house's lights show.
    pub glow: Glow,
    pub said: Said,
    /// The decks' tracks whose sound is known.
    pub playing: Vec<TrackId>,
    /// Those of them the frame before did not have.
    pub new: Vec<Playing>,
}

/// The ids of `now`, and those of it `had` has not, or not as it is now: a
/// track's scenes may be picked while it is on a deck.
pub fn told(had: &[Arc<Playing>], now: &[Arc<Playing>]) -> (Vec<TrackId>, Vec<Playing>) {
    let new = now
        .iter()
        .filter(|p| !had.iter().any(|h| Arc::ptr_eq(h, p)));
    (
        now.iter().map(|p| p.track.clone()).collect(),
        new.map(|p| Playing::clone(p)).collect(),
    )
}

/// What `held` becomes with a frame's `playing` and `new`.
pub fn taken(held: &[Arc<Playing>], playing: &[TrackId], new: Vec<Playing>) -> Vec<Arc<Playing>> {
    let new: Vec<_> = new.into_iter().map(Arc::new).collect();
    playing
        .iter()
        .filter_map(|t| new.iter().chain(held).find(|p| p.track == *t).cloned())
        .collect()
}

/// `snap` as it is `since_s` seconds on: each playing deck's beat run on at its
/// tempo, so the beat goes on between frames and through a gap in them.
pub fn run_on(snap: &Snapshot, since_s: f64) -> Snapshot {
    let mut s = snap.clone();
    for d in s.decks.iter_mut().filter(|d| d.playing) {
        d.beat = d.beat.map(|b| b + since_s * f64::from(d.bpm) / 60.0);
    }
    s
}

#[cfg(test)]
pub mod fixture {
    use super::*;
    use crate::control::Knob;
    use crate::deck::lamps::Lamps;
    use crate::deck::Deck;
    use crate::music::track::fixture::club;

    pub fn track(id: &str) -> Arc<Playing> {
        let mut p = club("x", 128.0, "8A", 0.8);
        p.id = TrackId(id.into());
        Arc::new(Playing::of(p))
    }

    pub fn snapshot(track: &str, beat: f64, playing: bool) -> Snapshot {
        Snapshot {
            decks: vec![Deck {
                number: 1,
                loaded: true,
                track: Some(TrackId(track.into())),
                song: None,
                bpm: 120.0,
                position_ms: 0.0,
                beat: Some(beat),
                playing,
                looping: None,
                lamps: Lamps::default(),
            }],
            master: Some(1),
            blind: None,
        }
    }

    pub fn frame() -> Frame {
        let mut mixer = Mixer::default();
        mixer.moved(Knob::Fader(1), 0.75);
        let (playing, new) = told(&[], &[track("a")]);
        Frame {
            run: 7,
            n: 1,
            pulses: None,
            at: Local::now(),
            screens: true,
            tv: true,
            snapshot: snapshot("a", 64.0, true),
            mixer,
            glow: Glow {
                calm: false,
                lights: vec![[255, 0, 0], [0, 0, 255]],
                header: None,
            },
            said: Said {
                banner: Some("one for Yen's mum".into()),
                holder: Holder::Zenj,
                ..Said::default()
            },
            playing,
            new,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::*;
    use super::*;

    /// **A frame reads as it was written**, the mixer's knobs and a track's
    /// sound and sections with it.
    #[test]
    fn a_frame_reads_as_it_was_written() {
        let f = frame();
        assert!(!f.new[0].feel.sections.is_empty());
        let text = serde_json::to_string(&f).unwrap();
        assert_eq!(serde_json::from_str::<Frame>(&text).unwrap(), f);
        assert_eq!(Said::of(&f.said.clone().live()), f.said);
    }

    /// **A track's sound is told once** and held while a deck has it.
    #[test]
    fn a_track_is_told_once() {
        let (a, b) = (track("a"), track("b"));
        let (ids, new) = told(&[], std::slice::from_ref(&a));
        assert_eq!(new.len(), 1);
        let held = taken(&[], &ids, new);
        let (both, new) = told(std::slice::from_ref(&a), &[a.clone(), b]);
        assert_eq!(new[0].track, TrackId("b".into()));
        assert_eq!(new.len(), 1);
        let held = taken(&held, &both, new);
        assert_eq!(held.len(), 2);
        assert_eq!(held[0], a);
        assert!(taken(&held, &[], Vec::new()).is_empty());
    }

    /// **The beat runs on at the tempo**, and a stopped deck's stands.
    #[test]
    fn the_beat_runs_on() {
        assert_eq!(
            run_on(&snapshot("a", 64.0, true), 0.5).decks[0].beat,
            Some(65.0)
        );
        assert_eq!(
            run_on(&snapshot("a", 64.0, false), 0.5).decks[0].beat,
            Some(64.0)
        );
    }
}
