//! The simulated rekordbox (`docs/zenj_simulation.md` §3): four decks, the
//! master, the mixer, and the browser — its playlists, the one open, the
//! row selected. It acts on the controls the virtual controller sends as
//! rekordbox does (`apply`), advances with the virtual clock (`advance`),
//! and shows itself as the deck reader and the browser's reader would
//! (`snapshot`, `browser`), so the night's code cannot tell it from the
//! real one.

use std::collections::{BTreeMap, HashMap};

use super::deck::Deck as SimDeck;
use crate::control::{Band, Button, Control, Knob};
use crate::deck::browser::{Browser, Row};
use crate::deck::lamps::Lamps;
use crate::deck::{Deck, Looping, Snapshot};
use crate::midi::Reading;
use crate::music::{Profile, TrackId};
use crate::next::Source;

/// rekordbox's decks.
pub const DECKS: usize = 4;

/// The simulated rekordbox.
pub struct Rekordbox {
    pub decks: [SimDeck; DECKS],
    /// The master deck, 1-based.
    pub master: Option<u8>,
    pub crossfader: f32,
    pub automix: bool,
    pub link: bool,
    pub source: Source,
    /// Each playlist's tracks, by name.
    pub playlists: BTreeMap<String, Vec<TrackId>>,
    pub open: Option<String>,
    pub selected: Option<usize>,
    /// Every track it can load.
    pub library: HashMap<TrackId, Profile>,
    /// The sampler's slots fired, in order.
    pub samples: Vec<u8>,
    /// Controls it took that it does not act on, by name: what a run reports.
    pub ignored: BTreeMap<String, u32>,
}

impl Rekordbox {
    pub fn new(library: impl IntoIterator<Item = Profile>) -> Rekordbox {
        Rekordbox {
            decks: Default::default(),
            master: None,
            crossfader: 0.5,
            automix: false,
            link: true,
            source: Source::Spotify,
            playlists: BTreeMap::new(),
            open: None,
            selected: None,
            library: library.into_iter().map(|p| (p.id.clone(), p)).collect(),
            samples: Vec::new(),
            ignored: BTreeMap::new(),
        }
    }

    fn deck(&mut self, n: u8) -> Option<&mut SimDeck> {
        self.decks.get_mut(usize::from(n).checked_sub(1)?)
    }

    /// The master deck's beat, while it has a track.
    fn master_beat(&self) -> Option<(f64, f32)> {
        let m = &self.decks[usize::from(self.master?) - 1];
        m.track.as_ref().map(|_| (m.beat(), m.bpm))
    }

    /// `track` loaded on deck `n` — what a load of the selected row does, and
    /// what a person starting the night does by hand.
    pub fn load(&mut self, n: u8, track: &TrackId) -> bool {
        let Some(p) = self.library.get(track).cloned() else {
            return false;
        };
        let Some(d) = self.deck(n) else { return false };
        d.load(&p);
        true
    }

    /// The row selected in the open playlist.
    fn selected_track(&self) -> Option<TrackId> {
        let list = self.playlists.get(self.open.as_ref()?)?;
        list.get(self.selected?).cloned()
    }

    /// What the control `c` says, as rekordbox acts on it.
    pub fn apply(&mut self, c: Control, r: Reading) {
        match (c, r) {
            (Control::Knob(k), Reading::At(at)) => self.knob(k, at),
            (Control::Button(b), Reading::Pressed) => self.press(b),
            (Control::Button(_), Reading::Released) => {}
            (c, _) => *self.ignored.entry(c.to_string()).or_default() += 1,
        }
    }

    fn knob(&mut self, k: Knob, at: f32) {
        match k {
            Knob::Crossfader => self.crossfader = at,
            Knob::Fader(n) => self.deck(n).into_iter().for_each(|d| d.fader = at),
            Knob::Filter(n) => self.deck(n).into_iter().for_each(|d| d.filter = at),
            Knob::Eq(n, band) => {
                let i = match band {
                    Band::High => 0,
                    Band::Mid => 1,
                    Band::Low => 2,
                };
                self.deck(n).into_iter().for_each(|d| d.eq[i] = at);
            }
            Knob::Tempo(n) => self
                .deck(n)
                .into_iter()
                .filter(|d| !d.sync)
                .for_each(|d| d.tempo_fader(at)),
            Knob::Trim(_) | Knob::FxLevel | Knob::SamplerVolume => {
                *self
                    .ignored
                    .entry(Control::Knob(k).to_string())
                    .or_default() += 1
            }
        }
    }

    fn press(&mut self, b: Button) {
        let master = self.master_beat();
        match b {
            Button::Play(n) => {
                if let Some(d) = self.deck(n) {
                    d.playing = !d.playing && d.track.is_some();
                    if d.playing && d.sync {
                        if let Some((beat, bpm)) = master {
                            d.bpm = bpm;
                            d.phase_to(beat);
                        }
                    }
                }
                self.hand_master();
            }
            Button::Load(n) => {
                if let Some(t) = self.selected_track() {
                    self.load(n, &t);
                }
            }
            Button::Master(n) => self.master = Some(n),
            Button::Sync(n) => {
                if let Some(d) = self.deck(n) {
                    d.sync = !d.sync;
                    if let (true, Some((_, bpm))) = (d.sync, master) {
                        d.bpm = bpm;
                    }
                }
            }
            Button::KeyLock(n) => self
                .deck(n)
                .into_iter()
                .for_each(|d| d.key_lock = !d.key_lock),
            Button::TempoUp(n) => self.deck(n).into_iter().for_each(|d| d.tempo_step(true)),
            Button::TempoDown(n) => self.deck(n).into_iter().for_each(|d| d.tempo_step(false)),
            Button::TempoReset(n) => self.deck(n).into_iter().for_each(|d| d.tempo_fader(0.5)),
            Button::JumpForward(n) => self.deck(n).into_iter().for_each(|d| d.jump(true)),
            Button::JumpBack(n) => self.deck(n).into_iter().for_each(|d| d.jump(false)),
            Button::JumpToStart(n) => self.deck(n).into_iter().for_each(|d| d.position_ms = 0.0),
            Button::AutoLoop(n) => self.deck(n).into_iter().for_each(|d| d.auto_loop()),
            Button::LoopDouble(n) => self.deck(n).into_iter().for_each(|d| d.loop_double()),
            Button::Reloop(n) => self.deck(n).into_iter().for_each(|d| d.reloop()),
            Button::Automix => self.automix = !self.automix,
            Button::Sampler(slot) => self.samples.push(slot),
            other => {
                *self
                    .ignored
                    .entry(Control::Button(other).to_string())
                    .or_default() += 1
            }
        }
    }

    /// `ms` of wall time: every deck plays on; a synced deck holds the
    /// master's tempo; a master that stops hands the master to a deck still
    /// playing, as rekordbox's beat sync does.
    pub fn advance(&mut self, ms: f64) {
        let master = self.master_beat().map(|(_, bpm)| bpm);
        for (i, d) in self.decks.iter_mut().enumerate() {
            if let (true, Some(bpm)) = (d.sync, master) {
                if self.master != Some(i as u8 + 1) {
                    d.bpm = bpm;
                }
            }
            d.advance(ms);
        }
        self.hand_master();
    }

    /// The master moved off a stopped deck to the first deck playing.
    fn hand_master(&mut self) {
        let stopped = self
            .master
            .is_none_or(|m| !self.decks[usize::from(m) - 1].playing);
        if stopped {
            if let Some(i) = self.decks.iter().position(|d| d.playing) {
                self.master = Some(i as u8 + 1);
            }
        }
    }

    /// Whether a deck is heard through the crossfader: decks 1 and 3 on its
    /// left, 2 and 4 on its right.
    pub fn heard(&self, n: u8) -> bool {
        let d = &self.decks[usize::from(n) - 1];
        let side = match n % 2 {
            1 => 1.0 - self.crossfader,
            _ => self.crossfader,
        };
        d.heard() && side > 0.05
    }

    /// The decks as the deck reader would publish them.
    pub fn snapshot(&self) -> Snapshot {
        let decks = self
            .decks
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let number = i as u8 + 1;
                Deck {
                    number,
                    loaded: d.track.is_some(),
                    track: d.track.clone(),
                    song: None,
                    bpm: d.bpm,
                    position_ms: d.position_ms,
                    beat: d.track.as_ref().map(|_| d.beat()),
                    playing: d.playing,
                    looping: d.looping.map(|l| Looping {
                        length_ms: l.len_ms,
                        for_ms: 0.0,
                    }),
                    lamps: Lamps {
                        playing: d.playing,
                        sync: d.sync,
                        master: self.master == Some(number),
                        loop_active: d.looping.is_some(),
                        key_lock: d.key_lock,
                        loaded: d.track.is_some(),
                        on_air: self.heard(number),
                        ..Lamps::default()
                    },
                }
            })
            .collect();
        Snapshot {
            decks,
            master: self.master,
            blind: None,
        }
    }

    /// The browser as its reader would publish it.
    pub fn browser(&self) -> Option<Browser> {
        let name = self.open.clone()?;
        let rows = self
            .playlists
            .get(&name)?
            .iter()
            .filter_map(|id| self.library.get(id))
            .map(|p| Row {
                title: p.title.clone(),
                artist: p.artist_line(),
                path: format!("spotify:track:{}", p.id),
            })
            .collect();
        Some(Browser {
            playlist: name,
            rows,
            selected: self.selected,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    fn rb() -> Rekordbox {
        let mut rb = Rekordbox::new([club("a", 124.0, "8A", 0.5), club("b", 128.0, "9A", 0.6)]);
        rb.playlists
            .insert("NYE Next".into(), vec![TrackId("b".into())]);
        rb
    }

    /// **"Load" puts the selected row on the deck; play starts it; a synced
    /// deck takes the master's tempo and its beat's phase.**
    #[test]
    fn load_play_and_sync_act_as_rekordbox() {
        let mut rb = rb();
        rb.load(1, &TrackId("a".into()));
        rb.apply(Control::Button(Button::Master(1)), Reading::Pressed);
        rb.apply(Control::Button(Button::Play(1)), Reading::Pressed);
        rb.advance(1_000.0);
        rb.open = Some("NYE Next".into());
        rb.selected = Some(0);
        rb.apply(Control::Button(Button::Load(2)), Reading::Pressed);
        assert_eq!(rb.decks[1].track, Some(TrackId("b".into())));
        rb.apply(Control::Button(Button::Sync(2)), Reading::Pressed);
        assert_eq!(rb.decks[1].bpm, 124.0);
        rb.apply(Control::Button(Button::Play(2)), Reading::Pressed);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        assert!((a.fract() - b.rem_euclid(1.0)).abs() < 1e-9, "{a} {b}");
        rb.advance(5_000.0);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        assert!((a.fract() - b.rem_euclid(1.0)).abs() < 1e-6, "{a} {b}");
        rb.apply(Control::Button(Button::Play(1)), Reading::Pressed);
        assert_eq!(rb.master, Some(2), "the master passed to the deck playing");
    }

    /// **What is heard is the decks playing through their faders and the
    /// crossfader's side**; the snapshot and the browser read as the readers
    /// publish them.
    #[test]
    fn what_is_heard_and_shown() {
        let mut rb = rb();
        rb.load(1, &TrackId("a".into()));
        rb.decks[0].playing = true;
        assert!(!rb.heard(1), "fader down");
        rb.apply(Control::Knob(Knob::Fader(1)), Reading::At(1.0));
        assert!(rb.heard(1));
        rb.apply(Control::Knob(Knob::Crossfader), Reading::At(1.0));
        assert!(!rb.heard(1), "crossfader to the right");
        let s = rb.snapshot();
        assert_eq!(s.deck(1).unwrap().track, Some(TrackId("a".into())));
        assert!(s.deck(1).unwrap().playing);
        assert_eq!(rb.browser(), None, "nothing open");
        rb.open = Some("NYE Next".into());
        assert_eq!(rb.browser().unwrap().rows[0].title, "b title");
    }
}
