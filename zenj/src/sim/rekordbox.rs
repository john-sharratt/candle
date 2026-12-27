//! The simulated rekordbox (`docs/zenj_simulation.md` §3): four decks, the
//! master, the mixer, and the browser — its playlists, the one open, the
//! row selected. It acts on the controls the virtual controller sends as
//! rekordbox does (`apply`), advances with the virtual clock (`advance`),
//! and shows itself as the deck reader and the browser's reader would
//! (`snapshot`, `browser`), so the night's code cannot tell it from the
//! real one.

use std::collections::{BTreeMap, HashMap, HashSet};
use std::sync::{Arc, Mutex};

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
/// How long a load takes to show on its deck: the stream fetched and its
/// analysis read.
pub const LOAD_MS: f64 = 2_000.0;

/// A load pressed, landing when its time is up.
#[derive(Debug, Clone, PartialEq)]
pub struct Loading {
    pub deck: u8,
    pub track: TrackId,
    pub left_ms: f64,
}

/// The tempo beat sync gives a deck whose track's own tempo is `own`
/// against a master at `master`: the master's, or half or double it,
/// whichever is nearest its own; and that octave.
pub fn synced(master: f32, own: f32) -> (f32, f64) {
    [0.5, 1.0, 2.0]
        .into_iter()
        .map(|o: f64| ((f64::from(master) * o) as f32, o))
        .min_by(|a, b| {
            let off = |x: f32| (x / own.max(1.0)).ln().abs();
            off(a.0).total_cmp(&off(b.0))
        })
        .unwrap_or((master, 1.0))
}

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
    /// Loads on their way to their decks.
    pub loading: Vec<Loading>,
    /// A dialog open over the browser, until it is closed: rekordbox loads
    /// nothing while one is.
    pub dialog: bool,
    /// Load presses still to be lost on the way, as MIDI messages are.
    pub lose_loads: u32,
    /// Whether the next track a load is pressed for becomes one it cannot
    /// load: a stream that will not open.
    pub break_next: bool,
    /// The track it cannot load, once one is.
    pub broken: Option<TrackId>,
    /// Whether the next track stocked in *NYE Next* is one the service
    /// never lists there.
    pub unlist_next: bool,
    /// The track the service never lists, once one is.
    pub unlisted: Option<TrackId>,
    /// Whether the next track the browser is made ready for is one the service
    /// does not have.
    pub lack_next: bool,
    /// The title it does not have, once one is.
    pub lacked: Option<String>,
    /// How long Spotify still gives no song, in milliseconds: a load is
    /// refused.
    pub withheld_ms: f64,
    /// The last refusal, as rekordbox's log has it.
    pub refused: Arc<Mutex<Option<String>>>,
    /// How many loads were refused.
    pub refusals: u32,
    /// The track put on a deck in place of the next one a load is pressed
    /// for, that one named once it is.
    pub mislaid: Option<(Option<TrackId>, TrackId)>,
    /// How long it is still not running, in milliseconds: it takes nothing,
    /// and its memory cannot be read.
    pub gone_ms: f64,
    /// Tracks no library names: a deck shows their title and artist alone.
    pub unnamed: HashSet<TrackId>,
}

impl Rekordbox {
    /// It stops running for `ms`, and is as newly opened after: its decks
    /// empty, no master, no playlist open.
    pub fn go(&mut self, ms: f64) {
        self.gone_ms = ms;
        self.decks = Default::default();
        self.master = None;
        self.crossfader = 0.5;
        self.open = None;
        self.selected = None;
        self.loading.clear();
    }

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
            loading: Vec::new(),
            dialog: false,
            lose_loads: 0,
            break_next: false,
            broken: None,
            unlist_next: false,
            unlisted: None,
            lack_next: false,
            lacked: None,
            withheld_ms: 0.0,
            refused: Arc::default(),
            refusals: 0,
            mislaid: None,
            gone_ms: 0.0,
            unnamed: HashSet::new(),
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
    /// what a person starting the night does by hand. A synced deck takes the
    /// master's tempo in the octave nearest its new track's own.
    pub fn load(&mut self, n: u8, track: &TrackId) -> bool {
        let Some(p) = self.library.get(track).cloned() else {
            return false;
        };
        let master = self
            .master_beat()
            .filter(|_| self.master != Some(n))
            .map(|(_, bpm)| bpm);
        let Some(d) = self.deck(n) else { return false };
        d.load(&p);
        if let (true, Some(bpm)) = (d.sync, master) {
            (d.bpm, d.octave) = synced(bpm, p.grid.bpm);
        }
        true
    }

    /// The row selected in the open playlist.
    pub fn selected_track(&self) -> Option<TrackId> {
        let list = self.playlists.get(self.open.as_ref()?)?;
        list.get(self.selected?).cloned()
    }

    /// What the control `c` says, as rekordbox acts on it.
    pub fn apply(&mut self, c: Control, r: Reading) {
        if self.gone_ms > 0.0 {
            return;
        }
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
                            let (bpm, octave) = synced(bpm, d.grid.bpm);
                            d.bpm = bpm;
                            d.octave = octave;
                            d.phase_to(beat * octave);
                        }
                    }
                }
                self.hand_master();
            }
            Button::Load(n) => {
                if self.lose_loads > 0 {
                    self.lose_loads -= 1;
                    return;
                }
                let selected = self.selected_track();
                if self.break_next && selected.is_some() {
                    self.break_next = false;
                    self.broken = selected.clone();
                }
                if selected.is_some() && selected == self.broken {
                    return;
                }
                if self.withheld_ms > 0.0 {
                    self.refusals += 1;
                    let line = format!("{}: DOWNLOAD_ERROR: error=4", self.refusals);
                    *self.refused.lock().unwrap_or_else(|e| e.into_inner()) = Some(line);
                    return;
                }
                let selected = selected.map(|t| match &mut self.mislaid {
                    Some((meant, wrong)) => match *meant.get_or_insert_with(|| t.clone()) == t {
                        true => wrong.clone(),
                        false => t,
                    },
                    None => t,
                });
                if let (false, Some(t)) = (self.dialog, selected) {
                    self.loading.retain(|l| l.deck != n);
                    self.loading.push(Loading {
                        deck: n,
                        track: t,
                        left_ms: LOAD_MS,
                    });
                }
            }
            Button::Master(n) => {
                self.master = Some(n);
                self.take_octaves();
            }
            Button::Sync(n) => {
                if let Some(d) = self.deck(n) {
                    d.sync = !d.sync;
                    if let (true, Some((_, bpm))) = (d.sync, master) {
                        (d.bpm, d.octave) = synced(bpm, d.grid.bpm);
                    }
                }
            }
            Button::KeyLock(n) => self
                .deck(n)
                .into_iter()
                .for_each(|d| d.key_lock = !d.key_lock),
            Button::KeyReset(n) => self.deck(n).into_iter().for_each(|d| d.shift = 0),
            Button::SemitoneUp(n) => self.deck(n).into_iter().for_each(|d| d.shift += 1),
            Button::SemitoneDown(n) => self.deck(n).into_iter().for_each(|d| d.shift -= 1),
            Button::TempoUp(n) => self.deck(n).into_iter().for_each(|d| d.tempo_step(true)),
            Button::TempoDown(n) => self.deck(n).into_iter().for_each(|d| d.tempo_step(false)),
            Button::TempoReset(n) => self.deck(n).into_iter().for_each(|d| d.tempo_fader(0.5)),
            Button::JumpForward(n, by) => {
                self.deck(n).into_iter().for_each(|d| d.jump(f64::from(by)))
            }
            Button::JumpBack(n, by) => self
                .deck(n)
                .into_iter()
                .for_each(|d| d.jump(-f64::from(by))),
            Button::JumpToStart(n) => self.deck(n).into_iter().for_each(|d| d.position_ms = 0.0),
            Button::AutoLoop(n) => self.deck(n).into_iter().for_each(|d| d.auto_loop()),
            Button::LoopDouble(n) => self.deck(n).into_iter().for_each(|d| d.loop_double()),
            Button::LoopHalf(n) => self.deck(n).into_iter().for_each(|d| d.loop_half()),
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
    /// master's tempo in the octave sync chose, however the master rides; a
    /// master that stops hands the master to a deck still playing, as
    /// rekordbox's beat sync does.
    pub fn advance(&mut self, ms: f64) {
        let master = self.master_beat().map(|(_, bpm)| bpm);
        for (i, d) in self.decks.iter_mut().enumerate() {
            if let (true, Some(bpm)) = (d.sync, master) {
                if self.master != Some(i as u8 + 1) {
                    d.bpm = (f64::from(bpm) * d.octave) as f32;
                }
            }
            d.advance(ms);
        }
        self.hand_master();
        self.withheld_ms = (self.withheld_ms - ms).max(0.0);
        self.gone_ms = (self.gone_ms - ms).max(0.0);
        let mut landed = Vec::new();
        self.loading.retain_mut(|l| {
            l.left_ms -= ms;
            let done = l.left_ms <= 0.0;
            if done {
                landed.push((l.deck, l.track.clone()));
            }
            !done
        });
        for (n, t) in landed {
            self.load(n, &t);
        }
    }

    /// The master moved off a stopped deck to the first deck playing.
    fn hand_master(&mut self) {
        let stopped = self
            .master
            .is_none_or(|m| !self.decks[usize::from(m) - 1].playing);
        if stopped {
            if let Some(i) = self.decks.iter().position(|d| d.playing) {
                self.master = Some(i as u8 + 1);
                self.take_octaves();
            }
        }
    }

    /// Each synced deck's octave against a new master: a playing deck's the
    /// one its tempo already stands in, so it goes on at the tempo it had; a
    /// stopped deck's the one nearest its track's own tempo.
    fn take_octaves(&mut self) {
        let Some((_, bpm)) = self.master_beat() else {
            return;
        };
        let master = self.master.map(|m| usize::from(m) - 1);
        for (i, d) in self.decks.iter_mut().enumerate() {
            if d.sync && Some(i) != master {
                let at = match d.playing {
                    true => d.bpm,
                    false => d.grid.bpm,
                };
                d.octave = synced(bpm, at).1;
            }
        }
    }

    /// Deck `n`'s gain through the crossfader: decks 1 and 3 on its left, 2
    /// and 4 on its right, each at full to the middle.
    fn side(&self, n: u8) -> f32 {
        let toward = match n % 2 {
            1 => 1.0 - self.crossfader,
            _ => self.crossfader,
        };
        (toward * 2.0).min(1.0)
    }

    /// How loud deck `n` is in the master: its fader, its side of the
    /// crossfader, its EQ and its filter — 1 the deck at full, its channel
    /// flat. The bands weigh as club music's loudness lies in them: half in
    /// the low, three tenths in the mid, a fifth in the high, so a deck with
    /// its bass cut is half as loud.
    pub fn level(&self, n: u8) -> f32 {
        let d = &self.decks[usize::from(n) - 1];
        if !d.playing {
            return 0.0;
        }
        let [high, mid, low] = d.eq;
        let tone = 2.0 * (0.5 * low + 0.3 * mid + 0.2 * high);
        d.fader * self.side(n) * tone * d.filter_open()
    }

    /// Deck `n`'s bass in the master, on the same scale.
    pub fn low(&self, n: u8) -> f32 {
        let d = &self.decks[usize::from(n) - 1];
        if !d.playing {
            return 0.0;
        }
        d.fader * self.side(n) * d.eq[2] * 2.0 * d.filter_open()
    }

    /// Whether a deck is heard in the master.
    pub fn heard(&self, n: u8) -> bool {
        self.level(n) > 0.05
    }

    /// The decks as the deck reader would publish them.
    pub fn snapshot(&self) -> Snapshot {
        if self.gone_ms > 0.0 {
            return Snapshot::blind("rekordbox is not running");
        }
        let decks = self
            .decks
            .iter()
            .enumerate()
            .map(|(i, d)| {
                let number = i as u8 + 1;
                let named = d.track.as_ref().filter(|t| !self.unnamed.contains(t));
                Deck {
                    number,
                    loaded: d.track.is_some(),
                    track: named.cloned(),
                    song: None,
                    bpm: d.bpm,
                    position_ms: d.position_ms,
                    beat: named.map(|_| d.beat()),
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
        rb.advance(LOAD_MS - 5.0);
        assert_eq!(rb.decks[1].track, None, "a load takes its time");
        rb.advance(5.0);
        assert_eq!(rb.decks[1].track, Some(TrackId("b".into())));
        rb.apply(Control::Button(Button::Sync(2)), Reading::Pressed);
        assert_eq!(rb.decks[1].bpm, 124.0);
        // A load lost on the way, then one refused behind a dialog.
        rb.lose_loads = 1;
        rb.apply(Control::Button(Button::Load(3)), Reading::Pressed);
        rb.dialog = true;
        rb.apply(Control::Button(Button::Load(3)), Reading::Pressed);
        rb.advance(LOAD_MS);
        assert!(rb.loading.is_empty());
        assert_eq!(rb.decks[2].track, None);
        rb.apply(Control::Button(Button::Play(2)), Reading::Pressed);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        assert!((a.fract() - b.rem_euclid(1.0)).abs() < 1e-9, "{a} {b}");
        rb.advance(5_000.0);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        assert!((a.fract() - b.rem_euclid(1.0)).abs() < 1e-6, "{a} {b}");
        rb.apply(Control::Button(Button::Play(1)), Reading::Pressed);
        assert_eq!(rb.master, Some(2), "the master passed to the deck playing");
    }

    /// **Beat sync takes the octave nearest the track's own tempo**: an R&B
    /// track at 62 synced to a 124 master plays at 62, in phase with every
    /// other beat of it.
    #[test]
    fn sync_takes_half_and_double_time() {
        assert_eq!(synced(124.0, 62.0), (62.0, 0.5));
        assert_eq!(synced(62.0, 126.0), (124.0, 2.0));
        assert_eq!(synced(124.0, 120.0), (124.0, 1.0));
        let mut rb = Rekordbox::new([club("a", 124.0, "8A", 0.5), club("b", 62.0, "8A", 0.3)]);
        rb.load(1, &TrackId("a".into()));
        rb.load(2, &TrackId("b".into()));
        rb.master = Some(1);
        rb.decks[0].playing = true;
        rb.advance(3_000.0);
        rb.apply(Control::Button(Button::Sync(2)), Reading::Pressed);
        rb.apply(Control::Button(Button::Play(2)), Reading::Pressed);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        assert_eq!(rb.decks[1].bpm, 62.0);
        let d = (a * 0.5 - b).rem_euclid(1.0);
        assert!(d.min(1.0 - d) < 1e-9, "{a} {b}");
    }

    /// **Sync holds the octave it took while the master rides**: a track at
    /// 89, synced to a 126 master in half time (63), stays in half time as
    /// the master rides down to 124 — though 124 is now nearer its own — so
    /// it never jumps a tempo, nor out of phase.
    #[test]
    fn sync_holds_its_octave_through_a_ride() {
        let mut rb = Rekordbox::new([club("a", 126.0, "8A", 0.5), club("b", 89.0, "8A", 0.5)]);
        rb.load(1, &TrackId("a".into()));
        rb.load(2, &TrackId("b".into()));
        rb.master = Some(1);
        rb.decks[0].playing = true;
        rb.advance(3_000.0);
        rb.apply(Control::Button(Button::Sync(2)), Reading::Pressed);
        rb.apply(Control::Button(Button::Play(2)), Reading::Pressed);
        assert_eq!(rb.decks[1].bpm, 63.0);
        assert_eq!(
            synced(124.0, 89.0),
            (124.0, 1.0),
            "124 alone would sync in full"
        );
        rb.decks[0].bpm = 124.0;
        rb.advance(10_000.0);
        assert_eq!(rb.decks[1].bpm, 62.0);
        let (a, b) = (rb.decks[0].beat(), rb.decks[1].beat());
        let d = (a * 0.5 - b).rem_euclid(1.0);
        assert!(d.min(1.0 - d) < 1e-6, "{a} {b}");
        // A new track on the synced deck takes its own octave.
        rb.apply(Control::Button(Button::Play(2)), Reading::Pressed);
        rb.load(2, &TrackId("a".into()));
        assert_eq!((rb.decks[1].bpm, rb.decks[1].octave), (124.0, 1.0));
        rb.advance(1_000.0);
        assert_eq!(rb.decks[1].bpm, 124.0);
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
        assert_eq!((rb.level(1), rb.low(1)), (1.0, 1.0));
        rb.apply(Control::Knob(Knob::Eq(1, Band::Low)), Reading::At(0.0));
        rb.apply(Control::Knob(Knob::Filter(1)), Reading::At(0.75));
        assert!(
            (rb.level(1) - 0.25).abs() < 1e-6,
            "half its tone, half filtered"
        );
        assert_eq!(rb.low(1), 0.0);
        rb.apply(Control::Knob(Knob::Crossfader), Reading::At(0.75));
        assert!(
            (rb.level(1) - 0.125).abs() < 1e-6,
            "the crossfader half over"
        );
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
