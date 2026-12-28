//! The DJ's hands as the room answers them (`docs/house_lights.md` §6.6):
//! the decks and the mixer looked at again and again, and every change the
//! lights answer said as a [`Reaction`] — placed on the next sixteenth of the
//! deck's grid, so the light it brings, sent early by each bulb's lag, lands
//! on the music.
//!
//! What is read, per deck: whether it plays and is on air, how much of it
//! the room hears (the mixer's air), its low EQ and its filter, whether it
//! loops and how long a loop is, what it has loaded and in what key, and the
//! hot cues held down. What is said:
//!
//! | Seen | Said |
//! |---|---|
//! | the deck on air's low EQ turned all the way down | `bass_out`, once, until it comes back past a third |
//! | the bass back | `bass_in` |
//! | the deck on air looping, or its loop halved or doubled | `loop` with the loop's length in beats |
//! | its loop let go | `loop_out` |
//! | its filter moved a tenth | `filter` |
//! | a hot cue pressed on a deck the room hears | `hot_cue` |
//! | another deck brought up while the one on air plays | `blend` with its air, a tenth at a time, and 0 when the blend is over |
//! | a track loaded on a deck not playing | `hint` with its key and genre; cleared when it plays or is gone |
//!
//! Pure: what was seen in, what to say out. Nothing is said for the first
//! look, nor while the deck reader is blind.

use std::collections::BTreeMap;

use effector_bridge::show::react::{Act, Reaction};

/// What a track's colour is made of: its key and its genre.
type Colour = (Option<String>, Option<String>);

/// One deck as the lights read it.
#[derive(Debug, Clone, PartialEq)]
pub struct DeckSeen {
    pub number: u8,
    pub playing: bool,
    /// How much of it the room hears, `0..=1`.
    pub air: f32,
    /// Its low EQ, `0..=1`, 0.5 flat.
    pub low: f32,
    /// Its filter, `0..=1`, 0.5 open.
    pub filter: f32,
    /// How long a time round its loop is, in beats, while it loops.
    pub loop_beats: Option<f64>,
    /// Whether a track is loaded.
    pub loaded: bool,
    /// The loaded track's key, as rekordbox writes it.
    pub key: Option<String>,
    /// Its genre, as its map on air names it.
    pub genre: Option<String>,
    /// How many of its hot cues are held down.
    pub cues_held: usize,
    /// Its beat on the track's grid, and its tempo: where the next sixteenth
    /// is.
    pub beat: Option<f64>,
    pub bpm: f32,
}

/// The decks at one look.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Seen {
    pub decks: Vec<DeckSeen>,
    /// The deck on air, by number.
    pub on_air: Option<u8>,
    /// Whether the deck reader vouches for what it read.
    pub blind: bool,
}

impl Seen {
    fn deck(&self, n: u8) -> Option<&DeckSeen> {
        self.decks.iter().find(|d| d.number == n)
    }
}

/// The instant of the next sixteenth on `d`'s grid after `now_ms`; `now_ms`
/// when its grid is not known.
pub fn next_sixteenth(d: &DeckSeen, now_ms: f64) -> f64 {
    match d.beat {
        Some(beat) if d.bpm > 0.0 && d.playing => {
            let next = (beat * 4.0).floor() / 4.0 + 0.25;
            now_ms + (next - beat) * 60_000.0 / f64::from(d.bpm)
        }
        _ => now_ms,
    }
}

/// A loop's length in beats, from its length in the track's milliseconds and
/// the track's grid: held to the nearest power of two from a quarter beat to
/// 64, as the loop buttons make them.
pub fn loop_beats(length_ms: f64, grid_bpm: f64) -> f64 {
    let beats = (length_ms * grid_bpm / 60_000.0).max(0.25);
    2f64.powf(beats.log2().round()).clamp(0.25, 64.0)
}

/// Below this the bass is out.
const KILLED: f32 = 0.1;
/// Above this the bass is back.
const BACK: f32 = 0.3;
/// Below this a deck is not heard.
const HEARD: f32 = 0.1;

/// A tenth: how finely a fader or the filter is followed.
fn tenth(x: f64) -> f64 {
    (x * 10.0).round() / 10.0
}

/// What the lights have been told, so each change is said once.
#[derive(Debug, Default)]
pub struct Reactor {
    last: Option<Seen>,
    /// The deck whose bass is out.
    killed: Option<u8>,
    /// The filter said last, per deck.
    filter: BTreeMap<u8, f64>,
    /// The blend said last: its deck and air.
    blend: Option<(u8, f64)>,
    /// The hint said last, per deck: its key.
    hint: BTreeMap<u8, Colour>,
}

impl Reactor {
    /// What to say for `now`, seen at `now_ms` on the house's clock.
    pub fn step(&mut self, now: Seen, now_ms: f64) -> Vec<Reaction> {
        if now.blind {
            self.last = None;
            return Vec::new();
        }
        let Some(was) = self.last.replace(now.clone()) else {
            self.prime(&now);
            return Vec::new();
        };
        let mut out = Vec::new();
        let at = |d: &DeckSeen| next_sixteenth(d, now_ms);
        let mut say = |at_ms: f64, act: Act| out.push(Reaction { at_ms, act });

        if let Some(d) = now.on_air.and_then(|n| now.deck(n)) {
            let deck = d.number;
            // The bass.
            match self.killed {
                Some(k) if k != deck => self.killed = None,
                Some(_) if d.low > BACK => {
                    self.killed = None;
                    say(at(d), Act::BassIn { deck });
                }
                None if d.low < KILLED && was.deck(deck).is_some_and(|w| w.low >= KILLED) => {
                    self.killed = Some(deck);
                    say(at(d), Act::BassOut { deck });
                }
                _ => {}
            }
            // The loop.
            let looped = was.deck(deck).and_then(|w| w.loop_beats);
            let same_deck = was.on_air == Some(deck);
            match (looped.filter(|_| same_deck), d.loop_beats) {
                (None, Some(beats)) => say(at(d), Act::Loop { deck, beats }),
                (Some(a), Some(b)) if a != b => say(at(d), Act::Loop { deck, beats: b }),
                (Some(_), None) => say(at(d), Act::LoopOut { deck }),
                _ => {}
            }
            // The filter.
            let amount = tenth((f64::from(d.filter) - 0.5) * 2.0);
            if self.filter.get(&deck).copied().unwrap_or(0.0) != amount {
                self.filter.insert(deck, amount);
                say(at(d), Act::Filter { deck, amount });
            }
        }

        for d in &now.decks {
            let deck = d.number;
            let w = was.deck(deck);
            // A hot cue fired on a deck the room hears.
            if d.cues_held > w.map_or(0, |w| w.cues_held) && d.air >= HEARD && d.playing {
                say(at(d), Act::HotCue { deck });
            }
            // What waits on a deck not playing.
            let waiting = (d.loaded && !d.playing && now.on_air != Some(deck))
                .then(|| (d.key.clone(), d.genre.clone()));
            let told = self.hint.get(&deck).cloned();
            let hint = |loaded: bool, (key, genre): Colour| Act::Hint {
                deck,
                loaded,
                key,
                genre,
            };
            match (waiting, told) {
                (Some(colour), told) if told.as_ref() != Some(&colour) => {
                    self.hint.insert(deck, colour.clone());
                    say(now_ms, hint(true, colour));
                }
                (None, Some(_)) => {
                    self.hint.remove(&deck);
                    say(now_ms, hint(false, Colour::default()));
                }
                _ => {}
            }
        }

        // A blend: another deck the room hears while the one on air plays.
        let on_air = now.on_air.and_then(|n| now.deck(n));
        let incoming = on_air.and_then(|o| {
            now.decks
                .iter()
                .filter(|d| d.number != o.number && d.playing && d.air >= HEARD && o.air >= HEARD)
                .max_by(|a, b| a.air.total_cmp(&b.air))
        });
        let blend = |deck: u8, air: f64, (key, genre): Colour| Act::Blend {
            deck,
            air,
            key,
            genre,
        };
        match (incoming, self.blend) {
            (Some(d), told) => {
                let air = tenth(f64::from(d.air));
                if told != Some((d.number, air)) {
                    self.blend = Some((d.number, air));
                    say(
                        at(d),
                        blend(d.number, air, (d.key.clone(), d.genre.clone())),
                    );
                }
            }
            (None, Some((deck, _))) => {
                self.blend = None;
                say(now_ms, blend(deck, 0.0, Colour::default()));
            }
            (None, None) => {}
        }
        out
    }

    /// Take in the first look as what the lights already know: nothing is
    /// said for the state the decks were found in but what waits on them.
    fn prime(&mut self, now: &Seen) {
        for d in &now.decks {
            self.filter
                .insert(d.number, tenth((f64::from(d.filter) - 0.5) * 2.0));
        }
        if let Some(d) = now.on_air.and_then(|n| now.deck(n)) {
            if d.low < KILLED {
                self.killed = Some(d.number);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn deck(number: u8) -> DeckSeen {
        DeckSeen {
            number,
            playing: false,
            air: 1.0,
            low: 0.5,
            filter: 0.5,
            loop_beats: None,
            loaded: false,
            key: None,
            genre: None,
            cues_held: 0,
            beat: None,
            bpm: 120.0,
        }
    }

    /// Deck 1 on air at 120 BPM on beat `beat`, deck 2 stopped.
    fn seen(beat: f64) -> Seen {
        let mut one = deck(1);
        one.playing = true;
        one.beat = Some(beat);
        one.loaded = true;
        Seen {
            decks: vec![one, deck(2)],
            on_air: Some(1),
            blind: false,
        }
    }

    fn acts(r: &[Reaction]) -> Vec<Act> {
        r.iter().map(|x| x.act.clone()).collect()
    }

    /// **The next sixteenth on the deck's grid**: at 120 BPM a sixteenth is
    /// 125 ms; a grid not known, or a deck stopped, is now.
    #[test]
    fn the_next_sixteenth() {
        let d = &seen(10.1).decks[0];
        assert!((next_sixteenth(d, 1_000.0) - (1_000.0 + 0.15 * 500.0)).abs() < 1e-9);
        let on = &seen(10.0).decks[0];
        let next = next_sixteenth(on, 0.0);
        assert!((next - 125.0).abs() < 1e-9, "on a sixteenth: the next");
        assert_eq!(next_sixteenth(&deck(2), 7.0), 7.0);
    }

    /// **A loop's length is a power of two in beats**, read off the grid.
    #[test]
    fn a_loops_length() {
        assert_eq!(loop_beats(2_000.0, 120.0), 4.0);
        assert_eq!(loop_beats(1_950.0, 120.0), 4.0, "a reading a little short");
        assert_eq!(loop_beats(250.0, 120.0), 0.5);
        assert_eq!(loop_beats(1.0, 120.0), 0.25);
        assert_eq!(loop_beats(1e9, 120.0), 64.0);
    }

    /// **The first look says nothing; the bass out is said once, on the next
    /// sixteenth, and its return once it is back past a third.**
    #[test]
    fn the_bass_out_and_back() {
        let mut r = Reactor::default();
        assert!(r.step(seen(0.0), 0.0).is_empty());
        let mut out = seen(1.1);
        out.decks[0].low = 0.0;
        let said = r.step(out.clone(), 1_000.0);
        assert_eq!(acts(&said), [Act::BassOut { deck: 1 }]);
        assert!((said[0].at_ms - 1_075.0).abs() < 1e-9);
        out.decks[0].low = 0.2;
        assert!(r.step(out.clone(), 1_100.0).is_empty(), "not back yet");
        out.decks[0].low = 0.5;
        assert_eq!(acts(&r.step(out, 1_200.0)), [Act::BassIn { deck: 1 }]);
    }

    /// **A loop is said as it begins and each time its length changes, and
    /// its end once.**
    #[test]
    fn the_loop() {
        let mut r = Reactor::default();
        r.step(seen(0.0), 0.0);
        let looped = |beats| Act::Loop { deck: 1, beats };
        let mut l = seen(1.0);
        l.decks[0].loop_beats = Some(4.0);
        assert_eq!(acts(&r.step(l.clone(), 10.0)), [looped(4.0)]);
        assert!(r.step(l.clone(), 20.0).is_empty());
        l.decks[0].loop_beats = Some(2.0);
        assert_eq!(acts(&r.step(l.clone(), 30.0)), [looped(2.0)]);
        l.decks[0].loop_beats = None;
        assert_eq!(acts(&r.step(l, 40.0)), [Act::LoopOut { deck: 1 }]);
    }

    /// **The filter is said a tenth at a time**, a low-pass negative.
    #[test]
    fn the_filter() {
        let mut r = Reactor::default();
        r.step(seen(0.0), 0.0);
        let mut f = seen(0.0);
        f.decks[0].filter = 0.52;
        assert!(r.step(f.clone(), 10.0).is_empty(), "inside a tenth of open");
        let filter = |amount| Act::Filter { deck: 1, amount };
        f.decks[0].filter = 0.25;
        assert_eq!(acts(&r.step(f.clone(), 20.0)), [filter(-0.5)]);
        f.decks[0].filter = 0.5;
        assert_eq!(acts(&r.step(f, 30.0)), [filter(0.0)]);
    }

    /// **A hot cue is said when pressed on a deck the room hears**, not
    /// while it is held, nor on a deck nobody hears.
    #[test]
    fn a_hot_cue() {
        let mut r = Reactor::default();
        r.step(seen(0.0), 0.0);
        let mut c = seen(0.0);
        c.decks[0].cues_held = 1;
        assert_eq!(acts(&r.step(c.clone(), 10.0)), [Act::HotCue { deck: 1 }]);
        assert!(r.step(c.clone(), 20.0).is_empty(), "held");
        c.decks[0].cues_held = 0;
        r.step(c.clone(), 30.0);
        c.decks[0].air = 0.0;
        c.decks[0].cues_held = 1;
        assert!(r.step(c, 40.0).is_empty(), "nobody hears it");
    }

    /// **A track waiting on a deck is hinted in its key and genre; the blend follows
    /// the incoming fader a tenth at a time, the hint gives way once it
    /// plays, and the blend's end is said once.**
    #[test]
    fn the_hint_and_the_blend() {
        let nine = || Some("9A".to_string());
        let trance = |key: &Option<String>| key.as_ref().map(|_| "trance".to_string());
        let hint = |loaded, key| Act::Hint {
            deck: 2,
            loaded,
            genre: trance(&key),
            key,
        };
        let blend = |air, key| Act::Blend {
            deck: 2,
            air,
            genre: trance(&key),
            key,
        };
        let mut r = Reactor::default();
        r.step(seen(0.0), 0.0);
        let mut b = seen(0.0);
        b.decks[1].loaded = true;
        b.decks[1].key = nine();
        b.decks[1].genre = Some("trance".into());
        b.decks[1].air = 0.0;
        assert_eq!(acts(&r.step(b.clone(), 10.0)), [hint(true, nine())]);
        b.decks[1].playing = true;
        b.decks[1].air = 0.34;
        assert_eq!(
            acts(&r.step(b.clone(), 20.0)),
            [hint(false, None), blend(0.3, nine())]
        );
        b.decks[1].air = 0.27;
        assert!(r.step(b.clone(), 30.0).is_empty(), "the same tenth");
        b.decks[1].air = 0.0;
        assert_eq!(acts(&r.step(b, 40.0)), [blend(0.0, None)]);
    }

    /// **Nothing is said while the reader is blind**, and the look after it
    /// is a first look again.
    #[test]
    fn nothing_while_blind() {
        let mut r = Reactor::default();
        r.step(seen(0.0), 0.0);
        let mut blind = seen(0.0);
        blind.blind = true;
        blind.decks[0].low = 0.0;
        assert!(r.step(blind, 10.0).is_empty());
        let mut out = seen(0.0);
        out.decks[0].low = 0.0;
        assert!(r.step(out, 20.0).is_empty(), "a first look");
    }
}
