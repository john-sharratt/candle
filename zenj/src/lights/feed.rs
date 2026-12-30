//! The music's feed, as the lights ask for it on the bus
//! (`docs/house_lights.md` §6.9): the track on air as the decks know it —
//! its live tempo, its first beat placed on the house's clock, its key, its
//! genre and its phrase map from rekordbox — or, with no deck on air, the
//! room's music as it is heard, or silence. Any track rekordbox holds is
//! known ([`Known`]), ZenJ's library or not.
//!
//! **A loop is one section, held.** A deck looping jumps back every time
//! round, which to the house would be the track moving on its grid and its
//! arrangement made again each time. So while it loops the map is the looped
//! phrase alone, from the instant the loop began and open-ended, under the
//! track's own name marked as a loop: one arrangement for as long as the loop
//! runs. Let go, the track's map comes back, and the house lights it from
//! where it is — a drop it lands in with the drop's hit.
//!
//! Pure: the decks, the tracks they name and the room's mood in, a feed out.

use effector_bridge::show::arrange::{Feed, Mood, SectionMap, SongMap};

use super::decks::section_at;
use super::moments::{moments, Moment};
use crate::deck::{Deck, Known, Looping, Snapshot};
use crate::music::feel::{genre, strength};
use crate::music::{Phrase, PhraseKind, Profile};

/// How many beats a held loop's section lasts: longer than any loop is held.
pub const HELD: f64 = 4096.0;

/// What a section of a track is called in a map, by its phrase and the
/// track's energy: a high-energy track's chorus is its drop.
fn kind(phrase: PhraseKind, energy: f32) -> &'static str {
    match phrase {
        PhraseKind::Intro => "intro",
        PhraseKind::Up => "up",
        PhraseKind::Down => "down",
        PhraseKind::Bridge => "bridge",
        PhraseKind::Chorus if energy >= 0.6 => "drop",
        PhraseKind::Chorus => "chorus",
        PhraseKind::Outro => "outro",
    }
}

/// The bass under `start..end` of `p`, of its fullest, and the share of it
/// that is sung; none when it was never read.
fn heard_in(p: &Profile, start: u32, end: u32) -> Option<(f32, f32)> {
    let n = end.saturating_sub(start).max(1) as f32;
    let bass = |b: u32| p.sound.bands(f64::from(b)).low;
    let sung = (start..end).filter(|b| p.sound.sings(*b)).count() as f32;
    (!p.sound.is_empty()).then(|| ((start..end).map(bass).sum::<f32>() / n, sung / n))
}

/// The map of `profile` as `deck` plays it, at `now_ms` on the house's
/// clock (Unix ms).
pub fn song(deck: &Deck, profile: &Profile, beat: f64, now_ms: f64) -> SongMap {
    let bpm = f64::from(deck.bpm.max(1.0));
    map(profile, bpm, now_ms - beat * 60_000.0 / bpm)
}

/// The map of `profile` at `bpm`, its first beat at `first_beat_ms`.
pub fn map(profile: &Profile, bpm: f64, first_beat_ms: f64) -> SongMap {
    let energy = profile.energy.clamp(0.0, 1.0);
    let mut sections: Vec<SectionMap> = profile
        .phrases
        .iter()
        .flat_map(|p| moments(profile, p).into_iter().map(move |m| (p.kind, m)))
        .map(
            |(
                phrase,
                Moment {
                    kind: heard,
                    start,
                    end,
                },
            )| {
                let part = Phrase {
                    kind: phrase,
                    start,
                    end,
                };
                SectionMap {
                    kind: heard.unwrap_or(kind(phrase, energy)).to_string(),
                    beat: f64::from(start),
                    beats: Some(f64::from(part.beats().max(1))),
                    energy: Some(strength(profile, &part)),
                    transition: None,
                    busy: profile.sound.carried(start, end),
                    bass: heard_in(profile, start, end).map(|h| h.0),
                    sung: heard_in(profile, start, end).map(|h| h.1),
                    hush: Some(f64::from(profile.sound.hush(start, end))),
                }
            },
        )
        .collect();
    if sections.is_empty() {
        // A track rekordbox has not phrased: one section, lit by its energy.
        let whole = match energy {
            e if e >= 0.75 => "drop",
            e if e >= 0.5 => "chorus",
            e if e >= 0.3 => "verse",
            _ => "ambient",
        };
        sections.push(SectionMap {
            kind: whole.to_string(),
            beat: 0.0,
            beats: Some(f64::from(profile.beats().max(1))),
            energy: Some(energy),
            transition: None,
            ..SectionMap::default()
        });
    }
    SongMap {
        bpm,
        first_beat_ms,
        genre: genre(profile).map(str::to_string),
        key: profile.key.map(|k| k.to_string()),
        track: Some(profile.id.to_string()),
        transitions: Default::default(),
        sections,
    }
}

/// The map of `profile` while `deck` loops `l`, at `now_ms`: the phrase it
/// loops in, from the instant the loop began, held.
pub fn held(deck: &Deck, profile: &Profile, beat: f64, l: Looping, now_ms: f64) -> SongMap {
    let energy = profile.energy.clamp(0.0, 1.0);
    let phrase = section_at(profile, beat).unwrap_or(PhraseKind::Chorus);
    let around = profile
        .phrases
        .iter()
        .find(|p| (f64::from(p.start)..f64::from(p.end)).contains(&beat));
    let looped = match around {
        Some(p) => strength(profile, p),
        None => phrase.weight() * (0.5 + 0.5 * energy),
    };
    SongMap {
        bpm: f64::from(deck.bpm.max(1.0)),
        first_beat_ms: now_ms - l.for_ms,
        genre: genre(profile).map(str::to_string),
        key: profile.key.map(|k| k.to_string()),
        track: Some(format!("{}#loop", profile.id)),
        transitions: Default::default(),
        sections: vec![SectionMap {
            kind: kind(phrase, energy).to_string(),
            beat: 0.0,
            beats: Some(HELD),
            energy: Some(looped),
            transition: None,
            busy: around.and_then(|p| profile.sound.carried(p.start, p.end)),
            ..SectionMap::default()
        }],
    }
}

/// The music now: the track on air when the decks know it — held while it
/// loops — else the room's `mood` as heard, else silence.
pub fn feed(snapshot: &Snapshot, known: &Known, mood: Option<Mood>, now_ms: f64) -> Feed {
    let on_air = (snapshot.blind.is_none())
        .then(|| snapshot.on_air())
        .flatten()
        .and_then(|d| {
            let profile = known.profile(d.track.as_ref()?)?;
            Some((d, profile, d.beat?))
        });
    match (on_air, mood) {
        (Some((deck, profile, beat)), _) => Feed::Song {
            song: match deck.looping {
                Some(l) => held(deck, &profile, beat, l, now_ms),
                None => song(deck, &profile, beat, now_ms),
            },
        },
        (None, Some(mood)) => Feed::Mood { mood },
        (None, None) => Feed::Silent,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use effector_bridge::show::arrange::{arrange, new_song};
    use serde_json::json;

    use super::*;
    use crate::control::Knob;
    use crate::deck::lamps::Lamps;
    use crate::library::Library;
    use crate::mixer::Mixer;
    use crate::music::sound::{BeatSound, Sound};
    use crate::music::{Camelot, TrackId};
    use crate::rekordbox::collection::Collection;

    /// What the decks can name: `tracks` in ZenJ's library, and a
    /// rekordbox with nothing in it.
    fn known(tracks: Vec<Profile>) -> Known {
        let dir = std::env::temp_dir().join("zenj-feed-tests-empty");
        Known::new(Library::new(tracks), Arc::new(Collection::new(&dir, &dir)))
    }

    fn profile() -> Profile {
        let mut p: Profile = serde_json::from_value(json!({
            "id": "isrc-1", "title": "A Track", "artists": ["Someone"],
            "duration_ms": 300_000, "grid": {"bpm": 124.0, "first_beat_ms": 0.0},
            "energy": 0.8, "tags": ["singalong", "Tech House"],
            "phrases": [
                {"kind": "intro", "start": 0, "end": 64},
                {"kind": "up", "start": 64, "end": 128},
                {"kind": "chorus", "start": 128, "end": 256},
                {"kind": "down", "start": 256, "end": 320},
                {"kind": "outro", "start": 320, "end": 384}
            ]
        }))
        .unwrap();
        p.key = Some(Camelot {
            number: 8,
            minor: true,
        });
        p
    }

    fn deck(beat: Option<f64>, playing: bool) -> Deck {
        Deck {
            number: 1,
            loaded: true,
            song: None,
            track: Some(TrackId("isrc-1".into())),
            bpm: 126.0,
            position_ms: 0.0,
            beat,
            playing,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    fn decks(d: Deck) -> Snapshot {
        Snapshot {
            decks: vec![d],
            master: Some(1),
            blind: None,
        }
    }

    /// **The track on air is its map**: the deck's live tempo, its first beat
    /// placed so the beat it is on now lands now, its key, its genre from
    /// its tags, and its phrases — a high-energy chorus a drop.
    #[test]
    fn the_track_on_air_is_its_map() {
        let lib = known(vec![profile()]);
        let Feed::Song { song } = feed(&decks(deck(Some(130.0), true)), &lib, None, 1_000_000.0)
        else {
            panic!("a song")
        };
        assert_eq!(song.bpm, 126.0, "the tempo it plays at, not its grid's");
        let ms_a_beat = 60_000.0 / 126.0;
        assert!((song.first_beat_ms + 130.0 * ms_a_beat - 1_000_000.0).abs() < 1e-6);
        assert_eq!(song.key.as_deref(), Some("8A"));
        assert_eq!(song.genre.as_deref(), Some("Tech House"));
        assert_eq!(song.track.as_deref(), Some("isrc-1"));
        let kinds: Vec<&str> = song.sections.iter().map(|s| s.kind.as_str()).collect();
        assert_eq!(kinds, ["intro", "up", "drop", "down", "outro"]);
        assert_eq!(song.sections[2].beats, Some(128.0));
        assert!(arrange(&song).is_ok(), "the house can light it");
    }

    /// **A blend by hand moves the lights to the track brought in**, though
    /// rekordbox still calls the one faded out its master.
    #[test]
    fn a_blend_by_hand_moves_the_lights() {
        let mut brought = profile();
        brought.id = TrackId("isrc-2".into());
        let lib = known(vec![profile(), brought]);
        let mut both = decks(deck(Some(300.0), true));
        both.decks.push(Deck {
            number: 2,
            track: Some(TrackId("isrc-2".into())),
            ..deck(Some(20.0), true)
        });
        let lit = |m: &Mixer| match feed(&m.led(&both), &lib, None, 0.0) {
            Feed::Song { song } => song.track,
            _ => None,
        };
        let mut mixer = Mixer::default();
        assert_eq!(lit(&mixer).as_deref(), Some("isrc-1"));
        mixer.moved(Knob::Fader(1), 0.0);
        assert_eq!(lit(&mixer).as_deref(), Some("isrc-2"));
    }

    /// **A section is as strong as it sounds**: a chorus the waveform finds
    /// half as loud as the track's loudest is given less than one as loud.
    #[test]
    fn a_section_is_as_strong_as_it_sounds() {
        let mut p = profile();
        let kind = p.phrases[2].kind.weight();
        let of = |p: &Profile| song(&deck(Some(0.0), true), p, 0.0, 0.0).sections[2].energy;
        assert_eq!(of(&p), Some(kind * 0.9), "its kind alone, unread");
        let beat = |v: u8| BeatSound {
            low: v,
            mid: v,
            high: v,
            held: v,
        };
        let quiet = |b: u32| (128..256).contains(&b);
        let beats = (0..384).map(|b| beat(if quiet(b) { 50 } else { 100 }));
        p.sound = Sound::from_beats(beats.collect());
        assert_eq!(of(&p), Some((kind + 0.5) / 2.0 * 0.9));
    }

    /// **With no deck on air the room's mood is the feed, and with neither,
    /// silence**; a blind reader's decks are not believed.
    #[test]
    fn no_deck_is_the_rooms_mood_or_silence() {
        let lib = known(vec![profile()]);
        let mood = Mood {
            bpm: Some(90.0),
            energy: 0.4,
            genre: None,
            key: None,
        };
        let stopped = decks(deck(Some(10.0), false));
        assert_eq!(
            feed(&stopped, &lib, Some(mood.clone()), 0.0),
            Feed::Mood { mood: mood.clone() }
        );
        assert_eq!(feed(&stopped, &lib, None, 0.0), Feed::Silent);
        let mut blind = decks(deck(Some(10.0), true));
        blind.blind = Some("rekordbox moved".into());
        assert_eq!(feed(&blind, &lib, None, 0.0), Feed::Silent);
        let unknown = known(Vec::new());
        assert_eq!(
            feed(&decks(deck(Some(10.0), true)), &unknown, None, 0.0),
            Feed::Silent
        );
    }

    /// **A loop is one section, held**: the phrase it loops in, from the
    /// instant the loop began, under the track's name marked as a loop — the
    /// same map every time round, so the house arranges it once; let go, the
    /// track's own map is new again.
    #[test]
    fn a_loop_is_one_section_held() {
        let lib = known(vec![profile()]);
        let looping = |for_ms: f64, beat: f64| {
            let mut d = deck(Some(beat), true);
            d.looping = Some(Looping {
                length_ms: 1904.76,
                for_ms,
            });
            decks(d)
        };
        // Looping in the chorus (beats 128–256), 3 s in and 3.5 s in, the
        // position back where it was.
        let Feed::Song { song: first } = feed(&looping(3_000.0, 140.0), &lib, None, 10_000.0)
        else {
            panic!("a song")
        };
        let Feed::Song { song: later } = feed(&looping(3_500.0, 140.0), &lib, None, 10_500.0)
        else {
            panic!("a song")
        };
        assert_eq!(first.track.as_deref(), Some("isrc-1#loop"));
        assert_eq!(first.first_beat_ms, 7_000.0, "when the loop began");
        assert_eq!(first.sections.len(), 1);
        assert_eq!(first.sections[0].kind, "drop", "the looped phrase");
        assert_eq!(first.sections[0].beats, Some(HELD));
        assert!(
            !new_song(Some(&first), &later),
            "the same arrangement round and round"
        );
        assert!(arrange(&first).is_ok());
        let Feed::Song { song: let_go } =
            feed(&decks(deck(Some(150.0), true)), &lib, None, 11_000.0)
        else {
            panic!("a song")
        };
        assert!(
            new_song(Some(&later), &let_go),
            "let go: the track's own map"
        );
    }

    /// **A track rekordbox has not phrased is one section, lit by its
    /// energy.**
    #[test]
    fn an_unphrased_track_is_one_section() {
        let mut p = profile();
        p.phrases.clear();
        p.energy = 0.55;
        let s = song(&deck(Some(0.0), true), &p, 0.0, 0.0);
        assert_eq!(s.sections.len(), 1);
        assert_eq!(s.sections[0].kind, "chorus");
        assert!(arrange(&s).is_ok());
    }
}
