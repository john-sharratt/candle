//! The music's feed, as the lights ask for it on the bus
//! (`docs/house_lights.md` §6.9): the track on air as the decks know it —
//! its live tempo, its first beat placed on the house's clock, its key, its
//! genre and its phrase map from rekordbox — or, with no deck on air, the
//! room's music as it is heard, or silence. Pure: the decks, the library and
//! the room's mood in, a feed out.

use effector_bridge::show::arrange::{Feed, Mood, SectionMap, SongMap};
use effector_bridge::show::library::Genre;

use crate::deck::{Deck, Snapshot};
use crate::library::Library;
use crate::music::{PhraseKind, Profile};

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

/// The genre a track's tags or crate name, the first a genre is read from.
fn genre(p: &Profile) -> Option<String> {
    p.tags
        .iter()
        .chain(p.crate_name.iter())
        .find(|t| Genre::parse(t).is_some())
        .cloned()
}

/// The map of `profile` as `deck` plays it, at `now_ms` on the house's
/// clock (Unix ms).
pub fn song(deck: &Deck, profile: &Profile, beat: f64, now_ms: f64) -> SongMap {
    let bpm = f64::from(deck.bpm.max(1.0));
    let first_beat_ms = now_ms - beat * 60_000.0 / bpm;
    let energy = profile.energy.clamp(0.0, 1.0);
    let mut sections: Vec<SectionMap> = profile
        .phrases
        .iter()
        .map(|p| SectionMap {
            kind: kind(p.kind, energy).to_string(),
            beat: f64::from(p.start),
            beats: Some(f64::from(p.beats().max(1))),
            energy: Some(p.kind.weight() * (0.5 + 0.5 * energy)),
            transition: None,
        })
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
        });
    }
    SongMap {
        bpm,
        first_beat_ms,
        genre: genre(profile),
        key: profile.key.map(|k| k.to_string()),
        track: Some(profile.id.to_string()),
        transitions: Default::default(),
        sections,
    }
}

/// The music now: the track on air when the decks know it, else the room's
/// `mood` as heard, else silence.
pub fn feed(snapshot: &Snapshot, library: &Library, mood: Option<Mood>, now_ms: f64) -> Feed {
    let on_air = (snapshot.blind.is_none())
        .then(|| snapshot.on_air())
        .flatten()
        .and_then(|d| {
            let profile = library.get(d.track.as_ref()?)?;
            Some((d, profile, d.beat?))
        });
    match (on_air, mood) {
        (Some((deck, profile, beat)), _) => Feed::Song {
            song: song(deck, profile, beat, now_ms),
        },
        (None, Some(mood)) => Feed::Mood { mood },
        (None, None) => Feed::Silent,
    }
}

#[cfg(test)]
mod tests {
    use effector_bridge::show::arrange::arrange;
    use serde_json::json;

    use super::*;
    use crate::music::{Camelot, TrackId};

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
            track: Some(TrackId("isrc-1".into())),
            bpm: 126.0,
            position_ms: 0.0,
            beat,
            playing,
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
        let lib = Library::new(vec![profile()]);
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

    /// **With no deck on air the room's mood is the feed, and with neither,
    /// silence**; a blind reader's decks are not believed.
    #[test]
    fn no_deck_is_the_rooms_mood_or_silence() {
        let lib = Library::new(vec![profile()]);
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
        let unknown = Library::new(Vec::new());
        assert_eq!(
            feed(&decks(deck(Some(10.0), true)), &unknown, None, 0.0),
            Feed::Silent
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
