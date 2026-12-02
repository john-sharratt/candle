//! The decks as the house reads them (`docs/house_lights.md` §5): each deck's
//! track — its title, artist, key and tempo — where it is in it, the phrase
//! it is in, whether it plays, loops or is on air and how much of it the room
//! hears; and what plays next: the track cued on another deck, else ZenJ's
//! own next. Pure: the reader's snapshot, the tracks it can name and the
//! mixer in, a view out. It rides with the music's feed on the bus, so the
//! decks' terminal reads it with the music.

use serde::{Deserialize, Serialize};

use crate::deck::{Deck, Known, Snapshot};
use crate::mixer::Mixer;
use crate::music::{PhraseKind, Profile};

/// One deck, as read.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct DeckView {
    pub number: u8,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub artist: Option<String>,
    /// The tempo it plays at now.
    pub bpm: f32,
    #[serde(default)]
    pub key: Option<String>,
    pub position_ms: f64,
    #[serde(default)]
    pub length_ms: Option<u64>,
    /// Its beat on the track's grid, and the bar it is in (from 1).
    #[serde(default)]
    pub beat: Option<f64>,
    #[serde(default)]
    pub bar: Option<u32>,
    /// The phrase it is in, as rekordbox's analysis names it.
    #[serde(default)]
    pub section: Option<String>,
    pub playing: bool,
    pub on_air: bool,
    /// The loop it plays, in beats, when it plays one.
    #[serde(default)]
    pub loop_beats: Option<f64>,
    /// How much of it the room hears, `0..=1`, from the mixer.
    pub air: f32,
}

/// Every deck, and what is next.
#[derive(Debug, Clone, PartialEq, Default, Serialize, Deserialize)]
pub struct DecksView {
    pub decks: Vec<DeckView>,
    /// The next track: cued on a deck not on air, else ZenJ's own next.
    #[serde(default)]
    pub next: Option<String>,
    /// Why the decks cannot be read, when they cannot.
    #[serde(default)]
    pub blind: Option<String>,
    /// Whether the FLX4's hands have been heard since ZenJ started.
    pub mixer_heard: bool,
}

/// What a phrase is called in the view.
pub fn phrase_name(k: PhraseKind) -> &'static str {
    match k {
        PhraseKind::Intro => "intro",
        PhraseKind::Up => "build",
        PhraseKind::Down => "breakdown",
        PhraseKind::Bridge => "bridge",
        PhraseKind::Chorus => "chorus",
        PhraseKind::Outro => "outro",
    }
}

/// The phrase of `p` that beat `beat` is in.
pub fn section_at(p: &Profile, beat: f64) -> Option<PhraseKind> {
    let b = beat.max(0.0) as u32;
    p.phrases
        .iter()
        .find(|ph| ph.start <= b && b < ph.end)
        .map(|ph| ph.kind)
}

/// A track's line: its title, and its artists after a dash.
pub fn line(p: &Profile) -> String {
    match p.artists.is_empty() {
        true => p.title.clone(),
        false => format!("{} — {}", p.artist_line(), p.title),
    }
}

fn deck_view(d: &Deck, profile: Option<&Profile>, on_air: bool, mixer: &Mixer) -> DeckView {
    let ms_a_beat = 60_000.0 / f64::from(d.bpm.max(1.0));
    DeckView {
        number: d.number,
        title: profile.map(|p| p.title.clone()),
        artist: profile.map(Profile::artist_line).filter(|a| !a.is_empty()),
        bpm: d.bpm,
        key: profile.and_then(|p| p.key).map(|k| k.to_string()),
        position_ms: d.position_ms,
        length_ms: profile.map(|p| p.duration_ms),
        beat: d.beat,
        bar: d.beat.map(|b| (b.max(0.0) / 4.0).floor() as u32 + 1),
        section: profile
            .zip(d.beat)
            .and_then(|(p, b)| section_at(p, b))
            .map(|k| phrase_name(k).to_string()),
        playing: d.playing,
        on_air,
        loop_beats: d
            .looping
            .map(|l| (l.length_ms / ms_a_beat * 4.0).round() / 4.0),
        air: mixer.air(d.number),
    }
}

/// The decks as `snapshot` reads them, each track named by `known`, the room
/// hearing them through `mixer`; `zenj_next` is ZenJ's own next track.
pub fn view(
    snapshot: &Snapshot,
    known: &Known,
    mixer: &Mixer,
    zenj_next: Option<String>,
) -> DecksView {
    let air_deck = snapshot.on_air().map(|d| d.number);
    let mut decks = Vec::with_capacity(snapshot.decks.len());
    let mut cued = None;
    for d in &snapshot.decks {
        let profile = d.track.as_ref().and_then(|t| known.profile(t));
        let on_air = air_deck == Some(d.number);
        if !on_air && !d.playing && cued.is_none() {
            cued = profile
                .as_ref()
                .map(|p| format!("{} (cued on deck {})", line(p), d.number));
        }
        decks.push(deck_view(d, profile.as_ref(), on_air, mixer));
    }
    DecksView {
        decks,
        next: cued.or(zenj_next),
        blind: snapshot.blind.clone(),
        mixer_heard: mixer.touches > 0,
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;
    use std::time::Instant;

    use super::*;
    use crate::control::Knob;
    use crate::deck::lamps::Lamps;
    use crate::deck::Looping;
    use crate::library::Library;
    use crate::midi::{Reading, Touch};
    use crate::music::track::fixture::track;
    use crate::music::TrackId;
    use crate::rekordbox::collection::Collection;

    fn known() -> (Known, tempfile::TempDir) {
        let dir = tempfile::tempdir().unwrap();
        let mut a = track(
            "a",
            128.0,
            "8A",
            0.8,
            256,
            &[(PhraseKind::Intro, 0, 64), (PhraseKind::Chorus, 64, 192)],
        );
        a.title = "One More Time".into();
        a.artists = vec!["Daft Punk".into()];
        let mut b = track("b", 124.0, "9A", 0.6, 256, &[]);
        b.title = "Next One".into();
        b.artists.clear();
        let lib = Library::new(vec![a, b]);
        (
            Known::new(lib, Arc::new(Collection::new(dir.path(), dir.path()))),
            dir,
        )
    }

    fn deck(number: u8, track: &str, beat: f64, playing: bool) -> Deck {
        Deck {
            number,
            loaded: true,
            song: None,
            track: Some(TrackId(track.into())),
            bpm: 128.0,
            position_ms: beat * 468.75,
            beat: Some(beat),
            playing,
            looping: None,
            lamps: Lamps::default(),
        }
    }

    /// **Each deck is its track and where it is in it**: title, artist, the
    /// bar and phrase it is in, on air or not, and the track cued on the
    /// other deck as next.
    #[test]
    fn each_deck_is_its_track_and_where_it_is() {
        let (k, _dir) = known();
        let snap = Snapshot {
            decks: vec![deck(1, "a", 100.0, true), deck(2, "b", 0.0, false)],
            master: Some(1),
            blind: None,
        };
        let v = view(&snap, &k, &Mixer::default(), Some("ZenJ's pick".into()));
        let one = &v.decks[0];
        assert_eq!(one.title.as_deref(), Some("One More Time"));
        assert_eq!(one.artist.as_deref(), Some("Daft Punk"));
        assert_eq!(one.bar, Some(26), "beat 100 is in the 26th bar");
        assert_eq!(one.section.as_deref(), Some("chorus"));
        assert!(one.on_air && one.playing);
        assert_eq!(one.air, 1.0, "a fader nobody touched is up");
        assert!(!v.decks[1].on_air);
        assert_eq!(v.next.as_deref(), Some("Next One (cued on deck 2)"));
        assert!(!v.mixer_heard);
    }

    /// **A loop is said in beats; the room hears a deck through the
    /// mixer**; with nothing cued, ZenJ's own next is next.
    #[test]
    fn loops_in_beats_air_from_the_mixer() {
        let (k, _dir) = known();
        let mut playing = deck(1, "a", 70.0, true);
        playing.looping = Some(Looping {
            length_ms: 1875.0,
            for_ms: 4000.0,
        });
        let snap = Snapshot {
            decks: vec![playing],
            master: Some(1),
            blind: None,
        };
        let mut mixer = Mixer::default();
        mixer.touch(&Touch {
            control: Knob::Fader(1).into(),
            reading: Reading::At(0.4),
            at: Instant::now(),
        });
        let v = view(&snap, &k, &mixer, Some("ZenJ's pick".into()));
        assert_eq!(v.decks[0].loop_beats, Some(4.0));
        assert_eq!(v.decks[0].air, 0.4);
        assert_eq!(v.next.as_deref(), Some("ZenJ's pick"));
        assert!(v.mixer_heard);
    }

    /// **The view is its JSON**, read back as itself — how it travels on the
    /// bus.
    #[test]
    fn the_view_is_its_json() {
        let (k, _dir) = known();
        let snap = Snapshot {
            decks: vec![deck(1, "a", 10.0, true)],
            master: Some(1),
            blind: None,
        };
        let v = view(&snap, &k, &Mixer::default(), None);
        let json = serde_json::to_value(&v).unwrap();
        assert_eq!(json["decks"][0]["section"], "intro");
        assert_eq!(serde_json::from_value::<DecksView>(json).unwrap(), v);
    }
}
