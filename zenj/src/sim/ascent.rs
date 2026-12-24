//! The night's ranking as a simulated library (`docs/zenj_simulation.md`
//! §4): one analysed track per ranked song, its artists and title as the
//! ranking names them, its tempo, key and energy from its card. What a card
//! does not know, rekordbox's analysis would: a track without a tempo or an
//! energy on its card is given its stage's — R&B and hip hop at 95 BPM,
//! pop at 115, house at 122, dance at 126, trance at 134 — and keeps no key.
//! Its length and first beat come from the seed, so one seed is one library.
//! A song ranked twice is one track, at its first rank, as the library
//! matches it.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use super::library::club_phrases;
use crate::ascent::{Ranked, Ranking};
use crate::music::{Grid, Liked, Profile, Sound, TrackId};

/// A stage's tempo, energy and tag, for what a card does not say.
pub fn stage(name: &str) -> (f32, f32, &'static str) {
    match name {
        "r&b / soul" => (95.0, 0.45, "r&b"),
        "hip hop" => (95.0, 0.55, "hip hop"),
        "pop / disco" => (115.0, 0.65, "pop"),
        "house" => (122.0, 0.7, "house"),
        "dance / edm" => (126.0, 0.75, "dance"),
        _ => (134.0, 0.8, "trance"),
    }
}

/// `t` as a library track, liked by each of `people` alike.
fn track(t: &Ranked, rng: &mut StdRng, people: &[String]) -> Profile {
    let (bpm, energy, tag) = stage(&t.stage);
    let bpm = t.bpm.unwrap_or(bpm);
    let grid = Grid {
        bpm,
        first_beat_ms: rng.random_range(0.0..400.0),
    };
    let seconds: f64 = rng.random_range(240.0..420.0);
    let beats = ((seconds * bpm as f64 / 60.0) as u32 / 32).max(10) * 32;
    let phrases = club_phrases(beats);
    let beats = phrases.last().map_or(beats, |p| p.end);
    let (artists, title) = t.song.split_once(" – ").unwrap_or(("", &t.song));
    Profile {
        id: TrackId(format!("nye{:03}", t.rank)),
        title: title.to_string(),
        artists: artists.split(", ").map(str::to_string).collect(),
        isrc: None,
        tidal_id: None,
        spotify_id: None,
        duration_ms: grid.ms_at(beats as f64 + 8.0).round() as u64,
        grid,
        key: t.key,
        energy: t.energy.unwrap_or(energy),
        phrases,
        cues: Vec::new(),
        year: None,
        tags: vec![tag.to_string()],
        liked: people
            .iter()
            .map(|p| Liked {
                person: p.clone(),
                weight: 0.5,
            })
            .collect(),
        crate_name: None,
        anlz: Some(format!("/PIONEER/USBANLZ/nye/{:03}/ANLZ0000.DAT", t.rank)),
        sound: Sound::default(),
    }
}

/// The ranking `r` as a library for `people`, from `seed`.
pub fn library(r: &Ranking, seed: u64, people: &[String]) -> Vec<Profile> {
    let mut rng = StdRng::seed_from_u64(seed);
    r.tracks()
        .iter()
        .map(|t| track(t, &mut rng, people))
        .filter(|p| r.rank_of(p).is_some_and(|x| p.id.0 == format!("nye{x:03}")))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::music::Camelot;

    /// **Each ranked song is one analysed track at its rank**, its facts
    /// from its card or its stage, the same for the same seed.
    #[test]
    fn each_ranked_song_is_one_track_at_its_rank() {
        let r = nye();
        let people = vec!["john".to_string()];
        let lib = library(&r, 1, &people);
        assert_eq!(lib, library(&r, 1, &people));
        assert!(lib.len() > 420 && lib.len() < 443, "{}", lib.len());
        assert!(lib.iter().all(|p| p.anlz.is_some()));
        let shivers = lib.iter().find(|p| p.id.0 == "nye381").unwrap();
        assert_eq!(shivers.artists, ["Armin van Buuren"]);
        assert_eq!(shivers.title, "Shivers");
        assert_eq!((shivers.grid.bpm, shivers.energy), (135.0, 0.8));
        assert_eq!(shivers.tags, ["trance"]);
        assert_eq!(r.rank_of(shivers), Some(381));
        let kelly = lib.iter().find(|p| p.id.0 == "nye049").unwrap();
        assert_eq!(
            (kelly.grid.bpm, kelly.energy, kelly.key),
            (99.51, 0.45, Camelot::parse("11A"))
        );
        // Fallen Angel, whose card has no published tempo or key: the measured.
        let fallen = lib.iter().find(|p| p.id.0 == "nye360").unwrap();
        assert_eq!((fallen.grid.bpm, fallen.key), (132.0, Camelot::parse("5A")));
        assert!(
            !lib.iter().any(|p| p.id.0 == "nye183"),
            "Regard – Ride It is #165's"
        );
    }
}
