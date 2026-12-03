//! A seeded library for a simulated night (`docs/zenj_simulation.md` §4):
//! club tracks with real grids, phrases, keys and energies — the tempo
//! rising with the energy as a house night's does, every track analysed so
//! it is playable, each liked by the night's people in some measure — the
//! same tracks for the same seed, so one seed is one night.

use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::music::{Camelot, Grid, Liked, Phrase, PhraseKind, Profile, Sound, TrackId};

/// The phrases of a club track of `beats` beats: intro, build, chorus,
/// breakdown and chorus again, its middle filled with builds and choruses,
/// an outro — each a whole number of 32-beat phrases.
pub fn club_phrases(beats: u32) -> Vec<Phrase> {
    use PhraseKind::*;
    let mut kinds = vec![Intro, Up, Chorus, Chorus, Down, Up, Chorus, Chorus];
    let phrases = (beats / 32).max(kinds.len() as u32 + 1);
    while (kinds.len() as u32) < phrases - 1 {
        kinds.push(if kinds.len() % 3 == 0 { Up } else { Chorus });
    }
    kinds.push(Outro);
    kinds
        .into_iter()
        .enumerate()
        .map(|(i, kind)| Phrase {
            kind,
            start: i as u32 * 32,
            end: (i as u32 + 1) * 32,
        })
        .collect()
}

/// `n` tracks for `people`, from `seed`.
pub fn library(seed: u64, n: usize, people: &[String]) -> Vec<Profile> {
    let mut rng = StdRng::seed_from_u64(seed);
    (0..n)
        .map(|i| {
            let energy: f32 = rng.random_range(0.15..0.98);
            let bpm = (112.0 + energy * 18.0 + rng.random_range(-2.0..2.0f32)).round();
            let grid = Grid {
                bpm,
                first_beat_ms: rng.random_range(0.0..400.0),
            };
            // Four to seven minutes, in whole phrases.
            let seconds: f64 = rng.random_range(240.0..420.0);
            let beats = ((seconds * bpm as f64 / 60.0) as u32 / 32).max(10) * 32;
            let phrases = club_phrases(beats);
            let beats = phrases.last().map_or(beats, |p| p.end);
            Profile {
                id: TrackId(format!("sim{i:04}")),
                title: format!("Track {i:04}"),
                artists: vec![format!("Artist {:03}", i % 211)],
                isrc: Some(format!("SIM{i:09}")),
                tidal_id: None,
                spotify_id: Some(format!("sp{i:04}")),
                duration_ms: grid.ms_at(beats as f64 + 8.0).round() as u64,
                grid,
                key: Some(Camelot {
                    number: rng.random_range(1..=12),
                    minor: rng.random_bool(0.6),
                }),
                energy,
                phrases,
                cues: Vec::new(),
                year: Some(rng.random_range(1995..=2026)),
                tags: Vec::new(),
                liked: people
                    .iter()
                    .map(|p| Liked {
                        person: p.clone(),
                        weight: rng.random_range(0.2..1.0),
                    })
                    .collect(),
                crate_name: None,
                anlz: Some(format!("/PIONEER/USBANLZ/sim/{i:04}/ANLZ0000.DAT")),
                sound: Sound::default(),
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **One seed, one library**: the same tracks for the same seed, every
    /// one analysed, its phrases whole and covering it, its tempo rising with
    /// its energy.
    #[test]
    fn one_seed_one_library() {
        let people = vec!["john".to_string()];
        let a = library(7, 50, &people);
        assert_eq!(a, library(7, 50, &people));
        assert_ne!(a, library(8, 50, &people));
        for t in &a {
            assert!(t.anlz.is_some());
            assert_eq!(t.phrases.first().unwrap().kind, PhraseKind::Intro);
            assert_eq!(t.phrases.last().unwrap().kind, PhraseKind::Outro);
            assert!(t.phrases.windows(2).all(|w| w[0].end == w[1].start));
            assert!(t.grid.ms_at(t.phrases.last().unwrap().end as f64) < t.duration_ms as f64);
        }
        let (low, high): (Vec<_>, Vec<_>) = a.iter().partition(|t| t.energy < 0.5);
        let mean = |v: &[&Profile]| v.iter().map(|t| t.grid.bpm).sum::<f32>() / v.len() as f32;
        assert!(mean(&low) < mean(&high));
    }
}
