//! Where in its track the music is, and how it feels there (§8): the section
//! the beat is in, how hard that section hits, the track's key, as the colours
//! the house's lights give it, and its genre. What a scene is chosen by
//! ([`crate::screens::choose`]) and when it changes
//! ([`crate::screens::scene`]).

use effector_bridge::show::library::Genre;
use effector_bridge::show::palette::{of_track, Palette};
use serde::{Deserialize, Serialize};

use super::picked::Part;
use super::playing::Playing;
use crate::brain::heart::heart;
use crate::music::feel::{genre, strength};
use crate::music::{PhraseKind, Profile, TrackId};

/// How hard music nobody has analysed is taken to hit.
const UNKNOWN: f32 = 0.5;
/// The hardest anything but a track's high point is shown as: the middle of
/// what the scenes go to.
const HELD_BACK: f32 = 0.55;
/// How hard a high point hits for it to be shown as hard as it does.
const HITS: f32 = 0.75;
/// The energy of a track up to which it is all gentle, and from which it
/// drives as a peak hour's does.
const GENTLE: f32 = 0.4;
const DRIVING: f32 = 0.8;
/// Whether music of `genre` is made to drive a floor: it does whatever its
/// energy is put at, which for a track with no card is only an estimate.
fn drives(genre: Genre) -> bool {
    matches!(
        genre,
        Genre::House
            | Genre::Techno
            | Genre::Trance
            | Genre::DrumAndBass
            | Genre::Dubstep
            | Genre::Dance
    )
}

/// How much drive a track needs for its high point to be shown as one: a soft
/// song's chorus is its own height, and no drop.
const DROPS: f32 = 0.75;
/// The share of a section's strength shown of a track with no drive.
const SOFT: f32 = 0.5;
/// The energy from which a track with no phrases is all chorus.
const LOUD: f32 = 0.6;

/// A section of a track, in beats from its first.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Section {
    pub kind: PhraseKind,
    pub start: u32,
    pub end: u32,
    /// How hard it hits, `0..=1`, as the lights take it.
    pub strength: f32,
    /// Whether it is of the track's high point ([`heart`]).
    pub high: bool,
}

/// What a track feels like, all through.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct Feel {
    pub sections: Vec<Section>,
    /// Its key's colours.
    pub palette: Option<Palette>,
    pub genre: Option<Genre>,
    /// The whole track's energy, `0..=1`.
    pub energy: f32,
    /// Its tempo.
    pub bpm: f32,
}

impl Feel {
    pub fn of(p: &Profile) -> Feel {
        let heart = heart(p);
        let of = genre(p).and_then(Genre::parse);
        let sections = p.phrases.iter().map(|ph| Section {
            high: heart.is_some_and(|h| (h.high..h.to).contains(&ph.start)),
            kind: ph.kind,
            start: ph.start,
            end: ph.end,
            strength: strength(p, ph),
        });
        Feel {
            sections: sections.collect(),
            palette: p.key.map(|k| of_track(Some(&k.to_string()), of)),
            genre: of,
            energy: p.energy.clamp(0.0, 1.0),
            bpm: p.grid.bpm,
        }
    }

    /// How hard the track drives, `0..=1`.
    pub fn drive(&self) -> f32 {
        match self.genre.is_some_and(drives) {
            true => 1.0,
            false => ((self.energy - GENTLE) / (DRIVING - GENTLE)).clamp(0.0, 1.0),
        }
    }
}

/// The music at a beat.
#[derive(Debug, Clone, PartialEq)]
pub struct Moment {
    /// The track on air; none when nobody can name it.
    pub track: Option<TrackId>,
    /// Which part of it the beat is in: the first of its sections that run on
    /// alike, of one kind and all of its high point or none.
    pub part: usize,
    pub kind: PhraseKind,
    pub strength: f32,
    /// Whether it is the track's high point.
    pub high: bool,
    /// How hard the whole track drives, `0..=1`: a section's strength is
    /// against its own track's others, this against the night's.
    pub drive: f32,
    /// Beats since the part began, and until it ends: without end when that
    /// is not known.
    pub into: f64,
    pub left: f64,
    pub palette: Option<Palette>,
    pub genre: Option<Genre>,
    /// The track's tempo.
    pub bpm: f32,
    /// The scene picked for the part, by its name in the scenes' list.
    pub picked: Option<String>,
}

/// The tempo of music nobody can name.
const SOME_BPM: f32 = 120.0;

impl Moment {
    /// Whether this is what the fiercest scenes are kept for: the high point
    /// of a track that drives, and one that hits.
    pub fn fierce(&self) -> bool {
        self.high && self.strength >= HITS && self.drive >= DROPS
    }

    /// How hard it is shown, `0..=1`: as hard as it hits at a high point, and
    /// held back everywhere else, however loud, so there is somewhere to go,
    /// and the more so the gentler the track.
    pub fn shown(&self) -> f32 {
        let s = self.strength.clamp(0.0, 1.0);
        match self.fierce() {
            true => s,
            false => s * HELD_BACK * (SOFT + (1.0 - SOFT) * self.drive),
        }
    }
}

/// The music at `beat` of `playing`, the track on air. Before its first section
/// it is at the start of that, and past its last at the end; a track with no
/// sections, and one nobody can name, is one section without end.
pub fn moment(playing: Option<&Playing>, beat: f64) -> Moment {
    let whole = |kind, strength| Moment {
        track: None,
        part: 0,
        kind,
        strength,
        high: false,
        drive: playing.map_or(UNKNOWN, |p| p.feel.drive()),
        into: beat.max(0.0),
        left: f64::INFINITY,
        palette: None,
        genre: None,
        bpm: playing.map_or(SOME_BPM, |p| p.feel.bpm),
        picked: None,
    };
    let Some(p) = playing else {
        return whole(PhraseKind::Bridge, UNKNOWN);
    };
    let feel = &p.feel;
    let begun = |s: &Section| f64::from(s.start) <= beat;
    let at = feel.sections.iter().rposition(begun).unwrap_or(0);
    let here = match feel.sections.get(at) {
        Some(s) => {
            let alike = |o: &Section| (o.kind, o.high) == (s.kind, s.high);
            let before = feel.sections[..at].iter().rev();
            let first = at - before.take_while(|o| alike(o)).count();
            let after = feel.sections[at..].iter().take_while(|o| alike(o));
            let end = after.last().map_or(s.end, |o| o.end);
            let start = feel.sections[first].start;
            let beats = f64::from(end.saturating_sub(start));
            let into = (beat - f64::from(start)).clamp(0.0, beats);
            Moment {
                part: first,
                high: s.high,
                into,
                left: beats - into,
                ..whole(s.kind, s.strength)
            }
        }
        None if feel.energy >= LOUD => whole(PhraseKind::Chorus, feel.energy),
        None => whole(PhraseKind::Bridge, feel.energy),
    };
    let part = Part::of(here.kind, here.high);
    let picked = p.picked.as_ref().and_then(|x| x.scenes.get(&part));
    Moment {
        track: Some(p.track.clone()),
        picked: picked.cloned(),
        palette: feel.palette,
        genre: feel.genre,
        ..here
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    fn playing(p: &Profile) -> Playing {
        Playing {
            picked: None,
            track: p.id.clone(),
            sound: p.sound.clone(),
            feel: Feel::of(p),
        }
    }

    /// **The moment is the section the beat is in**, as hard as the lights
    /// take it, in the key's own colour and the track's genre.
    #[test]
    fn the_moment_is_the_section_the_beat_is_in() {
        let mut p = club("a", 128.0, "8A", 0.8);
        p.tags = vec!["Peak Trance".into()];
        let m = moment(Some(&playing(&p)), 70.5);
        assert_eq!(m.track, Some(p.id.clone()));
        assert_eq!((m.part, m.kind), (2, PhraseKind::Chorus));
        assert_eq!((m.into, m.left), (6.5, 57.5));
        assert!((m.strength - 0.9).abs() < 1e-6);
        assert_eq!(
            m.palette.map(|p| (p.a, p.b, p.c)),
            Some((227.5, 317.5, 262.5))
        );
        assert_eq!(m.genre, Some(Genre::Trance));
        let before = moment(Some(&playing(&p)), -3.0);
        assert_eq!((before.part, before.into), (0, 0.0));
        let after = moment(Some(&playing(&p)), 300.0);
        assert_eq!((after.part, after.into, after.left), (5, 32.0, 0.0));
    }

    /// **Sections that run on alike are one part**: another build after a
    /// build is no change in the song, and its high point beginning is one.
    #[test]
    fn sections_that_run_on_alike_are_one_part() {
        let section = |kind, start, high| Section {
            kind,
            start,
            end: start + 32,
            strength: 0.8,
            high,
        };
        let p = Playing {
            feel: Feel {
                sections: vec![
                    section(PhraseKind::Up, 0, false),
                    section(PhraseKind::Up, 32, false),
                    section(PhraseKind::Chorus, 64, false),
                    section(PhraseKind::Chorus, 96, true),
                    section(PhraseKind::Chorus, 128, true),
                ],
                ..Feel::default()
            },
            ..playing(&club("a", 128.0, "8A", 0.8))
        };
        let at = |beat| {
            let m = moment(Some(&p), beat);
            (m.part, m.into, m.left)
        };
        assert_eq!(at(10.0), (0, 10.0, 54.0));
        assert_eq!(at(40.0), (0, 40.0, 24.0));
        assert_eq!(at(70.0), (2, 6.0, 26.0));
        assert_eq!(at(130.0), (3, 34.0, 30.0));
    }

    /// **A soft song's chorus is no drop**: as strong and as high as a dance
    /// track's, it is shown at half and is not fierce.
    #[test]
    fn a_soft_songs_chorus_is_no_drop() {
        let of = |energy: f32| {
            let m = moment(Some(&playing(&club("a", 128.0, "8A", energy))), 70.5);
            Moment {
                strength: 0.9,
                high: true,
                ..m
            }
        };
        let (soft, hard) = (of(0.4), of(0.8));
        assert_eq!((soft.drive, hard.drive), (0.0, 1.0));
        assert_eq!((soft.fierce(), hard.fierce()), (false, true));
        assert!((soft.shown() - 0.2475).abs() < 1e-6, "{}", soft.shown());
        assert_eq!(hard.shown(), 0.9);
        assert_eq!([of(0.6), of(0.72)].map(|m| m.fierce()), [false, true]);
    }

    /// **Dance music drives whatever its energy is put at**: a track with no
    /// card has only an estimate, and one a genre softer is gentle there.
    #[test]
    fn dance_music_always_drives() {
        let of = |genre, energy| {
            let feel = Feel {
                genre,
                energy,
                ..Feel::default()
            };
            feel.drive()
        };
        assert_eq!(of(Some(Genre::House), 0.5), 1.0);
        assert_eq!(of(Some(Genre::Trance), 0.6), 1.0);
        assert_eq!(of(Some(Genre::Dance), 0.6), 1.0);
        assert_eq!(of(Some(Genre::Rnb), 0.4), 0.0);
        assert_eq!(of(None, 0.4), 0.0);
    }

    /// **Music nobody has mapped is one section without end**, as hard as its
    /// energy when that is known.
    #[test]
    fn music_with_no_map_is_one_section() {
        let mut p = club("a", 128.0, "8A", 0.8);
        p.phrases.clear();
        let m = moment(Some(&playing(&p)), 40.0);
        assert_eq!((m.kind, m.strength), (PhraseKind::Chorus, 0.8));
        assert_eq!((m.part, m.into, m.left), (0, 40.0, f64::INFINITY));
        let m = moment(None, 40.0);
        assert_eq!((m.kind, m.strength), (PhraseKind::Bridge, 0.5));
        assert_eq!((m.track, m.palette), (None, None));
    }
}
