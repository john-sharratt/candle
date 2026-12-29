//! Which scene suits the music now (§8), chosen as it plays from what is known
//! of the music and measured of the scenes, with nothing written ahead for any
//! song:
//!
//! - **how lively** ([`Scene::lively`]) against how hard the section is shown
//!   ([`Moment::shown`]): a breakdown has the calm, dark ones, a verse and an
//!   early chorus what lies between, and only a song's high point the scenes
//!   that move and strike the most. It weighs the most, and a scene that is
//!   [`fierce`] is not shown anywhere else;
//! - **its colour**, for a scene that is of one, against the key's, the same
//!   colours the house's lights take from it: the key's own, its neighbour
//!   where the track rests, and its contrast too on a chorus, so a song has
//!   its colours and is not all one;
//! - **how it goes with the beat** at the song's own tempo
//!   ([`super::dance`]), the most in a build or a chorus, which are felt beat
//!   by beat, and **how smoothly it goes** in what is not;
//! - **its family**, the pack's own word for its look, against the section and
//!   the genre;
//! - **whether it draws a thing** — a dancer, a skull, a shoal of fish
//!   ([`super::figure`]) — which a room looks up at where it does not at one
//!   more pattern;
//! - and a chance of its own, so of the many that suit it is not always one.

use std::collections::BTreeSet;

use effector_bridge::show::library::Genre;
use effector_bridge::show::palette::Palette;
use sha2::{Digest, Sha256};

use super::catalogue::Scene;
use crate::music::PhraseKind;
use crate::visual::moment::Moment;

/// What a scene as far from the section's strength as can be loses.
const LIVELY: f32 = 4.0;
/// What a scene wholly of the section's colour gains, and one of its opposite
/// loses.
const COLOUR: f32 = 0.8;
/// A scene this much of one colour is wholly of it: few are more.
const ONE_COLOUR: f32 = 0.3;
/// What a scene that goes wholly with the beat gains where that is felt, and
/// what in a verse.
const BEAT: f32 = 1.5;
const VERSE_BEAT: f32 = 0.7;
/// What a scene that glides gains where the beat rests.
const GLIDE: f32 = 0.5;
/// What a family gains by suiting the section, and by suiting the genre.
const FAMILY: f32 = 0.25;
/// What a scene that draws a thing gains: more than chance gives any, so of
/// scenes that suit alike it is taken.
const FIGURE: f32 = 0.6;
/// The most a scene gains by chance.
const CHANCE: f32 = 0.5;

/// A scene livelier than this, by its place among the rest, is one to look
/// away from in anything but the biggest moment.
const FIERCE: f32 = 0.75;
/// What a fierce scene loses outside one: more than all else could gain it.
const OUT_OF_PLACE: f32 = 20.0;

/// Whether `scene` is kept for a high point.
pub fn fierce(scene: &Scene) -> bool {
    scene.lively > FIERCE
}

/// The families that suit a section.
fn of_section(kind: PhraseKind) -> &'static [&'static str] {
    match kind {
        PhraseKind::Chorus => &["Dancer", "Supernova", "Reaction", "Geometric"],
        PhraseKind::Up => &["Reaction", "Fractal", "Geometric", "Hypnotic"],
        PhraseKind::Down => &["Sparkle", "Particles", "Hypnotic", "Drawing"],
        PhraseKind::Bridge => &["Fractal", "Waveform", "Drawing"],
        PhraseKind::Intro | PhraseKind::Outro => &["Sparkle", "Particles", "Waveform"],
    }
}

/// The families that suit a genre.
fn of_genre(genre: Genre) -> &'static [&'static str] {
    match genre {
        Genre::House | Genre::Disco => &["Dancer", "Geometric", "Reaction"],
        Genre::Techno => &["Geometric", "Hypnotic", "Reaction"],
        Genre::Trance => &["Sparkle", "Supernova", "Particles", "Fractal"],
        Genre::DrumAndBass | Genre::Dubstep => &["Reaction", "Fractal", "Supernova"],
        Genre::HipHop | Genre::Rnb => &["Waveform", "Drawing", "Dancer"],
        Genre::Afro | Genre::Latin => &["Dancer", "Particles", "Drawing"],
        Genre::Pop | Genre::Dance => &["Sparkle", "Dancer", "Supernova"],
    }
}

/// How near two hues are: 1 for the same, −1 for opposite.
fn near(a: f32, b: f32) -> f32 {
    let apart = (a - b).rem_euclid(360.0);
    1.0 - apart.min(360.0 - apart) / 90.0
}

/// How near `hue` is to the colours of `p` a section of `kind` is in.
fn in_key(p: &Palette, kind: PhraseKind, hue: f32) -> f32 {
    let to = |h: f64| near(h as f32, hue);
    match kind {
        PhraseKind::Chorus => to(p.a).max(to(p.b)),
        PhraseKind::Down | PhraseKind::Bridge => to(p.c),
        PhraseKind::Intro | PhraseKind::Up | PhraseKind::Outro => to(p.a),
    }
}

/// How well `scene` suits `m`, chance apart; more is better.
pub fn suits(scene: &Scene, m: &Moment) -> f32 {
    let look = &scene.look;
    let colour = m.palette.map_or(0.0, |p| {
        in_key(&p, m.kind, look.hue) * (look.colour / ONE_COLOUR).min(1.0)
    });
    let beat = scene.dance.with_the_beat(f64::from(m.bpm));
    let moves = match m.kind {
        PhraseKind::Up | PhraseKind::Chorus => BEAT * beat,
        PhraseKind::Bridge => VERSE_BEAT * beat,
        PhraseKind::Intro | PhraseKind::Outro | PhraseKind::Down => GLIDE * scene.dance.glides(),
    };
    let has = |families: &[&str]| f32::from(u8::from(families.contains(&scene.family.as_str())));
    let family = has(of_section(m.kind)) + m.genre.map_or(0.0, |g| has(of_genre(g)));
    let figure = f32::from(u8::from(scene.figure));
    COLOUR * colour + moves + FAMILY * family + FIGURE * figure
        - LIVELY * (scene.lively - m.shown()).abs()
        - if fierce(scene) && !m.fierce() {
            OUT_OF_PLACE
        } else {
            0.0
        }
}

/// Scene `i`'s chance, `0..1`, in the draw `seed`.
fn chance(seed: &str, i: usize) -> f32 {
    let mut h = Sha256::new();
    h.update(seed.as_bytes());
    h.update(i.to_le_bytes());
    let d: [u8; 32] = h.finalize().into();
    f32::from(u16::from_le_bytes([d[0], d[1]])) / 65_536.0
}

/// How well scene `i` of `scenes` suits `m` in the draw `seed`.
pub fn score(scenes: &[Scene], i: usize, m: &Moment, seed: &str) -> f32 {
    suits(&scenes[i], m) + CHANCE * chance(seed, i)
}

/// The scene of `scenes` for `m` in the draw `seed`, none of `not`; none when
/// that leaves none.
pub fn choose(scenes: &[Scene], m: &Moment, seed: &str, not: &BTreeSet<usize>) -> Option<usize> {
    (0..scenes.len())
        .filter(|i| !not.contains(i))
        .map(|i| (i, score(scenes, i, m, seed)))
        .max_by(|a, b| a.1.total_cmp(&b.1))
        .map(|(i, _)| i)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screens::dance::Dance;
    use crate::screens::look::Look;

    fn scene(family: &str, lively: f32, hue: f32, colour: f32) -> Scene {
        Scene {
            path: "a.milk".into(),
            name: "a.milk".into(),
            dance: Dance {
                jumps: 1.0,
                ..Dance::default()
            },
            family: family.into(),
            look: Look {
                ms: 2.0,
                light: 0.3,
                motion: 0.05,
                pulse: 0.0,
                hue,
                colour,
            },
            figure: false,
            lively,
        }
    }

    /// A section this strong, a chorus being the song's high point.
    fn at(kind: PhraseKind, strength: f32) -> Moment {
        Moment {
            track: None,
            part: 0,
            kind,
            strength,
            high: kind == PhraseKind::Chorus,
            drive: 1.0,
            into: 0.0,
            left: 32.0,
            palette: Some(Palette {
                a: 210.0,
                b: 0.0,
                c: 250.0,
            }),
            genre: Some(Genre::House),
            bpm: 120.0,
            picked: None,
        }
    }

    /// **A drop has the liveliest scenes and a breakdown the calm ones**,
    /// whatever chance says.
    #[test]
    fn a_scene_is_as_lively_as_the_section() {
        let all: Vec<Scene> = (0..=10)
            .map(|k| scene("Other", k as f32 / 10.0, 0.0, 0.0))
            .collect();
        for seed in ["a", "b", "c", "d"] {
            let of = |m: &Moment| choose(&all, m, seed, &BTreeSet::new()).unwrap();
            assert!(of(&at(PhraseKind::Chorus, 0.95)) >= 8);
            assert!(of(&at(PhraseKind::Down, 0.2)) <= 3);
        }
    }

    /// **The fiercest scenes are kept for a song's high point**: another
    /// chorus of it as loud has none of them, nor has a high point that does
    /// not hit.
    #[test]
    fn the_fiercest_scenes_are_kept_for_the_high_point() {
        let all: Vec<Scene> = (0..=10)
            .map(|k| scene("Other", k as f32 / 10.0, 0.0, 0.0))
            .collect();
        let high = at(PhraseKind::Chorus, 0.95);
        let another = Moment {
            high: false,
            ..high.clone()
        };
        let soft = at(PhraseKind::Chorus, 0.6);
        for seed in ["a", "b", "c", "d"] {
            let of = |m: &Moment| choose(&all, m, seed, &BTreeSet::new()).unwrap();
            assert!(fierce(&all[of(&high)]));
            assert!((4..=7).contains(&of(&another)), "{}", of(&another));
            assert!(of(&soft) <= 5);
        }
    }

    /// **Of scenes as lively, the key's colour is preferred, and the families
    /// the section and the genre suit**: a scene of no one colour is neither
    /// helped nor harmed. A chorus is in the key's contrast too, and a
    /// breakdown in its neighbour.
    #[test]
    fn the_keys_colour_and_the_genres_family_are_preferred() {
        let of = |kind, f: &str, hue, colour| {
            let m = at(kind, 0.8);
            suits(&scene(f, m.shown(), hue, colour), &m)
        };
        let up = |hue, colour| of(PhraseKind::Up, "Other", hue, colour);
        assert_eq!(up(210.0, 0.3), 0.8);
        assert_eq!(up(30.0, 0.6), -0.8);
        assert_eq!(up(120.0, 0.3), 0.0);
        assert_eq!(up(30.0, 0.0), 0.0);
        let chorus = |f, hue, colour| of(PhraseKind::Chorus, f, hue, colour);
        assert_eq!(chorus("Other", 210.0, 0.3), 0.8);
        assert_eq!(chorus("Other", 0.0, 0.3), 0.8, "the contrast");
        assert_eq!(of(PhraseKind::Down, "Other", 250.0, 0.3), 0.8);
        assert_eq!(chorus("Supernova", 0.0, 0.0), 0.25, "the section's");
        assert_eq!(chorus("Dancer", 0.0, 0.0), 0.5, "the genre's too");
        assert!((near(350.0, 20.0) - 2.0 / 3.0).abs() < 1e-6);
    }

    /// **Of scenes that suit alike the one that draws a thing is taken**, by
    /// any draw; but not one that suits the section far less.
    #[test]
    fn a_scene_with_a_figure_is_preferred() {
        let mut all: Vec<Scene> = (0..100).map(|_| scene("Other", 0.5, 0.0, 0.0)).collect();
        all[40].figure = true;
        let m = at(PhraseKind::Bridge, 0.5);
        let of = |all: &[Scene], seed| choose(all, &m, seed, &BTreeSet::new());
        for seed in ["a", "b", "c", "d"] {
            assert_eq!(of(&all, seed), Some(40));
        }
        all[40].lively = 0.9;
        assert_ne!(of(&all, "a"), Some(40));
    }

    /// **A scene that goes with the beat is for builds and choruses, one that
    /// glides for where the beat rests.**
    #[test]
    fn the_beat_is_for_what_is_felt_beat_by_beat() {
        let mut s = scene("Other", 0.275, 0.0, 0.0);
        let of = |s: &Scene, kind| suits(s, &at(kind, 0.5));
        s.dance.quick = 1.0;
        assert_eq!(of(&s, PhraseKind::Up), 1.5);
        assert_eq!(of(&s, PhraseKind::Bridge), 0.7);
        assert_eq!(of(&s, PhraseKind::Down), 0.0);
        s.dance.late = 250.0;
        assert!(of(&s, PhraseKind::Up) < 1e-6, "between the beats");
        s.dance.jumps = 0.0;
        assert_eq!(of(&s, PhraseKind::Down), 0.5);
    }

    /// **The draw is the same each time, and another by another seed**; one
    /// left out is not chosen.
    #[test]
    fn a_draw_is_its_seeds() {
        let all: Vec<Scene> = (0..200).map(|_| scene("Other", 0.5, 0.0, 0.0)).collect();
        let m = at(PhraseKind::Bridge, 0.5);
        let of = |seed: &str, not: &BTreeSet<usize>| choose(&all, &m, seed, not);
        let first = of("a", &BTreeSet::new());
        assert_eq!(first, of("a", &BTreeSet::new()));
        assert_ne!(first, of("b", &BTreeSet::new()));
        assert_ne!(first, of("a", &first.into_iter().collect()));
        assert_eq!(of("a", &(0..200).collect()), None);
    }
}
