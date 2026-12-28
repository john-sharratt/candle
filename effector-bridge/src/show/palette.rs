//! A track's colours (`docs/house_lights.md` §6.4): its key round the colour
//! wheel, so a harmonic mix — a key one step away on the Camelot wheel —
//! moves the room's colour one step; and the part of the wheel its genre
//! keeps to, so slow R&B is warm whatever its key and techno red against
//! steel. A library script names its colours
//! `{a}` (the key's own), `{b}` (its contrast) and `{c}` (its neighbour), and
//! the palette fills them.

use serde::{Deserialize, Serialize};

use super::library::Genre;

/// Three colours, as hues in degrees.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Palette {
    pub a: f64,
    pub b: f64,
    pub c: f64,
}

/// The palette a track with no known key plays in: magenta, cyan, violet.
pub const DEFAULT: Palette = Palette {
    a: 300.0,
    b: 185.0,
    c: 268.0,
};

/// The Camelot number of a key as rekordbox or a musician writes it: `8A`,
/// `11B`, `Am`, `F#m`, `Db`. `None` for anything else.
pub fn camelot(key: &str) -> Option<(u32, bool)> {
    let k = key.trim();
    if let Some(minor) = k.strip_suffix(['A', 'a']).or(k.strip_suffix(['B', 'b'])) {
        if let Ok(n) = minor.parse::<u32>() {
            if (1..=12).contains(&n) {
                return Some((n, k.ends_with(['A', 'a'])));
            }
        }
    }
    const MAJOR: [(&str, u32); 17] = [
        ("B", 1),
        ("F#", 2),
        ("Gb", 2),
        ("Db", 3),
        ("C#", 3),
        ("Ab", 4),
        ("G#", 4),
        ("Eb", 5),
        ("D#", 5),
        ("Bb", 6),
        ("A#", 6),
        ("F", 7),
        ("C", 8),
        ("G", 9),
        ("D", 10),
        ("A", 11),
        ("E", 12),
    ];
    const MINOR: [(&str, u32); 17] = [
        ("G#", 1),
        ("Ab", 1),
        ("D#", 2),
        ("Eb", 2),
        ("Bb", 3),
        ("A#", 3),
        ("F", 4),
        ("C", 5),
        ("G", 6),
        ("D", 7),
        ("A", 8),
        ("E", 9),
        ("B", 10),
        ("F#", 11),
        ("Gb", 11),
        ("Db", 12),
        ("C#", 12),
    ];
    if let Some(root) = k.strip_suffix('m').filter(|r| !r.is_empty()) {
        return MINOR
            .iter()
            .find(|(n, _)| *n == root)
            .map(|(_, c)| (*c, true));
    }
    MAJOR
        .iter()
        .find(|(n, _)| *n == k)
        .map(|(_, c)| (*c, false))
}

/// The palette of `key`: its Camelot number a twelfth of the way round the
/// wheel each, a minor key a little cooler than its relative major; the
/// default when there is no key to read.
pub fn of_key(key: Option<&str>) -> Palette {
    let Some((n, minor)) = key.and_then(camelot) else {
        return DEFAULT;
    };
    let a = (f64::from(n - 1) * 30.0 + if minor { 15.0 } else { 0.0 }) % 360.0;
    Palette {
        a,
        b: (a + 150.0) % 360.0,
        c: (a + 40.0) % 360.0,
    }
}

/// The part of the wheel a genre keeps to.
struct Range {
    /// The hue in the middle of it.
    middle: f64,
    /// How much of the wheel it is, in degrees.
    wide: f64,
    /// Its contrast and its neighbour, from the key's own hue.
    contrast: f64,
    neighbour: f64,
}

/// The part of the wheel `genre` keeps to; `None` for one that takes it all.
fn range(genre: Genre) -> Option<Range> {
    let (middle, wide, contrast, neighbour) = match genre {
        // Ember to rose, and never far from it.
        Genre::Rnb => (5.0, 90.0, -45.0, 25.0),
        // Two colours, the other side of the wheel from each other.
        Genre::HipHop => (0.0, 360.0, 180.0, 180.0),
        Genre::Disco => (330.0, 160.0, 100.0, 50.0),
        Genre::House => (20.0, 200.0, 180.0, 30.0),
        Genre::Techno => (0.0, 40.0, 210.0, 15.0),
        Genre::Trance => (230.0, 180.0, 90.0, 35.0),
        Genre::DrumAndBass => (60.0, 280.0, 180.0, 30.0),
        Genre::Dubstep => (275.0, 120.0, 180.0, 40.0),
        Genre::Afro | Genre::Latin => (35.0, 110.0, 150.0, 30.0),
        Genre::Dance | Genre::Pop => return None,
    };
    Some(Range {
        middle,
        wide,
        contrast,
        neighbour,
    })
}

/// The palette of a track in `key` of `genre`: its key's own colour drawn
/// into the part of the wheel its genre keeps to, so a step on the Camelot
/// wheel is a step of colour still, a smaller one.
pub fn of_track(key: Option<&str>, genre: Option<Genre>) -> Palette {
    let own = of_key(key);
    let Some(r) = genre.and_then(range) else {
        return own;
    };
    let away = (own.a - r.middle + 540.0).rem_euclid(360.0) - 180.0;
    let a = (r.middle + away * r.wide / 360.0).rem_euclid(360.0);
    Palette {
        a,
        b: (a + r.contrast).rem_euclid(360.0),
        c: (a + r.neighbour).rem_euclid(360.0),
    }
}

impl Palette {
    /// `script` with its `{a}`, `{b}` and `{c}` filled with this palette's
    /// colours.
    pub fn fill(&self, script: &str) -> String {
        script
            .replace("{a}", &format!("hue:{}", self.a.round()))
            .replace("{b}", &format!("hue:{}", self.b.round()))
            .replace("{c}", &format!("hue:{}", self.c.round()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A key reads as rekordbox writes it and as a musician does.**
    #[test]
    fn a_key_reads_both_ways() {
        assert_eq!(camelot("8A"), Some((8, true)));
        assert_eq!(camelot("11b"), Some((11, false)));
        assert_eq!(camelot("Am"), Some((8, true)), "A minor is 8A");
        assert_eq!(camelot("C"), Some((8, false)), "C major is 8B");
        assert_eq!(camelot("F#m"), Some((11, true)));
        assert_eq!(camelot("Db"), Some((3, false)));
        assert_eq!(camelot("13A"), None);
        assert_eq!(camelot("H"), None);
        assert_eq!(camelot(""), None);
    }

    /// **A step round the Camelot wheel is a step round the colour wheel**,
    /// and a key nobody knows plays in the default.
    #[test]
    fn a_step_on_the_wheel_is_a_step_of_colour() {
        let eight = of_key(Some("8B"));
        let nine = of_key(Some("9B"));
        assert_eq!(nine.a - eight.a, 30.0);
        assert_eq!(
            eight,
            Palette {
                a: 210.0,
                b: 0.0,
                c: 250.0
            }
        );
        assert_eq!(of_key(Some("8A")).a, 225.0, "minor a little cooler");
        assert_eq!(of_key(None), DEFAULT);
        assert_eq!(of_key(Some("unknown")), DEFAULT);
    }

    /// **A genre keeps to its part of the wheel in every key**: R&B between
    /// rose and amber, techno within a step of red; pop takes the whole of it.
    #[test]
    fn a_genre_keeps_to_its_colours() {
        let from = |h: f64, middle: f64| ((h - middle + 540.0).rem_euclid(360.0) - 180.0).abs();
        for n in 1..=12 {
            for letter in ["A", "B"] {
                let key = format!("{n}{letter}");
                let rnb = of_track(Some(&key), Some(Genre::Rnb));
                assert!(from(rnb.a, 5.0) <= 45.0, "{key}: {rnb:?}");
                let techno = of_track(Some(&key), Some(Genre::Techno));
                assert!(from(techno.a, 0.0) <= 20.0, "{key}: {techno:?}");
                assert_eq!(of_track(Some(&key), Some(Genre::Pop)), of_key(Some(&key)));
                assert_eq!(of_track(Some(&key), None), of_key(Some(&key)));
            }
        }
        let trance = |k| of_track(Some(k), Some(Genre::Trance)).a;
        assert_eq!(trance("9B") - trance("8B"), 15.0, "a step of the key");
    }

    /// **A script's colours are filled from the palette.**
    #[test]
    fn a_scripts_colours_are_filled() {
        let p = Palette {
            a: 10.0,
            b: 160.0,
            c: 50.0,
        };
        assert_eq!(
            p.fill("4 bars: beam {a} + wash {b} @.1 + tide {c}"),
            "4 bars: beam hue:10 + wash hue:160 @.1 + tide hue:50"
        );
    }
}
