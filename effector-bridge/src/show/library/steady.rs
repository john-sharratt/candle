//! The looks the lights follow music with (`docs/house_lights.md` §6.9).
//!
//! **One colour, always lit, moving round the house.** Each look is the
//! track's own colour over every light, bright enough to see by, with a
//! brighter part of the same colour travelling through it. No second colour,
//! no strobe, no kick, no dark beat, and nothing that swells and fades the
//! whole house. A louder section is a brighter one that travels sooner.
//!
//! **One flash a song.** `one-burst` is a single white burst that falls into
//! the colour, on the first bar of the track's biggest drop.

use super::Entry;
use super::Section::{self, *};

const QUIET: &[Section] = &[Intro, Ambient, Outro, Breakdown, Still, Acapella];
const MIDDLE: &[Section] = &[Verse, Pre, Build, Bridge, Vocal];
const LOUD: &[Section] = &[Chorus, Drop, Dark];

const fn look(
    name: &'static str,
    about: &'static str,
    sections: &'static [Section],
    text: &'static str,
) -> Entry {
    Entry {
        name,
        about,
        sections,
        energy: (0.0, 1.0),
        genres: &[],
        repeat: true,
        text,
    }
}

/// Every look, two for each section, so one can take over from another.
pub const STEADY: &[Entry] = &[
    look(
        "warm-wander",
        "the house lit in the song's colour, a wide soft beam wandering round it",
        QUIET,
        "8 bars: wash {a} @.55 + beam {a} @.35 width 90 turn 32",
    ),
    look(
        "warm-lap",
        "the house lit in the song's colour, a long soft comet lapping it slowly",
        QUIET,
        "8 bars: wash {a} @.55 + orbit {a} @.35 turn 32 width .5",
    ),
    look(
        "slow-turn",
        "the house brighter, a wide beam going round it once in four bars",
        MIDDLE,
        "8 bars: wash {a} @.6 + beam {a} @.4 width 90 turn 16",
    ),
    look(
        "slow-lap",
        "the house brighter, a long comet lapping it once in four bars",
        MIDDLE,
        "8 bars: wash {a} @.6 + orbit {a} @.4 turn 16 width .5",
    ),
    look(
        "open-turn",
        "the house bright, a wide beam going round it once in two bars",
        LOUD,
        "8 bars: wash {a} @.7 + beam {a} @.3 width 90 turn 8",
    ),
    look(
        "open-lap",
        "the house bright, a long comet lapping it once in two bars",
        LOUD,
        "8 bars: wash {a} @.7 + orbit {a} @.3 turn 8 width .5",
    ),
    look(
        "full-turn",
        "the biggest drop: the house full, a wide beam going round it once in two bars",
        &[Peak],
        "8 bars: wash {a} @.8 + beam {a} @.2 width 90 turn 8",
    ),
    look(
        "full-lap",
        "the biggest drop: the house full, a long comet lapping it once in two bars",
        &[Peak],
        "8 bars: wash {a} @.8 + orbit {a} @.2 turn 8 width .5",
    ),
    Entry {
        name: "one-burst",
        about: "one white burst falling into the song's colour",
        sections: &[Impact],
        energy: (0.0, 1.0),
        genres: &[],
        repeat: false,
        text: "1 bar: wash white @1>.1 + wash {a} @.3>.9",
    },
];
