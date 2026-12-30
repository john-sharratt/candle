//! What the lights hold between patterns while they follow music, and the
//! light that lies under both (`docs/house_lights.md` §6.9).
//!
//! **Holds**: the whole house in the song's one colour, steady or pulsing
//! gently on the kick. The house holds until the song changes phase, and then
//! a pattern of the catalog's plays.
//!
//! **Under everything** ([`under`]) lie the song's colour and white, so no
//! light is ever low whatever a pattern leaves dark. **The kitchen is worked
//! in**: white lies so bright there that a pattern only tints it.

use super::Entry;
use super::Section::{self, *};

/// The light under every look the music plays.
const UNDER: &str = " + wash {a} @.3 + wash white @.3 + wash white @.6 where kitchen";

/// `text` with the light that lies under every look, on each of its phrases.
pub fn under(text: &str) -> String {
    let lines: Vec<String> = text.lines().map(|l| format!("{l}{UNDER}")).collect();
    lines.join("\n")
}

const CALM: &[Section] = &[
    Intro, Ambient, Outro, Breakdown, Still, Acapella, Verse, Bridge, Vocal, Chorus, Drop, Dark,
    Peak,
];
const MOVING: &[Section] = &[Verse, Pre, Build, Bridge, Vocal, Chorus, Drop, Dark, Peak];

const fn hold(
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

/// Every hold, and the one burst a song has.
pub const STEADY: &[Entry] = &[
    hold(
        "hold-still",
        "the whole house steady in the song's colour",
        CALM,
        "8 bars: wash {a} @.7",
    ),
    hold(
        "hold-pulse",
        "the whole house in the song's colour, pulsing gently on the kick",
        MOVING,
        "8 bars: wash {a} @.7 kick .65",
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
