//! rekordbox's display data (`djplay::DisplayDataManager`, one object, found
//! by its class's vtable): what its screens show, each a text field
//! (BlackWorld, 7.2.19, 2026-12-03):
//!
//! ```text
//! +148 deck 1's title · +150 its artist        (each deck 0x40 on: +188 · +190 deck 2)
//! +290 where the browse keys are: "rekordbox" at the top, a source's name
//!      ("Spotify") in its tree, a playlist's name in its list
//! ```
//!
//! The browse keys move through those levels — back up one, forward down one
//! — and +290 names the level the cursor is in: at the top, up and down move
//! between the sources without it changing until forward enters one.

use super::memory::Memory;
use super::texts::text;

pub const DISPLAY: &str = "djplay::DisplayDataManager";
/// What +290 reads at the top of the browse levels.
pub const TOP: &str = "rekordbox";
const PLACE: usize = 0x290;
const DECK_TITLE: usize = 0x148;
const DECK_ARTIST: usize = 0x150;
const DECK_STRIDE: usize = 0x40;
/// The decks whose songs it holds.
const DECKS: u8 = 4;
/// How far into the display data its texts are looked for.
const SPAN: usize = 0x400;

/// Where the browse keys are: the level's name.
pub fn place(mem: &dyn Memory, display: usize) -> Option<String> {
    text(mem, display + PLACE)
}

/// Deck `deck`'s song, title then artist, as its screen shows it; none for
/// a deck it has no field for, or an empty deck.
pub fn deck_song(mem: &dyn Memory, display: usize, deck: u8) -> Option<(String, String)> {
    if !(1..=DECKS).contains(&deck) {
        return None;
    }
    let at = display + (deck as usize - 1) * DECK_STRIDE;
    let title = text(mem, at + DECK_TITLE)?;
    let artist = text(mem, at + DECK_ARTIST)?;
    (!title.is_empty()).then_some((title, artist))
}

/// Every text the display data points at, by its field's offset. A field
/// pointing at what is not printable text is passed over.
pub fn texts(mem: &dyn Memory, display: usize) -> Vec<(usize, String)> {
    (0..SPAN)
        .step_by(8)
        .filter_map(|o| Some((o, text(mem, display + o)?)))
        .filter(|(_, t)| !t.is_empty() && t.chars().all(|c| !c.is_control()))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::texts::TEXT_MAX;

    const AT: usize = 0x2200_0000;

    fn put(m: &mut Image, from: usize, at: usize, t: &str) {
        let mut b = t.as_bytes().to_vec();
        b.resize(TEXT_MAX, 0);
        m.write(at, &b);
        m.pointer(from, at);
    }

    /// The display data as BlackWorld's read: Demo Track 1 on deck 1, Voices
    /// In My Head on deck 2, the cursor in Spotify's tree.
    fn image() -> Image {
        let mut m = Image::at(0x1_4000_0000);
        put(&mut m, AT + 0x148, AT + 0x1000, "Demo Track 1");
        put(&mut m, AT + 0x150, AT + 0x2000, "Loopmasters");
        put(&mut m, AT + 0x188, AT + 0x3000, "Voices In My Head");
        put(&mut m, AT + 0x190, AT + 0x4000, "Anyma, Argy, Son of Son");
        put(&mut m, AT + 0x290, AT + 0x5000, "Spotify");
        put(&mut m, AT + 0x158, AT + 0x6000, "\u{1}\u{2}");
        m.pointer(AT + 0x1C8, 0);
        m
    }

    /// **Each deck's song and where the browse keys are read by field.**
    #[test]
    fn the_decks_and_the_place_are_read() {
        let m = image();
        assert_eq!(place(&m, AT).as_deref(), Some("Spotify"));
        assert_eq!(
            deck_song(&m, AT, 1),
            Some(("Demo Track 1".into(), "Loopmasters".into()))
        );
        assert_eq!(
            deck_song(&m, AT, 2),
            Some(("Voices In My Head".into(), "Anyma, Argy, Son of Son".into()))
        );
        assert_eq!(deck_song(&m, AT, 3), None, "an empty deck");
        assert_eq!(deck_song(&m, AT, 5), None, "no such deck");
    }

    /// **Every text is said by field**, empty and unprintable ones passed
    /// over.
    #[test]
    fn the_texts_are_said() {
        let m = image();
        let offsets: Vec<usize> = texts(&m, AT).into_iter().map(|(o, _)| o).collect();
        assert_eq!(offsets, [0x148, 0x150, 0x188, 0x190, 0x290]);
    }
}
