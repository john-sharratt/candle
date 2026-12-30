//! What each deck holds as rekordbox shows it (§4.2): the song's title,
//! artist, album and artwork, read from rekordbox's players. Every deck is a
//! `djplay::UiPlayer` — found on the heap by its class's vtable
//! (`rekordbox::binary::classes`, `deck::heap`), so by name in any release —
//! pointing at a `djplay::SongInfo` that holds the loaded song (BlackWorld,
//! 7.2.19, 2026-12-03). JUCE keeps each text as a pointer to its UTF-8.
//!
//! ```text
//! UiPlayer +4D0 ──► SongInfo +10 title · +18 artist · +20 album · +28 BPM (f32)
//!                            +30 artwork URL · +38 path (the deck's own, as its chain reads it)
//! rbxfrm::DjPlayerState +10 playing (0 or 1) · +14 position in samples · +30 ──► inside its UiPlayer
//! ```
//!
//! Each `DjPlayerState` is its deck's by its link back into the player
//! (+30 points into the `UiPlayer` object): playing is read from it directly,
//! not inferred from a lamp (BlackWorld, 2026-12-03: 0 → 1 → 0 with play and
//! pause, the position moving only while it is 1).
//!
//! What is read is checked, not trusted: each player must still be a
//! `UiPlayer` (else the heap is searched again), its song a `SongInfo`, its
//! state a `DjPlayerState`, and the song's path is what matches it to its
//! deck — the path the deck's chain reads — so a layout an update moved
//! reads as no song, never as another deck's.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::{Deserialize, Serialize};

use super::heap::of_classes;
use super::memory::{Memory, Process};
use super::reader::EXE;
use super::rtti::class_of;
use super::texts::text;

/// A player's class, its song's, and its state's.
pub const PLAYER: &str = "djplay::UiPlayer";
pub const SONG: &str = "djplay::SongInfo";
pub const STATE: &str = "rbxfrm::DjPlayerState";
/// The state's flag, set while the deck plays.
const PLAYING: usize = 0x10;
/// The state's field pointing into its player.
const STATE_PLAYER: usize = 0x30;
/// How far into a player its state's link may point.
const PLAYER_SPAN: usize = 0x800;
/// The player's field pointing at its song.
const SONG_AT: usize = 0x4D0;
const TITLE: usize = 0x10;
const ARTIST: usize = 0x18;
const ALBUM: usize = 0x20;
const ARTWORK: usize = 0x30;
const PATH: usize = 0x38;
/// rekordbox's decks.
const PLAYERS: usize = 4;
/// How often the players are read: often enough that a deck starting is
/// seen within a frame of the screens'.
pub const PERIOD: Duration = Duration::from_millis(20);
/// How long before the heap is searched again after finding no players.
const RESEARCH: Duration = Duration::from_secs(5);

/// A deck's song as rekordbox shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Song {
    pub title: String,
    pub artist: String,
    pub album: String,
    /// The artwork's URL, a stream's; empty for a file's.
    pub artwork: String,
}

/// The song of the player at `player`, by its path; none when the player is
/// not one, or holds no song.
pub fn song_of(mem: &dyn Memory, player: usize) -> Option<(String, Song)> {
    let s = mem.read_u64(player + SONG_AT).ok()? as usize;
    if class_of(mem, s)?.as_str() != SONG {
        return None;
    }
    let path = text(mem, s + PATH)?;
    if path.is_empty() {
        return None;
    }
    Some((
        path,
        Song {
            title: text(mem, s + TITLE)?,
            artist: text(mem, s + ARTIST)?,
            album: text(mem, s + ALBUM)?,
            artwork: text(mem, s + ARTWORK)?,
        },
    ))
}

/// What a deck holds, as rekordbox's player shows it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Held {
    pub song: Song,
    /// Whether it plays, from the player's state; none when no state was
    /// found for the player.
    pub playing: Option<bool>,
}

/// The player each state's link points into, of `players`: the state at
/// `s` is the player's whose object holds the address its +30 holds.
pub fn states_of(mem: &dyn Memory, players: &[usize], states: &[usize]) -> HashMap<usize, usize> {
    let mut out = HashMap::new();
    for &s in states {
        let Ok(link) = mem.read_u64(s + STATE_PLAYER) else {
            continue;
        };
        let link = link as usize;
        if let Some(&p) = players
            .iter()
            .find(|&&p| link >= p && link < p + PLAYER_SPAN)
        {
            out.insert(p, s);
        }
    }
    out
}

/// Whether the deck whose state is at `s` plays; none when it is no state.
fn playing(mem: &dyn Memory, s: usize) -> Option<bool> {
    if class_of(mem, s)?.as_str() != STATE {
        return None;
    }
    let mut b = [0u8; 1];
    mem.read_into(s + PLAYING, &mut b).ok()?;
    Some(b[0] != 0)
}

/// What every player holds, by its song's path, its state among `states`
/// (by player); `None` when a player found before is no player now, and the
/// heap must be searched again.
pub fn held(
    mem: &dyn Memory,
    players: &[usize],
    states: &HashMap<usize, usize>,
) -> Option<HashMap<String, Held>> {
    let mut out = HashMap::new();
    for &p in players {
        if class_of(mem, p)?.as_str() != PLAYER {
            return None;
        }
        if let Some((path, song)) = song_of(mem, p) {
            let playing = states.get(&p).and_then(|&s| playing(mem, s));
            out.insert(path, Held { song, playing });
        }
    }
    Some(out)
}

/// The players' and their states' vtables' RVAs in rekordbox's executable.
#[derive(Debug, Clone, Copy)]
pub struct Vtables {
    pub player: u32,
    pub state: Option<u32>,
}

/// The players in `process`'s heap, each with its state; the players empty
/// when none is found.
pub fn find(process: &Process, vt: Vtables) -> (Vec<usize>, HashMap<usize, usize>) {
    let base = process.base();
    let vtables: Vec<u64> = [Some(vt.player), vt.state]
        .into_iter()
        .flatten()
        .map(|rva| (base + rva as usize) as u64)
        .collect();
    let mut found = of_classes(process, &vtables, PLAYERS * 4).into_iter();
    let players = found.next().unwrap_or_default();
    let states = found
        .next()
        .map_or_else(HashMap::new, |s| states_of(process, &players, &s));
    (players, states)
}

/// Whether the deck holding `title` by `artist` plays, of what the players
/// hold: yes when any player holding it plays, no when one says it does
/// not, none when none says.
pub fn plays(held: &HashMap<String, Held>, title: &str, artist: &str) -> Option<bool> {
    held.values()
        .filter(|h| h.song.title == title && h.song.artist == artist)
        .filter_map(|h| h.playing)
        .reduce(|a, b| a || b)
}

/// Read what the players hold until `stop`, publishing it by path to `out`.
pub fn run(vt: Vtables, out: Arc<ArcSwap<HashMap<String, Held>>>, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        let Ok(process) = Process::open(EXE) else {
            out.store(Arc::new(HashMap::new()));
            thread::sleep(RESEARCH);
            continue;
        };
        let (players, states) = find(&process, vt);
        if players.is_empty() {
            tracing::warn!("players: no {PLAYER} found in rekordbox's heap");
            thread::sleep(RESEARCH);
            continue;
        }
        tracing::info!(
            players = players.len(),
            states = states.len(),
            "players: found"
        );
        while !stop.load(Ordering::Relaxed) {
            match held(&process, &players, &states) {
                Some(h) => out.store(Arc::new(h)),
                None => break,
            }
            thread::sleep(PERIOD);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::rtti::build::object;
    use crate::deck::texts::TEXT_MAX;

    const BASE: usize = 0x1_4000_0000;

    /// A player at 0x2000_0000 pointing at a song at 0x2100_0000 holding
    /// Voices In My Head, its texts at 0x2200_0000 on.
    fn image() -> Image {
        let mut m = Image::at(BASE);
        object(
            &mut m,
            ".?AVUiPlayer@djplay@@",
            0x700_0000,
            0x1_4600_0000,
            0x1_4500_0010,
            0x2000_0000,
        );
        object(
            &mut m,
            ".?AVSongInfo@djplay@@",
            0x700_1000,
            0x1_4600_1000,
            0x1_4500_1010,
            0x2100_0000,
        );
        m.pointer(0x2000_0000 + SONG_AT, 0x2100_0000);
        let texts = [
            (TITLE, "Voices In My Head"),
            (ARTIST, "Anyma, Argy, Son of Son"),
            (ALBUM, "Voices In My Head"),
            (ARTWORK, "https://i.scdn.co/image/ab67"),
            (PATH, "spotify:track:05y9EYjVL7lcxesRLAKkvb"),
        ];
        for (i, (field, t)) in texts.iter().enumerate() {
            let at = 0x2200_0000 + i * 0x1000;
            let mut b = t.as_bytes().to_vec();
            b.resize(TEXT_MAX, 0);
            m.write(at, &b);
            m.pointer(0x2100_0000 + field, at);
        }
        m
    }

    fn voices() -> Song {
        Song {
            title: "Voices In My Head".into(),
            artist: "Anyma, Argy, Son of Son".into(),
            album: "Voices In My Head".into(),
            artwork: "https://i.scdn.co/image/ab67".into(),
        }
    }

    /// A state at 0x2300_0000 linked into the player at +0x3F0, as deck 2's
    /// was on BlackWorld, playing when `playing`.
    fn with_state(m: &mut Image, playing: bool) {
        object(
            m,
            ".?AVDjPlayerState@rbxfrm@@",
            0x700_2000,
            0x1_4600_2000,
            0x1_4500_2010,
            0x2300_0000,
        );
        m.write(0x2300_0000 + PLAYING, &[u8::from(playing), 0, 0, 0]);
        m.pointer(0x2300_0000 + STATE_PLAYER, 0x2000_0000 + 0x3F0);
    }

    /// **A player's song is read by its path**: its title, artist, album and
    /// artwork through the song it points at; with no state found, whether
    /// it plays is not said.
    #[test]
    fn a_players_song_is_read_by_its_path() {
        let m = image();
        let h = held(&m, &[0x2000_0000], &HashMap::new()).unwrap();
        assert_eq!(
            h.get("spotify:track:05y9EYjVL7lcxesRLAKkvb"),
            Some(&Held {
                song: voices(),
                playing: None
            })
        );
    }

    /// **A state is its player's by its link into it, and says whether the
    /// deck plays**; a state linked into no player is no one's.
    #[test]
    fn a_state_says_whether_its_player_plays() {
        let mut m = image();
        with_state(&mut m, true);
        m.pointer(0x2400_0000 + STATE_PLAYER, 0x5000_0000);
        let states = states_of(&m, &[0x2000_0000], &[0x2300_0000, 0x2400_0000]);
        assert_eq!(states, HashMap::from([(0x2000_0000, 0x2300_0000)]));
        let h = held(&m, &[0x2000_0000], &states).unwrap();
        assert_eq!(
            h["spotify:track:05y9EYjVL7lcxesRLAKkvb"].playing,
            Some(true)
        );
        m.write(0x2300_0000 + PLAYING, &[0, 0, 0, 0]);
        let h = held(&m, &[0x2000_0000], &states).unwrap();
        assert_eq!(
            h["spotify:track:05y9EYjVL7lcxesRLAKkvb"].playing,
            Some(false)
        );
    }

    /// **A deck plays when a player holding its song says so**: one of two
    /// holding it playing is enough, a state not read says nothing, and a
    /// song no player holds is not known.
    #[test]
    fn a_deck_plays_by_the_players_holding_its_song() {
        let at = |playing| Held {
            song: voices(),
            playing,
        };
        let title = "Voices In My Head";
        let artist = "Anyma, Argy, Son of Son";
        let held = HashMap::from([
            ("a".to_string(), at(Some(false))),
            ("b".to_string(), at(Some(true))),
        ]);
        assert_eq!(plays(&held, title, artist), Some(true));
        let held = HashMap::from([("a".to_string(), at(Some(false))), ("b".into(), at(None))]);
        assert_eq!(plays(&held, title, artist), Some(false));
        assert_eq!(plays(&held, title, "Anyma"), None);
        let held = HashMap::from([("a".to_string(), at(None))]);
        assert_eq!(plays(&held, title, artist), None);
    }

    /// **A player that is no longer one asks for the heap again; a song that
    /// is not a `SongInfo` is no song**, never read as one.
    #[test]
    fn what_is_not_a_player_or_a_song_is_not_read() {
        let mut m = image();
        let none = HashMap::new();
        assert_eq!(held(&m, &[0x2100_0000], &none), None, "a song is no player");
        m.pointer(0x2000_0000 + SONG_AT, 0x2200_0000);
        assert_eq!(held(&m, &[0x2000_0000], &none), Some(HashMap::new()));
    }
}
