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
//! ```
//!
//! What is read is checked, not trusted: each player must still be a
//! `UiPlayer` (else the heap is searched again), its song a `SongInfo`, and
//! the song's path is what matches it to its deck — the path the deck's
//! chain reads — so a layout an update moved reads as no song, never as
//! another deck's.

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use arc_swap::ArcSwap;
use serde::Serialize;

use super::heap::words;
use super::memory::{Memory, Process};
use super::reader::EXE;
use super::rtti::class_of;

/// A player's class, and its song's.
pub const PLAYER: &str = "djplay::UiPlayer";
pub const SONG: &str = "djplay::SongInfo";
/// The player's field pointing at its song.
const SONG_AT: usize = 0x4D0;
const TITLE: usize = 0x10;
const ARTIST: usize = 0x18;
const ALBUM: usize = 0x20;
const ARTWORK: usize = 0x30;
const PATH: usize = 0x38;
/// rekordbox's decks.
const PLAYERS: usize = 4;
const TEXT_MAX: usize = 512;
/// How often the songs are read.
pub const PERIOD: Duration = Duration::from_millis(250);
/// How long before the heap is searched again after finding no players.
const RESEARCH: Duration = Duration::from_secs(5);

/// A deck's song as rekordbox shows it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Song {
    pub title: String,
    pub artist: String,
    pub album: String,
    /// The artwork's URL, a stream's; empty for a file's.
    pub artwork: String,
}

/// The UTF-8 text a pointer at `at` points to, up to its NUL; empty for a
/// null pointer.
fn text(mem: &dyn Memory, at: usize) -> Option<String> {
    let p = mem.read_u64(at).ok()? as usize;
    if p == 0 {
        return Some(String::new());
    }
    let mut b = vec![0u8; TEXT_MAX];
    // A text near a region's end reads in shorter steps.
    let mut len = TEXT_MAX;
    while mem.read_into(p, &mut b[..len]).is_err() {
        len /= 2;
        if len < 8 {
            return None;
        }
    }
    let end = b[..len].iter().position(|&c| c == 0)?;
    String::from_utf8(b[..end].to_vec()).ok()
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

/// Every player's song, by its path; `None` when a player found before is no
/// player now, and the heap must be searched again.
pub fn songs(mem: &dyn Memory, players: &[usize]) -> Option<HashMap<String, Song>> {
    let mut out = HashMap::new();
    for &p in players {
        if class_of(mem, p)?.as_str() != PLAYER {
            return None;
        }
        if let Some((path, song)) = song_of(mem, p) {
            out.insert(path, song);
        }
    }
    Some(out)
}

/// Read the players' songs until `stop`, publishing them by path to `out`;
/// `vtable` is the players' vtable's RVA in rekordbox's executable.
pub fn run(vtable: u32, out: Arc<ArcSwap<HashMap<String, Song>>>, stop: Arc<AtomicBool>) {
    while !stop.load(Ordering::Relaxed) {
        let Ok(process) = Process::open(EXE) else {
            out.store(Arc::new(HashMap::new()));
            thread::sleep(RESEARCH);
            continue;
        };
        let vt = (process.base() + vtable as usize) as u64;
        let players = words(&process, vt, PLAYERS * 4);
        if players.is_empty() {
            tracing::warn!("players: no {PLAYER} found in rekordbox's heap");
            thread::sleep(RESEARCH);
            continue;
        }
        tracing::info!(players = players.len(), "players: found");
        while !stop.load(Ordering::Relaxed) {
            match songs(&process, &players) {
                Some(s) => out.store(Arc::new(s)),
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

    /// **A player's song is read by its path**: its title, artist, album and
    /// artwork through the song it points at.
    #[test]
    fn a_players_song_is_read_by_its_path() {
        let m = image();
        let s = songs(&m, &[0x2000_0000]).unwrap();
        assert_eq!(
            s.get("spotify:track:05y9EYjVL7lcxesRLAKkvb"),
            Some(&Song {
                title: "Voices In My Head".into(),
                artist: "Anyma, Argy, Son of Son".into(),
                album: "Voices In My Head".into(),
                artwork: "https://i.scdn.co/image/ab67".into(),
            })
        );
    }

    /// **A player that is no longer one asks for the heap again; a song that
    /// is not a `SongInfo` is no song**, never read as one.
    #[test]
    fn what_is_not_a_player_or_a_song_is_not_read() {
        let mut m = image();
        assert_eq!(songs(&m, &[0x2100_0000]), None, "a song is no player");
        m.pointer(0x2000_0000 + SONG_AT, 0x2200_0000);
        assert_eq!(songs(&m, &[0x2000_0000]), Some(HashMap::new()));
    }
}
