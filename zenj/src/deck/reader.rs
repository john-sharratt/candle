//! The deck reader's thread (§3.3): every few milliseconds, each deck's
//! tempo, position and loaded track read out of rekordbox's memory through
//! the offsets for its release, judged with what rekordbox says on the ZenJ
//! port (`state::Judge`, `lamps`), and published for
//! the conductor, the brain and the screens, each deck with its song as
//! rekordbox's player shows it (`players`). rekordbox restarted or not yet
//! running is a blind reader, retried each second; whether it runs at all is
//! what reserves the machine (`http::keep_status`).

use std::collections::HashMap;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};
use std::thread;
use std::time::{Duration, Instant};

use arc_swap::ArcSwap;

use super::lamps::Feedback;
use super::memory::{MemError, Memory, Process};
use super::offsets::Offsets;
use super::players::Held;
use super::state::{Judge, Raw, Snapshot, Tracks};

/// How often the decks are read.
pub const PERIOD: Duration = Duration::from_millis(5);
/// How long a reader waits to open rekordbox again.
const REOPEN: Duration = Duration::from_secs(1);
/// The executable read.
pub const EXE: &str = "rekordbox.exe";
/// The longest audio file path read.
const PATH_MAX: usize = 500;

/// One reading of every deck through `offsets`: tempo, position and the
/// loaded track's audio file, by the block's track chain. What rekordbox says
/// on the ZenJ port — playing, loops, the master — is its own
/// (`deck::lamps`), and the block's master and analysis chains are not read.
pub fn read(
    mem: &dyn Memory,
    offsets: &Offsets,
    decks: usize,
    held: &HashMap<String, Held>,
) -> Result<Vec<Raw>, MemError> {
    let mut raws = Vec::with_capacity(decks);
    for d in offsets.decks.iter().take(decks) {
        let path = mem.text_at(&d.info, PATH_MAX)?;
        let h = held.get(&path);
        raws.push(Raw {
            bpm: mem.f32_at(&d.bpm)?,
            samples: mem.i64_at(&d.samples)?,
            song: h.map(|h| h.song.clone()),
            playing: h.and_then(|h| h.playing),
            path,
        });
    }
    Ok(raws)
}

/// What the reader publishes.
pub struct Published {
    /// Each snapshot, with what rekordbox has said on the ZenJ port.
    pub snapshot: Arc<ArcSwap<Snapshot>>,
    /// Whether rekordbox runs at all — open, whether or not its memory reads.
    pub running: Arc<AtomicBool>,
}

/// Run the reader until `stop`, publishing to `out`; what each deck holds,
/// as rekordbox's players show it, taken from `songs` by its path
/// (`deck::players`).
pub fn run(
    offsets: Offsets,
    decks: usize,
    tracks: Arc<dyn Tracks + Send + Sync>,
    lamps: Arc<Mutex<Feedback>>,
    songs: Arc<ArcSwap<HashMap<String, Held>>>,
    out: Published,
    stop: Arc<AtomicBool>,
) {
    let Published {
        snapshot: out,
        running,
    } = out;
    let mut judge = Judge::new();
    while !stop.load(Ordering::Relaxed) {
        let process = match Process::open(EXE) {
            Ok(p) => p,
            Err(e) => {
                running.store(e != MemError::NotRunning, Ordering::Relaxed);
                out.store(Arc::new(Snapshot::blind(e.to_string())));
                thread::sleep(REOPEN);
                continue;
            }
        };
        running.store(true, Ordering::Relaxed);
        tracing::info!(version = %offsets.version, "deck reader: reading rekordbox");
        let mut next = Instant::now();
        while !stop.load(Ordering::Relaxed) {
            match read(&process, &offsets, decks, &songs.load()) {
                Ok(raws) => {
                    let lit = lamps
                        .lock()
                        .unwrap_or_else(|e| e.into_inner())
                        .decks
                        .clone();
                    let s = judge.judge(&raws, &lit, Instant::now(), tracks.as_ref());
                    out.store(Arc::new(s));
                }
                Err(e) => {
                    tracing::warn!("deck reader: {e}");
                    out.store(Arc::new(Snapshot::blind(e.to_string())));
                    break;
                }
            }
            next += PERIOD;
            let now = Instant::now();
            if next > now {
                thread::sleep(next - now);
            } else {
                next = now;
            }
        }
        thread::sleep(REOPEN);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::memory::fake::Image;
    use crate::deck::offsets::{parse, Chain, DeckChains, Offsets};
    use crate::deck::players::Song;

    fn chain(last: usize) -> Chain {
        Chain { hops: vec![], last }
    }

    /// **One reading takes every deck's chains in order** — tempo, position,
    /// and the track's audio file by the track chain — through the same image
    /// a running rekordbox would present.
    #[test]
    fn a_reading_takes_each_decks_chains() {
        let mut m = Image::default();
        m.write(0x100, &124.0f32.to_le_bytes());
        m.write(0x200, &88_200i64.to_le_bytes());
        // A path is read at its longest: the region holds that many bytes.
        let mut padded = b"C:/Music/Demo Track 1.mp3\0".to_vec();
        padded.resize(PATH_MAX, 0);
        m.write(0x300, &padded);
        let deck = DeckChains {
            bpm: chain(0x100),
            samples: chain(0x200),
            info: chain(0x300),
            anlz: chain(0x900),
            uuid: None,
        };
        let o = Offsets {
            version: "t".into(),
            master: chain(0x10),
            decks: vec![deck],
            sigs: Vec::new(),
        };
        let song = Song {
            title: "Demo Track 1".into(),
            artist: "Loopmasters".into(),
            album: String::new(),
            artwork: String::new(),
        };
        let held = HashMap::from([(
            "C:/Music/Demo Track 1.mp3".to_string(),
            Held {
                song: song.clone(),
                playing: Some(true),
            },
        )]);
        let raws = read(&m, &o, 2, &held).unwrap();
        assert_eq!(
            raws,
            vec![Raw {
                bpm: 124.0,
                samples: 88_200,
                path: "C:/Music/Demo Track 1.mp3".into(),
                song: Some(song),
                playing: Some(true),
            }]
        );
        assert!(parse("").unwrap().is_empty());
    }
}
