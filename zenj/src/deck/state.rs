//! The decks as ZenJ knows them (§4.2): each sample read from rekordbox's
//! memory — tempo, position, loaded track — checked before it is believed;
//! what rekordbox itself says of each deck on the ZenJ port — playing, loop
//! active, master, on air ([`Lamps`]) — taken as said; and the beat from the
//! track's grid. A reader that cannot vouch for what it read says it is
//! blind rather than guess, and a blind reader drops ZenJ to Automix (§7.4).

use std::time::Instant;

use serde::{Deserialize, Serialize};

use super::lamps::Lamps;
use super::memory::NOT_RUNNING;
use super::players::Song;
use crate::music::{Grid, TrackId};

/// rekordbox's sample position runs at this rate whatever the track's.
pub const SAMPLE_RATE: f64 = 44_100.0;
/// The tempos a loaded deck may report.
pub const BPM_RANGE: std::ops::RangeInclusive<f32> = 40.0..=250.0;
/// The loops a deck is believed to play: from a sixteenth at the fastest to
/// a minute, in milliseconds of the track.
pub const LOOP_MS: std::ops::RangeInclusive<f64> = 50.0..=60_000.0;

/// One deck as read, before it is checked.
#[derive(Debug, Clone, PartialEq)]
pub struct Raw {
    pub bpm: f32,
    pub samples: i64,
    /// The loaded track's audio file, empty with none loaded.
    pub path: String,
    /// The loaded song as rekordbox's player shows it (`deck::players`).
    pub song: Option<Song>,
    /// Whether it plays, as the player's state says; none when unread, and
    /// rekordbox's lamp says.
    pub playing: Option<bool>,
}

/// One deck as believed.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Deck {
    pub number: u8,
    /// Whether a track is loaded, named or not.
    pub loaded: bool,
    /// The loaded track, when a library names it.
    pub track: Option<TrackId>,
    /// The loaded song as rekordbox shows it: its title, artist, album and
    /// artwork, whether a library names it or not.
    pub song: Option<Song>,
    /// The tempo it plays at now.
    pub bpm: f32,
    pub position_ms: f64,
    /// Its beat on the track's grid, when the track is known.
    pub beat: Option<f64>,
    pub playing: bool,
    /// The loop it plays, when it plays one and has been round it once.
    pub looping: Option<Looping>,
    /// What rekordbox lights for it.
    pub lamps: Lamps,
}

/// A loop a deck plays: rekordbox's loop lamp lit, its length the jump back
/// the position makes each time round — a loop set by hand, an auto loop or
/// a pad's alike.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Looping {
    /// One time round, in milliseconds of the track.
    pub length_ms: f64,
    /// How long it has looped.
    pub for_ms: f64,
}

/// All decks at one instant.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Snapshot {
    pub decks: Vec<Deck>,
    /// The deck rekordbox follows as master, 1-based.
    pub master: Option<u8>,
    /// Why the reader cannot vouch for this sample, if it cannot.
    pub blind: Option<String>,
}

impl Snapshot {
    pub fn blind(why: impl Into<String>) -> Snapshot {
        Snapshot {
            decks: Vec::new(),
            master: None,
            blind: Some(why.into()),
        }
    }

    /// Whether rekordbox does not run at all, not only out of sight.
    pub fn gone(&self) -> bool {
        self.blind.as_deref() == Some(NOT_RUNNING)
    }

    pub fn deck(&self, number: u8) -> Option<&Deck> {
        self.decks.iter().find(|d| d.number == number)
    }

    /// The deck on air: the master while it plays, else the one playing.
    pub fn on_air(&self) -> Option<&Deck> {
        let master = self.master.and_then(|m| self.deck(m)).filter(|d| d.playing);
        master.or_else(|| self.decks.iter().find(|d| d.playing))
    }
}

/// An analysis file's path as rekordbox's library and its memory both name
/// it: from `PIONEER/USBANLZ/`, forward slashes, lower case — so one file
/// has one name whichever wrote it. (The share folder itself sits under
/// another `Pioneer`, in AppData, which is why the anchor is the pair.)
pub fn anlz_key(path: &str) -> Option<String> {
    let p = path.replace('\\', "/").to_ascii_lowercase();
    let at = p.find("pioneer/usbanlz/")?;
    Some(p[at..].to_string())
}

/// What the reader needs of the library: the track an audio file is, and its
/// grid.
pub trait Tracks {
    /// The track loaded from `path`, which rekordbox's player shows as `song`.
    fn loaded(&self, path: &str, song: Option<&Song>) -> Option<(TrackId, Grid)>;
}

/// One deck's history between samples: its last position, when its loop
/// lamp lit, and the jump back made since.
#[derive(Debug, Default, Clone)]
struct Seen {
    samples: Option<i64>,
    /// When rekordbox lit the loop lamp; `None` while it is out.
    loop_since: Option<Instant>,
    /// The last jump back since then, in milliseconds: one time round.
    round_ms: Option<f64>,
}

/// The check every sample passes (§4.2), and what the reader keeps between
/// samples to time loops.
#[derive(Debug, Default)]
pub struct Judge {
    seen: Vec<Seen>,
}

impl Judge {
    pub fn new() -> Judge {
        Judge::default()
    }

    /// The snapshot `raws` and rekordbox's `lamps` make at `now`, or a blind
    /// one naming the first deck whose sample cannot be believed.
    pub fn judge(
        &mut self,
        raws: &[Raw],
        lamps: &[Lamps],
        now: Instant,
        tracks: &dyn Tracks,
    ) -> Snapshot {
        if self.seen.len() < raws.len() {
            self.seen.resize(raws.len(), Seen::default());
        }
        let mut decks = Vec::with_capacity(raws.len());
        for (i, raw) in raws.iter().enumerate() {
            let number = i as u8 + 1;
            let loaded = !raw.path.is_empty();
            let lit = lamps.get(i).copied().unwrap_or_default();
            // A track neither library knows is a deck holding something
            // unnamed — a stream rekordbox has not written into its library
            // yet — not a reading to disbelieve.
            let track = loaded
                .then(|| tracks.loaded(&raw.path, raw.song.as_ref()))
                .flatten();
            // A stopped deck reads a tempo of 0 until rekordbox has analysed
            // what was just loaded on it.
            let unanalysed = raw.bpm == 0.0 && !raw.playing.unwrap_or(lit.playing);
            if loaded && !BPM_RANGE.contains(&raw.bpm) && !unanalysed {
                return Snapshot::blind(format!("deck {number}: a tempo of {}", raw.bpm));
            }
            // A cue before the first beat sits a little before zero; a minute
            // before it is no position.
            if loaded && raw.samples < -(SAMPLE_RATE as i64) * 60 {
                return Snapshot::blind(format!("deck {number}: a position of {}", raw.samples));
            }
            let seen = &mut self.seen[i];
            let playing = loaded && raw.playing.unwrap_or(lit.playing);
            match (lit.loop_active && playing, seen.loop_since) {
                (true, None) => {
                    seen.loop_since = Some(now);
                    seen.round_ms = None;
                }
                (false, Some(_)) => {
                    seen.loop_since = None;
                    seen.round_ms = None;
                }
                _ => {}
            }
            if let (Some(before), Some(_)) = (seen.samples, seen.loop_since) {
                let back_ms = (before - raw.samples) as f64 / SAMPLE_RATE * 1000.0;
                if LOOP_MS.contains(&back_ms) {
                    seen.round_ms = Some(back_ms);
                }
            }
            seen.samples = Some(raw.samples);
            let looping = match (seen.loop_since, seen.round_ms) {
                (Some(since), Some(length_ms)) => Some(Looping {
                    length_ms,
                    for_ms: now.duration_since(since).as_secs_f64() * 1000.0,
                }),
                _ => None,
            };
            let position_ms = raw.samples as f64 / SAMPLE_RATE * 1000.0;
            decks.push(Deck {
                number,
                loaded,
                song: raw.song.clone(),
                beat: track.as_ref().map(|(_, g)| g.beat_at(position_ms)),
                track: track.map(|(id, _)| id),
                bpm: raw.bpm,
                position_ms,
                playing,
                looping,
                lamps: lit,
            });
        }
        // The deck rekordbox lights as master, 1-based.
        let master = decks.iter().find(|d| d.lamps.master).map(|d| d.number);
        Snapshot {
            decks,
            master,
            blind: None,
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::time::Duration;

    use super::*;

    struct Lib(HashMap<String, (TrackId, Grid)>);

    impl Tracks for Lib {
        /// The library knows "Voices In My Head" by its title alone.
        fn loaded(&self, path: &str, song: Option<&Song>) -> Option<(TrackId, Grid)> {
            let voices = || {
                song.filter(|s| s.title == "Voices In My Head").map(|_| {
                    (
                        TrackId("voices".into()),
                        Grid {
                            bpm: 128.0,
                            first_beat_ms: 0.0,
                        },
                    )
                })
            };
            self.0.get(path).cloned().or_else(voices)
        }
    }

    fn lib() -> Lib {
        Lib(HashMap::from([(
            PATH.to_string(),
            (
                TrackId("t1".into()),
                Grid {
                    bpm: 120.0,
                    first_beat_ms: 100.0,
                },
            ),
        )]))
    }

    fn raw(bpm: f32, samples: i64, path: &str) -> Raw {
        Raw {
            bpm,
            samples,
            path: path.into(),
            song: None,
            playing: None,
        }
    }

    /// The loaded track's audio file.
    const PATH: &str = "C:/Users/j/Music/A Song.mp3";
    const ANLZ: &str = "C:\\Users\\j\\AppData\\Roaming\\Pioneer\\rekordbox\\share\\PIONEER\\USBANLZ\\a1b\\2c3d\\ANLZ0000.DAT";

    #[test]
    fn an_analysis_path_has_one_name_whoever_wrote_it() {
        assert_eq!(
            anlz_key(ANLZ).as_deref(),
            Some("pioneer/usbanlz/a1b/2c3d/anlz0000.dat")
        );
        assert_eq!(
            anlz_key("/PIONEER/USBANLZ/a1b/2c3d/ANLZ0000.DAT"),
            anlz_key(ANLZ)
        );
        assert_eq!(anlz_key("C:/music/song.mp3"), None);
    }

    fn lit(playing: bool, master: bool, loop_active: bool) -> Lamps {
        Lamps {
            playing,
            master,
            loop_active,
            ..Lamps::default()
        }
    }

    /// **A deck plays when rekordbox says it does**, the master is the deck
    /// it lights as master, and the beat is the position on the track's
    /// grid; a deck with nothing loaded never plays.
    #[test]
    fn a_deck_plays_when_rekordbox_says_so() {
        let mut j = Judge::new();
        let t0 = Instant::now();
        let lib = lib();
        let decks = [raw(120.0, 44_100, PATH), raw(0.0, 0, "")];
        let s = j.judge(&decks, &[], t0, &lib);
        assert_eq!(s.blind, None);
        assert_eq!(s.master, None, "nothing said yet");
        let d = s.deck(1).unwrap();
        assert_eq!(d.track, Some(TrackId("t1".into())));
        assert_eq!(d.position_ms, 1000.0);
        assert_eq!(d.beat, Some(1.8), "(1000 − 100) ms at 500 ms a beat");
        assert!(!d.playing);

        let s = j.judge(
            &decks,
            &[lit(true, true, false), lit(true, false, false)],
            t0,
            &lib,
        );
        assert!(s.deck(1).unwrap().playing);
        assert!(!s.deck(2).unwrap().playing, "nothing loaded on deck 2");
        assert_eq!(s.master, Some(1));
        assert_eq!(s.on_air().map(|d| d.number), Some(1));
        assert!(s.deck(1).unwrap().lamps.master);

        let s = j.judge(&decks, &[lit(false, true, false)], t0, &lib);
        assert!(!s.deck(1).unwrap().playing);
        assert_eq!(s.on_air(), None);
    }

    /// **A loop is rekordbox's loop lamp, its length the jump back each time
    /// round**: lit, the loop is timed from the lamp and measured from the
    /// first jump; out, there is no loop whatever the position does.
    #[test]
    fn a_loop_is_the_lamp_and_its_jumps() {
        let lib = lib();
        let mut j = Judge::new();
        let t0 = Instant::now();
        let step = Duration::from_millis(5);
        let per_step = (SAMPLE_RATE * 0.005) as i64;
        // A one-second loop from sample 44 100: play to its end, jump back.
        let start = 44_100i64;
        let mut samples = start;
        let mut now = t0;
        let mut seen = Vec::new();
        let looping = [lit(true, false, true)];
        for _ in 0..(2 * 200 + 50) {
            now += step;
            samples += per_step;
            if samples >= start + 44_100 {
                samples -= 44_100;
            }
            let s = j.judge(&[raw(120.0, samples, PATH)], &looping, now, &lib);
            seen.push(s.deck(1).unwrap().looping);
        }
        assert_eq!(seen[150], None, "lit, not yet round once");
        let l = seen[300].expect("round once");
        assert!((l.length_ms - 1000.0).abs() < 10.0, "{l:?}");
        assert!(
            (l.for_ms - 1500.0).abs() < 1.0,
            "timed from the lamp: {l:?}"
        );

        // The lamp out: no loop.
        now += step;
        let s = j.judge(
            &[raw(120.0, samples, PATH)],
            &[lit(true, false, false)],
            now,
            &lib,
        );
        assert_eq!(s.deck(1).unwrap().looping, None);

        // A jump back with the lamp out is a cue, never a loop.
        let mut k = Judge::new();
        let mut at = t0;
        let mut pos = 441_000i64;
        for n in 0..200 {
            at += step;
            pos += per_step;
            if n == 100 {
                pos -= 220_500;
            }
            let s = k.judge(
                &[raw(120.0, pos, PATH)],
                &[lit(true, false, false)],
                at,
                &lib,
            );
            assert_eq!(s.deck(1).unwrap().looping, None, "step {n}");
        }
    }

    /// **A track no library knows, and a stopped deck not yet analysed, are
    /// believed**: the deck is loaded with something unnamed, its tempo 0 —
    /// what rekordbox shows of a Spotify stream just loaded (BlackWorld,
    /// 2026-12-03). The other decks read on.
    #[test]
    fn an_unknown_or_unanalysed_track_is_believed() {
        let lib = lib();
        let mut j = Judge::new();
        let now = Instant::now();
        let s = j.judge(
            &[
                raw(120.0, 0, PATH),
                raw(0.0, 0, "spotify:track:43r2SAjisIVS2gcTwwWD8N"),
            ],
            &[],
            now,
            &lib,
        );
        assert_eq!(s.blind, None);
        assert_eq!(s.deck(1).unwrap().track, Some(TrackId("t1".into())));
        let d2 = s.deck(2).unwrap();
        assert_eq!(
            (d2.loaded, d2.track.as_ref(), d2.beat, d2.bpm),
            (true, None, None, 0.0)
        );
        let playing = Lamps {
            playing: true,
            ..Lamps::default()
        };
        assert_eq!(
            j.judge(&[raw(0.0, 0, PATH)], &[playing], now, &lib)
                .blind
                .as_deref(),
            Some("deck 1: a tempo of 0"),
            "a playing deck at tempo 0 is no reading"
        );
    }

    /// **A stream its path names no track of is named by the song rekordbox's
    /// player shows**, and the deck carries that song — its artwork among it.
    #[test]
    fn a_stream_is_named_by_its_song() {
        let song = Song {
            title: "Voices In My Head".into(),
            artist: "Anyma, Argy, Son of Son".into(),
            album: "Voices In My Head".into(),
            artwork: "https://i.scdn.co/image/ab67".into(),
        };
        let mut r = raw(128.0, 0, "spotify:track:05y9EYjVL7lcxesRLAKkvb");
        r.song = Some(song.clone());
        let s = Judge::new().judge(&[r], &[], Instant::now(), &lib());
        let d = s.deck(1).unwrap();
        assert_eq!(d.track, Some(TrackId("voices".into())));
        assert_eq!(d.song, Some(song));
    }

    /// **The player's state says whether a deck plays, over rekordbox's
    /// lamp**; with no state read, the lamp says.
    #[test]
    fn the_players_state_says_whether_it_plays() {
        let lit = Lamps {
            playing: true,
            ..Lamps::default()
        };
        let mut r = raw(120.0, 0, PATH);
        r.playing = Some(false);
        let s = Judge::new().judge(&[r], &[lit], Instant::now(), &lib());
        assert!(!s.deck(1).unwrap().playing);
        let s = Judge::new().judge(&[raw(120.0, 0, PATH)], &[lit], Instant::now(), &lib());
        assert!(s.deck(1).unwrap().playing);
    }

    /// **What cannot be believed blinds the reader**, naming the deck: a
    /// tempo out of range, a position a minute before the track.
    #[test]
    fn what_cannot_be_believed_blinds_the_reader() {
        let lib = lib();
        let mut j = Judge::new();
        let now = Instant::now();
        assert_eq!(
            j.judge(&[raw(900.0, 0, PATH)], &[], now, &lib)
                .blind
                .as_deref(),
            Some("deck 1: a tempo of 900")
        );
        assert_eq!(
            j.judge(&[raw(120.0, -44_100 * 61, PATH)], &[], now, &lib)
                .blind
                .as_deref(),
            Some("deck 1: a position of -2690100")
        );
    }
}
