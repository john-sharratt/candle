//! A playlist studied (`docs/zenj.md` §4.1): each of its songs rekordbox has
//! not analysed loaded in turn to a deck that is not playing, so rekordbox
//! streams and analyses it, and left there until its analysis is whole. It is
//! gentle, as Spotify limits how much an account streams: one song at a time,
//! a pause after each and a longer rest after every [`BATCH`]. A refusal from
//! Spotify is not argued with: nothing is asked for a long while, longer each
//! time ([`cooldown`]), and after [`REFUSALS`] in a row the study ends. What
//! is analysed already is passed over, so a study begun again goes on.
//!
//! rekordbox can stream a song by another id than its row's, so the analysis
//! that appears after a load is kept as the row's ([`Streams`]).

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::spotify_log::{FAILED, WHY};
use crate::deck::browser::Row;
use crate::library::matching::same_song;
use crate::library::streams::stream_id;
use crate::next::Source;
use crate::rekordbox::scenario::goal::Song;
use crate::rekordbox::scenario::midi_hands::ABSENT;

/// How long a study rests, in seconds: after each song, and after a batch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Pace {
    pub pause: u64,
    pub rest: u64,
}

impl Pace {
    /// How gently `source` is asked: Spotify refuses an account that streams
    /// too many songs too soon.
    pub fn of(source: Source) -> Pace {
        match source {
            Source::Spotify => Pace {
                pause: 30,
                rest: 240,
            },
            Source::Tidal => Pace { pause: 2, rest: 30 },
        }
    }
}

/// The songs between two rests.
const BATCH: usize = 25;
/// The wait after a first refusal, doubled after each more to the longest.
const COOL_S: u64 = 30 * 60;
const COOL_MAX_S: u64 = 2 * 60 * 60;
/// Refusals in a row that end the study.
const REFUSALS: u32 = 6;
/// How long a song's analysis is waited for, and how often looked for.
const ANALYSIS_S: u64 = 240;
const LOOK_S: u64 = 5;
/// How often the decks are looked at while one plays.
const BUSY_S: u64 = 60;
/// Songs in a row that fail otherwise, which end it: rekordbox is closed, or
/// not as the keys expect it.
const FAILURES: u32 = 5;

/// The file of [`Streams`] in the state folder.
pub const FILE: &str = "streams.json";

/// The id rekordbox streams each song by, by the id its playlist's row has.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Streams(pub BTreeMap<String, String>);

impl Streams {
    /// Those kept at `path`; none when it is not there yet.
    pub fn load(path: &Path) -> Result<Streams, String> {
        match fs::read_to_string(path) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Streams::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    pub fn save(&self, path: &Path) -> Result<(), String> {
        let part = path.with_extension("part");
        let text = serde_json::to_string_pretty(self).map_err(|e| e.to_string())?;
        fs::write(&part, text)
            .and_then(|()| fs::rename(&part, path))
            .map_err(|e| format!("{}: {e}", path.display()))
    }

    /// The id the song of row `id` is streamed by.
    pub fn of<'a>(&'a self, id: &'a str) -> &'a str {
        self.0.get(id).map_or(id, String::as_str)
    }

    /// Every song kept as streamed by the id of another of `rows` let go:
    /// that stream is the other song's. Whether any was.
    fn part(&mut self, rows: &[Row]) -> bool {
        let ids: HashSet<&str> = rows.iter().filter_map(|r| stream_id(&r.path)).collect();
        let had = self.0.len();
        self.0
            .retain(|id, stream| id == stream || !ids.contains(stream.as_str()));
        self.0.len() != had
    }
}

/// What a study works on: rekordbox, its analysis files and the clock.
pub trait Ground {
    /// How long it rests.
    fn pace(&self) -> Pace;
    /// Every row of the playlist studied.
    fn rows(&mut self) -> Result<Vec<Row>, String>;
    /// Whether no deck plays: a study leaves the decks to whoever does.
    fn idle(&mut self) -> bool;
    /// Row `n` loaded, its tempo showing.
    fn load(&mut self, n: usize) -> Result<(), String>;
    /// The ids of the streams that have an analysis.
    fn analysed(&mut self) -> HashSet<String>;
    /// Whether stream `id`'s analysis is whole: its phrases and its sound.
    fn whole(&mut self, id: &str) -> bool;
    /// `s` seconds passed; false when the study was told to stop.
    fn wait(&mut self, s: u64) -> bool;
    /// What happened, said.
    fn say(&mut self, line: String);
    /// `streams` kept.
    fn keep(&mut self, streams: &Streams) -> Result<(), String>;
}

/// The wait after the `n`th refusal in a row, from 1.
fn cooldown(n: u32) -> u64 {
    (COOL_S << (n - 1).min(8)).min(COOL_MAX_S)
}

/// The rows of `rows` to study, by number: those of `first` first, then the
/// rest as listed; none already in `done`, none twice, none that is no
/// Spotify stream.
fn order(
    rows: &[Row],
    first: &[Song],
    streams: &Streams,
    done: &HashSet<String>,
) -> Vec<(usize, String)> {
    let mut seen = HashSet::new();
    let left: Vec<(usize, String)> = rows
        .iter()
        .enumerate()
        .filter_map(|(n, r)| Some((n, stream_id(&r.path)?.to_string())))
        .filter(|(_, id)| !done.contains(streams.of(id)) && seen.insert(id.clone()))
        .collect();
    let wanted = |&(n, _): &(usize, String)| {
        let r = &rows[n];
        first
            .iter()
            .any(|s| same_song(&r.title, &r.artist, &s.title, &s.artists))
    };
    let (mut now, later): (Vec<_>, Vec<_>) = left.into_iter().partition(wanted);
    now.extend(later);
    now
}

/// The analysis row `id` got since `before`: its own, else the one new.
/// Waited for until it is whole, or for [`ANALYSIS_S`], and then as it is.
fn arrived(g: &mut impl Ground, id: &str, before: &HashSet<String>) -> Result<Option<String>, ()> {
    let mut got = None;
    for _ in 0..ANALYSIS_S / LOOK_S {
        if got.is_none() {
            let now = g.analysed();
            let mut new = now.difference(before);
            got = match now.contains(id) {
                true => Some(id.to_string()),
                false => new.next().filter(|_| new.next().is_none()).cloned(),
            };
        }
        if got.as_deref().is_some_and(|s| g.whole(s)) {
            break;
        }
        if !g.wait(LOOK_S) {
            return Err(());
        }
    }
    Ok(got)
}

/// The playlist of `g` studied, the songs of `first` before the others: what
/// came of it, or why it ended early.
pub fn study(g: &mut impl Ground, first: &[Song], mut streams: Streams) -> Result<String, String> {
    let rows = g.rows()?;
    if streams.part(&rows) {
        g.keep(&streams)?;
    }
    let done = g.analysed();
    let todo = order(&rows, first, &streams, &done);
    let all = todo.len();
    g.say(format!("{} songs, {} of them to study", rows.len(), all));
    let (mut studied, mut missed) = (0, Vec::new());
    let (mut refused, mut failed) = (0, 0);
    let ended = |studied: usize, why: &str| format!("{why}: {studied} of {all} songs studied");
    let mut left = todo.into_iter();
    let mut next = left.next();
    while let Some((n, id)) = next.clone() {
        let name = format!("{} — {}", rows[n].artist, rows[n].title);
        while !g.idle() {
            if !g.wait(BUSY_S) {
                return Ok(ended(studied, "stopped"));
            }
        }
        let before = g.analysed();
        match g.load(n) {
            Err(e) if e.contains(WHY) || e.contains(FAILED) => {
                refused += 1;
                if refused == REFUSALS {
                    return Err(ended(studied, &format!("Spotify refused {REFUSALS} times")));
                }
                let s = cooldown(refused);
                g.say(format!("{name}: refused; nothing asked for {} min", s / 60));
                if !g.wait(s) {
                    return Ok(ended(studied, "stopped"));
                }
                continue;
            }
            // rekordbox did as asked, and its search does not bring the song.
            Err(e) if e.contains(ABSENT) => {
                (refused, failed) = (0, 0);
                g.say(format!("{name}: not studied: {ABSENT}"));
                missed.push(name);
            }
            Err(e) => {
                failed += 1;
                g.say(format!("{name}: not studied: {e}"));
                missed.push(name);
                if failed == FAILURES {
                    return Err(ended(studied, &format!("{FAILURES} songs in a row failed")));
                }
            }
            Ok(()) => {
                (refused, failed) = (0, 0);
                match arrived(g, &id, &before) {
                    Err(()) => return Ok(ended(studied, "stopped")),
                    Ok(Some(stream)) => {
                        studied += 1;
                        if stream != id {
                            streams.0.insert(id, stream);
                            g.keep(&streams)?;
                        }
                        g.say(format!("{name}: studied, {studied} of {all}"));
                    }
                    Ok(None) => {
                        g.say(format!("{name}: loaded, and no analysis of it was found"));
                        missed.push(name);
                    }
                }
            }
        }
        next = left.next();
        let rest = match studied > 0 && studied % BATCH == 0 {
            true => g.pace().rest,
            false => g.pace().pause,
        };
        if next.is_some() && !g.wait(rest) {
            return Ok(ended(studied, "stopped"));
        }
    }
    Ok(match missed.is_empty() {
        true => ended(studied, "done"),
        false => format!("{}; not: {}", ended(studied, "done"), missed.join("; ")),
    })
}

#[cfg(test)]
mod tests {
    use std::collections::VecDeque;

    use super::*;

    /// rekordbox as a study sees it: what each load answers in turn, and the
    /// stream its analysis is of.
    #[derive(Default)]
    struct Fake {
        rows: Vec<Row>,
        answers: VecDeque<Result<&'static str, String>>,
        analysed: HashSet<String>,
        loaded: Vec<usize>,
        waited: Vec<u64>,
        said: Vec<String>,
        kept: Streams,
        stop_after: Option<usize>,
        /// Looks at the decks that find one playing.
        busy: usize,
    }

    impl Ground for Fake {
        fn pace(&self) -> Pace {
            Pace::of(Source::Spotify)
        }
        fn idle(&mut self) -> bool {
            let idle = self.busy == 0;
            self.busy = self.busy.saturating_sub(1);
            idle
        }
        fn rows(&mut self) -> Result<Vec<Row>, String> {
            Ok(self.rows.clone())
        }
        fn load(&mut self, n: usize) -> Result<(), String> {
            self.loaded.push(n);
            let id = self.answers.pop_front().unwrap()?;
            if !id.is_empty() {
                self.analysed.insert(id.into());
            }
            Ok(())
        }
        fn analysed(&mut self) -> HashSet<String> {
            self.analysed.clone()
        }
        fn whole(&mut self, id: &str) -> bool {
            self.analysed.contains(id)
        }
        fn wait(&mut self, s: u64) -> bool {
            self.waited.push(s);
            self.stop_after != Some(self.waited.len())
        }
        fn say(&mut self, line: String) {
            self.said.push(line);
        }
        fn keep(&mut self, streams: &Streams) -> Result<(), String> {
            self.kept = streams.clone();
            Ok(())
        }
    }

    fn rows(ids: &[&str]) -> Vec<Row> {
        ids.iter()
            .map(|id| Row {
                title: format!("Song {id}"),
                artist: "Someone".into(),
                path: format!("spotify:track:{id}"),
            })
            .collect()
    }

    fn fake(ids: &[&str], answers: Vec<Result<&'static str, String>>) -> Fake {
        Fake {
            rows: rows(ids),
            answers: answers.into(),
            ..Fake::default()
        }
    }

    /// **Songs analysed are passed over, the wanted ones come first**, a
    /// pause between, and a stream of another id is kept as its row's.
    #[test]
    fn a_playlist_is_studied_wanted_songs_first() {
        let mut f = fake(&["a", "b", "c", "b", "d"], vec![Ok("d"), Ok("x"), Ok("c")]);
        f.analysed.insert("a".into());
        let first = [Song {
            title: "Song d".into(),
            artists: vec!["Someone".into()],
        }];
        assert_eq!(
            study(&mut f, &first, Streams::default()),
            Ok("done: 3 of 3 songs studied".into())
        );
        assert_eq!(f.loaded, [4, 1, 2]);
        assert_eq!(f.waited, [30, 30]);
        assert_eq!(f.kept.0, BTreeMap::from([("b".into(), "x".into())]));
        let mut again = fake(&["a", "b", "c", "b", "d"], vec![]);
        again.analysed = f.analysed;
        assert_eq!(
            study(&mut again, &first, f.kept),
            Ok("done: 0 of 0 songs studied".into())
        );
    }

    /// **A song kept under another's stream is studied again**: the stream is
    /// the other's.
    #[test]
    fn a_song_kept_under_anothers_stream_is_studied_again() {
        let mut f = fake(&["a", "b", "c"], vec![Ok("b")]);
        f.analysed = ["a", "x"].map(String::from).into();
        let kept = [("b", "a"), ("c", "x")].map(|(k, v)| (k.to_string(), v.to_string()));
        let right = BTreeMap::from([kept[1].clone()]);
        assert_eq!(
            study(&mut f, &[], Streams(kept.into())),
            Ok("done: 1 of 1 songs studied".into())
        );
        assert_eq!((f.loaded, f.kept.0), (vec![1], right));
    }

    /// **A refusal waits long, longer each time, then the same song is asked
    /// once more**; refusals without end stop the study.
    #[test]
    fn a_refusal_waits_long_and_asks_again() {
        let no = || Err(format!("refused: {WHY}"));
        let mut f = fake(&["a"], vec![no(), no(), Ok("a")]);
        assert!(study(&mut f, &[], Streams::default()).is_ok());
        assert_eq!(f.loaded, [0, 0, 0]);
        assert_eq!(f.waited, [1800, 3600]);
        let mut f = fake(&["a", "b"], vec![no(), no(), no(), no(), no(), no()]);
        assert_eq!(
            study(&mut f, &[], Streams::default()),
            Err("Spotify refused 6 times: 0 of 2 songs studied".into())
        );
        assert_eq!(f.waited, [1800, 3600, 7200, 7200, 7200]);
    }

    /// **A song that fails otherwise is passed over and named**; several in
    /// a row end it, as does a stop.
    #[test]
    fn a_failure_is_passed_over_and_named() {
        let mut f = fake(&["a", "b"], vec![Err("no row".into()), Ok("b")]);
        assert_eq!(
            study(&mut f, &[], Streams::default()),
            Ok("done: 1 of 2 songs studied; not: Someone — Song a".into())
        );
        let bad = vec![Err("closed".to_string()); 5];
        let mut f = fake(&["a", "b", "c", "d", "e", "f"], bad);
        assert_eq!(
            study(&mut f, &[], Streams::default()),
            Err("5 songs in a row failed: 0 of 6 songs studied".into())
        );
        let mut f = fake(&["a", "b"], vec![Ok("a")]);
        f.stop_after = Some(1);
        assert_eq!(
            study(&mut f, &[], Streams::default()),
            Ok("stopped: 1 of 2 songs studied".into())
        );
    }

    /// **Songs a search does not bring are named and passed over**, however
    /// many in a row.
    #[test]
    fn a_song_not_found_ends_no_study() {
        let no = || Err(format!("refused: {ABSENT}"));
        let answers = vec![no(), no(), no(), no(), no(), Ok("f")];
        let mut f = fake(&["a", "b", "c", "d", "e", "f"], answers);
        let said = study(&mut f, &[], Streams::default()).unwrap();
        assert!(said.starts_with("done: 1 of 6 songs studied; not: Someone — Song a; "));
    }

    /// **A song whose analysis never shows is waited for, then named.**
    #[test]
    fn an_analysis_that_never_shows_is_said() {
        let mut f = fake(&["a"], vec![Ok("")]);
        assert_eq!(
            study(&mut f, &[], Streams::default()),
            Ok("done: 0 of 1 songs studied; not: Someone — Song a".into())
        );
        assert_eq!(f.waited, vec![LOOK_S; 48]);
    }

    /// **While a deck plays nothing is loaded.**
    #[test]
    fn a_playing_deck_is_waited_for() {
        let mut f = fake(&["a"], vec![Ok("a")]);
        f.busy = 2;
        assert!(study(&mut f, &[], Streams::default()).is_ok());
        assert_eq!((f.waited, f.loaded), (vec![BUSY_S, BUSY_S], vec![0]));
    }

    /// **A rest comes after every batch.**
    #[test]
    fn a_rest_comes_after_a_batch() {
        let ids: Vec<String> = (0..27).map(|n| format!("i{n}")).collect();
        let ids: Vec<&'static str> = ids.into_iter().map(|s| &*s.leak()).collect();
        let mut f = fake(&ids, ids.iter().map(|&i| Ok(i)).collect());
        assert!(study(&mut f, &[], Streams::default()).is_ok());
        assert_eq!(f.waited[23..], [30, 240, 30]);
    }
}
