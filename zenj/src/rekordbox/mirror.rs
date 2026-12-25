//! A playlist of one service made again on another (`docs/zenj.md` §4.1),
//! song by song through rekordbox's own search: each looked for as a longer
//! cut, then as itself, the version chosen by `library::versions`, and its
//! row added to the playlist and sent to a deck, where rekordbox analyses it
//! while the next is looked for. It asks gently, a pause after each song and a
//! rest after every [`BATCH`]. What each song became is kept ([`Mirror`]), so
//! a mirroring begun again goes on where it was, and at the end the playlist
//! is read back and what is not in it added once more.

use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::ErrorKind;
use std::path::Path;
use std::slice;

use serde::{Deserialize, Serialize};

use crate::library::matching::normal;
use crate::library::streams::stream_id;
use crate::library::versions::{asked_for, choose, is_extended, mix_of, Cut, Why};
use crate::rekordbox::screen::drive::NETWORK;

/// The pause after each song.
const PAUSE_S: u64 = 6;
/// The songs between two rests, and the rest.
const BATCH: usize = 40;
const REST_S: u64 = 30;
/// How often the decks are looked at while one plays.
const BUSY_S: u64 = 60;
/// Songs in a row that fail, which end it: rekordbox is closed, or not as
/// the hands expect it.
const FAILURES: u32 = 5;

/// The wait after a first refusal, doubled after each more to the longest, and
/// the refusals in a row that end it.
const COOL_S: u64 = 10 * 60;
const COOL_MAX_S: u64 = 60 * 60;
const REFUSALS: u32 = 6;

/// The file of [`Mirror`] in the state folder.
pub const FILE: &str = "mirror.json";

/// What a song became.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Placed {
    pub ours: Cut,
    pub cut: Cut,
    pub why: Why,
    /// The same recording, where a longer cut was taken over it.
    pub same: Option<Cut>,
    /// The words the search brought it for.
    pub words: String,
}

/// A song to be matched afresh, whatever it was mirrored as.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Again {
    /// Its stream's id.
    pub id: String,
    /// The artist and title of the track to take in its place.
    pub instead: Option<(String, String)>,
}

/// Each song mirrored, by the path of ours.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Mirror(pub BTreeMap<String, Placed>);

impl Mirror {
    /// The one kept at `path`; empty when none is yet.
    pub fn load(path: &Path) -> Result<Mirror, String> {
        match fs::read_to_string(path) {
            Ok(t) => serde_json::from_str(&t).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Mirror::default()),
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

    /// Without what the songs of `again` were placed as, so they are
    /// matched afresh.
    fn without(mut self, again: &[Again]) -> Mirror {
        let named =
            |path: &String| stream_id(path).is_some_and(|id| again.iter().any(|a| a.id == id));
        self.0.retain(|path, _| !named(path));
        self
    }

    /// What was placed as the stream `id`.
    pub fn streamed(&self, id: &str) -> Option<&Placed> {
        (self.0.values()).find(|p| stream_id(&p.cut.path) == Some(id))
    }
}

/// The wait after the `n`th refusal in a row, from 1.
fn cooldown(n: u32) -> u64 {
    (COOL_S << (n - 1).min(8)).min(COOL_MAX_S)
}

/// What a mirroring works on.
pub trait Ground {
    /// The songs mirrored, each with its length.
    fn ours(&mut self) -> Result<Vec<Cut>, String>;
    /// The paths of the tracks the playlist holds; none when the service shows
    /// no such playlist.
    fn there(&mut self) -> Result<Option<HashSet<String>>, String>;
    /// What a search for `words` brings; nothing is no fault.
    fn search(&mut self, words: &str) -> Result<Vec<Cut>, String>;
    /// The track `path`, which a search for `words` brings, added to the
    /// playlist.
    fn add(&mut self, words: &str, path: &str) -> Result<(), String>;
    /// The track `path`, which a search for `words` brings, selected.
    fn show(&mut self, words: &str, path: &str) -> Result<(), String>;
    /// The track `path`, selected, sent to a deck for rekordbox to analyse
    /// while the next song is looked for.
    fn analyse(&mut self, path: &str) -> Result<(), String>;
    /// Whether no deck plays.
    fn idle(&mut self) -> bool;
    /// `s` seconds passed; false when it was told to stop.
    fn wait(&mut self, s: u64) -> bool;
    /// What happened, said.
    fn say(&mut self, line: String);
    /// `mirror` kept.
    fn keep(&mut self, mirror: &Mirror) -> Result<(), String>;
}

/// The words `song` is searched for by, in turn: as a longer cut, unless it
/// is one, as it is titled, then by its first artist and bare title.
fn searches(song: &Cut) -> Vec<String> {
    let first = song.artist.split(',').next().unwrap_or("").trim();
    let letters = |c: char| match c.is_alphanumeric() || "'’&.$!?@#".contains(c) {
        true => c,
        false => ' ',
    };
    let title: String = song.title.chars().map(letters).collect();
    let title = title.split_whitespace().collect::<Vec<_>>().join(" ");
    let bare = format!("{first} {}", normal(&song.title));
    let mut out = Vec::new();
    if !is_extended(&song.title) {
        let words = format!("{bare} {} extended", mix_of(&song.title));
        out.push(words.split_whitespace().collect::<Vec<_>>().join(" "));
    }
    out.push(format!("{first} {title}"));
    if !out[out.len() - 1].eq_ignore_ascii_case(&bare) {
        out.push(bare);
    }
    out
}

/// `ms` as a length is written, `5:07`.
fn clock(ms: u64) -> String {
    let s = (ms + 500) / 1000;
    format!("{}:{:02}", s / 60, s % 60)
}

fn named(c: &Cut) -> String {
    format!("{} — {} ({})", c.artist, c.title, clock(c.length_ms))
}

/// What `ours` is mirrored as, from the searches for it: a longer cut ends
/// them, and so does the song itself once a longer one was looked for.
fn found(g: &mut impl Ground, ours: &Cut) -> Result<Option<Placed>, String> {
    let words = searches(ours);
    let last = words.len() - 1;
    let mut seen: Vec<(Cut, String)> = Vec::new();
    for (n, w) in words.iter().enumerate() {
        for c in g.search(w)? {
            // Kept by the last search that brings it: its list is the one
            // showing.
            seen.retain(|(s, _)| s.path != c.path);
            seen.push((c, w.clone()));
        }
        let cuts: Vec<Cut> = seen.iter().map(|(c, _)| c.clone()).collect();
        let Some(t) = choose(ours, &cuts) else {
            continue;
        };
        let enough = match t.why {
            Why::Longer => true,
            Why::Same => n > 0 || last == 0 || is_extended(&ours.title),
            Why::Near | Why::Asked => n == last,
        };
        if !enough {
            continue;
        }
        let words = seen.iter().find(|(c, _)| c.path == t.cut.path);
        return Ok(Some(Placed {
            ours: ours.clone(),
            cut: t.cut.clone(),
            why: t.why,
            same: t.same.filter(|s| s.path != t.cut.path).cloned(),
            words: words.map(|(_, w)| w.clone()).unwrap_or_default(),
        }));
    }
    Ok(None)
}

/// The track `title` of `artist`, asked for in the place of `ours`, as a
/// search for it brings it.
fn named_for(
    g: &mut impl Ground,
    ours: &Cut,
    (artist, title): &(String, String),
) -> Result<Option<Placed>, String> {
    let want = Cut {
        artist: artist.clone(),
        title: title.clone(),
        ..ours.clone()
    };
    for words in searches(&want) {
        let cuts = g.search(&words)?;
        if let Some(cut) = asked_for(ours, artist, title, &cuts) {
            return Ok(Some(Placed {
                ours: ours.clone(),
                cut: cut.clone(),
                why: Why::Asked,
                same: None,
                words,
            }));
        }
    }
    Ok(None)
}

/// The songs of `g` mirrored, `mirror` those done before, but for those of
/// `again`: what came of it, or
/// why it ended early.
pub fn mirror(g: &mut impl Ground, mirror: Mirror, again: &[Again]) -> Result<String, String> {
    let mut mirror = mirror.without(again);
    let ours = g.ours()?;
    // With no playlist to be seen the songs are matched and analysed all the
    // same, and added by the mirroring that finds it.
    let listed = g.there()?;
    let shown = listed.is_some();
    let mut there = listed.unwrap_or_default();
    let all = ours.len();
    g.say(format!(
        "{all} songs to mirror, {} tracks there",
        there.len()
    ));
    let (mut missing, mut faults) = (Vec::new(), 0);
    let mut asked = 0;
    for song in &ours {
        // One no longer taken for the song is looked for again.
        let still =
            |p: &Placed| p.why == Why::Asked || choose(song, slice::from_ref(&p.cut)).is_some();
        let instead = (again.iter())
            .find(|a| stream_id(&song.path) == Some(&a.id))
            .and_then(|a| a.instead.as_ref());
        let kept = mirror.0.remove(&song.path).filter(still);
        let done = |p: &Placed| !shown || there.contains(&p.cut.path);
        if let Some(p) = kept.clone().filter(done) {
            there.insert(p.cut.path.clone());
            mirror.0.insert(song.path.clone(), p);
            continue;
        }
        while !g.idle() {
            if !g.wait(BUSY_S) {
                return Ok(ended("stopped", &mirror, (&there, shown), all, &missing));
            }
        }
        let mut refused = 0;
        let came = loop {
            let placed = match kept.clone() {
                Some(p) => Ok(Some(p)),
                None => match instead {
                    Some(named) => named_for(g, song, named),
                    None => found(g, song),
                },
            };
            let came = placed.and_then(|p| {
                let Some(p) = p else { return Ok(None) };
                if !there.contains(&p.cut.path) {
                    match shown {
                        true => g.add(&p.words, &p.cut.path)?,
                        false => g.show(&p.words, &p.cut.path)?,
                    }
                    // One that is not sent is left to a study of the playlist.
                    if let Err(e) = g.analyse(&p.cut.path) {
                        g.say(format!("{} is not analysed yet: {e}", named(&p.cut)));
                    }
                }
                Ok(Some(p))
            });
            match &came {
                // The service gives nothing: it is let be, and the same song
                // asked for after a while.
                Err(e) if e.contains(NETWORK) && refused < REFUSALS => {
                    refused += 1;
                    let s = cooldown(refused);
                    g.say(format!(
                        "{}: {NETWORK}; nothing asked for {} min",
                        named(song),
                        s / 60
                    ));
                    if !g.wait(s) {
                        return Ok(ended("stopped", &mirror, (&there, shown), all, &missing));
                    }
                }
                Err(e) if e.contains(NETWORK) => {
                    let why = format!("refused {REFUSALS} times");
                    return Err(ended(&why, &mirror, (&there, shown), all, &missing));
                }
                _ => break came,
            }
        };
        asked += 1;
        match came {
            Ok(Some(p)) => {
                faults = 0;
                there.insert(p.cut.path.clone());
                let why = match p.why {
                    Why::Same => "the same",
                    Why::Longer => "longer",
                    Why::Near => "the nearest",
                    Why::Asked => "as asked",
                };
                g.say(format!("{} is {why}: {}", named(song), named(&p.cut)));
                mirror.0.insert(song.path.clone(), p);
                g.keep(&mirror)?;
            }
            Ok(None) => {
                faults = 0;
                g.say(format!("{} is not there", named(song)));
                missing.push(named(song));
            }
            Err(e) => {
                faults += 1;
                g.say(format!("{}: not mirrored: {e}", named(song)));
                missing.push(named(song));
                if faults == FAILURES {
                    let why = format!("{FAILURES} songs in a row failed");
                    return Err(ended(&why, &mirror, (&there, shown), all, &missing));
                }
            }
        }
        let rest = match asked % BATCH == 0 {
            true => REST_S,
            false => PAUSE_S,
        };
        if !g.wait(rest) {
            return Ok(ended("stopped", &mirror, (&there, shown), all, &missing));
        }
    }
    // The playlist may have come to show meanwhile.
    let Some(mut there) = g.there()? else {
        return Ok(ended("done", &mirror, (&there, shown), all, &missing));
    };
    let shown = true;
    for song in &ours {
        let Some(p) = mirror.0.get(&song.path) else {
            continue;
        };
        if there.contains(&p.cut.path) {
            continue;
        }
        match g.add(&p.words, &p.cut.path) {
            Ok(()) => g.say(format!("{} added again", named(&p.cut))),
            Err(e) => g.say(format!("{}: not added again: {e}", named(&p.cut))),
        }
        if !g.wait(PAUSE_S) {
            return Ok(ended("stopped", &mirror, (&there, shown), all, &missing));
        }
    }
    there = g.there()?.unwrap_or(there);
    Ok(ended("done", &mirror, (&there, shown), all, &missing))
}

/// How a mirroring ended, `why`: how many songs are in the playlist — or, when
/// it is not `shown`, matched to be added to it — and as
/// what, and which are not.
fn ended(
    why: &str,
    mirror: &Mirror,
    (there, shown): (&HashSet<String>, bool),
    all: usize,
    missing: &[String],
) -> String {
    let held = || mirror.0.values().filter(|p| there.contains(&p.cut.path));
    let of = |w: Why| held().filter(|p| p.why == w).count();
    let how = match shown {
        true => "there",
        false => "matched, to be added once the playlist shows",
    };
    let mut out = format!(
        "{why}: {} of {all} songs are {how}, {} the same, {} longer, {} the nearest, {} as asked",
        held().count(),
        of(Why::Same),
        of(Why::Longer),
        of(Why::Near),
        of(Why::Asked)
    );
    if !missing.is_empty() {
        out += &format!("; not: {}", missing.join("; "));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cut(title: &str, s: u64, path: &str) -> Cut {
        Cut {
            title: title.into(),
            artist: "A, B".into(),
            path: path.into(),
            length_ms: s * 1000,
            bpm: None,
        }
    }

    /// A service whose search brings the tracks whose title holds a word
    /// asked for, `extended` only those that say it.
    #[derive(Default)]
    struct Fake {
        ours: Vec<Cut>,
        has: Vec<Cut>,
        list: Vec<String>,
        /// Adds that do not take, by path, once each.
        lose: Vec<String>,
        searched: Vec<String>,
        chosen: Vec<String>,
        analysed: Vec<String>,
        said: Vec<String>,
        kept: Mirror,
        waited: Vec<u64>,
        fails: bool,
        /// Searches the service refuses.
        refuses: usize,
        stop_after: Option<usize>,
        /// The looks for the playlist, and one, until it shows.
        hidden: usize,
    }

    impl Ground for Fake {
        fn ours(&mut self) -> Result<Vec<Cut>, String> {
            Ok(self.ours.clone())
        }
        fn there(&mut self) -> Result<Option<HashSet<String>>, String> {
            self.hidden = self.hidden.saturating_sub(1);
            if self.hidden > 0 {
                return Ok(None);
            }
            Ok(Some(self.list.iter().cloned().collect()))
        }
        fn search(&mut self, words: &str) -> Result<Vec<Cut>, String> {
            self.searched.push(words.into());
            if self.refuses > 0 {
                self.refuses -= 1;
                return Err(NETWORK.into());
            }
            if self.fails {
                return Err("closed".into());
            }
            let long = words.ends_with(" extended");
            let hit = |c: &&Cut| {
                let t = c.title.to_lowercase();
                let first = t.split_whitespace().next().unwrap_or("");
                words.to_lowercase().contains(first) && (!long || t.contains("extended"))
            };
            Ok(self.has.iter().filter(hit).cloned().collect())
        }
        fn add(&mut self, _words: &str, path: &str) -> Result<(), String> {
            match self.lose.iter().position(|p| p == path) {
                Some(n) => drop(self.lose.remove(n)),
                None => self.list.push(path.into()),
            }
            Ok(())
        }
        fn show(&mut self, _words: &str, path: &str) -> Result<(), String> {
            self.chosen.push(path.into());
            Ok(())
        }
        fn analyse(&mut self, path: &str) -> Result<(), String> {
            self.analysed.push(path.into());
            Ok(())
        }
        fn idle(&mut self) -> bool {
            true
        }
        fn wait(&mut self, s: u64) -> bool {
            self.waited.push(s);
            self.stop_after != Some(self.waited.len())
        }
        fn say(&mut self, line: String) {
            self.said.push(line);
        }
        fn keep(&mut self, m: &Mirror) -> Result<(), String> {
            self.kept = m.clone();
            Ok(())
        }
    }

    fn songs() -> Fake {
        Fake {
            ours: vec![
                cut("One", 200, "s1"),
                cut("Two - Extended Mix", 400, "s2"),
                cut("Three", 180, "s3"),
                cut("Four", 180, "s4"),
            ],
            has: vec![
                cut("One", 200, "t1"),
                cut("One (Extended Mix)", 330, "t1x"),
                cut("Two (Extended Mix)", 401, "t2"),
                cut("Three", 180, "t3"),
            ],
            ..Fake::default()
        }
    }

    /// **Each song is added as the longer cut there is, else as itself**, and
    /// one not there is named; what each became is kept.
    #[test]
    fn a_playlist_is_mirrored() {
        let mut f = songs();
        assert_eq!(
            mirror(&mut f, Mirror::default(), &[]),
            Ok(
                "done: 3 of 4 songs are there, 2 the same, 1 longer, 0 the nearest, 0 as asked; \
                 not: A, B — Four (3:00)"
                    .into()
            )
        );
        assert_eq!(f.list, ["t1x", "t2", "t3"]);
        assert_eq!(f.analysed, f.list);
        assert_eq!(f.kept.0["s1"].words, "A one extended");
        assert_eq!(
            f.searched,
            [
                "A one extended",
                "A Two Extended Mix",
                "A three extended",
                "A Three",
                "A four extended",
                "A Four"
            ]
        );
        assert_eq!(
            f.said[1],
            "A, B — One (3:20) is longer: A, B — One (Extended Mix) (5:30)"
        );
    }

    /// **Begun again, a mirroring searches for nothing it has placed**, and
    /// adds what the playlist does not hold; an add that did not take is made
    /// again at the end.
    #[test]
    fn a_mirroring_goes_on_where_it_was() {
        let mut f = songs();
        f.stop_after = Some(2);
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap();
        assert!(said.starts_with("stopped: 2 of 4"), "{said}");
        let mut again = songs();
        again.list = vec!["t1x".into()];
        again.lose = vec!["t3".into()];
        let said = mirror(&mut again, f.kept, &[]).unwrap();
        assert!(said.starts_with("done: 3 of 4"), "{said}");
        assert_eq!(again.list, ["t1x", "t2", "t3"]);
        assert_eq!(again.searched.len(), 4);
    }

    /// **A song named is matched afresh**, by its stream's id, and every other
    /// stands as it was placed.
    #[test]
    fn a_song_named_is_let_go() {
        let placed = Placed {
            ours: cut("One", 200, "s1"),
            cut: cut("One", 200, "t1"),
            why: Why::Same,
            same: None,
            words: String::new(),
        };
        let of = |id: &str| (format!("?/spotify:track:{id}"), placed.clone());
        let all = Mirror([of("s1"), of("s2")].into());
        assert_eq!(
            all.without(&[Again {
                id: "s1".into(),
                instead: None,
            }]),
            Mirror([of("s2")].into())
        );
    }

    /// **A track asked for in a song's place is taken**, though its length and
    /// title are another's, and stands when the mirroring is begun again.
    #[test]
    fn a_track_asked_for_stands() {
        let mut f = songs();
        f.ours = vec![cut("Four", 180, "spotify:track:s4")];
        let again = [Again {
            id: "s4".into(),
            instead: Some(("A".into(), "One (Extended Mix)".into())),
        }];
        let said = mirror(&mut f, Mirror::default(), &again).unwrap();
        assert!(said.ends_with("1 as asked"), "{said}");
        assert_eq!(f.list, ["t1x"]);
        let kept = f.kept.clone();
        f.searched.clear();
        mirror(&mut f, kept, &[]).unwrap();
        assert!(f.searched.is_empty());
    }

    /// **What is no longer taken for a song is looked for again**, though the
    /// playlist holds it.
    #[test]
    fn a_wrong_choice_is_made_again() {
        let mut f = songs();
        f.ours.truncate(1);
        f.list = vec!["t9".into()];
        let wrong = Placed {
            ours: f.ours[0].clone(),
            cut: cut("One (Live)", 200, "t9"),
            why: Why::Same,
            same: None,
            words: "A One".into(),
        };
        let kept = Mirror([("s1".to_string(), wrong)].into());
        let said = mirror(&mut f, kept, &[]).unwrap();
        assert!(said.starts_with("done: 1 of 1"), "{said}");
        assert_eq!(f.kept.0["s1"].cut.path, "t1x");
    }

    /// **A service that gives nothing is let be**, longer each time, and the
    /// same song asked for again; six times in a row end it.
    #[test]
    fn a_refusal_is_waited_out() {
        let mut f = songs();
        f.ours.truncate(1);
        f.refuses = 2;
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap();
        assert!(said.starts_with("done: 1 of 1"), "{said}");
        assert_eq!(f.waited, [600, 1200, PAUSE_S]);
        let mut f = songs();
        f.refuses = 100;
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap_err();
        assert!(said.starts_with("refused 6 times: 0 of 4"), "{said}");
        assert_eq!(f.waited, [600, 1200, 2400, 3600, 3600, 3600]);
    }

    /// **A playlist that does not show holds nothing up**: the songs are
    /// matched and analysed, and added once it shows — at the end, or by the
    /// next mirroring, which searches for none of them again.
    #[test]
    fn a_playlist_not_shown_is_added_to_later() {
        let mut f = songs();
        f.hidden = 9;
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap();
        assert!(
            said.starts_with("done: 3 of 4 songs are matched, to be added once the playlist shows"),
            "{said}"
        );
        assert_eq!(f.list, Vec::<String>::new());
        assert_eq!(f.analysed, f.chosen);
        assert_eq!(f.chosen, ["t1x", "t2", "t3"]);
        let mut again = songs();
        again.ours.truncate(3);
        let said = mirror(&mut again, f.kept, &[]).unwrap();
        assert!(said.starts_with("done: 3 of 3 songs are there"), "{said}");
        assert_eq!(again.list, ["t1x", "t2", "t3"]);
        assert_eq!(again.searched, Vec::<String>::new());
        let mut f = songs();
        f.hidden = 2;
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap();
        assert!(said.starts_with("done: 3 of 4 songs are there"), "{said}");
        assert_eq!(f.list, ["t1x", "t2", "t3"]);
    }

    /// **What was placed is found by its stream's id**, wherever it is kept.
    #[test]
    fn a_stand_in_is_found_by_its_stream() {
        let placed = Placed {
            ours: cut("One", 200, "spotify:track:s1"),
            cut: cut("One (Extended Mix)", 330, "?/tidal:tracks:11"),
            why: Why::Longer,
            same: None,
            words: "A one extended".into(),
        };
        let m = Mirror([("spotify:track:s1".to_string(), placed.clone())].into());
        assert_eq!(m.streamed("11"), Some(&placed));
        assert_eq!(m.streamed("1"), None);
    }

    /// **Songs that fail in a row end it.**
    #[test]
    fn failures_in_a_row_end_it() {
        let mut f = songs();
        f.ours.push(cut("Five", 180, "s5"));
        f.fails = true;
        let said = mirror(&mut f, Mirror::default(), &[]).unwrap_err();
        assert!(
            said.starts_with("5 songs in a row failed: 0 of 5"),
            "{said}"
        );
    }

    /// **A song is searched for as a longer cut, as titled, then bare.**
    #[test]
    fn a_song_is_searched_for_in_turn() {
        assert_eq!(
            searches(&cut("Titanium (feat. Sia) - Alesso Remix", 230, "s")),
            [
                "A titanium alesso remix extended",
                "A Titanium feat. Sia Alesso Remix",
                "A titanium"
            ]
        );
        assert_eq!(
            searches(&cut("Two - Extended Mix", 1, "s")),
            ["A Two Extended Mix", "A two"]
        );
    }
}
