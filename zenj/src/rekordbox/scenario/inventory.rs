//! What rekordbox's browser holds, as the MIDI hands have read it (§6.2):
//! each source's playlists, as its tree in memory names them, and each
//! playlist's rows as last fetched, with when. The hands add to it whenever
//! they look at a tree or read a list, and a survey (`MidiHands::survey`)
//! reads every playlist of a source, so the engine chooses a song from what
//! is there and sends the place it is — a [`Target`] — to be loaded. Kept
//! as one JSON file in zenj's data folder (`inventory.json`), so it holds
//! from the start.

use std::collections::BTreeMap;
use std::fs;
use std::io::ErrorKind;
use std::path::Path;

use serde::{Deserialize, Serialize};

use super::target::Target;
use crate::deck::browser::Row;
use crate::deck::tree::{same_name, Item};
use crate::library::matching::same_song;
use crate::next::Source;

/// A playlist's rows as read.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Listing {
    pub rows: Vec<Row>,
    /// When they were read, in milliseconds since 1970.
    pub read_ms: u64,
}

/// What the browser holds, by source.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Inventory {
    /// Each source's playlists, by the source's name, in its tree's order.
    pub playlists: BTreeMap<String, Vec<String>>,
    /// Each playlist's rows, by its source's name and then its own.
    pub lists: BTreeMap<String, BTreeMap<String, Listing>>,
    /// Each source's folders, as a survey found them: a folder not opened
    /// yet is in its tree as a playlist is, so these are kept apart.
    pub folders: BTreeMap<String, Vec<String>>,
    /// The folders each playlist is in, from its source's item down, by
    /// the source's name and then the playlist's: the way to it where its
    /// folders' items are not made yet, or its name is another's too.
    pub within: BTreeMap<String, BTreeMap<String, Vec<String>>>,
}

/// A row found, and the target that loads it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Found {
    pub target: Target,
    pub row: Row,
}

impl Inventory {
    /// The inventory kept at `path`; empty when none is kept yet.
    pub fn load(path: &Path) -> Result<Inventory, String> {
        match fs::read_to_string(path) {
            Ok(text) => serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display())),
            Err(e) if e.kind() == ErrorKind::NotFound => Ok(Inventory::default()),
            Err(e) => Err(format!("{}: {e}", path.display())),
        }
    }

    /// Kept at `path`, through a file beside it renamed over it.
    pub fn save(&self, path: &Path) -> Result<(), String> {
        let tmp = path.with_extension("tmp");
        let text = serde_json::to_string_pretty(self).expect("an inventory serializes");
        fs::write(&tmp, text).map_err(|e| format!("{}: {e}", tmp.display()))?;
        fs::rename(&tmp, path).map_err(|e| format!("{}: {e}", path.display()))
    }

    /// `source`'s tree seen as `tree`, whose item is the source's: its
    /// leaves not known as folders added to the playlists known, after
    /// them, as a tree shows one tab at a time. Whether any was new.
    pub fn saw_tree(&mut self, source: Source, tree: &Item) -> bool {
        let folders = self.folders.get(source.name());
        let known = self.playlists.entry(source.name().into()).or_default();
        let within = self.within.entry(source.name().into()).or_default();
        let mut new = false;
        for (path, leaf) in tree.leaves() {
            let name = leaf.name.trim();
            let folder = folders.is_some_and(|f| f.iter().any(|k| same_name(k, name)));
            if folder {
                continue;
            }
            if !known.iter().any(|k| same_name(k, name)) {
                known.push(name.into());
                new = true;
            }
            if !within.contains_key(name) {
                within.insert(name.into(), path);
            }
        }
        new
    }

    /// `source`'s playlists, each with the folders it is in, and its
    /// folders, exactly as a survey found them: lists of playlists no
    /// longer there are let go.
    pub fn surveyed(
        &mut self,
        source: Source,
        playlists: Vec<(Vec<String>, String)>,
        folders: Vec<String>,
    ) {
        if let Some(lists) = self.lists.get_mut(source.name()) {
            lists.retain(|p, _| playlists.iter().any(|(_, n)| same_name(n, p)));
        }
        let names = playlists.iter().map(|(_, n)| n.clone()).collect();
        self.playlists.insert(source.name().into(), names);
        let within = playlists.into_iter().map(|(w, n)| (n, w)).collect();
        self.within.insert(source.name().into(), within);
        self.folders.insert(source.name().into(), folders);
    }

    /// The way to `source`'s `playlist` from its source's item: the
    /// folders it is in, as last seen, then its name as seen; its name
    /// alone when it was not.
    pub fn path(&self, source: Source, playlist: &str) -> Vec<String> {
        let seen = self
            .within
            .get(source.name())
            .and_then(|w| w.iter().find(|(n, _)| same_name(n, playlist)));
        match seen {
            Some((name, within)) => within.iter().chain([name]).cloned().collect(),
            None => vec![playlist.trim().to_string()],
        }
    }

    /// `source`'s `playlist` read as `rows` at `read_ms`.
    pub fn read(&mut self, source: Source, playlist: &str, rows: Vec<Row>, read_ms: u64) {
        let lists = self.lists.entry(source.name().into()).or_default();
        let name = lists
            .keys()
            .find(|k| same_name(k, playlist))
            .cloned()
            .unwrap_or_else(|| playlist.trim().to_string());
        lists.insert(name, Listing { rows, read_ms });
    }

    /// `source`'s `playlist` as last read; none when it never was, or empty.
    pub fn kept(&self, source: Source, playlist: &str) -> Option<&Listing> {
        let lists = self.lists.get(source.name())?;
        let (_, l) = lists.iter().find(|(k, _)| same_name(k, playlist))?;
        Some(l).filter(|l| !l.rows.is_empty())
    }

    /// Every row, with its target: by source, playlist, then row.
    fn rows(&self) -> impl Iterator<Item = Found> + '_ {
        self.lists.iter().flat_map(|(source, lists)| {
            let source = [Source::Spotify, Source::Tidal]
                .into_iter()
                .find(|s| s.name() == source);
            lists.iter().flat_map(move |(playlist, l)| {
                l.rows.iter().filter_map(move |r| {
                    Some(Found {
                        target: Target {
                            source: source?,
                            playlist: playlist.clone(),
                            song: r.title.clone(),
                        },
                        row: r.clone(),
                    })
                })
            })
        })
    }

    /// The rows whose artist and title hold every word of `query`, case
    /// aside.
    pub fn find(&self, query: &str) -> Vec<Found> {
        let words: Vec<String> = query.split_whitespace().map(str::to_lowercase).collect();
        self.rows()
            .filter(|f| {
                let text = format!("{} {}", f.row.artist, f.row.title).to_lowercase();
                words.iter().all(|w| text.contains(w.as_str()))
            })
            .collect()
    }

    /// The rows that are the song `title` by `artists`: where it can be
    /// loaded from.
    pub fn locate(&self, title: &str, artists: &[String]) -> Vec<Found> {
        self.rows()
            .filter(|f| same_song(&f.row.title, &f.row.artist, title, artists))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use std::{env, process};

    use super::*;
    use crate::deck::tree::Openness;
    use crate::rekordbox::scenario::fake_keys::row;

    fn item(name: &str, openness: Openness, children: Vec<Item>) -> Item {
        Item {
            at: 0,
            vtable: 0,
            name: name.into(),
            y: 0,
            height: 15,
            total: 15,
            uid: 0,
            flags: 2,
            openness,
            children,
        }
    }

    fn tab(name: &str, playlists: &[&str]) -> Item {
        let leaves = playlists
            .iter()
            .map(|p| item(p, Openness::Default, vec![]))
            .collect();
        item(
            "Spotify",
            Openness::Open,
            vec![item(name, Openness::Open, leaves)],
        )
    }

    /// **A tree's playlists are added after those known**, one tab and
    /// then the other; a survey's replace them, letting go of lists gone,
    /// and the folders it found are no playlists after.
    #[test]
    fn playlists_are_gathered_from_each_tab() {
        let mut inv = Inventory::default();
        assert!(inv.saw_tree(
            Source::Spotify,
            &tab("Your Library", &["Liked Songs", "NYE 2027 "])
        ));
        assert!(!inv.saw_tree(Source::Spotify, &tab("Your Library", &["nye 2027"])));
        assert!(inv.saw_tree(Source::Spotify, &tab("Made to DJ", &["R&B"])));
        assert_eq!(inv.playlists["Spotify"], ["Liked Songs", "NYE 2027", "R&B"]);
        assert_eq!(inv.path(Source::Spotify, "r&b"), ["Made to DJ", "R&B"]);
        assert_eq!(inv.path(Source::Tidal, "Unseen "), ["Unseen"]);
        inv.read(Source::Spotify, "R&B", vec![row("Pony", "Ginuwine")], 1);
        inv.read(
            Source::Spotify,
            "Liked Songs",
            vec![row("Alright", "Junerule")],
            2,
        );
        let lib = vec!["Your Library".to_string()];
        inv.surveyed(
            Source::Spotify,
            vec![(lib, "Liked Songs".into())],
            vec!["Mixes".into()],
        );
        assert_eq!(inv.playlists["Spotify"], ["Liked Songs"]);
        assert_eq!(inv.path(Source::Spotify, "R&B"), ["R&B"]);
        assert_eq!(
            inv.path(Source::Spotify, "Liked Songs"),
            ["Your Library", "Liked Songs"]
        );
        assert_eq!(
            inv.lists["Spotify"].keys().collect::<Vec<_>>(),
            ["Liked Songs"]
        );
        assert!(!inv.saw_tree(Source::Spotify, &tab("Your Library", &["mixes"])));
        assert_eq!(inv.playlists["Spotify"], ["Liked Songs"]);
    }

    /// **A row is found by the words of its artist and title, or located
    /// as a song**, each with the target that loads it; a list read again
    /// replaces the one before under the name it was first read by.
    #[test]
    fn rows_are_found_with_their_targets() {
        let mut inv = Inventory::default();
        inv.read(
            Source::Spotify,
            "NYE 2027",
            vec![
                row("Love Without Tragedy", "Rihanna"),
                row("The Pact", "Anyma"),
            ],
            1,
        );
        inv.read(Source::Tidal, "NYE Next", vec![row("Voices", "Anyma")], 2);
        inv.read(
            Source::Spotify,
            "nye 2027 ",
            vec![row("The Pact", "Anyma")],
            3,
        );
        let found: Vec<String> = inv
            .find("anyma")
            .iter()
            .map(|f| f.target.to_string())
            .collect();
        assert_eq!(
            found,
            ["Spotify/NYE 2027/The Pact", "TIDAL/NYE Next/Voices"]
        );
        let kept = |p: &str| inv.kept(Source::Spotify, p).map(|l| l.rows.len());
        assert_eq!([kept("NYE 2027 "), kept("NYE Next")], [Some(1), None]);
        assert_eq!(inv.find("pact anyma").len(), 1);
        assert!(inv.find("rihanna").is_empty());
        let at = inv.locate("Voices", &["Anyma".into()]);
        assert_eq!(at[0].target.to_string(), "TIDAL/NYE Next/Voices");
        let path = env::temp_dir().join(format!("zenj-inventory-{}.json", process::id()));
        inv.save(&path).unwrap();
        assert_eq!(Inventory::load(&path), Ok(inv));
        fs::remove_file(&path).unwrap();
        let none = path.with_extension("none");
        assert_eq!(Inventory::load(&none), Ok(Inventory::default()));
    }
}
