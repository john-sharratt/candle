//! The ranking as ZenJ reads it: `ranking.md`'s lines — each rank's song and
//! stage — joined with each rank's card (`cards/NNN-*.md`) and the facts on
//! it. A library track is found in it by its first artist and its title, as
//! the ranking names them: its exact title first, since the ranking may hold
//! two mixes of a song at two ranks (*Silence*, an EDM remix at #169 and the
//! trance original at #274); else its title stripped of what services dress
//! it in, so the same song from any service is one rank — the first that
//! names it.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::card::{facts, Voice};
use crate::library::matching::normal;
use crate::music::{Camelot, Profile};

/// One ranked track.
#[derive(Debug, Clone, PartialEq)]
pub struct Ranked {
    pub rank: u32,
    /// `Artist, Artist – Title`, as the ranking writes it.
    pub song: String,
    /// Its stage of the night, `trance / techno`.
    pub stage: String,
    pub bpm: Option<f32>,
    pub key: Option<Camelot>,
    pub energy: Option<f32>,
    pub voice: Voice,
    /// How many published NYE sets played it.
    pub sets: u32,
    /// Its card's path in the repository, `zenj/kb/nye/cards/249-….md`.
    pub card: String,
}

/// The night's ranking, rank 1 first.
#[derive(Debug, Clone, Default)]
pub struct Ranking {
    tracks: Vec<Ranked>,
    /// Each rank by its first artist and exact title.
    by_title: HashMap<String, u32>,
    /// Each song's first rank by its first artist and normal title.
    by_name: HashMap<String, u32>,
    /// The knowledge base's path in the repository, `zenj/kb/nye`.
    pub kb: String,
}

/// The artists a song names, lowercased, split where the ranking joins them.
pub fn artists_of(song: &str) -> Vec<String> {
    let artists = song.split(" – ").next().unwrap_or("").to_lowercase();
    let mut out = vec![artists];
    for sep in [", ", " & ", " vs. ", " vs "] {
        out = out
            .iter()
            .flat_map(|a| a.split(sep).map(str::to_string).collect::<Vec<_>>())
            .collect();
    }
    out
}

/// `s` as its letters and digits, lowercased.
fn letters(s: &str) -> String {
    s.to_lowercase()
        .chars()
        .filter(|c| c.is_alphanumeric())
        .collect()
}

/// The first of the artists `artists` names, as letters and digits.
fn first(artists: &str) -> String {
    artists_of(artists)
        .first()
        .map(|a| letters(a))
        .unwrap_or_default()
}

/// The name a song is found by: its first artist and its normal title, as
/// letters and digits.
fn name(first_artist: &str, title: &str) -> String {
    format!("{}|{}", first(first_artist), letters(&normal(title)))
}

/// The name one mix of a song is found by: its first artist and its whole
/// title, as letters and digits.
fn exact(first_artist: &str, title: &str) -> String {
    format!("{}|{}", first(first_artist), letters(title))
}

impl Ranking {
    /// The ranking from `ranking_md` and each rank's card as `(path, text)`,
    /// the knowledge base being at `kb` in the repository.
    pub fn parse(
        kb: &str,
        ranking_md: &str,
        cards: &[(String, String)],
    ) -> Result<Ranking, String> {
        let card_of: HashMap<u32, &(String, String)> = cards
            .iter()
            .filter_map(|c| {
                let file = c.0.rsplit('/').next()?;
                Some((file.get(..3)?.parse().ok()?, c))
            })
            .collect();
        let mut r = Ranking {
            kb: kb.to_string(),
            ..Ranking::default()
        };
        for line in ranking_md.lines() {
            let Some((n, rest)) = line.split_once(". ") else {
                continue;
            };
            let Ok(rank) = n.parse::<u32>() else { continue };
            if rank as usize != r.tracks.len() + 1 {
                return Err(format!("ranking.md: #{rank} out of order"));
            }
            let (song, stage) = rest
                .rsplit_once(" (")
                .and_then(|(s, st)| Some((s, st.strip_suffix(')')?)))
                .ok_or_else(|| format!("ranking.md: #{rank} names no stage"))?;
            let (path, text) = card_of
                .get(&rank)
                .ok_or_else(|| format!("#{rank} has no card"))?;
            let f = facts(text);
            let title = song.split_once(" – ").map_or(song, |(_, t)| t);
            r.by_name.entry(name(song, title)).or_insert(rank);
            r.by_title.entry(exact(song, title)).or_insert(rank);
            r.tracks.push(Ranked {
                rank,
                song: song.to_string(),
                stage: stage.to_string(),
                bpm: f.bpm,
                key: f.key,
                energy: f.energy,
                voice: f.voice,
                sets: f.sets,
                card: path.clone(),
            });
        }
        if r.tracks.is_empty() {
            return Err("ranking.md ranks nothing".into());
        }
        Ok(r)
    }

    /// The ranking in the knowledge base at `dir`, which is at `kb` in the
    /// repository.
    pub fn load(dir: &Path, kb: &str) -> Result<Ranking, String> {
        let read = |p: &Path| fs::read_to_string(p).map_err(|e| format!("{}: {e}", p.display()));
        let md = read(&dir.join("ranking.md"))?;
        let cards_dir = dir.join("cards");
        let mut cards = Vec::new();
        for e in fs::read_dir(&cards_dir).map_err(|e| format!("{}: {e}", cards_dir.display()))? {
            let e = e.map_err(|e| e.to_string())?;
            let file = e.file_name().to_string_lossy().to_string();
            if file.ends_with(".md") {
                cards.push((format!("{kb}/cards/{file}"), read(&e.path())?));
            }
        }
        Ranking::parse(kb, &md, &cards)
    }

    pub fn len(&self) -> u32 {
        self.tracks.len() as u32
    }

    pub fn is_empty(&self) -> bool {
        self.tracks.is_empty()
    }

    pub fn get(&self, rank: u32) -> Option<&Ranked> {
        self.tracks.get((rank as usize).checked_sub(1)?)
    }

    pub fn tracks(&self) -> &[Ranked] {
        &self.tracks
    }

    /// `p`'s rank, when the ranking names its song: the rank of its mix,
    /// else the song's first.
    pub fn rank_of(&self, p: &Profile) -> Option<u32> {
        let first = p.artists.first()?;
        self.by_title
            .get(&exact(first, &p.title))
            .or_else(|| self.by_name.get(&name(first, &p.title)))
            .copied()
    }

    /// A path of the knowledge base in the repository.
    pub fn path(&self, file: &str) -> String {
        format!("{}/{file}", self.kb)
    }
}

#[cfg(test)]
pub mod fixture {
    use super::*;

    /// The knowledge base checked in beside ZenJ.
    pub fn nye() -> Ranking {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb").join("nye");
        Ranking::load(&dir, "zenj/kb/nye").unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::nye;
    use super::*;
    use crate::music::track::fixture::club;

    /// **The checked-in ranking reads whole**: every rank in order, with
    /// its card and the facts on it.
    #[test]
    fn the_checked_in_ranking_reads_whole() {
        let r = nye();
        assert_eq!(r.len(), 307);
        assert_eq!(
            r.get(249),
            Some(&Ranked {
                rank: 249,
                song: "Armin van Buuren – Shivers".into(),
                stage: "trance / techno".into(),
                bpm: Some(135.0),
                key: Camelot::parse("3B"),
                energy: Some(0.8),
                voice: Voice::Vocal,
                sets: 1,
                card: "zenj/kb/nye/cards/249-armin-van-buuren-shivers.md".into(),
            })
        );
        assert_eq!(r.get(1).map(|t| t.stage.as_str()), Some("r&b / soul"));
        assert_eq!(r.get(308), None);
        assert_eq!(r.get(0), None);
    }

    /// **A library track is found by its first artist and title**, however
    /// its title is dressed: brackets and a ` - ` suffix aside.
    #[test]
    fn a_track_is_found_by_its_first_artist_and_title() {
        let r = nye();
        let mut t = club("x", 136.0, "10A", 0.85);
        t.artists = vec!["Ferry Corsten".into(), "Armin van Buuren".into()];
        t.title = "Brute".into();
        assert_eq!(r.rank_of(&t), Some(237));
        t.artists = vec!["Above & Beyond".into(), "Zoë Johnston".into()];
        t.title = "Quicksand (Don't Go)".into();
        assert_eq!(r.rank_of(&t), Some(240));
        t.artists = vec!["Avicii".into()];
        t.title = "Levels - Original Version".into();
        assert_eq!(r.rank_of(&t), Some(107));
        t.title = "Levels".into();
        assert_eq!(r.rank_of(&t), Some(142), "each mix at its own rank");
        t.title = "Levels (Radio Edit)".into();
        assert_eq!(
            r.rank_of(&t),
            Some(107),
            "another mix: the song's first rank"
        );
        t.artists = vec!["Delerium".into()];
        t.title = "Silence".into();
        assert_eq!(r.rank_of(&t), Some(274));
        t.title = "Silence - Niels van Gogh vs Thomas Gold Remix [Radio Edit]".into();
        assert_eq!(r.rank_of(&t), Some(169));
        t.title = "Not A Song".into();
        assert_eq!(r.rank_of(&t), None);
    }

    #[test]
    fn a_songs_artists_are_split_as_the_ranking_joins_them() {
        assert_eq!(
            artists_of("Above & Beyond, Zoë Johnston – Carry Me Home"),
            ["above", "beyond", "zoë johnston"]
        );
        assert_eq!(artists_of("W&W – Impact"), ["w&w"]);
        assert_eq!(artists_of("A vs. B – C"), ["a", "b"]);
    }
}
