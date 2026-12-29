//! The ranking as ZenJ reads it: `ranking.md`'s lines — each rank's song and
//! stage — joined with each rank's card (`cards/NNN-*.md`) and the facts on
//! it. A library track is found in it by its Spotify id where `songs.yaml`
//! names the track a song is played as; else by its first artist and its
//! title, as the ranking names them: its exact title first, since the ranking
//! may hold two mixes of a song at two ranks (*Silence*, an EDM remix and the
//! trance original); else its title stripped of what services dress it in, so
//! the same song from any service is one rank — the first that names it.
//! Whose song it is and its priority are `songs.yaml`'s.

use std::collections::HashMap;
use std::fs;
use std::path::Path;

use super::agree::stretches;
use super::card::{facts, Voice};
use super::shape::Shape;
use super::songs::{self, Flavour, Priority, Song};
use super::studied::{self, Studied};
use crate::library::matching::{normal, LENGTH_SLACK_MS};
use crate::music::{Camelot, Profile, Sound};

/// The playlist holding every ranked song, as rekordbox's browser lists it.
pub const PLAYLIST: &str = "NYE Ascent";

/// How long a song is sung in all to be a vocal, its card not saying: less
/// may be a hook or a sample over an instrumental.
pub const VOCAL_MS: u32 = 45_000;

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
    /// Whose song it is, as the config names people.
    pub people: Vec<String>,
    pub priority: Priority,
    pub flavour: Option<Flavour>,
}

impl Ranked {
    /// Whether it is R&B or hip hop; a ballad is neither, wherever it is
    /// ranked.
    pub fn urban(&self) -> bool {
        !self.ballad() && matches!(self.stage.as_str(), "r&b / soul" | "hip hop")
    }

    pub fn ballad(&self) -> bool {
        self.flavour == Some(Flavour::Ballad)
    }
}

/// The night's ranking, rank 1 first.
#[derive(Debug, Clone, Default)]
pub struct Ranking {
    tracks: Vec<Ranked>,
    shape: Shape,
    /// Each rank by the Spotify track `songs.yaml` says is played there, or
    /// that was studied for it.
    by_id: HashMap<String, u32>,
    /// Each rank by its first artist and exact title.
    by_title: HashMap<String, u32>,
    /// Each song's first rank by its first artist and normal title.
    by_name: HashMap<String, u32>,
    /// By rank, the length in milliseconds of the recording studied and the
    /// stretches it is sung ([`stretches`]).
    sung: HashMap<u32, (u64, Vec<(u32, u32)>)>,
    /// By rank, that length and what the recording sounds like.
    sounds: HashMap<u32, (u64, Sound)>,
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
    /// the knowledge base being at `kb` in the repository, with what people
    /// want of `songs`, each of which it must rank.
    pub fn parse(
        kb: &str,
        ranking_md: &str,
        cards: &[(String, String)],
        songs: &[Song],
    ) -> Result<Ranking, String> {
        let wanted: HashMap<&str, &Song> = songs.iter().map(|s| (s.song.as_str(), s)).collect();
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
            let want = wanted.get(song);
            if let Some(id) = want.and_then(|s| s.id.clone()) {
                r.by_id.entry(id).or_insert(rank);
            }
            r.tracks.push(Ranked {
                people: want.map(|s| s.people.clone()).unwrap_or_default(),
                priority: want.map(|s| s.priority).unwrap_or_default(),
                flavour: want.and_then(|s| s.flavour),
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
        if let Some(s) = songs
            .iter()
            .find(|s| !r.tracks.iter().any(|t| t.song == s.song))
        {
            return Err(format!(
                "ranking.md does not rank {}, which songs.yaml names: run `zenj ascent`",
                s.song
            ));
        }
        r.shape = Shape::of(&r.tracks)?;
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
        let mut r = Ranking::parse(kb, &md, &cards, &songs::load(dir)?)?;
        r.hear(&studied::load(dir)?);
        Ok(r)
    }

    /// Which track each ranked song is, when it is sung, and that it is a
    /// vocal where its card does not say, from what was `studied` of it.
    fn hear(&mut self, studied: &[Studied]) {
        let of: HashMap<&str, &Studied> = studied.iter().map(|s| (s.song.as_str(), s)).collect();
        for t in &mut self.tracks {
            let Some(s) = of.get(t.song.as_str()) else {
                continue;
            };
            if let Some(id) = &s.id {
                self.by_id.entry(id.clone()).or_insert(t.rank);
            }
            let (Some(length), sung) = (s.length_ms, stretches(s)) else {
                continue;
            };
            let sings: u32 = sung.iter().map(|&(from, to)| to - from).sum();
            if t.voice == Voice::Unknown && sings >= VOCAL_MS {
                t.voice = Voice::Vocal;
            }
            if !sung.is_empty() {
                self.sung.insert(t.rank, (length, sung));
            }
            if let Some(m) = &s.analysis {
                self.sounds.insert(t.rank, (length, m.levels.sound()));
            }
        }
    }

    /// What `p` sounds like, bar by bar, its voice aside: its ranked song,
    /// when the recording studied is as long as `p`.
    pub fn sound(&self, p: &Profile) -> Option<&Sound> {
        let (length, sound) = self.sounds.get(&self.rank_of(p)?)?;
        (length.abs_diff(p.duration_ms) <= LENGTH_SLACK_MS).then_some(sound)
    }

    /// The stretches `p` is sung, in milliseconds: its ranked song's, when
    /// the recording studied is as long as `p`. None when it is not ranked,
    /// is another edit, or nobody is known to sing in it.
    pub fn sung(&self, p: &Profile) -> Option<&[(u32, u32)]> {
        let (length, sung) = self.sung.get(&self.rank_of(p)?)?;
        (length.abs_diff(p.duration_ms) <= LENGTH_SLACK_MS).then_some(sung)
    }

    /// The night's shape in its ranks.
    pub fn shape(&self) -> &Shape {
        &self.shape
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

    /// `p`'s rank: the one its Spotify track is played at, else, when
    /// the ranking names its song, the rank of its mix, else the song's
    /// first.
    pub fn rank_of(&self, p: &Profile) -> Option<u32> {
        let given = p.spotify_id.as_ref().and_then(|id| self.by_id.get(id));
        given
            .copied()
            .or_else(|| self.rank_named(p.artists.first()?, &p.title))
    }

    /// The rank of `title` by `first`, its first artist: of its mix, else of
    /// the song's first.
    pub fn rank_named(&self, first: &str, title: &str) -> Option<u32> {
        self.rank_titled(first, title)
            .or_else(|| self.by_name.get(&name(first, title)).copied())
    }

    /// The rank of the very mix `title` names, by `first`.
    pub fn rank_titled(&self, first: &str, title: &str) -> Option<u32> {
        self.by_title.get(&exact(first, title)).copied()
    }

    /// Every mix the ranking has of the song `title` by `first`, in rank
    /// order.
    pub fn mixes(&self, first: &str, title: &str) -> impl Iterator<Item = &Ranked> {
        let wanted = name(first, title);
        self.tracks.iter().filter(move |t| {
            let title = t.song.split_once(" – ").map_or("", |(_, title)| title);
            name(&t.song, title) == wanted
        })
    }

    /// A path of the knowledge base in the repository.
    pub fn path(&self, file: &str) -> String {
        format!("{}/{file}", self.kb)
    }
}

#[cfg(test)]
pub mod fixture {
    use std::sync::OnceLock;

    use tempfile::TempDir;

    use super::*;
    use crate::ascent::place;

    /// The heading in `songs.yaml` the songs added last stand under.
    const ADDED: &str = "# A change of colour:";

    /// The knowledge base checked in beside ZenJ.
    pub fn live() -> Ranking {
        let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb").join("nye");
        Ranking::load(&dir, "zenj/kb/nye").unwrap()
    }

    /// The same without the songs added last, so that adding one there moves
    /// no rank a test names: 443 songs, worked out once from a copy.
    pub fn nye() -> Ranking {
        static COPY: OnceLock<TempDir> = OnceLock::new();
        let copy = COPY.get_or_init(|| {
            let from = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb").join("nye");
            let to = tempfile::tempdir().unwrap();
            fs::create_dir(to.path().join("cards")).unwrap();
            for e in fs::read_dir(from.join("cards")).unwrap() {
                let e = e.unwrap();
                fs::copy(e.path(), to.path().join("cards").join(e.file_name())).unwrap();
            }
            for f in ["ranking.md", "studied.json"] {
                fs::copy(from.join(f), to.path().join(f)).unwrap();
            }
            let songs = fs::read_to_string(from.join("songs.yaml")).unwrap();
            let (before, _) = songs.split_once(ADDED).unwrap();
            fs::write(to.path().join("songs.yaml"), before).unwrap();
            place::run(to.path()).unwrap();
            to
        });
        Ranking::load(copy.path(), "zenj/kb/nye").unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{live, nye};
    use super::*;
    use crate::music::track::fixture::club;

    /// **The checked-in ranking reads whole**: every rank in order, with
    /// its card and the facts on it.
    #[test]
    fn the_checked_in_ranking_reads_whole() {
        let r = nye();
        assert_eq!(r.len(), 443);
        assert_eq!(
            r.get(381),
            Some(&Ranked {
                rank: 381,
                song: "Armin van Buuren – Shivers".into(),
                stage: "trance / techno".into(),
                bpm: Some(135.0),
                key: Camelot::parse("1A"),
                energy: Some(0.8),
                voice: Voice::Vocal,
                sets: 1,
                card: "zenj/kb/nye/cards/381-armin-van-buuren-shivers.md".into(),
                flavour: None,
                people: Vec::new(),
                priority: Priority::Normal,
            })
        );
        assert_eq!(r.get(1).map(|t| t.stage.as_str()), Some("r&b / soul"));
        assert_eq!(r.get(444), None);
        assert_eq!(r.get(0), None);
        assert_eq!(
            *r.shape(),
            Shape {
                top: 443,
                doors: 112,
                midnight: 381,
                peak_lo: 370,
                end: 28,
                saved_from: 328,
            }
        );
        let adagio = r.get(416).unwrap();
        assert_eq!(adagio.song, "Tiësto – Adagio For Strings");
        assert_eq!(
            (&adagio.people[..], adagio.priority),
            (&["yen".to_string()][..], Priority::High)
        );
    }

    /// **A song its card says nothing of is a vocal when it is sung long
    /// enough**, and what a card does say stands.
    #[test]
    fn a_song_sung_long_enough_is_a_vocal() {
        let r = nye();
        let voice = |rank: u32| r.get(rank).map(|t| (t.song.as_str(), t.voice));
        assert_eq!(
            voice(290),
            Some(("Nicky Romero, NERVO – Like Home (Radio Edit)", Voice::Vocal))
        );
        let (song, said) = voice(355).unwrap();
        assert_eq!(
            (song, said),
            (
                "Mr. Sam vs. Fred Baker present As One – Forever Waiting",
                Voice::Instrumental
            )
        );
    }

    /// **The craft guide names the night's shape as it is measured**, since
    /// Zen reads the ranks there.
    #[test]
    fn the_craft_guide_names_the_shape() {
        let craft = include_str!("../../kb/nye/craft.md");
        let s = *live().shape();
        println!("{s:?}");
        for rank in [s.top, s.midnight, s.peak_lo, s.end] {
            assert!(craft.contains(&format!("#{rank}")), "#{rank}");
        }
    }

    /// **A library track is found by its first artist and title**, however
    /// its title is dressed: brackets and a ` - ` suffix aside.
    #[test]
    fn a_track_is_found_by_its_first_artist_and_title() {
        let r = nye();
        let mut t = club("x", 136.0, "10A", 0.85);
        t.artists = vec!["Ferry Corsten".into(), "Armin van Buuren".into()];
        t.title = "Brute".into();
        assert_eq!(r.rank_of(&t), Some(368));
        t.artists = vec!["Above & Beyond".into(), "Zoë Johnston".into()];
        t.title = "Quicksand (Don't Go)".into();
        assert_eq!(r.rank_of(&t), Some(371));
        t.artists = vec!["Avicii".into()];
        t.title = "Levels - Original Version".into();
        assert_eq!(r.rank_of(&t), Some(208));
        t.title = "Levels".into();
        assert_eq!(r.rank_of(&t), Some(252), "each mix at its own rank");
        t.title = "Levels (Radio Edit)".into();
        assert_eq!(
            r.rank_of(&t),
            Some(208),
            "another mix: the song's first rank"
        );
        t.artists = vec!["Delerium".into()];
        t.title = "Silence".into();
        assert_eq!(r.rank_of(&t), Some(408));
        t.title = "Silence - Niels van Gogh vs Thomas Gold Remix [Radio Edit]".into();
        assert_eq!(r.rank_of(&t), Some(288));
        t.title = "Not A Song".into();
        assert_eq!(r.rank_of(&t), None);
    }

    /// **A track `songs.yaml` names by its id has that song's rank, whatever
    /// it is titled**: a substitute stands where the song it replaces is
    /// ranked. The same title under another id is found by name alone.
    #[test]
    fn a_track_given_by_its_id_has_its_songs_rank() {
        let r = nye();
        let mut t = club("x", 128.0, "8A", 0.8);
        t.artists = vec!["Fatboy Slim".into()];
        t.title = "Star 69".into();
        assert_eq!(r.rank_of(&t), None);
        t.spotify_id = Some("42BBBnUhe01JGQjsE7nJ3g".into());
        assert_eq!(r.rank_of(&t), Some(351));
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
