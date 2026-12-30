//! What people know and want of the night's songs: the knowledge base's
//! `songs.yaml`, a line per song, written by hand. It says whose a song is
//! and its priority, which leans the shortlist (`brain::shortlist`) and is
//! said in the question; and the facts `zenj ascent` works into the ranking
//! and the song's card ([`super::place`]). A field it does not name is
//! refused, so a mistyped one is found when it is read. What is measured of a
//! song is not here but in `studied.json` ([`super::studied`]).

use std::collections::HashSet;
use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::card::Voice;
use crate::music::Camelot;

/// The file's name in the knowledge base.
pub const FILE: &str = "songs.yaml";

/// How much a song is wanted beyond its place in the ranking.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Priority {
    #[default]
    Normal,
    /// Leans the picks toward it.
    High,
    /// Never mixed; the ranking keeps its place, so no other rank moves.
    Never,
}

/// What a song is besides its stage of the night.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Deserialize)]
pub enum Flavour {
    /// Vietnamese pop, whatever stage its remix belongs in.
    #[serde(rename = "v-pop")]
    VPop,
    /// A slow song, whatever stage it is ranked in: it comes among the R&B
    /// of a calm hour, one at a time ([`super::ballads`]).
    #[serde(rename = "ballad")]
    Ballad,
}

/// One song's line.
#[derive(Debug, Clone, Default, PartialEq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct Song {
    /// `Artist, Artist – Title`, as the ranking writes it.
    pub song: String,
    /// Its Spotify track id.
    #[serde(default)]
    pub id: Option<String>,
    /// The stage it is placed in; none for a song that keeps the place the
    /// ranking has it at.
    #[serde(default)]
    pub stage: Option<String>,
    #[serde(default)]
    pub bpm: Option<f32>,
    /// Its key on the Camelot wheel, `8A`.
    #[serde(default)]
    pub key: Option<String>,
    #[serde(default)]
    pub energy: Option<f32>,
    #[serde(default)]
    pub voice: Option<Voice>,
    #[serde(default)]
    pub singalong: bool,
    /// Whose song it is, as the config names people.
    #[serde(default, rename = "for")]
    pub people: Vec<String>,
    #[serde(default)]
    pub priority: Priority,
    #[serde(default)]
    pub flavour: Option<Flavour>,
    /// What Zen should know when it chooses.
    #[serde(default)]
    pub notes: Option<String>,
}

impl Song {
    pub fn camelot(&self) -> Option<Camelot> {
        self.key.as_deref().and_then(Camelot::parse)
    }

    /// Whose it is, as a sentence names them: `Yen`, `John and Yen`.
    pub fn whose(&self) -> String {
        names(&self.people)
    }

    fn check(&self) -> Result<(), String> {
        let bad = |what: String| Err(format!("{FILE}: {}: {what}", self.song));
        if !self.song.contains(" – ") {
            return bad("not `Artist – Title`".into());
        }
        if let Some(k) = self.key.as_deref().filter(|k| Camelot::parse(k).is_none()) {
            return bad(format!("{k} is no key"));
        }
        if self.energy.is_some_and(|e| !(0.0..=1.0).contains(&e)) {
            return bad("its energy is not from 0 to 1".into());
        }
        if self.bpm.is_some_and(|b| !(40.0..=220.0).contains(&b)) {
            return bad("its tempo is not from 40 to 220 BPM".into());
        }
        Ok(())
    }
}

/// `people` as a sentence names them, each with a capital.
pub fn names(people: &[String]) -> String {
    people
        .iter()
        .map(|p| {
            let mut c = p.chars();
            c.next()
                .map(|f| f.to_uppercase().chain(c).collect::<String>())
                .unwrap_or_default()
        })
        .collect::<Vec<_>>()
        .join(" and ")
}

/// The songs of `yaml`, each named once.
pub fn parse(yaml: &str) -> Result<Vec<Song>, String> {
    let songs: Vec<Song> = serde_yaml::from_str(yaml).map_err(|e| format!("{FILE}: {e}"))?;
    let mut seen = HashSet::new();
    for s in &songs {
        s.check()?;
        if !seen.insert(s.song.as_str()) {
            return Err(format!("{FILE}: {} is named twice", s.song));
        }
    }
    Ok(songs)
}

/// The songs of the knowledge base at `dir`.
pub fn load(dir: &Path) -> Result<Vec<Song>, String> {
    let path = dir.join(FILE);
    parse(&fs::read_to_string(&path).map_err(|e| format!("{}: {e}", path.display()))?)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A line is read whole, and what it leaves out is unknown.**
    #[test]
    fn a_line_is_read_whole() {
        let songs = parse(
            "- {song: \"A, B – C\", id: x1, stage: hip hop, bpm: 104.5, key: 11A, energy: 0.75, voice: vocal, singalong: true, for: [yen, john], priority: high, flavour: v-pop, notes: \"Loud.\"}\n\
             - {song: \"D – E\"}\n",
        )
        .unwrap();
        assert_eq!(
            songs[0],
            Song {
                song: "A, B – C".into(),
                id: Some("x1".into()),
                stage: Some("hip hop".into()),
                bpm: Some(104.5),
                key: Some("11A".into()),
                energy: Some(0.75),
                voice: Some(Voice::Vocal),
                singalong: true,
                people: vec!["yen".into(), "john".into()],
                flavour: Some(Flavour::VPop),
                priority: Priority::High,
                notes: Some("Loud.".into()),
            }
        );
        assert_eq!(songs[0].whose(), "Yen and John");
        assert_eq!(songs[1].priority, Priority::Normal);
        assert_eq!((songs[1].bpm, songs[1].voice), (None, None));
    }

    /// **A mistake is refused, naming the song**: a field mistyped, a key
    /// or an energy that is none, a song without a title, one named twice.
    #[test]
    fn a_mistake_is_refused() {
        assert!(parse("- {song: \"A – B\", prority: high}").is_err());
        let err = |y: &str| parse(y).unwrap_err();
        assert_eq!(
            err("- {song: \"A – B\", key: 14C}"),
            "songs.yaml: A – B: 14C is no key"
        );
        assert_eq!(
            err("- {song: \"A – B\", energy: 7}"),
            "songs.yaml: A – B: its energy is not from 0 to 1"
        );
        assert_eq!(
            err("- {song: \"A – B\", bpm: 12}"),
            "songs.yaml: A – B: its tempo is not from 40 to 220 BPM"
        );
        assert_eq!(
            err("- {song: \"A\"}"),
            "songs.yaml: A: not `Artist – Title`"
        );
        assert_eq!(
            err("- {song: \"A – B\"}\n- {song: \"A – B\"}"),
            "songs.yaml: A – B is named twice"
        );
    }
}
