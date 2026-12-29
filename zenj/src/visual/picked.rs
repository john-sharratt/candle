//! The scenes picked for a song (§8): one for each of its parts, by name, and
//! whether its screens go black before its drop. Zen picks them
//! ([`crate::screens::asking`]): for the songs of the ranking ahead of the
//! night, kept in `kb/nye/picked.json` by the ranking's own names, and for a
//! song the night brings in as it is loaded. A song with none has the screens
//! choose as they go ([`crate::screens::choose`]).

use std::collections::{BTreeMap, HashMap};
use std::fs;
use std::path::Path;
use std::sync::{Mutex, PoisonError};

use serde::{Deserialize, Serialize};

use crate::ascent::Ranking;
use crate::music::{PhraseKind, Profile, TrackId};

/// The file of the songs picked for ahead of the night, in the knowledge base.
pub const FILE: &str = "picked.json";

/// A part of a song as a scene is picked for it.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Part {
    /// Its start and its end.
    Edges,
    Verse,
    Build,
    Chorus,
    /// Its high point.
    High,
    Breakdown,
}

impl Part {
    /// The part a section of `kind` is, of the song's high point or not.
    pub fn of(kind: PhraseKind, high: bool) -> Part {
        match kind {
            PhraseKind::Chorus if high => Part::High,
            PhraseKind::Chorus => Part::Chorus,
            PhraseKind::Intro | PhraseKind::Outro => Part::Edges,
            PhraseKind::Bridge => Part::Verse,
            PhraseKind::Up => Part::Build,
            PhraseKind::Down => Part::Breakdown,
        }
    }

    /// What it is called, to Zen and in the answer.
    pub fn name(self) -> &'static str {
        match self {
            Part::Edges => "edges",
            Part::Verse => "verse",
            Part::Build => "build",
            Part::Chorus => "chorus",
            Part::High => "high",
            Part::Breakdown => "breakdown",
        }
    }
}

/// What is picked for one song.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Picked {
    /// The scene of each part, by its name in the scenes' list.
    pub scenes: BTreeMap<Part, String>,
    /// Whether the screens go black in the pause before its drop.
    pub black: bool,
    /// Why, in Zen's words.
    pub why: String,
}

/// The songs picked for: ahead of the night, and since.
#[derive(Default)]
pub struct Picks {
    ranking: Option<Ranking>,
    ahead: BTreeMap<String, Picked>,
    since: Mutex<HashMap<TrackId, Picked>>,
}

impl Picks {
    /// Those of the knowledge base in `dir`, named `kb` in the repository.
    pub fn load(dir: &Path, kb: &str) -> Result<Picks, String> {
        let at = dir.join(FILE);
        let said = |e: &dyn std::fmt::Display| format!("{}: {e}", at.display());
        let text = fs::read_to_string(&at).map_err(|e| said(&e))?;
        Ok(Picks {
            ranking: Some(Ranking::load(dir, kb)?),
            ahead: serde_json::from_str(&text).map_err(|e| said(&e))?,
            since: Mutex::default(),
        })
    }

    /// What is picked for `p`, whichever service's recording it is.
    pub fn of(&self, p: &Profile) -> Option<Picked> {
        let since = self.since.lock().unwrap_or_else(PoisonError::into_inner);
        if let Some(found) = since.get(&p.id) {
            return Some(found.clone());
        }
        let r = self.ranking.as_ref()?;
        self.ahead.get(&r.get(r.rank_of(p)?)?.song).cloned()
    }

    /// How many songs each scene is picked for.
    pub fn used(&self) -> HashMap<String, u32> {
        let since = self.since.lock().unwrap_or_else(PoisonError::into_inner);
        let mut out = HashMap::new();
        for p in self.ahead.values().chain(since.values()) {
            for name in p.scenes.values() {
                *out.entry(name.clone()).or_default() += 1;
            }
        }
        out
    }

    /// `picked` for the track `id`.
    pub fn put(&self, id: TrackId, picked: Picked) {
        let mut since = self.since.lock().unwrap_or_else(PoisonError::into_inner);
        since.insert(id, picked);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    /// **A chorus of the high point is a part of its own**, and a song's start
    /// and end are one.
    #[test]
    fn a_section_is_a_part() {
        let of = |kind| Part::of(kind, true).name();
        assert_eq!(of(PhraseKind::Chorus), "high");
        assert_eq!(Part::of(PhraseKind::Chorus, false).name(), "chorus");
        assert_eq!(of(PhraseKind::Intro), of(PhraseKind::Outro));
        assert_eq!(of(PhraseKind::Up), "build");
    }

    /// **What is picked is kept as the parts' own names.**
    #[test]
    fn a_pick_is_written_by_its_parts_names() {
        let p = Picked {
            scenes: [(Part::High, "p/F/a.milk".to_string())].into(),
            black: true,
            why: "w".into(),
        };
        let text = r#"{"scenes":{"high":"p/F/a.milk"},"black":true,"why":"w"}"#;
        assert_eq!(serde_json::to_string(&p).unwrap(), text);
        assert_eq!(serde_json::from_str::<Picked>(text).unwrap(), p);
        let picks = Picks::default();
        let song = club("a", 120.0, "8A", 1.0);
        assert_eq!(picks.of(&song), None);
        picks.put(song.id.clone(), p.clone());
        assert_eq!(picks.of(&song), Some(p.clone()));
        let picks = Picks {
            ahead: [("a song".to_string(), p.clone())].into(),
            ..picks
        };
        assert_eq!(picks.used(), [("p/F/a.milk".to_string(), 2)].into());
    }
}
