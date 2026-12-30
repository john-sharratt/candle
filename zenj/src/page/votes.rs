//! The votes given on the page (§14.1), kept in `votes.json` in its folder.
//! The brain goes by them (`brain::votes`): it is told them as ZenJ starts and
//! at each change.

use std::fs;
use std::path::PathBuf;

use super::kept::write_whole;
use crate::brain::votes::Votes;

pub struct KeptVotes {
    path: PathBuf,
    all: Votes,
}

impl KeptVotes {
    /// The votes kept at `path`, none when there is no file yet; refused for
    /// one that does not read.
    pub fn open(path: PathBuf) -> Result<KeptVotes, String> {
        let all = match fs::read_to_string(&path) {
            Ok(text) => {
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?
            }
            Err(_) if !path.exists() => Votes::default(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        Ok(KeptVotes { path, all })
    }

    pub fn all(&self) -> &Votes {
        &self.all
    }

    /// `votes` in place of what was kept, once they are written.
    pub fn keep(&mut self, votes: Votes) -> Result<(), String> {
        let text = serde_json::to_string_pretty(&votes).map_err(|e| e.to_string())?;
        write_whole(&self.path, &text)?;
        self.all = votes;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::brain::votes::{Vote, Voted};
    use crate::music::TrackId;

    /// **A vote outlives ZenJ**: it is there when the file is opened again.
    #[test]
    fn a_vote_is_kept() {
        let folder = tempfile::tempdir().unwrap();
        let path = folder.path().join("votes.json");
        let mut kept = KeptVotes::open(path.clone()).unwrap();
        let mut votes = kept.all().clone();
        votes.give(Voted {
            track: TrackId("a".into()),
            title: "Sandstorm".into(),
            artist: "Darude".into(),
            vote: Vote::Down,
            by: "John".into(),
        });
        kept.keep(votes.clone()).unwrap();
        assert_eq!(KeptVotes::open(path.clone()).unwrap().all(), &votes);
        fs::write(&path, "{").unwrap();
        assert!(KeptVotes::open(path).is_err());
    }
}
