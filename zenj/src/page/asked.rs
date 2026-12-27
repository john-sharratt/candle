//! The songs asked for on the page (§14.1), kept in `requests.json` in its
//! folder: who asked for what, and what came of it. The brain places them;
//! this is the page's record, from which a ZenJ that starts again asks for
//! those still waiting.

use std::fs;
use std::path::PathBuf;

use chrono::{DateTime, Local, TimeDelta};
use serde::{Deserialize, Serialize};

use super::kept::write_whole;
use crate::brain::run::Hit;

/// How many songs one person may have waiting, so nobody has the night to
/// themselves.
pub const WAITING_EACH: usize = 3;

/// How long a request waits before it belongs to another night.
const NIGHT: TimeDelta = TimeDelta::hours(12);

/// The most kept, the oldest let go first.
const MOST: usize = 1_000;

/// What came of a request.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Came {
    Waiting,
    Played,
    Withdrawn,
}

/// One request.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    pub id: u64,
    pub track: String,
    pub title: String,
    pub artist: String,
    /// Who asked: the account, and the name shown.
    pub account: String,
    pub by: String,
    pub at: DateTime<Local>,
    pub came: Came,
}

pub struct Requests {
    path: PathBuf,
    all: Vec<Request>,
}

impl Requests {
    /// The requests kept at `path`, none when there is no file yet; refused
    /// for one that does not read.
    pub fn open(path: PathBuf) -> Result<Requests, String> {
        let all = match fs::read_to_string(&path) {
            Ok(text) => {
                serde_json::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?
            }
            Err(_) if !path.exists() => Vec::new(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        Ok(Requests { path, all })
    }

    fn save(&mut self) -> Result<(), String> {
        let over = self.all.len().saturating_sub(MOST);
        self.all.drain(..over);
        let text = serde_json::to_string_pretty(&self.all).map_err(|e| e.to_string())?;
        write_whole(&self.path, &text)
    }

    /// The requests waiting at `now`, oldest first.
    pub fn waiting(&self, now: DateTime<Local>) -> Vec<Request> {
        let waits = |r: &&Request| r.came == Came::Waiting && now - r.at < NIGHT;
        self.all.iter().filter(waits).cloned().collect()
    }

    /// Whether `account` may ask for `song` at `now`: why not, when it is
    /// asked for already or they have as many waiting as one person may.
    pub fn may(&self, account: &str, song: &Hit, now: DateTime<Local>) -> Result<(), String> {
        let waiting = self.waiting(now);
        if let Some(r) = waiting.iter().find(|r| r.track == song.id) {
            return Err(format!("{} is on its way: {} asked for it.", r.title, r.by));
        }
        if waiting.iter().filter(|r| r.account == account).count() >= WAITING_EACH {
            return Err(format!(
                "You have {WAITING_EACH} songs waiting: ask again once one has played."
            ));
        }
        Ok(())
    }

    /// `song` asked for by `by`, whose account is `account`.
    pub fn add(
        &mut self,
        account: &str,
        by: &str,
        song: &Hit,
        now: DateTime<Local>,
    ) -> Result<(), String> {
        self.all.push(Request {
            id: self.all.last().map_or(1, |r| r.id + 1),
            track: song.id.clone(),
            title: song.title.clone(),
            artist: song.artist.clone(),
            account: account.into(),
            by: by.into(),
            at: now,
            came: Came::Waiting,
        });
        self.save()
    }

    /// The request `id` while it waits.
    pub fn find(&self, id: u64, now: DateTime<Local>) -> Option<Request> {
        self.waiting(now).into_iter().find(|r| r.id == id)
    }

    /// Request `id` came to `came`.
    pub fn settle(&mut self, id: u64, came: Came) -> Result<(), String> {
        for r in self.all.iter_mut().filter(|r| r.id == id) {
            r.came = came;
        }
        self.save()
    }

    /// `track` is on air: its request, if one waits, has played.
    pub fn on_air(&mut self, track: &str, now: DateTime<Local>) -> Result<(), String> {
        match self.waiting(now).iter().find(|r| r.track == track) {
            Some(r) => self.settle(r.id, Came::Played),
            None => Ok(()),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn song(id: &str) -> Hit {
        Hit {
            id: id.into(),
            title: id.to_uppercase(),
            artist: "Artist".into(),
            played: false,
        }
    }

    /// **A song waits until it plays or is let go, is asked for once, and a
    /// person has three waiting at most**; a restart forgets none of it, and
    /// last night's are not tonight's.
    #[test]
    fn requests_wait_until_they_play() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page").join("requests.json");
        let now = Local::now();
        let mut r = Requests::open(path.clone()).unwrap();
        for id in ["a", "b", "c"] {
            r.may("g:1", &song(id), now).unwrap();
            r.add("g:1", "Yen", &song(id), now).unwrap();
        }
        assert_eq!(
            r.may("g:2", &song("a"), now),
            Err("A is on its way: Yen asked for it.".into())
        );
        assert!(r
            .may("g:1", &song("d"), now)
            .unwrap_err()
            .starts_with("You have 3"));
        assert_eq!(r.may("g:2", &song("d"), now), Ok(()));

        let mut r = Requests::open(path).unwrap();
        r.on_air("b", now).unwrap();
        r.on_air("never asked for", now).unwrap();
        r.settle(1, Came::Withdrawn).unwrap();
        let ids: Vec<u64> = r.waiting(now).iter().map(|r| r.id).collect();
        assert_eq!(ids, [3]);
        assert_eq!(r.find(1, now), None);
        assert!(r.waiting(now + NIGHT).is_empty());
    }
}
