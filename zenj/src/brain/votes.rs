//! The votes on songs (§14.1): one given a thumbs down is not mixed again, on
//! this night or any other, and one given a thumbs up is wanted, as a song of
//! high priority is and a little more (`shortlist`). A vote is on the song,
//! so it holds for the same recording from the other service.

use serde::{Deserialize, Serialize};

use crate::library::matching::same_song;
use crate::music::{Profile, TrackId};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Vote {
    Up,
    Down,
}

/// One song's vote.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Voted {
    pub track: TrackId,
    pub title: String,
    pub artist: String,
    pub vote: Vote,
    /// Who gave it, by the name shown.
    pub by: String,
}

/// Every vote that stands, one a song.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(transparent)]
pub struct Votes(Vec<Voted>);

impl Votes {
    /// The vote on `track`.
    pub fn on(&self, track: &TrackId) -> Option<Vote> {
        self.0.iter().find(|v| v.track == *track).map(|v| v.vote)
    }

    /// The vote on `p`, or on the same song by another id.
    pub fn of(&self, p: &Profile) -> Option<Vote> {
        self.on(&p.id).or_else(|| {
            let same = |v: &&Voted| same_song(&v.title, &v.artist, &p.title, &p.artists);
            self.0.iter().find(same).map(|v| v.vote)
        })
    }

    /// `v` in place of any vote on its track.
    pub fn give(&mut self, v: Voted) {
        self.take_back(&v.track);
        self.0.push(v);
    }

    /// `track` with no vote.
    pub fn take_back(&mut self, track: &TrackId) {
        self.0.retain(|v| v.track != *track);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;

    fn voted(p: &Profile, vote: Vote) -> Voted {
        Voted {
            track: p.id.clone(),
            title: p.title.clone(),
            artist: p.artist_line(),
            vote,
            by: "John".into(),
        }
    }

    /// **The last vote on a song stands**, for the same song under another id
    /// too, until it is taken back.
    #[test]
    fn the_last_vote_on_a_song_stands() {
        let a = club("a", 128.0, "8A", 0.7);
        let twin = Profile {
            id: TrackId("tidal:1".into()),
            ..a.clone()
        };
        let mut v = Votes::default();
        assert_eq!(v.of(&a), None);
        v.give(voted(&a, Vote::Up));
        v.give(voted(&a, Vote::Down));
        assert_eq!(
            (v.of(&a), v.of(&twin)),
            (Some(Vote::Down), Some(Vote::Down))
        );
        assert_eq!(v.of(&club("b", 128.0, "8A", 0.7)), None);
        v.take_back(&a.id);
        assert_eq!(v, Votes::default());
    }
}
