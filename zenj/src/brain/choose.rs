//! Zen's choice (§5.2): the shortlist put to Zen as the ranking's question
//! (`ascent::question`) — the clock and the pace, the night so far, what the
//! room said, the requests waiting, and each candidate against the playing
//! track as the decks know them — and Zen's answer read back to a track, a
//! reason and a line for the room. Zen is asked from the doors, once the
//! playing track is in the ranking; before that, and when it does not
//! answer in time, the shortlist's top entry stands.

use chrono::{DateTime, Local, Timelike};

use super::credits::strays;
use super::night::Night;
use super::shortlist::Scored;
use crate::ascent::{ask, fit, read, stands, Candidate, Promise, Question, Ranking, Scene};
use crate::music::TrackId;

/// How many of the tracks before the playing one the question names: enough
/// to hear what the night has been, not only what it is.
pub const HISTORY: usize = 8;

/// What Zen chose.
#[derive(Debug, Clone, PartialEq)]
pub struct Choice {
    pub id: TrackId,
    /// For John: the deciding facts.
    pub why: String,
    /// For the room, on the screens.
    pub screen: String,
}

/// The ranks of the night's tracks played so far, in order.
pub fn played_ranks(night: &Night, r: &Ranking) -> Vec<u32> {
    night
        .played
        .iter()
        .filter_map(|(id, _)| r.rank_of(night.library.get(id)?))
        .collect()
}

/// The question for `list` at `now`, or why Zen is not asked: before the
/// doors, without a ranking, or while the playing track or a candidate is
/// not in it.
pub fn question(night: &Night, list: &[Scored], now: DateTime<Local>) -> Result<Question, String> {
    let r = night.ranking.as_deref().ok_or("the night has no ranking")?;
    if now < night.ambience.until {
        return Err("before the doors".into());
    }
    let playing = &night.sounding().ok_or("nothing known is playing")?;
    let here = r
        .rank_of(playing)
        .ok_or("the playing track is not in the ranking")?;
    let candidates = list
        .iter()
        .map(|s| {
            let c = night.library.get(&s.id)?;
            let rank = r.rank_of(c)?;
            let name = format!("{} – {}", c.artist_line(), c.title);
            Some(Candidate {
                rank,
                tempo: fit::tempo(Some(playing.grid.bpm), Some(c.grid.bpm)),
                key: fit::key(playing.key, c.key),
                mix: s.mix.map(|m| m.name()),
                plays: r
                    .get(rank)
                    .filter(|t| !strays(&t.song, &name).is_empty())
                    .map(|_| name),
                change: s.spice > 0.0,
            })
        })
        .collect::<Option<Vec<_>>>()
        .ok_or("a shortlisted track is not in the ranking")?;
    if candidates.is_empty() {
        return Err("the shortlist is empty".into());
    }
    let played = played_ranks(night, r);
    let before: Vec<u32> = played.iter().copied().filter(|x| *x != here).collect();
    let walked: Vec<u32> = before.iter().copied().chain([here]).collect();
    let history = &before[before.len().saturating_sub(HISTORY)..];
    let promises: Vec<Promise> = night
        .requests
        .iter()
        .filter_map(|q| {
            Some(Promise {
                rank: r.rank_of(night.library.get(&q.track)?)?,
                who: q.by.clone(),
                note: q.note.clone(),
            })
        })
        .collect();
    let notes: Vec<String> = night
        .midnight_track
        .as_ref()
        .filter(|m| !night.played.iter().any(|(p, _)| p == *m))
        .and_then(|m| night.library.get(m))
        .and_then(|m| r.get(r.rank_of(m)?))
        .map(|m| {
            format!(
                "The midnight track is {} (#{}): it follows the track you pick, its drop on the countdown. Leave its name and its artist out of the screen line: the room learns it when it plays.",
                m.song, m.rank
            )
        })
        .into_iter()
        .collect();
    let room: Vec<String> = night.said.iter().cloned().collect();
    Ok(ask(
        r,
        &Scene {
            clock: (now.hour(), now.minute()),
            here,
            stands: stands(r, &walked).unwrap_or(here),
            history,
            played: &played,
            notes: &notes,
            promises: &promises,
            room: &room,
            candidates: &candidates,
        },
    ))
}

/// Zen's answer `text` to the question for `list`; `None` when it names
/// nothing on it.
pub fn choice(text: &str, list: &[Scored]) -> Option<Choice> {
    let p = read(text, list.len())?;
    Some(Choice {
        id: list.get(p.pick - 1)?.id.clone(),
        why: p.reason,
        screen: p.screen,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn scored(id: &str) -> Scored {
        Scored {
            id: TrackId(id.into()),
            score: 1.0,
            tempo: 1.0,
            key: 1.0,
            energy: 1.0,
            pace: 1.0,
            taste: 0.0,
            request: 0.0,
            owed: 0.0,
            like_now: 0.0,
            wanted: 0.0,
            known: 0.0,
            spice: 0.0,
            trick: None,
            mix: None,
        }
    }

    /// **An answer is read to the shortlisted track it numbers**, with its
    /// reason and its line for the room; a number off the list is none.
    #[test]
    fn an_answer_is_read_to_its_track() {
        let list = [scored("a"), scored("b")];
        assert_eq!(
            choice(
                r#"{"pick": 2, "reason": "On the pace.", "screen": "Here we go"}"#,
                &list
            ),
            Some(Choice {
                id: TrackId("b".into()),
                why: "On the pace.".into(),
                screen: "Here we go".into(),
            })
        );
        assert_eq!(
            choice(r#"{"pick": 3, "reason": "", "screen": ""}"#, &list),
            None
        );
    }
}
