//! The decks' terminal (`docs/house_lights.md` §5): `zenj`'s DJ on
//! BlackWorld, reached over the gateway's bus. Its verbs — `dj_start`,
//! `dj_stop`, `dj_status` — open and close rekordbox through `zenj` and link
//! the lights to it: started, rekordbox comes up and the house's lights follow
//! whatever the decks play, every section of a track lit on its beat; stopped,
//! the room is handed back and rekordbox closed — refused by `zenj` while a
//! deck still plays, so the music is never cut by the lights' terminal.
//!
//! **Connecting takes the stereo for the decks; letting go gives it back**
//! (`docs/zenj.md` §11.1): `zenj` remembers it as it stood, puts it on CD at
//! the night's starting level and rides its volume plan while the decks
//! play, and puts it back as it was when whoever connected lets go — by
//! disconnecting, or by connecting to another terminal. Nothing here plays
//! music: rekordbox opens with its decks stopped, and what plays is a
//! person's or ZenJ's choice at the decks.

use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use cluster::member::AppMember;
use effector_bridge::show::arrange::Feed;
use effector_bridge::show::transition::Transition;
use host::cluster::bus::ask;
use serde_json::json;

use super::decks_seen::{decks_of, decks_said, DecksSeen};
use super::light_show::{feed_of, SONG_TOPIC};
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::engine::terminal::Kind;
use crate::house::switch::{ask_decks, ask_stereo, Decks};
use crate::world::Hosted;

/// How long `zenj` is given to say what plays.
const FEED_WAIT: Duration = Duration::from_secs(3);

/// What the music's feed says, in a line.
pub fn feed_line(feed: &Feed) -> String {
    match feed {
        Feed::Song { song } => {
            let track = song.track.as_deref().unwrap_or("a track");
            let key = song
                .key
                .as_deref()
                .map(|k| format!(", in {k}"))
                .unwrap_or_default();
            format!(
                "On air: {track} at {:.1} BPM{key}, {} sections mapped.",
                song.bpm,
                song.sections.len()
            )
        }
        Feed::Mood { mood } => {
            let bpm = mood
                .bpm
                .map(|b| format!(" at about {b:.0} BPM"))
                .unwrap_or_default();
            format!(
                "No deck on air; the room's music is heard at energy {:.2}{bpm}.",
                mood.energy
            )
        }
        Feed::Silent => "Nothing is playing.".into(),
    }
}

/// What became of the decks, in a line.
pub fn decks_line(d: &Decks) -> &str {
    match d {
        Decks::Done(l) | Decks::Refused(l) | Decks::Unreached(l) => l,
    }
}

fn unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_millis() as u64)
}

/// Ask `zenj` what plays: the music's feed, and the decks as it reads them
/// when it sends them.
async fn now_playing(member: &AppMember) -> Result<(Feed, Option<DecksSeen>), String> {
    let id = format!("{:x}", unix_ms());
    let reply = format!("{SONG_TOPIC}/result/{id}");
    let answer = ask(member, SONG_TOPIC, json!({"id": id}), &reply, FEED_WAIT)
        .await
        .map_err(|e| format!("zenj did not say what plays: {e:?}"))?;
    let feed = feed_of(&answer).ok_or_else(|| format!("zenj answered no feed: {answer}"))?;
    Ok((feed, decks_of(&answer)))
}

impl Runtime {
    /// What connecting to the decks does: rekordbox opened through `zenj`, as
    /// `dj_start` opens it, so the decks are up for whoever connected, and
    /// the stereo taken for them. The lights follow them only once
    /// `dj_start` says so.
    pub(super) async fn decks_connected(&self) -> String {
        let member = self.standing.member().cloned();
        let opened = match ask_decks(member.clone(), "open").await {
            Decks::Done(line) => line,
            other => format!("rekordbox was not opened: {}", decks_line(&other)),
        };
        let taken = match ask_stereo(member, "take").await {
            Decks::Done(line) => line,
            other => format!("The stereo was not taken: {}", decks_line(&other)),
        };
        format!("{opened}\n{taken}")
    }

    /// What letting go of the decks does: the stereo put back as it was
    /// before they took it.
    pub(super) async fn decks_let_go(&self) -> String {
        match ask_stereo(self.standing.member().cloned(), "release").await {
            Decks::Done(line) => line,
            other => format!("The stereo was not put back: {}", decks_line(&other)),
        }
    }

    /// What letting go of `was` in `hosted` does: the decks' letting go
    /// when it is the decks, nothing otherwise.
    pub(super) async fn let_go_of(&self, hosted: &Hosted, was: &str) -> Option<String> {
        let t = self.terminal_named(hosted, was)?;
        match t.kind {
            Kind::Decks => Some(self.decks_let_go().await),
            _ => None,
        }
    }

    /// One of the decks' verbs.
    pub(super) async fn decks(&self, hosted: &Hosted, act: &Act) -> (bool, String) {
        let member: Option<Arc<AppMember>> = self.standing.member().cloned();
        match act.tool {
            "dj_start" => {
                let opened = ask_decks(member, "open").await;
                if let Decks::Done(_) = opened {
                    hosted.with_sim(|s| s.lights.following = true);
                    let (_, tried) = self.ready_lights(hosted).await;
                    return (
                        true,
                        format!(
                            "{} The lights follow the decks now: every track played is lit \
                             section by section from its own map. {tried}",
                            decks_line(&opened)
                        ),
                    );
                }
                (
                    false,
                    format!("The decks were not started: {}", decks_line(&opened)),
                )
            }
            "dj_stop" => {
                hosted.with_sim(|s| s.lights.following = false);
                let (_, lights) = self.stop_show(hosted, Transition::Fade(4.0)).await;
                let closed = ask_decks(member, "close").await;
                let ok = matches!(closed, Decks::Done(_));
                (
                    ok,
                    format!(
                        "The lights no longer follow the decks. {lights} {}",
                        decks_line(&closed)
                    ),
                )
            }
            "dj_status" => {
                let Some(member) = member else {
                    return (
                        false,
                        "The decks cannot be reached: this house is on no cluster.".into(),
                    );
                };
                let following = hosted.sim(|s| s.lights.following);
                let lights = match following {
                    true => "The lights follow the decks.",
                    false => "The lights do not follow the decks.",
                };
                let lights = match hosted.sim(|s| s.lights.trouble.clone()) {
                    Some(why) => format!("{lights} {why}."),
                    None => lights.to_string(),
                };
                match now_playing(&member).await {
                    Ok((feed, decks)) => {
                        let decks = decks
                            .map(|d| format!("\n{}", decks_said(&d)))
                            .unwrap_or_default();
                        (true, format!("{} {lights}{decks}", feed_line(&feed)))
                    }
                    Err(why) => (false, format!("{why} {lights}")),
                }
            }
            other => (false, format!("`{other}` is no verb of the decks.")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use effector_bridge::show::arrange::{Mood, SectionMap, SongMap};

    use super::*;

    /// **What plays is said plainly**: a track by its map, the room's music
    /// by its mood, or nothing.
    #[test]
    fn the_feed_is_said_plainly() {
        let song = SongMap {
            bpm: 124.0,
            first_beat_ms: 0.0,
            genre: None,
            key: Some("8A".into()),
            track: Some("One More Time".into()),
            transitions: BTreeMap::new(),
            sections: vec![SectionMap {
                kind: "intro".into(),
                beat: 0.0,
                beats: Some(32.0),
                energy: None,
                transition: None,
                ..SectionMap::default()
            }],
        };
        assert_eq!(
            feed_line(&Feed::Song { song }),
            "On air: One More Time at 124.0 BPM, in 8A, 1 sections mapped."
        );
        let mood = Mood {
            bpm: Some(92.4),
            energy: 0.5,
            genre: None,
            key: None,
        };
        assert_eq!(
            feed_line(&Feed::Mood { mood }),
            "No deck on air; the room's music is heard at energy 0.50 at about 92 BPM."
        );
        assert_eq!(feed_line(&Feed::Silent), "Nothing is playing.");
    }

    #[test]
    fn the_decks_answer_is_their_line() {
        assert_eq!(
            decks_line(&Decks::Refused("a deck plays".into())),
            "a deck plays"
        );
    }
}
