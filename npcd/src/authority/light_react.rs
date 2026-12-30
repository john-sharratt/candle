//! The lights answering the DJ's hands (`docs/house_lights.md` §6.6). While
//! a world's lights follow the music, its leaseholder keeps an ask open on
//! the bus's [`REACT_TOPIC`]; `zenj` holds it until something is done at the
//! controller and answers with what was done — each a reaction at the
//! sixteenth it lands on — and the music's feed as it stands then. The feed
//! is lit first when its track is new, so the reactions light the track on
//! air now, and the world's show is then changed by each reaction and sent
//! to the agent owning the lights, as any other change of the show is.
//!
//! One hop of the bus, not the two-second ask of the music: a hand on the
//! mixer is in the lights within the sixteenth it is placed on.

use std::sync::Arc;
use std::time::Duration;

use cluster::member::AppMember;
use effector_bridge::show::arrange::{new_song, Feed};
use effector_bridge::show::light::Light;
use effector_bridge::show::react::{react, Reaction};
use host::cluster::bus::{ask, Unasked};
use serde_json::{json, Value};

use super::light_show::{feed_of, light_song, unix_ms};
use crate::engine::runtime::Runtime;
use crate::sim::light_show::LightShow;
use crate::world::Hosted;

/// What the DJ's hands are asked on.
pub const REACT_TOPIC: &str = "dj/react";

/// How long `zenj` may hold an ask open before answering with nothing.
pub const HOLD: Duration = Duration::from_secs(10);

/// How long past the hold the gateway waits for its answer.
const MARGIN: Duration = Duration::from_secs(2);

/// How long to wait before asking again when nothing listens, or when no
/// world's lights follow the music.
const IDLE: Duration = Duration::from_secs(2);

/// The reactions an answer on [`REACT_TOPIC`] carries; none for an answer
/// that carries none.
pub fn reactions_of(answer: &Value) -> Vec<Reaction> {
    answer
        .get("reactions")
        .and_then(|r| serde_json::from_value(r.clone()).ok())
        .unwrap_or_default()
}

/// The show changed by `feed` and `reactions` at `now`: the feed's track
/// lit when it is new, then each reaction on the track on air. Whether
/// anything changed; a reaction refused is passed over, said in the log.
/// With no show playing the hands light nothing: a room the music has not
/// lit is not lit by a fader.
pub fn answer_hands(
    show: &mut LightShow,
    feed: Option<&Feed>,
    reactions: &[Reaction],
    now: f64,
    lights: &[Light],
) -> Result<bool, String> {
    let mut changed = false;
    if let Some(Feed::Song { song }) = feed {
        let was = show.playing.as_ref().and_then(|p| p.song.as_ref());
        if new_song(was, song) {
            light_song(show, song, now, lights)?;
            changed = true;
        }
    }
    for r in reactions {
        let Some(p) = show.playing.as_mut() else {
            break;
        };
        let song = p.song.clone();
        match react(&mut p.timeline, song.as_ref(), r, now, lights) {
            Ok(line) => {
                tracing::debug!(at_ms = r.at_ms, "lights: {line}");
                changed = true;
            }
            Err(why) => tracing::debug!(?r, "lights: a reaction passed over: {why}"),
        }
    }
    Ok(changed)
}

impl Runtime {
    /// The worlds this member holds whose lights follow the music.
    fn following(&self) -> Vec<Arc<Hosted>> {
        self.hosted
            .ids()
            .into_iter()
            .filter(|w| self.standing.role(w).is_authority())
            .filter_map(|w| self.hosted.get(&w))
            .filter(|h| h.sim(|s| s.lights.following))
            .collect()
    }
}

/// Keep the DJ's hands asked after for as long as the daemon runs, while a
/// world this member holds follows the music, and light every reaction.
pub async fn hands(rt: Arc<Runtime>, member: Arc<AppMember>) {
    loop {
        if rt.stopping() {
            return;
        }
        if rt.following().is_empty() {
            tokio::time::sleep(IDLE).await;
            continue;
        }
        let id = format!("{:x}", unix_ms() as u64);
        let reply = format!("{REACT_TOPIC}/result/{id}");
        let payload = json!({"id": id, "wait_ms": HOLD.as_millis() as u64});
        let answer = match ask(&member, REACT_TOPIC, payload, &reply, HOLD + MARGIN).await {
            Ok(a) => a,
            Err(Unasked::Timeout) => continue,
            Err(e) => {
                tracing::debug!("lights: the DJ's hands could not be asked after: {e:?}");
                tokio::time::sleep(IDLE).await;
                continue;
            }
        };
        let reactions = reactions_of(&answer);
        if reactions.is_empty() {
            continue;
        }
        let feed = feed_of(&answer);
        for hosted in rt.following() {
            let (ok, line) = rt
                .change_show(&hosted, "", |s, now, lights| match s.following {
                    true => answer_hands(s, feed.as_ref(), &reactions, now, lights),
                    false => Ok(false),
                })
                .await;
            tracing::info!(ok, n = reactions.len(), "lights: the DJ's hands: {line}");
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;
    use std::slice::from_ref;

    use effector_bridge::show::arrange::{SectionMap, SongMap};
    use effector_bridge::show::react::Act;
    use effector_bridge::show::transition::Transition;

    use super::*;

    fn room() -> Vec<Light> {
        (0..4)
            .map(|i| Light {
                name: format!("wiz_{i}"),
                angle: f64::from(i) * 90.0,
                depth: f64::from(i) / 4.0,
                run: if i < 2 { "desk" } else { "lounge" }.into(),
                at: [0.0, 0.0],
            })
            .collect()
    }

    fn song(track: &str) -> SongMap {
        SongMap {
            bpm: 120.0,
            first_beat_ms: 0.0,
            genre: None,
            key: Some("8A".into()),
            track: Some(track.into()),
            transitions: BTreeMap::new(),
            sections: vec![
                SectionMap {
                    kind: "intro".into(),
                    beat: 0.0,
                    beats: Some(16.0),
                    energy: None,
                    transition: None,
                    ..SectionMap::default()
                },
                SectionMap {
                    kind: "drop".into(),
                    beat: 16.0,
                    beats: Some(32.0),
                    energy: None,
                    transition: None,
                    ..SectionMap::default()
                },
            ],
        }
    }

    /// **An answer carries its reactions**; one with none, or with none
    /// readable, carries nothing.
    #[test]
    fn an_answer_carries_its_reactions() {
        let a =
            json!({"feed": "silent", "reactions": [{"at_ms": 5.0, "act": "hot_cue", "deck": 1}]});
        assert_eq!(
            reactions_of(&a),
            [Reaction {
                at_ms: 5.0,
                act: Act::HotCue { deck: 1 }
            }]
        );
        assert!(reactions_of(&json!({"feed": "silent"})).is_empty());
        assert!(reactions_of(&json!({"reactions": "no"})).is_empty());
    }

    /// **A new track in the feed is lit first, so the reaction lands on
    /// it**: the bass back is the drop's hit on the track now on air.
    #[test]
    fn the_feeds_track_is_lit_before_the_reaction() {
        let mut show = LightShow::default();
        let feed = Feed::Song { song: song("one") };
        let bass_out = Reaction {
            at_ms: 1_000.0,
            act: Act::BassOut { deck: 1 },
        };
        let bass_in = Reaction {
            at_ms: 3_000.0,
            act: Act::BassIn { deck: 1 },
        };
        assert_eq!(
            answer_hands(&mut show, Some(&feed), &[bass_out], 1_000.0, &room()),
            Ok(true)
        );
        assert_eq!(show.playing.as_ref().unwrap().song, Some(song("one")));
        let queued = show.playing.as_ref().unwrap().timeline.queued(1_000.0);
        assert!(queued.is_empty(), "the drop let go for the breakdown");
        assert_eq!(
            answer_hands(&mut show, Some(&feed), &[bass_in], 3_000.0, &room()),
            Ok(true),
            "the same track: not lit again, the reaction still answered"
        );
        let t = &show.playing.as_ref().unwrap().timeline;
        let cue = &t.cues()[t.current(3_000.0).unwrap()];
        assert_eq!(
            (cue.start, cue.transition),
            (3_000.0, Transition::Fade(4.0))
        );
    }

    /// **With no show playing the hands light nothing; a reaction that
    /// cannot be answered is passed over, and the others still are.**
    #[test]
    fn a_refused_reaction_is_passed_over() {
        let filter = Reaction {
            at_ms: 0.0,
            act: Act::Filter {
                deck: 1,
                amount: -0.5,
            },
        };
        let mut dark = LightShow::default();
        assert_eq!(
            answer_hands(&mut dark, None, from_ref(&filter), 0.0, &room()),
            Ok(false)
        );
        assert_eq!(dark, LightShow::default(), "nothing lit");
        let mut show = LightShow::default();
        light_song(&mut show, &song("one"), 0.0, &room()).unwrap();
        show.playing.as_mut().unwrap().song = None;
        let drop_with_no_track = Reaction {
            at_ms: 0.0,
            act: Act::BassIn { deck: 1 },
        };
        assert_eq!(
            answer_hands(&mut show, None, from_ref(&drop_with_no_track), 0.0, &room()),
            Ok(false)
        );
        assert_eq!(
            answer_hands(&mut show, None, &[drop_with_no_track, filter], 0.0, &room()),
            Ok(true)
        );
        assert_eq!(show.playing.as_ref().unwrap().timeline.trims().len(), 1);
    }
}
