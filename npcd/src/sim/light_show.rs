//! The house's light show as the world keeps it (`docs/house_lights.md` §2,
//! §6.9): the timeline of scripts the room plays, the version it was written
//! at, what every bulb showed before the show began, what the room was lit to
//! — a track, a mood — and whether the lights follow the music; and the
//! house's own side of the lights: the look in force, the schedule, the
//! settings over the mind's defaults, and the scheduled script last begun.
//!
//! World state, replicated with the rest of it and written only by the
//! world's leaseholder, so a restart, or the world moving to another member,
//! loses no show: the next holder reads it and sends it on to the agent owning
//! the lights. Nothing here reads a clock: every instant is the caller's.

use std::collections::BTreeMap;

use effector_bridge::show::arrange::{Mood, Planned, SongMap};
use effector_bridge::show::conductor::When;
use effector_bridge::show::light::Light;
use effector_bridge::show::stage::Before;
use effector_bridge::show::timeline::Timeline;
use effector_bridge::show::transition::Transition;
use serde::{Deserialize, Serialize};

use crate::house::looks::cloud::Cloud;
use crate::house::looks::schedule::Entry;
use crate::house::looks::settings::Settings;
use crate::house::looks::Target;
use crate::house::Mode;

/// The show playing: what the room does and what it goes back to.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Playing {
    pub timeline: Timeline,
    /// What each light showed before the show began, in the order the show's
    /// lights were placed; `None` until the agent owning them has read it.
    #[serde(default)]
    pub before: Option<Before>,
    /// The live music's mood the room is lit to, when it is.
    #[serde(default)]
    pub mood: Option<Mood>,
    /// The DJ's track the room is lit to, when it is.
    #[serde(default)]
    pub song: Option<SongMap>,
}

/// The house's look in force (`docs/house_lights.md` §4): what it is called,
/// the mode it was drawn for, its score and each light's white in it. A show
/// that ends hands the room back to it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct LookOn {
    pub name: String,
    #[serde(default)]
    pub mode: Option<Mode>,
    pub score: String,
    pub targets: BTreeMap<String, Target>,
    /// For a step of a look coming in (`docs/house_lights.md` §4.8), when the
    /// next is due (Unix ms).
    #[serde(default)]
    pub until: Option<u64>,
}

impl LookOn {
    /// The look asked from now, handed to by `transition`, held until
    /// something follows it.
    pub fn ask(&self, transition: Transition) -> Planned {
        Planned {
            name: format!("{LOOK}{}", self.name),
            score: self.score.clone(),
            when: When::Now,
            repeat: true,
            transition,
        }
    }

    /// Put it on `timeline` at `now`, handed to by `transition`. A step of a
    /// look coming in leaves a light set by hand as it was set.
    pub fn put(
        &self,
        timeline: &mut Timeline,
        now: f64,
        transition: Transition,
        lights: &[Light],
    ) -> Result<(), String> {
        timeline.ask(now, &self.ask(transition), lights)?;
        if self.until.is_some() {
            timeline.yield_to_hands(now);
        }
        Ok(())
    }
}

/// What a look's script is called before its name: what tells a look on the
/// timeline from a show.
pub const LOOK: &str = "look: ";

/// Whether the script called `name` is a look.
pub fn is_look(name: &str) -> bool {
    name.starts_with(LOOK)
}

/// What a scheduled script is called before its entry's id
/// (`docs/house_lights.md` §4.7): what tells it on the timeline from a show
/// somebody asked for.
pub const SCHEDULED: &str = "scheduled: ";

/// Whether the script called `name` is one the schedule began.
pub fn is_scheduled(name: &str) -> bool {
    name.starts_with(SCHEDULED)
}

/// A scheduled script begun: its entry, when that firing began and when its
/// minutes run out (Unix ms). Kept so a firing is begun once, however a show
/// or a mode interrupts it.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Fired {
    pub id: String,
    pub start: u64,
    pub until: u64,
}

/// The house's lights, as the show has them.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct LightShow {
    /// The version last written; every change is written one above it.
    #[serde(default)]
    pub version: u64,
    /// The show; `None` while none plays.
    #[serde(default)]
    pub playing: Option<Playing>,
    /// Whether the lights follow the music.
    #[serde(default)]
    pub following: bool,
    /// The house's look in force, once one has been drawn.
    #[serde(default)]
    pub look: Option<LookOn>,
    /// Until when the day's fill is lifted for a dull day (Unix ms): the
    /// next sunset after `lights_day brighter` was said.
    #[serde(default)]
    pub brighter_until: Option<u64>,
    /// The cloud over the house, as last read.
    #[serde(default)]
    pub cloud: Cloud,
    /// The lights' schedule; `None` until it is first begun from the file.
    #[serde(default)]
    pub schedule: Option<Vec<Entry>>,
    /// The lights' settings over the file's defaults.
    #[serde(default)]
    pub settings: Settings,
    /// The scheduled script last begun.
    #[serde(default)]
    pub fired: Option<Fired>,
    /// Why the lights take no change, as last tried; `None` while they do.
    #[serde(default)]
    pub trouble: Option<String>,
}

// Every instant on a timeline is a finite Unix millisecond, and every energy
// and tempo a finite reading: equality is total over what is kept.
impl Eq for LightShow {}

impl LightShow {
    /// The version a change made at `now_ms` is written at: one above the
    /// last, and never below the clock, so a member whose world it becomes
    /// writes above whatever its last holder sent.
    pub fn next_version(&mut self, now_ms: u64) -> u64 {
        self.version = (self.version + 1).max(now_ms);
        self.version
    }

    /// The show playing, begun empty when none is.
    pub fn playing_mut(&mut self) -> &mut Playing {
        self.playing.get_or_insert_with(Playing::default)
    }

    /// Forget what the room can no longer see at `t`. Whether the show has
    /// run out by then: it is cleared ([`Self::end`]) only once the agent
    /// owning the lights has been sent it, so the room is put back even when
    /// the agent that played it is gone.
    pub fn prune(&mut self, t: f64) -> bool {
        let Some(p) = self.playing.as_mut() else {
            return false;
        };
        p.timeline.prune(t);
        p.timeline.done(t)
    }

    /// Clear a show that has run out by `t`; a newer one is left playing.
    pub fn end(&mut self, t: f64) {
        if self.playing.as_ref().is_some_and(|p| p.timeline.done(t)) {
            self.playing = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::house::looks::schedule::seed;

    fn room() -> Vec<Light> {
        vec![Light {
            name: "wiz_1".into(),
            angle: 0.0,
            depth: 0.0,
            run: "a".into(),
            at: [0.0, 0.0],
        }]
    }

    fn red(repeat: bool) -> Planned {
        Planned {
            name: "red".into(),
            score: "tempo 120\n1 bar: wash red".into(),
            when: When::Now,
            repeat,
            transition: Transition::Cut,
        }
    }

    /// **Every change is written one above the last, and never below the
    /// clock.**
    #[test]
    fn versions_rise() {
        let mut s = LightShow::default();
        assert_eq!(s.next_version(1_000), 1_000);
        assert_eq!(s.next_version(1_000), 1_001, "one above the last");
        assert_eq!(s.next_version(500), 1_002, "a clock behind changes nothing");
        assert_eq!(s.next_version(9_000), 9_000);
    }

    /// **A show that has run out is said to have, and cleared only when
    /// ended**; one still playing is never cleared.
    #[test]
    fn a_show_run_out_is_cleared_when_ended() {
        let mut s = LightShow::default();
        assert!(!s.prune(0.0), "nothing to run out");
        s.playing_mut()
            .timeline
            .ask(0.0, &red(false), &room())
            .unwrap();
        assert!(!s.prune(1_000.0));
        s.end(1_000.0);
        assert!(s.playing.is_some(), "still playing");
        assert!(s.prune(2_000.0), "a bar at 120 is 2 s");
        assert!(s.playing.is_some(), "kept until the owner has been sent it");
        s.end(2_000.0);
        assert_eq!(s.playing, None);
    }

    /// **The show is kept as JSON**, and a world from before it has none.
    #[test]
    fn the_show_is_kept() {
        let mut s = LightShow {
            following: true,
            schedule: Some(seed()),
            settings: Settings {
                brightness: Some(0.8),
                ..Settings::default()
            },
            fired: Some(Fired {
                id: "glow".into(),
                start: 1,
                until: 2,
            }),
            ..LightShow::default()
        };
        s.next_version(42);
        s.playing_mut()
            .timeline
            .ask(5.0, &red(true), &room())
            .unwrap();
        let json = serde_json::to_string(&s).unwrap();
        assert_eq!(serde_json::from_str::<LightShow>(&json).unwrap(), s);
        assert_eq!(
            serde_json::from_str::<LightShow>("{}").unwrap(),
            LightShow::default()
        );
    }
}
