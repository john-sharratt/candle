//! The house's looks kept on its lights (`docs/house_lights.md` §4, §4.6):
//! every [`super::light_show::KEEP_EVERY`] the world's leaseholder draws the
//! look the mode and the hour call for and, when it has moved enough to see,
//! asks it on the world's timeline — the same timeline a show plays on, sent
//! to the same one agent that owns the lights. And `lights_day`, which lifts
//! the day's fill for a dull day.
//!
//! **The look never fights the show.** While a show plays — the music
//! followed, a script asked — the look waits, however the hour or the mode
//! moves; a show that hands the room back hands it to the look in force
//! ([`super::light_show::hand_back`]). The look takes the room only when what
//! plays is a look, or nothing does.
//!
//! **A look fades.** A look's beat is a second, so its transition is counted
//! in seconds: a minute as the day moves, a few seconds when the mode changes
//! or the look first takes the room, ten when the day is said to be dull.

use std::time::{SystemTime, UNIX_EPOCH};

use chrono::DateTime;
use effector_bridge::show::transition::Transition;
use serde_json::{Map, Value};

use super::light_show::Lit;
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::house::looks::sun::next_set;
use crate::house::looks::{choose, draw, load, score, Room};
use crate::house::rooms::house_room;
use crate::sim::light_show::{is_look, LightShow, LookOn};
use crate::world::Hosted;

/// How long a look fades in when the mode changes or it first takes the
/// room, in seconds.
pub const MODE_FADE: f64 = 4.0;
/// How long a look fades as the day moves it, in seconds.
pub const DAY_FADE: f64 = 60.0;
/// How long a look fades when the day is said to be dull or bright again.
pub const SAID_FADE: f64 = 10.0;

/// What has the room now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// A look.
    Look,
    /// A show: the look waits.
    Show,
    /// Nothing: the room is the bulbs' own, or a show is handing it back.
    Empty,
}

/// What has the room at `now`.
pub fn on_stage(show: &LightShow, now: f64) -> Stage {
    match show.playing.as_ref().and_then(|p| p.timeline.playing(now)) {
        Some(name) if is_look(name) => Stage::Look,
        Some(_) => Stage::Show,
        None => Stage::Empty,
    }
}

/// Whether `now` differs from `was` by what an eye would see: another
/// light, or a light gone on, off, brighter, dimmer, warmer or cooler.
pub fn moved(was: &LookOn, now: &LookOn) -> bool {
    was.targets.len() != now.targets.len()
        || now
            .targets
            .iter()
            .any(|(light, t)| was.targets.get(light).is_none_or(|before| before.moved(*t)))
}

/// How long `now` fades in over `was`, on a stage holding `stage`: the
/// day's minute while the mode and the look's own name hold; a few seconds
/// otherwise.
pub fn fade_for(was: Option<&LookOn>, now: &LookOn, stage: Stage) -> f64 {
    match was {
        Some(w) if stage == Stage::Look && w.mode == now.mode => DAY_FADE,
        _ => MODE_FADE,
    }
}

fn text(args: &Map<String, Value>, key: &str) -> Option<String> {
    let s = args.get(key)?.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_lowercase())
}

fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// A look drawn now, and what it could not reach, said.
struct Evaluated {
    look: LookOn,
    said: Option<String>,
}

impl Runtime {
    /// The look world `hosted`'s mode and the hour call for at `now`, drawn
    /// on the lights `lit` reaches; `None` for a mind that writes no looks.
    fn evaluate(&self, hosted: &Hosted, lit: &Lit, now: f64) -> Result<Option<Evaluated>, String> {
        let mind = self
            .mind_files()
            .ok_or("The house's looks cannot be read: there is no mind.")?;
        let Some(looks) = load(&mind)? else {
            return Ok(None);
        };
        let room =
            house_room(&mind).map_err(|e| format!("The house's rooms cannot be read: {e}"))?;
        let reached: Vec<String> = lit.lights.iter().map(|p| p.light.name.clone()).collect();
        let (mode, brighter_until) = hosted.sim(|s| (s.house.mode(), s.lights.brighter_until));
        let brighter = brighter_until.is_some_and(|u| (u as f64) > now);
        let chosen = choose(mode, &looks, now);
        let drawn = draw(
            chosen,
            &looks,
            &Room {
                fixtures: &room.fixtures,
                items: &room.items,
                reached: &reached,
            },
            now,
            brighter,
        );
        let mut missing = drawn.unreached.clone();
        missing.extend(room.unlit.iter().map(|s| format!("spot {s} (no bulb)")));
        let said = (!missing.is_empty()).then(|| {
            format!(
                "Not lit, the house not reaching them: {}.",
                missing.join(", ")
            )
        });
        Ok(Some(Evaluated {
            look: LookOn {
                name: drawn.name.clone(),
                mode,
                score: score(&drawn),
                targets: drawn.targets,
            },
            said,
        }))
    }

    /// Put `look` on world `hosted`'s timeline, faded in over `fade`
    /// seconds, unless a show has the room by then.
    async fn put_look(&self, hosted: &Hosted, look: LookOn, fade: f64) -> (bool, String) {
        self.change_show(
            hosted,
            "A show has the room: the look waits.",
            |s, now, lights| {
                if on_stage(s, now) == Stage::Show {
                    return Ok(false);
                }
                s.playing_mut()
                    .timeline
                    .ask(now, &look.ask(Transition::Fade(fade)), lights)?;
                s.look = Some(look.clone());
                Ok(true)
            },
        )
        .await
    }

    /// A mind that writes no looks any more: the look in force is let go,
    /// and the room handed back to the bulbs' own if the look had it.
    async fn retire_look(&self, hosted: &Hosted) {
        if hosted.sim(|s| s.lights.look.is_none()) {
            return;
        }
        let (_, line) = self
            .change_show(hosted, "", |s, now, _| {
                let had = on_stage(s, now) == Stage::Look;
                s.look = None;
                if had {
                    if let Some(p) = s.playing.as_mut() {
                        p.timeline.stop(now, Transition::Fade(MODE_FADE));
                    }
                }
                Ok(true)
            })
            .await;
        tracing::info!("lights: the house has no looks now: {line}");
    }

    /// Keep world `hosted`'s look: drawn afresh, and put on its lights when
    /// it has moved enough to see — never over a show.
    pub(super) async fn keep_look(&self, hosted: &Hosted) {
        if hosted.sim(|s| s.house.table().is_none()) {
            return;
        }
        let now = unix_ms();
        let stage = hosted.sim(|s| on_stage(&s.lights, now));
        if stage == Stage::Show {
            return;
        }
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => {
                tracing::debug!("lights: no look can be drawn: {why}");
                return;
            }
        };
        let e = match self.evaluate(hosted, &lit, now) {
            Ok(Some(e)) => e,
            Ok(None) => return self.retire_look(hosted).await,
            Err(why) => {
                tracing::debug!("lights: no look can be drawn: {why}");
                return;
            }
        };
        let kept = hosted.sim(|s| s.lights.look.clone());
        if stage == Stage::Look && kept.as_ref().is_some_and(|k| !moved(k, &e.look)) {
            return;
        }
        let fade = fade_for(kept.as_ref(), &e.look, stage);
        let name = e.look.name.clone();
        let (ok, line) = self.put_look(hosted, e.look, fade).await;
        let said = e.said.unwrap_or_default();
        tracing::info!(ok, look = %name, fade, "lights: the house's look: {line} {said}");
    }

    /// `lights_day`: lift the day's fill until sunset for a dull day, or let
    /// it follow the sun again; the look redrawn at once.
    pub(super) async fn lights_day(&self, hosted: &Hosted, act: &Act) -> (bool, String) {
        let brighter = match text(&act.args, "day").as_deref() {
            Some("brighter") => true,
            Some("normal") => false,
            _ => return (false, "Say how the day is: brighter or normal.".into()),
        };
        let Some(mind) = self.mind_files() else {
            return (
                false,
                "The house's looks cannot be read: there is no mind.".into(),
            );
        };
        let looks = match load(&mind) {
            Ok(Some(l)) => l,
            Ok(None) => {
                return (
                    false,
                    "The house has no looks: they are the mind's house/looks.yaml.".into(),
                )
            }
            Err(why) => return (false, format!("The house's looks are wrong: {why}")),
        };
        let now = unix_ms();
        let p = &looks.place;
        let until = match brighter {
            true => match next_set(p.lat, p.lon, now) {
                Some(t) => Some(t as u64),
                None => {
                    return (
                        false,
                        "The sun does not set here soon: the day stays as it is.".into(),
                    )
                }
            },
            false => None,
        };
        hosted.with_sim(|s| s.lights.brighter_until = until);
        let first = match until {
            Some(t) => {
                let at = DateTime::from_timestamp_millis(t as i64)
                    .unwrap_or_default()
                    .with_timezone(&p.tz);
                format!(
                    "The day's fill is lifted until sunset, at {}.",
                    at.format("%H:%M")
                )
            }
            None => "The day's fill follows the sun again.".to_string(),
        };
        let stage = hosted.sim(|s| on_stage(&s.lights, now));
        if stage == Stage::Show {
            return (
                true,
                format!("{first} A show has the room: the look waits for it."),
            );
        }
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => return (true, format!("{first} {why}")),
        };
        match self.evaluate(hosted, &lit, now) {
            Ok(Some(e)) => {
                let name = e.look.name.clone();
                let (ok, line) = self.put_look(hosted, e.look, SAID_FADE).await;
                let mut out = format!("{first} The room is in the {name} look. {line}");
                if let Some(said) = e.said {
                    out = format!("{out} {said}");
                }
                (ok, out)
            }
            Ok(None) => (true, first),
            Err(why) => (false, format!("{first} {why}")),
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use effector_bridge::show::arrange::Planned;
    use effector_bridge::show::conductor::When;
    use effector_bridge::show::light::Light;

    use super::*;
    use crate::house::looks::Target;
    use crate::house::Mode;

    fn room() -> Vec<Light> {
        vec![Light {
            name: "wiz_1".into(),
            angle: 0.0,
            depth: 0.0,
            run: "a".into(),
        }]
    }

    fn look(name: &str, mode: Option<Mode>, level: u8) -> LookOn {
        LookOn {
            name: name.into(),
            mode,
            score: format!(
                "tempo 60\n4 beats: white 2700 @{} on wiz_1",
                f64::from(level) / 100.0
            ),
            targets: BTreeMap::from([(
                "wiz_1".to_string(),
                Target {
                    kelvin: 2700,
                    level,
                },
            )]),
        }
    }

    /// **What has the room is told by what plays**: a look, a show, or
    /// nothing.
    #[test]
    fn what_has_the_room() {
        let mut s = LightShow::default();
        assert_eq!(on_stage(&s, 0.0), Stage::Empty);
        s.playing_mut()
            .timeline
            .ask(
                0.0,
                &look("evening", None, 40).ask(Transition::Cut),
                &room(),
            )
            .unwrap();
        assert_eq!(on_stage(&s, 10.0), Stage::Look);
        let show = Planned {
            name: "glow".into(),
            score: "tempo 120\n1 bar: wash red".into(),
            when: When::Now,
            repeat: true,
            transition: Transition::Cut,
        };
        s.playing_mut().timeline.ask(20.0, &show, &room()).unwrap();
        assert_eq!(on_stage(&s, 30.0), Stage::Show);
    }

    /// **A look moves when an eye would see it**, and fades a minute as the
    /// day moves it, a few seconds when the mode changed or it first takes
    /// the room.
    #[test]
    fn a_look_moves_and_fades() {
        let was = look("day", Some(Mode::Home), 40);
        assert!(!moved(&was, &look("day", Some(Mode::Home), 41)));
        assert!(moved(&was, &look("day", Some(Mode::Home), 45)));
        let mut other = look("day", Some(Mode::Home), 40);
        other.targets.insert("wiz_2".into(), Target::OFF);
        assert!(moved(&was, &other));
        let now = look("evening", Some(Mode::Home), 30);
        assert_eq!(fade_for(Some(&was), &now, Stage::Look), DAY_FADE);
        assert_eq!(
            fade_for(
                Some(&was),
                &look("watching", Some(Mode::Watching), 10),
                Stage::Look
            ),
            MODE_FADE
        );
        assert_eq!(fade_for(None, &now, Stage::Look), MODE_FADE);
        assert_eq!(fade_for(Some(&was), &now, Stage::Empty), MODE_FADE);
    }
}
