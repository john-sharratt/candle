//! The house's looks kept on its lights (`docs/house_lights.md` §4, §4.6,
//! §4.7): every [`super::light_show::KEEP_EVERY`] the world's leaseholder
//! reads the schedule, draws the look it and the mode call for and, when it
//! has moved enough to see, asks it on the world's timeline — the same
//! timeline a show plays on, sent to the same one agent that owns the lights;
//! begins a scheduled script when one fires and hands the room back to the
//! look when its minutes run out; and has the cloud over the house read for
//! the day's look ([`super::cloud`]). And `lights_day`, which lifts the day's
//! fill for a dull day.
//!
//! **The look never fights the show.** While a show plays — the music
//! followed, a script asked — the look waits, however the hour or the mode
//! moves; a show that hands the room back hands it to the look in force
//! ([`super::light_show::hand_back`]). The look takes the room only when what
//! plays is a look, or nothing does. A scheduled script begins only over a
//! look or nothing, and only while the mode follows the schedule.
//!
//! **A world with no schedule begins one from the file** — the day at
//! sunrise, the evening at sunset, the night at bedtime — written once, so
//! from then on the schedule is the world's to change.
//!
//! **A look fades.** A look's beat is a second, so its transition is counted
//! in seconds: the settings' day fade while the mode holds, their change
//! fade when the mode changes or the look first takes the room, ten seconds
//! when the day is said to be dull.
//!
//! **A look coming in is asked a step at a time** ([`Ramp`]): each step fades
//! to where the room should be at the step's end, and is not asked while the
//! one before is still fading, so the room never jumps and the look is whole
//! on the instant its entry fires. The day it comes in from is the day as it
//! was when it began to, and its cloud is not read meanwhile.

use std::sync::Arc;

use chrono::DateTime;
use effector_bridge::show::arrange::Planned;
use effector_bridge::show::conductor::When;
use effector_bridge::show::library::named;
use effector_bridge::show::palette::of_key;
use effector_bridge::show::plan::Room as PlanRoom;
use effector_bridge::show::transition::Transition;
use serde_json::{Map, Value};

use super::cloud::keep_cloud;
use super::light_show::{hand_back, unix_ms, Lit};
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::house::looks::day::Sky;
use crate::house::looks::ramp::Ramp;
use crate::house::looks::schedule::{seed, Clock, Does, Entry};
use crate::house::looks::settings::{Settings, Tuned};
use crate::house::looks::sun::next_set;
use crate::house::looks::{
    choose, draw, follows_schedule, load, score, Drawn, Look, Looks, Room, Target,
};
use crate::house::rooms::house_room;
use crate::house::Mode;
use crate::sim::light_show::{is_look, is_scheduled, Fired, LightShow, LookOn, SCHEDULED};
use crate::world::Hosted;

/// How long a look fades when the day is said to be dull or bright again.
pub const SAID_FADE: f64 = 10.0;

/// The tempo a scheduled script plays at.
pub const SCRIPT_TEMPO: f64 = 120.0;

/// What has the room now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Stage {
    /// A look.
    Look,
    /// A scheduled script.
    Scheduled,
    /// A show: the look waits.
    Show,
    /// Nothing: the room is the bulbs' own, or a show is handing it back.
    Empty,
}

/// What has the room at `now`.
pub fn on_stage(show: &LightShow, now: f64) -> Stage {
    match show.playing.as_ref().and_then(|p| p.timeline.playing(now)) {
        Some(name) if is_look(name) => Stage::Look,
        Some(name) if is_scheduled(name) => Stage::Scheduled,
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

/// Whether the look `now` is to be put on `show`, `stage` having the room at
/// `at`: nothing or another look has it, or something a show left rides on
/// the look, which would colour it until it is let go. Each step of a look
/// coming in is one of its own, however little it moves, and so is the look
/// whole.
pub fn wanted(show: &LightShow, now: &LookOn, stage: Stage, at: f64) -> bool {
    stage != Stage::Look
        || show.look.as_ref().is_none_or(|was| {
            moved(was, now) || was.until != now.until || was.name != now.name
        })
        || show.playing.as_ref().is_some_and(|p| p.timeline.ridden(at))
}

/// How long `now` fades in over `was`, on a stage holding `stage`: the day's
/// fade while a look holds the room and the mode holds; the change's
/// otherwise.
pub fn fade_for(was: Option<&LookOn>, now: &LookOn, stage: Stage, tuned: &Tuned) -> f64 {
    match was {
        Some(w) if stage == Stage::Look && w.mode == now.mode => tuned.fade_day,
        _ => tuned.fade_change,
    }
}

/// Whether the look `was` goes on holding the room in `mode`: what follows it
/// is the day or the schedule moving on.
pub fn goes_on(was: Option<&LookOn>, stage: Stage, mode: Option<Mode>) -> bool {
    stage == Stage::Look && was.is_some_and(|w| w.mode == mode)
}

/// When the step of `ramp` asked at `now` ends: the end of the one standing,
/// `was`, while it goes on and is not over; otherwise the first at least
/// `least` ms off.
pub fn aim(ramp: &Ramp, was: Option<&LookOn>, now: f64, least: f64) -> f64 {
    was.and_then(|w| w.until)
        .map(|u| u as f64)
        .filter(|u| *u > now && *u <= ramp.at)
        .unwrap_or_else(|| ramp.step_end(now, least))
}

/// What to do about a scheduled script at `now`.
#[derive(Clone, Debug, PartialEq)]
pub enum ScriptStep {
    /// Nothing.
    Keep,
    /// Begin the entry's script, fired at `start`, until `until`.
    Begin {
        id: String,
        script: String,
        start: f64,
        until: f64,
    },
    /// The script playing is over, or the mode no longer follows the
    /// schedule: hand the room back to the look.
    End,
}

/// What to do about the schedule's scripts at `now`, the room holding
/// `stage`, the mode `mode`, the script last begun `fired`.
pub fn script_step(
    clock: &Clock,
    entries: &[Entry],
    stage: Stage,
    mode: Option<Mode>,
    fired: Option<&Fired>,
    now: f64,
) -> ScriptStep {
    let follows = follows_schedule(mode);
    if stage == Stage::Scheduled {
        let over = fired.is_none_or(|f| now >= f.until as f64);
        return match over || !follows {
            true => ScriptStep::End,
            false => ScriptStep::Keep,
        };
    }
    if !follows || !matches!(stage, Stage::Look | Stage::Empty) {
        return ScriptStep::Keep;
    }
    let Some((f, until)) = clock.playing(entries, now) else {
        return ScriptStep::Keep;
    };
    let begun = fired.is_some_and(|x| x.id == f.entry.id && x.start == f.at as u64);
    match (&f.entry.does, begun) {
        (Does::Script { script, .. }, false) => ScriptStep::Begin {
            id: f.entry.id.clone(),
            script: script.clone(),
            start: f.at,
            until,
        },
        _ => ScriptStep::Keep,
    }
}

fn text(args: &Map<String, Value>, key: &str) -> Option<String> {
    let s = args.get(key)?.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_lowercase())
}

/// Everything a look is drawn from.
pub(super) struct Ctx {
    pub(super) looks: Looks,
    pub(super) room: PlanRoom,
    pub(super) entries: Vec<Entry>,
    pub(super) settings: Settings,
    pub(super) tuned: Tuned,
    pub(super) mode: Option<Mode>,
    /// The sky the day is drawn under: the one it was when a look coming in
    /// began to.
    pub(super) sky: Sky,
    pub(super) fired: Option<Fired>,
    /// The look coming in, if one is.
    pub(super) ramp: Option<Ramp>,
}

impl Ctx {
    pub(super) fn clock(&self) -> Clock<'_> {
        Clock {
            place: &self.looks.place,
            night_at: self.tuned.night_at,
        }
    }
}

/// A look drawn now, and what it could not reach, said.
struct Evaluated {
    look: LookOn,
    said: Option<String>,
}

/// The look `ctx` calls for at `now`, drawn on the lights `reached` names;
/// while one comes in and the mode shows it, the room as it should be at
/// `aim` of its ramp, and that instant.
fn drawn_at(
    ctx: &Ctx,
    reached: &[String],
    now: f64,
    aim: impl Fn(&Ramp) -> f64,
) -> (Drawn, Option<u64>) {
    let room = Room {
        fixtures: &ctx.room.fixtures,
        reached,
    };
    let drawn = |look: &Look, at: f64| {
        let chosen = choose(ctx.mode, look.clone());
        draw(&chosen, &ctx.looks, &ctx.tuned, &room, at, ctx.sky)
    };
    // A mode with a look of its own shows neither.
    let shows = |r: &&Ramp| choose(ctx.mode, r.from.clone()) != choose(ctx.mode, r.to.clone());
    let Some(ramp) = ctx.ramp.as_ref().filter(shows) else {
        let (scheduled, _) = ctx.clock().look(&ctx.entries, &ctx.looks, now);
        return (drawn(&scheduled, now), None);
    };
    let end = aim(ramp);
    let from = drawn(&ramp.from, ramp.start);
    let to = drawn(&ramp.to, ramp.at);
    let targets = to
        .targets
        .into_iter()
        .map(|(light, t)| {
            let was = from.targets.get(&light).copied().unwrap_or(Target::OFF);
            (light, ramp.target(was, t, end))
        })
        .collect();
    let step = Drawn {
        name: format!("{} into {}", from.name, to.name),
        targets,
        unreached: to.unreached,
    };
    (step, Some(end as u64))
}

impl Runtime {
    /// Everything world `hosted`'s look is drawn from at `now` — its
    /// schedule begun from the file if it has none — or `None` for a mind
    /// that writes no looks.
    pub(super) fn looks_context(&self, hosted: &Hosted, now: f64) -> Result<Option<Ctx>, String> {
        let mind = self
            .mind_files()
            .ok_or("The house's looks cannot be read: there is no mind.")?;
        let Some(looks) = load(&mind).map_err(|e| format!("The house's looks are wrong: {e}"))?
        else {
            return Ok(None);
        };
        let room =
            house_room(&mind).map_err(|e| format!("The house's rooms cannot be read: {e}"))?;
        let entries = hosted.with_sim(|s| s.lights.schedule.get_or_insert_with(seed).clone());
        let (mode, settings, fired) = hosted.sim(|s| {
            (
                s.house.lit_mode(),
                s.lights.settings.clone(),
                s.lights.fired.clone(),
            )
        });
        let tuned = settings.tuned(&looks);
        let clock = Clock {
            place: &looks.place,
            night_at: tuned.night_at,
        };
        let ramp = clock.ramp(&entries, &looks, now);
        let seen = ramp.as_ref().map_or(now, |r| r.start);
        let sky = hosted.sim(|s| Sky {
            cloud: s.lights.cloud.now(seen as u64),
            brighter: s.lights.brighter_until.is_some_and(|u| (u as f64) > seen),
        });
        Ok(Some(Ctx {
            looks,
            room,
            entries,
            settings,
            tuned,
            mode,
            sky,
            fired,
            ramp,
        }))
    }

    /// The look `ctx` calls for at `now`, drawn on the lights `lit` reaches:
    /// while one comes in, the step that ends at `aim` of its ramp.
    fn evaluate(ctx: &Ctx, lit: &Lit, now: f64, aim: impl Fn(&Ramp) -> f64) -> Evaluated {
        let reached: Vec<String> = lit.lights.iter().map(|p| p.light.name.clone()).collect();
        let (drawn, until) = drawn_at(ctx, &reached, now, aim);
        let mut missing = drawn.unreached.clone();
        missing.extend(ctx.room.unlit.iter().map(|s| format!("spot {s} (no bulb)")));
        let said = (!missing.is_empty()).then(|| {
            format!(
                "Not lit, the house not reaching them: {}.",
                missing.join(", ")
            )
        });
        Evaluated {
            look: LookOn {
                name: drawn.name.clone(),
                mode: ctx.mode,
                score: score(&drawn),
                targets: drawn.targets,
                until,
            },
            said,
        }
    }

    /// Put `look` on world `hosted`'s timeline, faded in over `fade`
    /// seconds, unless a show has the room by then.
    async fn put_look(&self, hosted: &Hosted, look: LookOn, fade: f64) -> (bool, String) {
        self.change_show(
            hosted,
            "A show has the room: the look waits.",
            |s, now, lights| {
                if matches!(on_stage(s, now), Stage::Show | Stage::Scheduled) {
                    return Ok(false);
                }
                let t = &mut s.playing_mut().timeline;
                t.clear_hands(now);
                look.put(t, now, Transition::Fade(fade), lights)?;
                s.look = Some(look.clone());
                Ok(true)
            },
        )
        .await
    }

    /// Begin entry `id`'s `script`, fired at `start`, until `until`, faded in
    /// over `fade` seconds — unless a show has the room by then.
    async fn begin_script(
        &self,
        hosted: &Hosted,
        id: &str,
        script: &str,
        (start, until): (f64, f64),
        fade: f64,
    ) -> (bool, String) {
        let Some(entry) = named(script) else {
            return (false, format!("There is no script called {script}."));
        };
        let ask = Planned {
            name: format!("{SCHEDULED}{id}: {}", entry.name),
            score: entry.score(SCRIPT_TEMPO, of_key(None)),
            when: When::Now,
            repeat: true,
            transition: Transition::Fade(fade * SCRIPT_TEMPO / 60.0),
        };
        let fired = Fired {
            id: id.to_string(),
            start: start as u64,
            until: until as u64,
        };
        self.change_show(
            hosted,
            "A show has the room: the script waits.",
            |s, now, lights| {
                if matches!(on_stage(s, now), Stage::Show | Stage::Scheduled) {
                    return Ok(false);
                }
                s.playing_mut().timeline.ask(now, &ask, lights)?;
                s.fired = Some(fired.clone());
                Ok(true)
            },
        )
        .await
    }

    /// Hand the room back from a scheduled script to `look`, faded over
    /// `fade` seconds.
    async fn end_script(&self, hosted: &Hosted, look: LookOn, fade: f64) -> (bool, String) {
        self.change_show(hosted, "", |s, now, lights| {
            if on_stage(s, now) != Stage::Scheduled {
                return Ok(false);
            }
            s.look = Some(look.clone());
            hand_back(s, now, Transition::Fade(fade), lights).map(|_| true)
        })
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
                let had = matches!(on_stage(s, now), Stage::Look | Stage::Scheduled);
                s.look = None;
                if had {
                    if let Some(p) = s.playing.as_mut() {
                        p.timeline.stop(now, Transition::Fade(4.0));
                    }
                }
                Ok(true)
            })
            .await;
        tracing::info!("lights: the house has no looks now: {line}");
    }

    /// Keep world `hosted`'s look: its scheduled scripts begun and ended, and
    /// the look drawn afresh and put on its lights when it has moved enough
    /// to see — never over a show.
    pub(super) async fn keep_look(&self, hosted: &Arc<Hosted>) {
        if hosted.sim(|s| s.house.table().is_none()) {
            return;
        }
        let now = unix_ms();
        let stage = hosted.sim(|s| on_stage(&s.lights, now));
        if stage == Stage::Show {
            return;
        }
        let ctx = match self.looks_context(hosted, now) {
            Ok(Some(c)) => c,
            Ok(None) => return self.retire_look(hosted).await,
            Err(why) => {
                tracing::debug!("lights: no look can be drawn: {why}");
                return;
            }
        };
        if ctx.ramp.is_none() {
            keep_cloud(hosted, &ctx.looks, now);
        }
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => {
                tracing::debug!("lights: no look can be drawn: {why}");
                return;
            }
        };
        let was = hosted.sim(|s| s.lights.look.clone());
        let on = was
            .as_ref()
            .filter(|_| goes_on(was.as_ref(), stage, ctx.mode));
        let least = match on {
            Some(_) => 0.0,
            None => ctx.tuned.fade_change * 1_000.0,
        };
        let e = Self::evaluate(&ctx, &lit, now, |r| aim(r, on, now, least));
        let step = script_step(
            &ctx.clock(),
            &ctx.entries,
            stage,
            ctx.mode,
            ctx.fired.as_ref(),
            now,
        );
        match step {
            ScriptStep::Begin {
                id,
                script,
                start,
                until,
            } => {
                let (ok, line) = self
                    .begin_script(hosted, &id, &script, (start, until), ctx.tuned.fade_change)
                    .await;
                tracing::info!(ok, entry = %id, "lights: a scheduled script: {line}");
                return;
            }
            ScriptStep::End => {
                let (ok, line) = self.end_script(hosted, e.look, ctx.tuned.fade_change).await;
                tracing::info!(ok, "lights: a scheduled script handed back: {line}");
                return;
            }
            ScriptStep::Keep if stage == Stage::Scheduled => return,
            ScriptStep::Keep => {}
        }
        let (wanted, fading) = hosted.sim(|s| {
            let p = s.lights.playing.as_ref();
            (
                wanted(&s.lights, &e.look, stage, now),
                p.is_some_and(|p| p.timeline.handing_over(now)),
            )
        });
        // A step begun while the room is still being handed to the look
        // before it would jump to that look.
        let step_waits = on.is_some() && e.look.until.is_some() && fading;
        if !wanted || step_waits {
            return;
        }
        let fade = match (on, e.look.until) {
            (Some(_), Some(until)) => (until as f64 - now) / 1_000.0,
            _ => fade_for(was.as_ref(), &e.look, stage, &ctx.tuned),
        };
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
        let now = unix_ms();
        let ctx = match self.looks_context(hosted, now) {
            Ok(Some(c)) => c,
            Ok(None) => {
                return (
                    false,
                    "The house has no looks: they are the mind's house/looks.yaml.".into(),
                )
            }
            Err(why) => return (false, why),
        };
        let p = &ctx.looks.place;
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
        if matches!(stage, Stage::Show | Stage::Scheduled) {
            return (
                true,
                format!("{first} A show has the room: the look waits for it."),
            );
        }
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => return (true, format!("{first} {why}")),
        };
        let ctx = Ctx {
            sky: Sky {
                brighter: until.is_some(),
                ..ctx.sky
            },
            ..ctx
        };
        let e = Self::evaluate(&ctx, &lit, now, |r| r.step_end(now, SAID_FADE * 1_000.0));
        let name = e.look.name.clone();
        let (ok, line) = self.put_look(hosted, e.look, SAID_FADE).await;
        let mut out = format!("{first} The room is in the {name} look. {line}");
        if let Some(said) = e.said {
            out = format!("{out} {said}");
        }
        (ok, out)
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use effector_bridge::show::conductor::{Conductor, Drawings};
    use effector_bridge::show::light::Light;
    use effector_bridge::show::render::Cell;
    use effector_bridge::show::timeline::Piece;
    use serde_json::json;

    use super::*;
    use crate::house::looks::draw::tests::{fixtures, reached};
    use crate::house::looks::schedule::tests::{darwin, looks};

    fn room() -> Vec<Light> {
        vec![Light {
            name: "wiz_1".into(),
            angle: 0.0,
            depth: 0.0,
            run: "a".into(),
            at: [0.0, 0.0],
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
            until: None,
        }
    }

    /// A house whose day keeps the kitchen lit and whose evening comes in
    /// over the hour before 19:00, drawn in `mode` at `now`.
    fn coming(mode: Option<Mode>, now: f64) -> Ctx {
        let mut looks = looks();
        looks.day.keep = BTreeMap::from([(
            "kitchen".to_string(),
            Target {
                kelvin: 4000,
                level: 20,
            },
        )]);
        // The sun in the window under a clear sky: the day's fill is out.
        looks.day.windows = vec![270.0];
        let entry = |v: serde_json::Value| Entry::from_args(v.as_object().unwrap(), &looks);
        let entries = vec![
            entry(json!({"id": "day", "at": "06:00", "look": "day"})).unwrap(),
            entry(json!({"id": "evening", "at": "19:00", "look": "evening", "over": 60})).unwrap(),
        ];
        let settings = Settings::default();
        let tuned = settings.tuned(&looks);
        let ramp = Clock {
            place: &looks.place,
            night_at: tuned.night_at,
        }
        .ramp(&entries, &looks, now);
        Ctx {
            room: PlanRoom {
                fixtures: fixtures(),
                ..PlanRoom::default()
            },
            looks,
            entries,
            settings,
            tuned,
            mode,
            sky: Sky {
                cloud: Some(0.0),
                brighter: false,
            },
            fired: None,
            ramp,
        }
    }

    /// The whites of the desk, the table and the kitchen in `d`.
    fn whites(d: &Drawn) -> [(u16, u8); 3] {
        ["wiz_5", "wiz_4", "wiz_12"].map(|l| (d.targets[l].kelvin, d.targets[l].level))
    }

    /// **The evening comes in over its hour**: the day until it begins, every
    /// evening light on from then, halfway at the half hour, whole at the
    /// firing and the same after it; the day's own light goes evenly to its
    /// evening.
    #[test]
    fn the_evening_comes_in_over_its_hour() {
        let at = |h, m| {
            let now = darwin(0, h, m);
            drawn_at(&coming(None, now), &reached(), now, |r| {
                aim(r, None, now, 0.0)
            })
        };
        let (day, until) = at(17, 59);
        assert_eq!((day.name.as_str(), until), ("day", None));
        assert_eq!(day.targets["wiz_5"].level, 0);
        assert_eq!(day.targets["wiz_12"].level, 20);
        let (first, until) = at(18, 0);
        assert_eq!(first.name, "day into evening");
        assert_eq!(until, Some(darwin(0, 18, 1) as u64));
        assert_eq!(whites(&first), [(4000, 10), (2700, 11), (4000, 20)]);
        let (half, until) = at(18, 29);
        assert_eq!(until, Some(darwin(0, 18, 30) as u64));
        assert_eq!(whites(&half), [(4000, 23), (2700, 30), (4000, 15)]);
        let (last, until) = at(18, 59);
        assert_eq!(until, Some(darwin(0, 19, 0) as u64));
        let (evening, over) = at(19, 0);
        assert_eq!((evening.name.as_str(), over), ("evening", None));
        assert_eq!(whites(&evening), [(4000, 35), (2700, 50), (2700, 0)]);
        assert_eq!(last.targets, evening.targets, "whole as it fires");
        assert_eq!(at(20, 0).0.targets, evening.targets);
    }

    /// **A mode with a look of its own keeps it while one comes in**; one that
    /// follows the schedule has its own touch on both.
    #[test]
    fn a_mode_keeps_its_look_while_one_comes_in() {
        let now = darwin(0, 18, 30);
        let of = |mode| {
            drawn_at(&coming(Some(mode), now), &reached(), now, |r| {
                aim(r, None, now, 0.0)
            })
        };
        for (mode, name) in [
            (Mode::Away, "off"),
            (Mode::Asleep, "night"),
            (Mode::Party, "evening"),
        ] {
            let (d, until) = of(mode);
            assert_eq!((d.name.as_str(), until), (name, None));
        }
        let (d, until) = of(Mode::Watching);
        assert_eq!(d.name, "watching day into watching evening");
        assert!(until.is_some());
        assert!(d.targets["wiz_5"].level <= 15, "no brighter than watching");
    }

    /// The room's first light on `show` at `t`: its white and its percent.
    fn shown(show: &LightShow, t: f64) -> (f64, f64) {
        let timeline = &show.playing.as_ref().unwrap().timeline;
        let drawn = Conductor::draw(timeline, &room(), &mut Drawings::default()).unwrap();
        match drawn.frame(t).unwrap().cells[0] {
            Cell::White { kelvin, level } => (kelvin, (level * 1e8).round() / 1e6),
            other => panic!("{other:?}"),
        }
    }

    /// Keep a look coming in from nothing to 60% over the hour from 0 on
    /// `show`, as the keeping does, every two seconds from `from` to `to`.
    fn keep(show: &mut LightShow, from: f64, to: f64) {
        let ramp = Ramp {
            from: Look::Day,
            to: Look::named("evening"),
            start: 0.0,
            at: 3_600_000.0,
        };
        let mut now = from;
        while now < to {
            let was = show.look.clone();
            let end = aim(&ramp, was.as_ref(), now, 0.0);
            let whole = now >= ramp.at;
            let level = ramp.target(Target::OFF, Target::new(2700.0, 0.6), end).level;
            let mut next = look(if whole { "evening" } else { "coming" }, None, level);
            next.until = (!whole).then_some(end as u64);
            let t = &mut show.playing_mut().timeline;
            let waits = next.until.is_some() && t.handing_over(now);
            if wanted(show, &next, Stage::Look, now) && !waits {
                let fade = if whole { 60.0 } else { (end - now) / 1_000.0 };
                let t = &mut show.playing_mut().timeline;
                next.put(t, now, Transition::Fade(fade), &room()).unwrap();
                t.prune(now);
                show.look = Some(next);
            }
            now += 2_000.0;
        }
    }

    /// A room dark under the day's look.
    fn dark() -> LightShow {
        let mut s = LightShow::default();
        let day = look("day", None, 0);
        let t = &mut s.playing_mut().timeline;
        day.put(t, -100_000.0, Transition::Cut, &room()).unwrap();
        s.look = Some(day);
        s
    }

    /// **The room rises without a jump and is whole at the firing**, its
    /// steps joined, a light's brightness never falling nor moving two points
    /// in two seconds once it is on.
    #[test]
    fn the_steps_join() {
        let mut s = dark();
        let mut before = 0.0;
        for n in 0..1_860 {
            let now = 700.0 + f64::from(n) * 2_000.0;
            keep(&mut s, now, now + 1.0);
            let (_, level) = shown(&s, now + 1_999.0);
            assert!(level >= before - 1e-9, "{now}: {before} to {level}");
            if now > 62_000.0 {
                assert!(level - before < 2.0, "{now}: {before} to {level}");
            }
            before = level;
        }
        assert_eq!(before, 60.0);
        let mut s = dark();
        keep(&mut s, 700.0, 1_800_000.0);
        assert_eq!(shown(&s, 1_800_000.0), (2700.0, 35.0), "halfway");
        keep(&mut s, 1_800_700.0, 3_600_000.0);
        assert_eq!(shown(&s, 3_600_000.0), (2700.0, 60.0), "whole at the firing");
    }

    /// **A restart in the middle goes on from where the room should be**: no
    /// keeping for ten minutes, and within a minute after it the room is where
    /// the hour has it.
    #[test]
    fn a_restart_goes_on() {
        let mut s = dark();
        keep(&mut s, 700.0, 1_200_000.0);
        let json = serde_json::to_string(&s).unwrap();
        let mut s: LightShow = serde_json::from_str(&json).unwrap();
        let held = shown(&s, 1_799_000.0).1;
        assert_eq!(held, 27.0, "held where the last step left it");
        keep(&mut s, 1_800_700.0, 1_860_000.0);
        assert!(shown(&s, 1_800_800.0).1 - held < 1.0, "no jump");
        assert_eq!(shown(&s, 1_860_000.0).1, 36.0);
    }

    /// **A step stands until its end**: the one asked is the one the next
    /// look aims at, and a change of mode aims past its own fade.
    #[test]
    fn a_step_stands_until_its_end() {
        let ramp = Ramp {
            from: Look::Day,
            to: Look::named("evening"),
            start: 0.0,
            at: 3_600_000.0,
        };
        let mut was = look("coming", None, 20);
        was.until = Some(120_000);
        assert_eq!(aim(&ramp, Some(&was), 59_000.0, 0.0), 120_000.0);
        assert_eq!(aim(&ramp, Some(&was), 120_000.0, 0.0), 180_000.0);
        assert_eq!(aim(&ramp, None, 59_000.0, 4_000.0), 120_000.0);
        assert!(goes_on(Some(&was), Stage::Look, None));
        assert!(!goes_on(Some(&was), Stage::Look, Some(Mode::Watching)));
        assert!(!goes_on(Some(&was), Stage::Show, None));
        assert!(!goes_on(None, Stage::Look, None));
    }

    fn tuned() -> Tuned {
        Settings {
            fade_day: Some(90.0),
            fade_change: Some(3.0),
            ..Settings::default()
        }
        .tuned(&looks())
    }

    /// **What has the room is told by what plays**: a look, a scheduled
    /// script, a show, or nothing.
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
        let show = |name: &str| Planned {
            name: name.into(),
            score: "tempo 120\n1 bar: wash red".into(),
            when: When::Now,
            repeat: true,
            transition: Transition::Cut,
        };
        s.playing_mut()
            .timeline
            .ask(20.0, &show("scheduled: fri: glow"), &room())
            .unwrap();
        assert_eq!(on_stage(&s, 30.0), Stage::Scheduled);
        s.playing_mut()
            .timeline
            .ask(40.0, &show("glow"), &room())
            .unwrap();
        assert_eq!(on_stage(&s, 50.0), Stage::Show);
    }

    /// **A look moves when an eye would see it**, and fades the settings'
    /// day fade while the mode holds, their change fade when the mode
    /// changed or it first takes the room.
    #[test]
    fn a_look_moves_and_fades() {
        let t = tuned();
        let was = look("day", Some(Mode::Home), 40);
        assert!(!moved(&was, &look("day", Some(Mode::Home), 41)));
        assert!(moved(&was, &look("day", Some(Mode::Home), 45)));
        let mut other = look("day", Some(Mode::Home), 40);
        other.targets.insert("wiz_2".into(), Target::OFF);
        assert!(moved(&was, &other));
        let now = look("evening", Some(Mode::Home), 30);
        assert_eq!(fade_for(Some(&was), &now, Stage::Look, &t), 90.0);
        assert_eq!(
            fade_for(
                Some(&was),
                &look("watching", Some(Mode::Watching), 10),
                Stage::Look,
                &t
            ),
            3.0
        );
        assert_eq!(fade_for(None, &now, Stage::Look, &t), 3.0);
        assert_eq!(fade_for(Some(&was), &now, Stage::Empty, &t), 3.0);
    }

    /// **A look a show's colours were left on is put up again, without
    /// them**, though the look itself has not moved: a world kept from
    /// before, or a hand that came as the show ended.
    #[test]
    fn a_look_with_a_shows_colours_on_it_is_put_up_again() {
        let day = look("day", None, 40);
        let mut s = LightShow::default();
        let put = |s: &mut LightShow, at: f64| {
            let t = &mut s.playing_mut().timeline;
            t.clear_hands(at);
            t.ask(at, &day.ask(Transition::Cut), &room()).unwrap();
            s.look = Some(day.clone());
        };
        assert!(wanted(&s, &day, Stage::Empty, 0.0));
        put(&mut s, 0.0);
        assert!(!wanted(&s, &day, Stage::Look, 10.0));
        let pink = Piece::of("pink", "tempo 120\n1 bar: wash #ff00bf @0.15", &room()).unwrap();
        s.playing_mut()
            .timeline
            .overlay(20.0, 20.0, "blend", Some(pink), true);
        assert!(wanted(&s, &day, Stage::Look, 30.0));
        put(&mut s, 40.0);
        assert!(!wanted(&s, &day, Stage::Look, 50.0));
    }

    /// **A scheduled script begins once, over a look or nothing, while the
    /// mode follows the schedule; it ends when its minutes run out or the
    /// mode stops following; a show is never played over.**
    #[test]
    fn a_scheduled_script_begins_once_and_ends() {
        let l = looks();
        let clock = Clock {
            place: &l.place,
            night_at: l.night_at,
        };
        let args = json!({"id": "glow", "at": "20:00", "script": "glow", "minutes": 30});
        let entries = vec![Entry::from_args(args.as_object().unwrap(), &l).unwrap()];
        let at = darwin(0, 20, 5);
        let home = Some(Mode::Home);
        let begin = script_step(&clock, &entries, Stage::Look, home, None, at);
        assert_eq!(
            begin,
            ScriptStep::Begin {
                id: "glow".into(),
                script: "glow".into(),
                start: darwin(0, 20, 0),
                until: darwin(0, 20, 30)
            }
        );
        let fired = Fired {
            id: "glow".into(),
            start: darwin(0, 20, 0) as u64,
            until: darwin(0, 20, 30) as u64,
        };
        assert_eq!(
            script_step(&clock, &entries, Stage::Look, home, Some(&fired), at),
            ScriptStep::Keep,
            "begun once: a show that took it over is not followed by it again"
        );
        assert_eq!(
            script_step(&clock, &entries, Stage::Show, home, None, at),
            ScriptStep::Keep,
            "never over a show"
        );
        assert_eq!(
            script_step(
                &clock,
                &entries,
                Stage::Look,
                Some(Mode::Watching),
                None,
                at
            ),
            ScriptStep::Keep,
            "never in a mode that overrides the schedule"
        );
        assert_eq!(
            script_step(&clock, &entries, Stage::Scheduled, home, Some(&fired), at),
            ScriptStep::Keep
        );
        assert_eq!(
            script_step(
                &clock,
                &entries,
                Stage::Scheduled,
                home,
                Some(&fired),
                darwin(0, 20, 30)
            ),
            ScriptStep::End,
            "its minutes run out"
        );
        assert_eq!(
            script_step(
                &clock,
                &entries,
                Stage::Scheduled,
                Some(Mode::Away),
                Some(&fired),
                at
            ),
            ScriptStep::End,
            "the mode stopped following"
        );
    }
}
