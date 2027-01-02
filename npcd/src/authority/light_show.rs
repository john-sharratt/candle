//! The lights terminal's show (`docs/house_lights.md` §2, §6.9): its verbs —
//! `lights_play`, `lights_stop`, `lights_song`, `lights_mood`,
//! `lights_follow`, `lights_library`, `lights_scenario` — and the loop that keeps the show.
//!
//! **The show is the world's** ([`crate::sim::light_show`]). A verb changes
//! the world's timeline, written one version above the last, and only then is
//! the whole show sent to the agent owning the lights (`agent::lights`):
//! whichever agent holds the world's lights key, or — none holding it — the
//! one the gateway gives it to, which takes it. Every [`KEEP_EVERY`] the world's
//! leaseholder sends the show again, so an owner that died is replaced within
//! that, its successor carrying on at the same instant from the same timeline
//! and putting the room back from the world's reading. The house's WiZ key
//! goes with a call only when the owner asks for it.
//!
//! **Following the music** is the same loop: while the world says the lights
//! follow it, `zenj` is asked what plays — a DJ's track, live music's mood,
//! or silence — and a track that is new or moved on its grid is arranged, a
//! mood that moved is played, and silence after music hands the room back.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use agent::lights::LightsCall;
use cluster::member::AppMember;
use effector_bridge::show::arrange::{for_mood, moved, new_song, Feed, Mood, Planned, SongMap};
use effector_bridge::show::conductor::When;
use effector_bridge::show::follow;
use effector_bridge::show::library::{all, named};
use effector_bridge::show::light::Light;
use effector_bridge::show::palette::of_track;
use effector_bridge::show::scenario::{self, Scenario};
use effector_bridge::show::score::parse;
use effector_bridge::show::stage::{Placed, Show, Taken};
use effector_bridge::show::transition::Transition;
use host::cluster::bus::ask;
use serde_json::{json, Map, Value};
use tokio::time::{interval, MissedTickBehavior};

use super::light_ready::Looks;
use super::light_unheard::Unheard;
use crate::bridge::finding::WIZ;
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::house::rooms::room_lights;
use crate::sim::light_show::LightShow;
use crate::sim::terminals::Device;
use crate::world::Hosted;

/// The show's verbs.
pub const SHOW_ACTS: &[&str] = &[
    "lights_play",
    "lights_stop",
    "lights_song",
    "lights_mood",
    "lights_follow",
    "lights_library",
    "lights_scenario",
];

/// Whether `tool` is one of the show's verbs.
pub fn is_show(tool: &str) -> bool {
    SHOW_ACTS.contains(&tool)
}

/// How often the world's leaseholder sends the show to the agent owning the
/// lights, and asks after the music while the lights follow it.
pub const KEEP_EVERY: Duration = Duration::from_secs(2);

/// What the DJ's side is asked on: the music now.
pub const SONG_TOPIC: &str = "dj/song";

/// How long the DJ's side is given to answer.
const FOLLOW_WAIT: Duration = Duration::from_secs(3);

/// How long before a scenario's first beat it is asked for, so every bulb has
/// it by then.
const LEAD_MS: f64 = 1_000.0;

/// How long a looped scenario goes round before the room is given back,
/// nobody having stopped it.
const LOOPED_MS: f64 = 30.0 * 60_000.0;

/// The line a mood that has not moved answers.
const UNMOVED: &str = "The music has not moved: the look stays.";

fn text(args: &Map<String, Value>, key: &str) -> Option<String> {
    let s = args.get(key)?.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_string())
}

/// The scenarios, one a line, in the order they are walked through.
pub fn scenarios() -> String {
    let lines: Vec<String> = scenario::ALL
        .iter()
        .enumerate()
        .map(|(n, s)| {
            format!(
                "{}. {} ({:.0} s): {}. Watch for: {}.",
                n + 1,
                s.name,
                s.seconds(),
                s.about,
                s.watch
            )
        })
        .collect();
    format!("The scenarios:\n{}", lines.join("\n"))
}

/// Play scenario `s` from a moment after `now`, in place of whatever show
/// plays — once, or `looped` round again for [`LOOPED_MS`] — and hand the
/// room back when it is over.
pub fn play_scenario(
    show: &mut LightShow,
    s: &Scenario,
    looped: bool,
    now: f64,
    lights: &[Light],
) -> Result<(), String> {
    let first = now + LEAD_MS;
    let p = show.playing_mut();
    p.timeline.clear_from(now);
    p.timeline.clear_hands(now);
    let mut at = first;
    loop {
        let (asks, end) = s.plan(at)?;
        for a in &asks {
            p.timeline.ask(now, a, lights)?;
        }
        at = end;
        if !looped || at - first >= LOOPED_MS {
            break;
        }
    }
    hand_back(show, at, Transition::Fade(4.0), lights)
}

/// The number `args` carry under `key`: a JSON number, or a string holding
/// one, which is how the act grammar carries a decimal.
fn number(args: &Map<String, Value>, key: &str) -> Option<f64> {
    match args.get(key)? {
        Value::String(s) => s.trim().parse().ok(),
        v => v.as_f64(),
    }
    .filter(|n: &f64| n.is_finite())
}

/// The transition `args` names, or `default`.
fn transition(args: &Map<String, Value>, default: Transition) -> Result<Transition, String> {
    match text(args, "transition") {
        Some(t) => Transition::parse(&t),
        None => Ok(default),
    }
}

/// When `args` says an ask begins: now, interrupt or queue.
fn when(args: &Map<String, Value>) -> Result<When, String> {
    match text(args, "when").as_deref() {
        None | Some("now") => Ok(When::Now),
        Some("interrupt") => Ok(When::Interrupt),
        Some("queue") => Ok(When::Queue),
        Some(other) => Err(format!("`{other}` is no when: now, interrupt or queue")),
    }
}

/// The ask `lights_play`'s `args` make: a score, or a library script in a
/// key at a tempo.
pub fn play_ask(args: &Map<String, Value>) -> Result<Planned, String> {
    let (name, score, own_repeat) = match (text(args, "score"), text(args, "script")) {
        (Some(score), None) => {
            parse(&score).map_err(|e| format!("The score is wrong: {e}"))?;
            ("your show".to_string(), score, false)
        }
        (None, Some(script)) => {
            let e = named(&script).ok_or_else(|| {
                format!("There is no script called {script}: `lights_library` lists them.")
            })?;
            let tempo = number(args, "tempo").unwrap_or(120.0).clamp(40.0, 200.0);
            let key = text(args, "key");
            (
                e.name.to_string(),
                e.score(tempo, of_track(key.as_deref(), e.genres.first().copied())),
                e.repeat,
            )
        }
        (Some(_), Some(_)) => return Err("Give a score or a script, not both.".into()),
        (None, None) => return Err("Give the show's score, or a script by name.".into()),
    };
    Ok(Planned {
        name,
        score,
        when: when(args)?,
        repeat: args
            .get("repeat")
            .and_then(Value::as_bool)
            .unwrap_or(own_repeat),
        transition: transition(args, Transition::Fade(2.0))?,
    })
}

/// The mood `lights_mood`'s `args` describe.
pub fn mood_of(args: &Map<String, Value>) -> Result<Mood, String> {
    let energy =
        number(args, "energy").ok_or("Say how hard the music is going: energy, 0 to 1.")?;
    Ok(Mood {
        bpm: number(args, "bpm"),
        energy: energy.clamp(0.0, 1.0) as f32,
        genre: text(args, "genre"),
        key: text(args, "key"),
    })
}

/// The library, a script a line.
pub fn library() -> String {
    let lines: Vec<String> = all()
        .map(|e| {
            let sections: Vec<String> = e
                .sections
                .iter()
                .map(|s| format!("{s:?}").to_lowercase())
                .collect();
            let genres = match e.genres.is_empty() {
                true => "any music".to_string(),
                false => e
                    .genres
                    .iter()
                    .map(|g| format!("{g:?}"))
                    .collect::<Vec<_>>()
                    .join(", "),
            };
            let kind = if e.repeat { "loops" } else { "once" };
            format!(
                "- {} ({}; {}; {kind}): {}",
                e.name,
                sections.join(", "),
                genres,
                e.about
            )
        })
        .collect();
    format!(
        "The library's {} scripts:\n{}",
        lines.len(),
        lines.join("\n")
    )
}

pub(super) fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// Light a DJ's track from `map` at `now`: the section playing and every one
/// to come, over what was scheduled ([`follow::light`]).
pub fn light_song(
    show: &mut LightShow,
    map: &SongMap,
    now: f64,
    lights: &[Light],
) -> Result<(), String> {
    let p = show.playing_mut();
    follow::light(&mut p.timeline, map, p.song.as_ref(), now, lights)
        .map_err(|why| format!("The track cannot be lit: {why}"))?;
    p.song = Some(map.clone());
    p.mood = None;
    Ok(())
}

/// Light the room to live music's `mood` at `now`; `false` when it has not
/// moved from the one the room is lit to, and nothing changes.
pub fn light_mood(
    show: &mut LightShow,
    mood: Mood,
    now: f64,
    lights: &[Light],
) -> Result<bool, String> {
    let unmoved = show
        .playing
        .as_ref()
        .and_then(|p| p.mood.as_ref())
        .is_some_and(|was| !moved(was, &mood));
    if unmoved {
        return Ok(false);
    }
    let ask = for_mood(&mood, now as u64);
    let p = show.playing_mut();
    p.timeline.ask(now, &ask, lights)?;
    p.mood = Some(mood);
    p.song = None;
    Ok(true)
}

/// Hand the room back from `now` by `t`: to the house's look when one is in
/// force (`docs/house_lights.md` §4.6), drawn on `lights`, else to what every
/// bulb showed before the show.
pub fn hand_back(
    show: &mut LightShow,
    now: f64,
    t: Transition,
    lights: &[Light],
) -> Result<(), String> {
    let look = show.look.clone();
    let Some(p) = show.playing.as_mut() else {
        return Err("No show is playing.".into());
    };
    match look {
        Some(look) => {
            p.timeline.clear_from(now);
            p.timeline.clear_hands(now);
            look.put(&mut p.timeline, now, t, lights)?;
        }
        None => p.timeline.stop(now, t),
    }
    p.mood = None;
    p.song = None;
    Ok(())
}

/// The house's lights as a show plays them.
pub(super) struct Lit {
    /// Each light the house can reach, placed in its room at its address.
    pub(super) lights: Vec<Placed>,
    /// What the house holds for its bulbs: the key changes are signed with.
    creds: Map<String, Value>,
    /// The lights the rooms place that the house cannot reach.
    unknown: Vec<String>,
}

impl Lit {
    pub(super) fn lights(&self) -> Vec<Light> {
        self.lights.iter().map(|p| p.light.clone()).collect()
    }

    /// `line`, with the lights the house cannot reach named after it.
    fn noted(&self, line: String) -> String {
        match self.unknown.is_empty() {
            true => line,
            false => format!(
                "{line} Not reached, the house not knowing where they are: {}.",
                self.unknown.join(", ")
            ),
        }
    }
}

impl Runtime {
    /// The house's lights, each placed in its room and at its bulb's address,
    /// with what the house holds for them — and the lights the rooms place
    /// that the house cannot reach.
    pub(super) fn placed(&self, hosted: &Hosted) -> Result<Lit, String> {
        let mind = self
            .mind_files()
            .ok_or("The house's rooms cannot be read: there is no mind.")?;
        let placed =
            room_lights(&mind).map_err(|e| format!("The house's rooms cannot be read: {e}"))?;
        let (bulbs, house) = hosted.sim(|s| {
            (
                s.terminals
                    .lights()
                    .into_iter()
                    .cloned()
                    .collect::<Vec<Device>>(),
                s.terminals.house_creds(WIZ),
            )
        });
        let marked = self.rgb_only();
        let mut lights = Vec::new();
        let mut unknown = Vec::new();
        for light in placed {
            match bulbs
                .iter()
                .find(|b| b.name.eq_ignore_ascii_case(&light.name))
            {
                Some(b) if !b.finding.address.is_empty() => lights.push(Placed {
                    address: b.finding.address.clone(),
                    rgb_only: marked.contains(&light.name),
                    light,
                }),
                _ => unknown.push(light.name),
            }
        }
        if lights.is_empty() {
            return Err(
                "No light the rooms place is one the house can reach: survey the house network."
                    .into(),
            );
        }
        let creds = house
            .into_iter()
            .filter(|(k, _)| !k.starts_with('_'))
            .map(|(k, v)| (k, Value::from(v)))
            .collect();
        Ok(Lit {
            lights,
            creds,
            unknown,
        })
    }

    /// Change the world's show by `change`, made at the instant it is given
    /// on the room's lights, written one version above the last — refused
    /// whole, the world untouched, when it is wrong — then send it to the
    /// agent owning the lights. A change that says it changed nothing writes
    /// nothing and sends nothing, and answers `unchanged`.
    ///
    /// The change is tried on a copy first, so one that changes nothing never
    /// touches the world, then made under the world's lock on the show as it
    /// stands then, so a change made meanwhile is never written over.
    pub(super) async fn change_show(
        &self,
        hosted: &Hosted,
        unchanged: &str,
        change: impl Fn(&mut LightShow, f64, &[Light]) -> Result<bool, String>,
    ) -> (bool, String) {
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => return (false, why),
        };
        let now = unix_ms();
        let lights = lit.lights();
        let mut probe = hosted.sim(|s| s.lights.clone());
        match change(&mut probe, now, &lights) {
            Ok(true) => {}
            Ok(false) => return (true, unchanged.to_string()),
            Err(why) => return (false, why),
        }
        let made = hosted.with_sim(|s| {
            let mut next = s.lights.clone();
            let changed = change(&mut next, now, &lights)?;
            if changed {
                next.next_version(now as u64);
                s.lights = next;
            }
            Ok::<bool, String>(changed)
        });
        match made {
            Ok(true) => {
                let (ok, line) = self.send_show(hosted, &lit, false).await;
                (ok, lit.noted(line))
            }
            Ok(false) => (true, unchanged.to_string()),
            Err(why) => (false, why),
        }
    }

    /// Send the world's show as it stands to the agent owning its lights,
    /// with the house's key when `keyed` or when the agent asks for it; keep
    /// the room's reading the agent answers with.
    async fn send_show(&self, hosted: &Hosted, lit: &Lit, keyed: bool) -> (bool, String) {
        match self.tell_show(hosted, lit, keyed).await {
            Ok(t) => (true, t.line),
            Err(why) => (false, why),
        }
    }

    /// [`Self::send_show`], answered with what the agent made of it.
    async fn tell_show(&self, hosted: &Hosted, lit: &Lit, keyed: bool) -> Result<Taken, String> {
        let Some(agents) = self.agents() else {
            return Err("No agent in the house can be reached right now.".into());
        };
        let (version, playing) = hosted.sim(|s| (s.lights.version, s.lights.playing.clone()));
        let Some(playing) = playing else {
            return Ok(Taken {
                line: "No show is playing.".into(),
                ..Taken::default()
            });
        };
        let mut call = LightsCall {
            show: Show {
                world: hosted.id().to_string(),
                version,
                lights: lit.lights.clone(),
                timeline: playing.timeline,
                before: playing.before,
            },
            creds: keyed.then(|| lit.creds.clone()),
        };
        let mut taken = agents.lights(&call).await;
        if matches!(&taken, Ok(t) if t.needs_key) {
            call.creds = Some(lit.creds.clone());
            taken = agents.lights(&call).await;
        }
        let mut t = taken.map_err(|e| format!("The lights could not be reached: {e}"))?;
        if let Some(read) = t.before.take() {
            hosted.with_sim(|s| {
                if let Some(p) = s.lights.playing.as_mut() {
                    p.before.get_or_insert(read);
                }
            });
        }
        if !t.mended.is_empty() {
            tracing::info!(lights = ?t.mended, "lights: found astray and put right");
        }
        Ok(t)
    }

    /// Hand the agent playing the world's show the key the house holds now:
    /// it signs with the one it was given until it is handed another.
    pub(super) async fn rekey_show(&self, hosted: &Hosted) {
        let Ok(lit) = self.placed(hosted) else {
            return;
        };
        let (ok, line) = self.send_show(hosted, &lit, true).await;
        if !ok {
            tracing::warn!("lights: the show did not take the house's key: {line}");
        }
    }

    /// Whether the rooms place a light the house cannot reach.
    pub(super) fn lights_missing(&self, hosted: &Hosted) -> bool {
        self.placed(hosted).map_or(true, |l| !l.unknown.is_empty())
    }

    /// One of the show's verbs, on the lights terminal.
    pub(super) async fn light_show(&self, hosted: &Hosted, act: &Act) -> (bool, String) {
        let args = &act.args;
        match act.tool {
            "lights_play" => match play_ask(args) {
                Ok(ask) => {
                    self.change_show(hosted, "", |s, now, lights| {
                        s.playing_mut()
                            .timeline
                            .ask(now, &ask, lights)
                            .map(|_| true)
                    })
                    .await
                }
                Err(why) => (false, why),
            },
            "lights_stop" => match transition(args, Transition::Fade(4.0)) {
                Ok(t) => self.stop_show(hosted, t).await,
                Err(why) => (false, why),
            },
            "lights_song" => {
                let Some(song) = text(args, "song") else {
                    return (false, "Give the track's map.".into());
                };
                match serde_json::from_str::<SongMap>(&song) {
                    Ok(map) => {
                        self.change_show(hosted, "", |s, now, lights| {
                            light_song(s, &map, now, lights).map(|_| true)
                        })
                        .await
                    }
                    Err(e) => (false, format!("The track's map is not one: {e}")),
                }
            }
            "lights_mood" => match mood_of(args) {
                Ok(mood) => self.play_mood(hosted, mood).await,
                Err(why) => (false, why),
            },
            "lights_follow" => {
                let on = args.get("music").and_then(Value::as_bool).unwrap_or(true);
                hosted.with_sim(|s| s.lights.following = on);
                if on {
                    let (ok, tried) = self.ready_lights(hosted).await;
                    return (
                        ok,
                        format!(
                            "The lights follow the music now: a DJ's track as the decks know it, \
                             or the room's music as it is heard. {tried}"
                        ),
                    );
                }
                let (_, line) = self.stop_show(hosted, Transition::Fade(4.0)).await;
                (
                    true,
                    format!("The lights no longer follow the music. {line}"),
                )
            }
            "lights_library" => (true, library()),
            "lights_scenario" => {
                let Some(name) = text(args, "name") else {
                    return (true, scenarios());
                };
                let Some(s) = scenario::scenario(&name) else {
                    return (
                        false,
                        format!("There is no scenario called {name}. {}", scenarios()),
                    );
                };
                if hosted.sim(|s| s.lights.following) {
                    return (
                        false,
                        "The lights are following the music: `lights_follow` with music false \
                         first."
                            .into(),
                    );
                }
                let looped = args.get("repeat").and_then(Value::as_bool) == Some(true);
                let ends = match looped {
                    true => "round and round until `lights_stop`, or half an hour",
                    false => "then the room goes back",
                };
                let (ok, line) = self
                    .change_show(hosted, "", |show, now, lights| {
                        play_scenario(show, s, looped, now, lights).map(|()| true)
                    })
                    .await;
                match ok {
                    true => (
                        true,
                        format!(
                            "{}: {}. {:.0} seconds, {ends}. Watch for: {}. {line}",
                            s.name,
                            s.about,
                            s.seconds(),
                            s.watch
                        ),
                    ),
                    false => (false, line),
                }
            }
            other => (false, format!("`{other}` is no verb of the show.")),
        }
    }

    /// Light the room to live music's `mood`, unless it has not moved.
    async fn play_mood(&self, hosted: &Hosted, mood: Mood) -> (bool, String) {
        self.change_show(hosted, UNMOVED, |s, now, lights| {
            light_mood(s, mood.clone(), now, lights)
        })
        .await
    }

    /// Hand the room back by `t`; nothing to hand back when no show plays.
    pub(super) async fn stop_show(&self, hosted: &Hosted, t: Transition) -> (bool, String) {
        if hosted.sim(|s| s.lights.playing.is_none()) {
            return (true, "No show is playing.".into());
        }
        self.change_show(hosted, "", |s, now, lights| {
            hand_back(s, now, t, lights).map(|_| true)
        })
        .await
    }

    /// Keep world `hosted`'s show: forget what the room can no longer see,
    /// send it to the agent owning the lights — which takes it over when the
    /// last owner is gone — and clear it once it has run out and been sent.
    /// Whether any light's bulb has stopped answering.
    async fn keep_show(&self, hosted: &Hosted) -> bool {
        let now = unix_ms();
        // Written only when something passes out of sight: a show held
        // steady is no change to the world.
        let Some((passed, ran_out)) = hosted.sim(|s| {
            let p = s.lights.playing.as_ref()?;
            Some((p.timeline.stale(now), p.timeline.done(now)))
        }) else {
            return false;
        };
        if passed {
            hosted.with_sim(|s| s.lights.prune(now));
        }
        let lit = match self.placed(hosted) {
            Ok(l) => l,
            Err(why) => {
                tracing::debug!("lights: the show cannot be kept: {why}");
                return false;
            }
        };
        let gone = match self.tell_show(hosted, &lit, false).await {
            Ok(t) => !t.gone.is_empty(),
            Err(why) => {
                tracing::debug!("lights: the show was not taken: {why}");
                return false;
            }
        };
        if ran_out {
            hosted.with_sim(|s| s.lights.end(now));
            tracing::info!("lights: the show ran out and the room is put back");
        }
        gone
    }

    /// Ask the DJ's side what plays and light it, for world `hosted`, whose
    /// lights follow the music. Whether it answered.
    async fn follow_music(&self, hosted: &Hosted, member: &AppMember) -> bool {
        let id = format!("{:x}", unix_ms() as u64);
        let reply = format!("{SONG_TOPIC}/result/{id}");
        let answer = match ask(member, SONG_TOPIC, json!({"id": id}), &reply, FOLLOW_WAIT).await {
            Ok(a) => a,
            Err(e) => {
                tracing::debug!("lights: the music could not be asked after: {e:?}");
                return false;
            }
        };
        let (song, mood) = hosted.sim(|s| {
            let p = s.lights.playing.as_ref();
            (
                p.and_then(|p| p.song.clone()),
                p.and_then(|p| p.mood.clone()),
            )
        });
        match feed_of(&answer) {
            Some(Feed::Song { song: now }) if new_song(song.as_ref(), &now) => {
                let (ok, line) = self
                    .change_show(hosted, "", |s, at, lights| match s.following {
                        true => light_song(s, &now, at, lights).map(|_| true),
                        // Told to stop while the DJ's side was answering.
                        false => Ok(false),
                    })
                    .await;
                tracing::info!(ok, track = ?now.track, "lights: a track arranged: {line}");
            }
            Some(Feed::Song { .. }) => {}
            Some(Feed::Mood { mood: heard }) if hosted.sim(|s| s.lights.following) => {
                let (ok, line) = self.play_mood(hosted, heard).await;
                if ok && line != UNMOVED {
                    tracing::info!("lights: the room's music moved: {line}");
                }
            }
            Some(Feed::Silent) if song.is_some() || mood.is_some() => {
                let (_, line) = self.stop_show(hosted, Transition::Fade(4.0)).await;
                tracing::info!("lights: the music stopped: {line}");
            }
            Some(Feed::Silent | Feed::Mood { .. }) => {}
            None => tracing::debug!("lights: the DJ's side answered no feed: {answer}"),
        }
        true
    }

    /// The DJ's side has not been heard for [`Unheard::GONE`]: what it had
    /// playing is ended, and the room put back.
    async fn music_gone(&self, hosted: &Hosted) {
        let plays = hosted.sim(|s| {
            let p = s.lights.playing.as_ref();
            p.is_some_and(|p| p.song.is_some() || p.mood.is_some())
        });
        if plays {
            let (_, line) = self.stop_show(hosted, Transition::Fade(4.0)).await;
            tracing::info!("lights: the DJ's side is gone: {line}");
        }
    }
}

/// The feed an answer on [`SONG_TOPIC`] carries; `None` for one that is no
/// feed.
pub fn feed_of(answer: &Value) -> Option<Feed> {
    serde_json::from_value(answer.clone()).ok()
}

/// Keep every show of the worlds this member holds: every [`KEEP_EVERY`],
/// each world's show is sent to the agent owning its lights, and while a
/// world's lights follow the music, the music is asked after and lit.
pub async fn keep(rt: Arc<Runtime>, member: Arc<AppMember>) {
    let mut tick = interval(KEEP_EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut looks = Looks::default();
    let mut unheard = Unheard::default();
    loop {
        tick.tick().await;
        if rt.stopping() {
            return;
        }
        for world in rt.hosted.ids() {
            if !rt.standing.role(&world).is_authority() {
                continue;
            }
            let Some(hosted) = rt.hosted.get(&world) else {
                continue;
            };
            let following = hosted.sim(|s| s.lights.following);
            if following {
                let heard = rt.follow_music(&hosted, &member).await;
                if unheard.look(&world, heard, Instant::now()) {
                    rt.music_gone(&hosted).await;
                }
            }
            rt.keep_look(&hosted).await;
            let gone = rt.keep_show(&hosted).await;
            looks.look(&rt, &hosted, following, gone);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::sim::light_show::LookOn;
    use effector_bridge::show::arrange::SectionMap;
    use std::collections::BTreeMap;

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    fn room() -> Vec<Light> {
        (0..4)
            .map(|i| Light {
                name: format!("wiz_{i}"),
                angle: f64::from(i) * 90.0,
                depth: f64::from(i) / 4.0,
                run: "lounge".into(),
                at: [0.0, 0.0],
            })
            .collect()
    }

    /// **A play is a score or a library script, with its when, repeat and
    /// transition, or a refusal that says what is wrong.**
    #[test]
    fn a_play_is_a_score_or_a_script() {
        let a = play_ask(&args(json!({"score": "1 bar: hit"}))).unwrap();
        assert_eq!(
            (a.name.as_str(), a.repeat, a.when, a.transition),
            ("your show", false, When::Now, Transition::Fade(2.0))
        );
        let s = play_ask(&args(json!({"script": "Ring-Kick", "tempo": 122, "key": "8A", "when": "queue", "transition": "hit"}))).unwrap();
        assert_eq!(s.name, "ring-kick");
        assert!(s.score.starts_with("tempo 122\n"));
        assert!(s.repeat, "the script's own choice");
        assert_eq!((s.when, s.transition), (When::Queue, Transition::Hit));
        let once = play_ask(&args(json!({"script": "ring-kick", "repeat": false}))).unwrap();
        assert!(!once.repeat);
        assert_eq!(
            play_ask(&args(json!({"score": "4 bars: sparkle"}))).unwrap_err(),
            "The score is wrong: line 1: `sparkle` is no layer: wash, beam, counter, tide, call, meet, orbit, half, wave, ripple, chase, alternate, twinkle, fill, breathe, spectrum, strobe, black, hit, handback or white"
        );
        assert!(play_ask(&args(json!({"script": "nope"})))
            .unwrap_err()
            .starts_with("There is no script called nope"));
        assert_eq!(
            play_ask(&args(json!({}))).unwrap_err(),
            "Give the show's score, or a script by name."
        );
        assert_eq!(
            play_ask(&args(json!({"score": "1 bar: hit", "script": "glow"}))).unwrap_err(),
            "Give a score or a script, not both."
        );
        assert_eq!(
            play_ask(&args(json!({"score": "1 bar: hit", "when": "later"}))).unwrap_err(),
            "`later` is no when: now, interrupt or queue"
        );
        assert!(play_ask(&args(json!({"score": "1 bar: hit", "transition": "wipe"}))).is_err());
    }

    /// **A mood needs its energy; the rest is what is heard.**
    #[test]
    fn a_mood_needs_its_energy() {
        let m = mood_of(&args(json!({"energy": 1.4, "bpm": 78, "genre": "R&B"}))).unwrap();
        assert_eq!(
            (m.energy, m.bpm, m.genre.as_deref()),
            (1.0, Some(78.0), Some("R&B"))
        );
        assert!(mood_of(&args(json!({"bpm": 78}))).is_err());
        let carried = mood_of(&args(json!({"energy": " 0.75 ", "bpm": 124}))).unwrap();
        assert_eq!((carried.energy, carried.bpm), (0.75, Some(124.0)));
        assert!(mood_of(&args(json!({"energy": "loud"}))).is_err());
    }

    /// **The DJ's answer is its feed**: a track, a mood or silence; anything
    /// else is none.
    #[test]
    fn the_answer_is_its_feed() {
        assert_eq!(feed_of(&json!({"feed": "silent"})), Some(Feed::Silent));
        let m = feed_of(&json!({"feed": "mood", "mood": {"energy": 0.5}})).unwrap();
        assert!(matches!(m, Feed::Mood { mood } if mood.energy == 0.5 && mood.bpm.is_none()));
        let s = feed_of(&json!({"feed": "song", "song": {
            "bpm": 124.0, "first_beat_ms": 5.0, "sections": [{"kind": "intro", "beat": 0.0}]
        }}))
        .unwrap();
        assert!(matches!(s, Feed::Song { song } if song.bpm == 124.0 && song.sections.len() == 1));
        assert_eq!(
            feed_of(&json!({"ok": false, "line": "rekordbox is closed"})),
            None
        );
    }

    /// **The library lists every script with what it is for.**
    #[test]
    fn the_library_lists_every_script() {
        let l = library();
        assert!(l.starts_with(&format!("The library's {} scripts:\n", all().count())));
        assert!(l.contains("- handback (outro; any music; once): "));
        assert_eq!(l.lines().count(), all().count() + 1);
    }

    /// **A mood lights the room and is kept with the show; one that has not
    /// moved changes nothing; one that moved interrupts it.**
    #[test]
    fn a_mood_is_lit_once_until_it_moves() {
        let mut s = LightShow::default();
        let calm = Mood {
            bpm: Some(80.0),
            energy: 0.2,
            genre: Some("R&B".into()),
            key: None,
        };
        assert_eq!(light_mood(&mut s, calm.clone(), 1_000.0, &room()), Ok(true));
        let p = s.playing.clone().unwrap();
        assert_eq!(p.mood, Some(calm.clone()));
        assert_eq!(p.timeline.cues().len(), 1);
        assert_eq!(light_mood(&mut s, calm, 3_000.0, &room()), Ok(false));
        assert_eq!(
            s.playing.as_ref().unwrap().timeline.cues().len(),
            1,
            "unmoved"
        );
        let peak = Mood {
            bpm: Some(128.0),
            energy: 0.9,
            genre: Some("house".into()),
            key: None,
        };
        assert_eq!(light_mood(&mut s, peak, 5_000.0, &room()), Ok(true));
        let p = s.playing.as_ref().unwrap();
        assert_eq!(
            p.timeline.cues().len(),
            2,
            "the peak look interrupts the calm one"
        );
        assert!(p.timeline.playing(5_000.0).is_some());
    }

    /// **A track is lit section by section, replacing what was scheduled from
    /// its first beat, and kept with the show.**
    #[test]
    fn a_track_replaces_what_was_scheduled() {
        let mut s = LightShow::default();
        let map = |first: f64| SongMap {
            bpm: 120.0,
            first_beat_ms: first,
            genre: Some("house".into()),
            key: Some("8A".into()),
            track: Some("one".into()),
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
        };
        light_song(&mut s, &map(10_000.0), 0.0, &room()).unwrap();
        let first = s.playing.as_ref().unwrap().timeline.cues().len();
        assert!(first >= 2, "a cue a section");
        light_song(&mut s, &map(10_000.0), 1_000.0, &room()).unwrap();
        assert_eq!(
            s.playing.as_ref().unwrap().timeline.cues().len(),
            first,
            "the same track again replaces itself"
        );
        assert_eq!(s.playing.as_ref().unwrap().song, Some(map(10_000.0)));
    }

    /// **A scenario plays in place of the show and gives the room back to its
    /// look when it is over.**
    #[test]
    fn a_scenario_plays_and_gives_the_room_back() {
        let mut s = LightShow {
            look: Some(LookOn {
                name: "evening".into(),
                mode: None,
                score: "tempo 60\n4 beats: white 2700 @0.4".into(),
                targets: BTreeMap::new(),
                until: None,
            }),
            ..LightShow::default()
        };
        for sc in scenario::ALL {
            play_scenario(&mut s, sc, false, 1_000.0, &room()).unwrap();
            let t = &s.playing.as_ref().unwrap().timeline;
            let ends = 2_000.0 + sc.seconds() * 1_000.0;
            let playing = t.playing(2_100.0).unwrap();
            assert!(!playing.is_empty(), "{}", sc.name);
            let last = t.cues().last().unwrap();
            assert!((last.start - ends).abs() < 1e-6, "{}", sc.name);
            assert!(last.repeat && t.playing(ends + 1.0).unwrap().contains("evening"));
        }
        assert!(scenarios().contains("\n5. big-drop (75 s): "));
    }

    /// **A looped scenario comes round again on its own first beat**, and a
    /// stop ends it there and then.
    #[test]
    fn a_looped_scenario_comes_round_until_it_is_stopped() {
        let mut s = LightShow::default();
        let lines = scenario::scenario("lines").unwrap();
        play_scenario(&mut s, lines, true, 0.0, &room()).unwrap();
        let round = lines.seconds() * 1_000.0;
        let at = |s: &LightShow, t: f64| {
            let t = s.playing.as_ref().unwrap().timeline.playing(t);
            t.map(str::to_string)
        };
        for n in 0..20 {
            let begins = LEAD_MS + f64::from(n) * round;
            assert_eq!(at(&s, begins + 1.0).as_deref(), Some("line-runner"), "{n}");
        }
        assert_eq!(at(&s, LEAD_MS + LOOPED_MS + round), None, "over by itself");
        hand_back(&mut s, 60_000.0, Transition::Fade(4.0), &room()).unwrap();
        assert_eq!(at(&s, 70_000.0), None);
        assert!(s
            .playing
            .as_ref()
            .unwrap()
            .timeline
            .queued(60_000.0)
            .is_empty());
    }

    /// **A stop needs a show, and hands the room back from its instant.**
    #[test]
    fn a_stop_hands_the_room_back() {
        let mut s = LightShow::default();
        assert_eq!(
            hand_back(&mut s, 0.0, Transition::Cut, &room()),
            Err("No show is playing.".into())
        );
        light_mood(
            &mut s,
            Mood {
                bpm: None,
                energy: 0.5,
                genre: None,
                key: None,
            },
            0.0,
            &room(),
        )
        .unwrap();
        hand_back(&mut s, 1_000.0, Transition::Cut, &room()).unwrap();
        let p = s.playing.as_ref().unwrap();
        assert_eq!(p.mood, None);
        assert!(p.timeline.done(1_000.0));
    }

    /// **With a look in force, a stop hands the room back to the look**,
    /// faded by the stop's transition and held, never to the before-reading.
    #[test]
    fn a_stop_hands_the_room_back_to_the_look() {
        let mut s = LightShow {
            look: Some(LookOn {
                name: "evening".into(),
                mode: None,
                score: "tempo 60\n4 beats: white 2700 @0.4 on wiz_0".into(),
                targets: BTreeMap::new(),
                until: None,
            }),
            ..LightShow::default()
        };
        light_mood(
            &mut s,
            Mood {
                bpm: None,
                energy: 0.5,
                genre: None,
                key: None,
            },
            0.0,
            &room(),
        )
        .unwrap();
        hand_back(&mut s, 1_000.0, Transition::Fade(4.0), &room()).unwrap();
        let t = &s.playing.as_ref().unwrap().timeline;
        assert_eq!(t.playing(60_000.0), Some("look: evening"));
        assert!(!t.done(60_000.0), "held");
        assert_eq!(t.cues().last().unwrap().transition, Transition::Fade(4.0));
    }
}
