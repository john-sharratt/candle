//! The lights terminal's show (`docs/house_lights.md` §6.9): its verbs —
//! `lights_play`, `lights_stop`, `lights_song`, `lights_mood`,
//! `lights_library` — turned into asks of the show on an in-network agent
//! that declares it can play one.
//!
//! **One agent keeps a show.** The agent the first ask went to plays it, and
//! every later ask about it goes to that agent, so a queue, a stop or a mood
//! change reaches the show it is about. When that agent no longer answers, the
//! next show begins wherever one can be played.

use std::sync::{Arc, Mutex};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use agent::client::Agents;
use agent::wire::{BridgeCall, Bridged};
use cluster::member::AppMember;
use effector_bridge::show::arrange::{
    arrange, for_mood, moved, new_song, Feed, Mood, Planned, SongMap,
};
use effector_bridge::show::conductor::When;
use effector_bridge::show::library::catalog::ALL;
use effector_bridge::show::library::named;
use effector_bridge::show::palette::of_key;
use effector_bridge::show::score::parse;
use effector_bridge::show::stage::Placed;
use effector_bridge::show::transition::Transition;
use host::cluster::bus::ask;
use serde_json::{json, Map, Value};
use tokio::time::{interval, MissedTickBehavior};

use crate::bridge::finding::WIZ;
use crate::engine::act::Act;
use crate::engine::runtime::Runtime;
use crate::house::rooms::room_lights;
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
];

/// Whether `tool` is one of the show's verbs.
pub fn is_show(tool: &str) -> bool {
    SHOW_ACTS.contains(&tool)
}

/// The agent playing the house's show.
static SHOW_AGENT: Mutex<Option<u64>> = Mutex::new(None);

/// The mood the room was last lit to.
static MOOD: Mutex<Option<Mood>> = Mutex::new(None);

fn pinned() -> Option<u64> {
    *SHOW_AGENT.lock().unwrap_or_else(|e| e.into_inner())
}

fn pin(agent: Option<u64>) {
    *SHOW_AGENT.lock().unwrap_or_else(|e| e.into_inner()) = agent;
}

fn text(args: &Map<String, Value>, key: &str) -> Option<String> {
    let s = args.get(key)?.as_str()?.trim();
    (!s.is_empty()).then(|| s.to_string())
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

/// The transition `args` names under `key`, or `default`.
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
                e.score(tempo, of_key(key.as_deref())),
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
    let lines: Vec<String> = ALL
        .iter()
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
    format!("The library's {} scripts:\n{}", ALL.len(), lines.join("\n"))
}

fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// Send `call` to the agent playing the show — or, for a show's first ask,
/// to any that can play one — keeping the agent that took it.
async fn send(agents: Option<&Agents>, call: BridgeCall, begins: bool) -> (bool, String) {
    let Some(agents) = agents else {
        return (
            false,
            "No agent in the house can be reached right now.".into(),
        );
    };
    let to = pinned();
    if to.is_none() && !begins {
        return (false, "No show is playing.".into());
    }
    let result = agents.bridge_on(&call, to).await;
    let answered = |(b, at): (Bridged, Option<u64>)| {
        if begins && b.ok {
            pin(at.or(to));
        }
        (b.ok, b.line)
    };
    match result {
        Ok(got) => answered(got),
        Err(_) if to.is_some() && begins => {
            // The agent that kept the show is gone: begin it where one can.
            pin(None);
            match agents.bridge_on(&call, None).await {
                Ok(got) => answered(got),
                Err(e) => (false, format!("The show could not be begun: {e}")),
            }
        }
        Err(e) => {
            pin(None);
            (false, format!("The show could not be reached: {e}"))
        }
    }
}

/// The house's lights as a show plays them.
struct Lit {
    /// Each light the house can reach, placed in its room at its address.
    lights: Vec<Placed>,
    /// What the house holds for its bulbs: the key changes are signed with.
    args: Map<String, Value>,
    /// The lights the rooms place that the house cannot reach.
    unknown: Vec<String>,
}

impl Runtime {
    /// The house's lights, each placed in its room and at its bulb's address,
    /// with what the house holds for them — and the lights the rooms place
    /// that the house cannot reach.
    fn placed(&self, hosted: &Hosted) -> Result<Lit, String> {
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
        let mut lights = Vec::new();
        let mut unknown = Vec::new();
        for light in placed {
            match bulbs
                .iter()
                .find(|b| b.name.eq_ignore_ascii_case(&light.name))
            {
                Some(b) if !b.finding.address.is_empty() => lights.push(Placed {
                    address: b.finding.address.clone(),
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
        let args = house
            .into_iter()
            .filter(|(k, _)| !k.starts_with('_'))
            .map(|(k, v)| (k, Value::from(v)))
            .collect();
        Ok(Lit {
            lights,
            args,
            unknown,
        })
    }

    /// Asks `asks` of the house's show, letting go what was scheduled from
    /// `clear_from`.
    async fn show(
        &self,
        hosted: &Hosted,
        asks: Vec<Planned>,
        clear_from: Option<f64>,
    ) -> (bool, String) {
        let Lit {
            lights,
            args,
            unknown,
        } = match self.placed(hosted) {
            Ok(p) => p,
            Err(why) => return (false, why),
        };
        let call = BridgeCall::Show {
            lights,
            asks,
            clear_from,
            args,
        };
        let (ok, line) = send(self.agents().as_ref(), call, true).await;
        match (ok, unknown.is_empty()) {
            (true, false) => (
                true,
                format!(
                    "{line} Not reached, the house not knowing where they are: {}.",
                    unknown.join(", ")
                ),
            ),
            _ => (ok, line),
        }
    }

    /// One of the show's verbs, on the lights terminal.
    pub(super) async fn light_show(&self, hosted: &Hosted, act: &Act) -> (bool, String) {
        let args = &act.args;
        match act.tool {
            "lights_play" => match play_ask(args) {
                Ok(ask) => self.show(hosted, vec![ask], None).await,
                Err(why) => (false, why),
            },
            "lights_stop" => {
                let t = match transition(args, Transition::Fade(4.0)) {
                    Ok(t) => t,
                    Err(why) => return (false, why),
                };
                *MOOD.lock().unwrap_or_else(|e| e.into_inner()) = None;
                send(
                    self.agents().as_ref(),
                    BridgeCall::ShowStop { transition: t },
                    false,
                )
                .await
            }
            "lights_song" => {
                let Some(song) = text(args, "song") else {
                    return (false, "Give the track's map.".into());
                };
                match serde_json::from_str::<SongMap>(&song) {
                    Ok(map) => self.play_song(hosted, &map).await,
                    Err(e) => (false, format!("The track's map is not one: {e}")),
                }
            }
            "lights_mood" => match mood_of(args) {
                Ok(mood) => self.play_mood(hosted, mood).await,
                Err(why) => (false, why),
            },
            "lights_follow" => {
                let on = args.get("music").and_then(Value::as_bool).unwrap_or(true);
                if on {
                    follow_world(Some(hosted.id().to_string()));
                    return (
                        true,
                        "The lights follow the music now: a DJ's track as the decks know it, \
                         or the room's music as it is heard."
                            .into(),
                    );
                }
                follow_world(None);
                let (_, line) = send(
                    self.agents().as_ref(),
                    BridgeCall::ShowStop {
                        transition: Transition::Fade(4.0),
                    },
                    false,
                )
                .await;
                (
                    true,
                    format!("The lights no longer follow the music. {line}"),
                )
            }
            "lights_library" => (true, library()),
            other => (false, format!("`{other}` is no verb of the show.")),
        }
    }

    /// Light a DJ's track from its map: an ask for every section, replacing
    /// what was scheduled from its first.
    async fn play_song(&self, hosted: &Hosted, map: &SongMap) -> (bool, String) {
        let plan = match arrange(map) {
            Ok(p) => p,
            Err(why) => return (false, format!("The track cannot be lit: {why}")),
        };
        let from = plan.iter().find_map(|p| match p.when {
            When::At { ms } => Some(ms),
            _ => None,
        });
        *MOOD.lock().unwrap_or_else(|e| e.into_inner()) = None;
        self.show(hosted, plan, from).await
    }

    /// Light the room to live music's `mood` — unless it has not moved from
    /// the one the room is lit to.
    async fn play_mood(&self, hosted: &Hosted, mood: Mood) -> (bool, String) {
        let was = MOOD.lock().unwrap_or_else(|e| e.into_inner()).clone();
        if was.as_ref().is_some_and(|w| !moved(w, &mood)) && pinned().is_some() {
            return (true, "The music has not moved: the look stays.".into());
        }
        let ask = match for_mood(&mood, unix_ms() as u64) {
            Ok(a) => a,
            Err(why) => return (false, why),
        };
        let (ok, line) = self.show(hosted, vec![ask], None).await;
        if ok {
            *MOOD.lock().unwrap_or_else(|e| e.into_inner()) = Some(mood);
        }
        (ok, line)
    }
}

/// The world whose lights follow the music, if any do.
static FOLLOWING: Mutex<Option<String>> = Mutex::new(None);

fn follow_world(world: Option<String>) {
    *FOLLOWING.lock().unwrap_or_else(|e| e.into_inner()) = world;
}

fn following() -> Option<String> {
    FOLLOWING.lock().unwrap_or_else(|e| e.into_inner()).clone()
}

/// What the DJ's side is asked on: the music now.
pub const SONG_TOPIC: &str = "dj/song";

/// How often the music is asked after while the lights follow it.
pub const FOLLOW_EVERY: Duration = Duration::from_secs(2);

/// How long the DJ's side is given to answer.
const FOLLOW_WAIT: Duration = Duration::from_secs(3);

/// The feed an answer on [`SONG_TOPIC`] carries; `None` for one that is no
/// feed.
pub fn feed_of(answer: &Value) -> Option<Feed> {
    serde_json::from_value(answer.clone()).ok()
}

/// Follow the music while a world's lights are set to: ask the DJ's side
/// what plays every [`FOLLOW_EVERY`], arrange a track when it is new or has
/// moved on its grid, play live music's mood when it moves, and hand the
/// room back once the music stops. Asks nothing while nothing follows.
pub async fn follow(rt: Arc<Runtime>, member: Arc<AppMember>) {
    let mut tick = interval(FOLLOW_EVERY);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let mut last: Option<SongMap> = None;
    let mut lit = false;
    loop {
        tick.tick().await;
        if rt.stopping() {
            return;
        }
        let Some(world) = following() else {
            last = None;
            lit = false;
            continue;
        };
        let Some(hosted) = rt.hosted.get(&world) else {
            continue;
        };
        let id = format!("{:x}", unix_ms() as u64);
        let reply = format!("{SONG_TOPIC}/result/{id}");
        let answer = match ask(&member, SONG_TOPIC, json!({"id": id}), &reply, FOLLOW_WAIT).await {
            Ok(a) => a,
            Err(e) => {
                tracing::debug!("lights: the music could not be asked after: {e:?}");
                continue;
            }
        };
        match feed_of(&answer) {
            Some(Feed::Song { song }) => {
                if new_song(last.as_ref(), &song) {
                    let (ok, line) = rt.play_song(&hosted, &song).await;
                    tracing::info!(ok, track = ?song.track, "lights: a track arranged: {line}");
                    if ok {
                        last = Some(song);
                        lit = true;
                    }
                }
            }
            Some(Feed::Mood { mood }) => {
                last = None;
                let (ok, line) = rt.play_mood(&hosted, mood).await;
                if ok && !line.starts_with("The music has not moved") {
                    tracing::info!("lights: the room's music moved: {line}");
                }
                lit |= ok;
            }
            Some(Feed::Silent) if lit => {
                last = None;
                lit = false;
                *MOOD.lock().unwrap_or_else(|e| e.into_inner()) = None;
                let (_, line) = send(
                    rt.agents().as_ref(),
                    BridgeCall::ShowStop {
                        transition: Transition::Fade(4.0),
                    },
                    false,
                )
                .await;
                tracing::info!("lights: the music stopped: {line}");
            }
            Some(Feed::Silent) => {}
            None => tracing::debug!("lights: the DJ's side answered no feed: {answer}"),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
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
            "The score is wrong: line 1: `sparkle` is no layer: wash, beam, counter, tide, call, spectrum, strobe, black, hit or handback"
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

    /// **Following is set for one world, or none.**
    #[test]
    fn following_is_one_world_or_none() {
        follow_world(Some("moon".into()));
        assert_eq!(following().as_deref(), Some("moon"));
        follow_world(None);
        assert_eq!(following(), None);
    }

    /// **The library lists every script with what it is for.**
    #[test]
    fn the_library_lists_every_script() {
        let l = library();
        assert!(l.starts_with(&format!("The library's {} scripts:\n", ALL.len())));
        assert!(l.contains("- handback (outro; any music; once): "));
        assert_eq!(l.lines().count(), ALL.len() + 1);
    }
}
