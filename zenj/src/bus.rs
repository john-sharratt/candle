//! The house's asks over the gateway's bus (`docs/house_modes.md` §3). The
//! mode switch asks [`TOPIC`] to open or close rekordbox, naming an `id`, and
//! `zenj` answers on the topic's [`reply_topic`] of that id: `{ok, line}`. The lights,
//! following the music (`docs/house_lights.md` §6.9), and the decks'
//! terminal ask [`SONG_TOPIC`] what plays, and `zenj` answers at once with
//! the music's feed — the track on air as the decks know it, the room's music
//! as it is heard, or silence — and the decks' view beside it. They also ask
//! [`REACT_TOPIC`] for what the DJ's hands do, and `zenj` holds that ask open
//! until a reaction comes (§6.6), answering it with the reactions and the
//! feed as it stands then — so a hand on the mixer reaches the lights in one
//! hop of the bus, not at the next two-second ask. The decks'
//! terminal asks [`STEREO_TOPIC`] to `take` the stereo when someone connects
//! and to `release` it when they let go (§11.1), answered as rekordbox's
//! asks are. It subscribes over the gateway's `/gateway/events` WebSocket as the service
//! `zenj`, with its key. With `zenj` not running nothing is subscribed, and
//! the gateway tells the asker at once that nothing listens — the house is
//! never held waiting on a DJ that is not there.

use std::sync::Arc;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use futures_util::{SinkExt, StreamExt};
use serde_json::{json, Value};
use tokio::sync::mpsc;
use tokio_tungstenite::connect_async;
use tokio_tungstenite::tungstenite::client::IntoClientRequest;
use tokio_tungstenite::tungstenite::http::HeaderValue;
use tokio_tungstenite::tungstenite::Message;

use effector_bridge::profile::webos::Standing;
use effector_bridge::show::arrange::Feed;
use effector_bridge::show::floor::{Lights, Staged};
use effector_bridge::show::react::Reaction;

use crate::lights::decks::DecksView;
use crate::lights::house::House;
use crate::lights::reactions::Reactions;
use crate::party::tv::Tv;
use crate::rekordbox::control::{Act, Rekordbox};
use crate::stereo::run::{Ask, Stereo};

/// What the house asks rekordbox on.
pub const TOPIC: &str = "dj/rekordbox";

/// What the decks' terminal asks the stereo on.
pub const STEREO_TOPIC: &str = "dj/stereo";

/// What the lights ask the music on.
pub const SONG_TOPIC: &str = "dj/song";

/// What the lights ask the DJ's hands on: an ask held open until a reaction
/// comes (`docs/house_lights.md` §6.6).
pub const REACT_TOPIC: &str = "dj/react";

/// What the house's lights ask the page's wish on, saying how they stand: an
/// ask held open until an admin on the page wants them otherwise (§14.1).
pub const LIGHTS_TOPIC: &str = "dj/lights";

/// The longest a reaction ask is held open, whatever it asks for.
pub const REACT_WAIT_MOST: Duration = Duration::from_secs(20);

/// What answers the lights: the music's feed now, with the decks' view
/// ([`music_answer`]).
pub type Music = Arc<dyn Fn() -> Value + Send + Sync>;

/// The answer to an ask on [`SONG_TOPIC`]: the music's `feed`, which the
/// house's lights follow, with the `decks` beside it under `decks`, which
/// the decks' terminal reads.
pub fn music_answer(feed: &Feed, decks: &DecksView) -> Value {
    let mut v = serde_json::to_value(feed).unwrap_or_else(|_| json!({"feed": "silent"}));
    if let (Some(o), Ok(d)) = (v.as_object_mut(), serde_json::to_value(decks)) {
        o.insert("decks".into(), d);
    }
    v
}

/// How long a dropped socket waits before connecting again.
const AGAIN: Duration = Duration::from_secs(5);

/// Now on the house's clock, the one a reaction's instant is on.
fn unix_ms() -> f64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0.0, |d| d.as_secs_f64() * 1_000.0)
}

/// Where the answer to ask `id` on `topic` is published.
pub fn reply_topic(topic: &str, id: &str) -> String {
    format!("{topic}/result/{id}")
}

/// The frame that subscribes to the asks.
pub fn subscribe_frame() -> String {
    let topics = [TOPIC, SONG_TOPIC, STEREO_TOPIC, REACT_TOPIC, LIGHTS_TOPIC];
    json!({"op": "subscribe", "topics": topics}).to_string()
}

/// What the house said of its lights, asking after the page's wish.
pub struct LightsAsk {
    pub id: String,
    /// How long it may be held open.
    pub wait: Duration,
    pub lights: Lights,
    pub staged: Option<Staged>,
    /// What keeps them from taking a show, in the house's words.
    pub trouble: Option<String>,
    /// How the television stands, while it is watched (§14.2).
    pub tv: Option<Standing>,
}

/// An ask on [`LIGHTS_TOPIC`] as a frame carried it; `None` for any other
/// frame. A show that does not read leaves the lights standing with none.
pub fn lights_asked(frame: &str) -> Option<LightsAsk> {
    let mut f: Value = serde_json::from_str(frame).ok()?;
    if f["op"] != "message" || f["topic"] != LIGHTS_TOPIC {
        return None;
    }
    let p = &mut f["payload"];
    Some(LightsAsk {
        id: p["id"].as_str().filter(|id| !id.is_empty())?.to_string(),
        wait: Duration::from_millis(p["wait_ms"].as_u64().unwrap_or(0)).min(REACT_WAIT_MOST),
        lights: serde_json::from_value(p["lights"].take()).ok()?,
        staged: serde_json::from_value(p["staged"].take()).unwrap_or(None),
        trouble: p["trouble"].as_str().map(str::to_string),
        tv: serde_json::from_value(p["tv"].take()).unwrap_or(None),
    })
}

/// An ask on [`REACT_TOPIC`] as a frame carried it: its id, and how long it
/// may be held open — `wait_ms`, at most [`REACT_WAIT_MOST`]. `None` for any
/// other frame.
pub fn react_asked(frame: &str) -> Option<(String, Duration)> {
    let f: Value = serde_json::from_str(frame).ok()?;
    if f["op"] != "message" || f["topic"] != REACT_TOPIC {
        return None;
    }
    let p = &f["payload"];
    let id = p["id"].as_str().filter(|id| !id.is_empty())?.to_string();
    let wait = Duration::from_millis(p["wait_ms"].as_u64().unwrap_or(0)).min(REACT_WAIT_MOST);
    Some((id, wait))
}

/// The answer to a reaction ask: the music as [`music_answer`] gives it, with
/// the `reactions` taken beside it.
pub fn react_answer(music: Value, reactions: &[Reaction]) -> Value {
    let mut v = music;
    if let (Some(o), Ok(r)) = (v.as_object_mut(), serde_json::to_value(reactions)) {
        o.insert("reactions".into(), r);
    }
    v
}

/// One ask of the stereo as a frame carried it: its id, and whether it asks
/// `take` or `release`. `None` for a frame that is no such ask.
pub fn stereo_asked(frame: &str) -> Option<(String, Result<Ask, String>)> {
    let f: Value = serde_json::from_str(frame).ok()?;
    if f["op"] != "message" || f["topic"] != STEREO_TOPIC {
        return None;
    }
    let p = &f["payload"];
    let id = p["id"].as_str().filter(|id| !id.is_empty())?.to_string();
    let ask = p["act"]
        .as_str()
        .and_then(Ask::parse)
        .ok_or_else(|| format!("`{}` is neither take nor release", p["act"]));
    Some((id, ask))
}

/// The id of an ask on [`SONG_TOPIC`], from a frame the bus carried; `None`
/// for any other frame.
pub fn song_asked(frame: &str) -> Option<String> {
    let f: Value = serde_json::from_str(frame).ok()?;
    if f["op"] != "message" || f["topic"] != SONG_TOPIC {
        return None;
    }
    f["payload"]["id"]
        .as_str()
        .filter(|id| !id.is_empty())
        .map(str::to_string)
}

/// The frame answering song ask `id` with `answer` ([`music_answer`]).
pub fn song_frame(id: &str, answer: &Value) -> String {
    json!({"op": "publish", "topic": format!("{SONG_TOPIC}/result/{id}"), "payload": answer})
        .to_string()
}

/// One ask as a frame from the bus carried it: its id, and what it asks or
/// why it asks nothing `zenj` does. `None` for a frame that is no ask — a
/// refusal, a message on another topic, one with no id to answer.
pub fn asked(frame: &str) -> Option<(String, Result<Act, String>)> {
    let f: Value = serde_json::from_str(frame).ok()?;
    if f["op"] != "message" || f["topic"] != TOPIC {
        return None;
    }
    let p = &f["payload"];
    let id = p["id"].as_str().filter(|id| !id.is_empty())?.to_string();
    let force = p["force"].as_bool().unwrap_or(false);
    let act = p["act"]
        .as_str()
        .and_then(|a| Act::parse(a, force))
        .ok_or_else(|| format!("`{}` is neither open nor close", p["act"]));
    Some((id, act))
}

/// The frame answering ask `id` on `topic` with `done`.
pub fn answer_frame(topic: &str, id: &str, done: &Result<String, String>) -> String {
    let payload = match done {
        Ok(line) => json!({"ok": true, "line": line}),
        Err(why) => json!({"ok": false, "line": why}),
    };
    json!({"op": "publish", "topic": reply_topic(topic, id), "payload": payload}).to_string()
}

/// Where the bus is, and how `zenj` is admitted to it.
#[derive(Clone)]
pub struct Bus {
    /// `ws://127.0.0.1/gateway/events`.
    pub url: String,
    /// The site named in `Host`.
    pub host: String,
    /// The service key.
    pub key: String,
}

impl Bus {
    /// The bus at `gateway` (`http://127.0.0.1`).
    pub fn at(gateway: &str, host: &str, key: &str) -> Bus {
        let base = gateway.trim_end_matches('/');
        let ws = match base.strip_prefix("https://") {
            Some(rest) => format!("wss://{rest}"),
            None => format!("ws://{}", base.trim_start_matches("http://")),
        };
        Bus {
            url: format!("{ws}/gateway/events"),
            host: host.to_string(),
            key: key.to_string(),
        }
    }

    /// Answer the house's asks for as long as `zenj` runs, connecting again
    /// whenever the socket drops.
    pub async fn serve(
        self,
        rekordbox: Arc<Rekordbox>,
        stereo: Option<Arc<Stereo>>,
        music: Music,
        reactions: Arc<Reactions>,
        house: Arc<House>,
        tv: Arc<Tv>,
    ) {
        loop {
            let once = self.once(&rekordbox, &stereo, &music, &reactions, &house, &tv);
            if let Err(e) = once.await {
                tracing::warn!("bus: {e}; connecting again in {} s", AGAIN.as_secs());
            }
            tokio::time::sleep(AGAIN).await;
        }
    }

    async fn once(
        &self,
        rekordbox: &Arc<Rekordbox>,
        stereo: &Option<Arc<Stereo>>,
        music: &Music,
        reactions: &Arc<Reactions>,
        house: &Arc<House>,
        tv: &Arc<Tv>,
    ) -> Result<(), String> {
        let mut req = self
            .url
            .as_str()
            .into_client_request()
            .map_err(|e| format!("{}: {e}", self.url))?;
        let headers = req.headers_mut();
        headers.insert(
            "authorization",
            HeaderValue::from_str(&format!("Bearer {}", self.key)).map_err(|e| e.to_string())?,
        );
        headers.insert(
            "host",
            HeaderValue::from_str(&self.host).map_err(|e| e.to_string())?,
        );
        let (socket, _) = connect_async(req)
            .await
            .map_err(|e| format!("{}: {e}", self.url))?;
        let (mut up, mut down) = socket.split();
        up.send(Message::Text(subscribe_frame()))
            .await
            .map_err(|e| e.to_string())?;
        tracing::info!(topic = TOPIC, "bus: answering the house");
        let (answers, mut answered) = mpsc::channel::<String>(16);
        loop {
            tokio::select! {
                frame = down.next() => match frame {
                    Some(Ok(Message::Text(text))) => {
                        if text.contains("\"refused\"") {
                            return Err(format!("the gateway refused: {text}"));
                        }
                        if let Some(id) = song_asked(&text) {
                            let frame = song_frame(&id, &music());
                            up.send(Message::Text(frame)).await.map_err(|e| e.to_string())?;
                            continue;
                        }
                        if let Some((id, wait)) = react_asked(&text) {
                            let (reactions, music, answers) =
                                (reactions.clone(), music.clone(), answers.clone());
                            tokio::spawn(async move {
                                let took = reactions.wait(wait, unix_ms).await;
                                let payload = react_answer(music(), &took);
                                let frame = json!({
                                    "op": "publish",
                                    "topic": reply_topic(REACT_TOPIC, &id),
                                    "payload": payload,
                                })
                                .to_string();
                                let _ = answers.send(frame).await;
                            });
                            continue;
                        }
                        if let Some(ask) = lights_asked(&text) {
                            house.hear(ask.lights, ask.staged, ask.trouble, Instant::now());
                            tv.hear(ask.tv);
                            let (house, tv, answers) = (house.clone(), tv.clone(), answers.clone());
                            tokio::spawn(async move {
                                let mut payload = match house.wait(ask.wait).await {
                                    Some(want) => json!({"set": want}),
                                    None => json!({}),
                                };
                                if let Some(act) = tv.answer(Instant::now()) {
                                    payload["tv"] = act;
                                }
                                let frame = json!({
                                    "op": "publish",
                                    "topic": reply_topic(LIGHTS_TOPIC, &ask.id),
                                    "payload": payload,
                                });
                                let _ = answers.send(frame.to_string()).await;
                            });
                            continue;
                        }
                        if let Some((id, ask)) = stereo_asked(&text) {
                            let (stereo, answers) = (stereo.clone(), answers.clone());
                            tokio::spawn(async move {
                                let done = match (ask, stereo) {
                                    (Ok(ask), Some(stereo)) => stereo.ask(ask).await,
                                    (Ok(_), None) => {
                                        Err("ZenJ holds no stereo: its config named none it could use".into())
                                    }
                                    (Err(why), _) => Err(why),
                                };
                                let _ = answers.send(answer_frame(STEREO_TOPIC, &id, &done)).await;
                            });
                            continue;
                        }
                        let Some((id, act)) = asked(&text) else { continue };
                        let (rekordbox, answers) = (rekordbox.clone(), answers.clone());
                        tokio::spawn(async move {
                            let done = match act {
                                Ok(act) => rekordbox.act(act).await,
                                Err(why) => Err(why),
                            };
                            let _ = answers.send(answer_frame(TOPIC, &id, &done)).await;
                        });
                    }
                    Some(Ok(Message::Close(_))) | None => return Err("the socket closed".into()),
                    Some(Ok(_)) => {}
                    Some(Err(e)) => return Err(e.to_string()),
                },
                Some(frame) = answered.recv() => {
                    up.send(Message::Text(frame)).await.map_err(|e| e.to_string())?;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use effector_bridge::show::react::Act as Hand;

    use super::*;

    /// **An ask on the topic is read with its id; anything else is no ask**,
    /// and an ask for something `zenj` does not do is answered as such.
    #[test]
    fn asks_are_read_from_the_bus_frames() {
        let frame = |payload: Value| {
            json!({"op": "message", "topic": TOPIC, "payload": payload, "at_ms": 1}).to_string()
        };
        assert_eq!(
            asked(&frame(json!({"id": "01J", "act": "open"}))),
            Some(("01J".into(), Ok(Act::Open)))
        );
        assert_eq!(
            asked(&frame(json!({"id": "02K", "act": "close", "force": true}))),
            Some(("02K".into(), Ok(Act::Close { force: true })))
        );
        assert_eq!(
            asked(&frame(json!({"id": "03L", "act": "dance"}))),
            Some((
                "03L".into(),
                Err("`\"dance\"` is neither open nor close".into())
            ))
        );
        assert_eq!(
            asked(&frame(json!({"act": "open"}))),
            None,
            "no id to answer"
        );
        assert_eq!(
            asked(&json!({"op": "message", "topic": "repo/x", "payload": {}}).to_string()),
            None
        );
        assert_eq!(asked("not json"), None);
    }

    /// **The answer goes to the ask's own reply topic**, as `{ok, line}`.
    #[test]
    fn an_answer_is_published_on_the_asks_reply_topic() {
        assert_eq!(
            answer_frame(TOPIC, "01J", &Ok("rekordbox is open".into())),
            r#"{"op":"publish","topic":"dj/rekordbox/result/01J","payload":{"ok":true,"line":"rekordbox is open"}}"#
        );
        assert_eq!(
            answer_frame(TOPIC, "01J", &Err("no".into())),
            r#"{"op":"publish","topic":"dj/rekordbox/result/01J","payload":{"ok":false,"line":"no"}}"#
        );
        assert_eq!(
            answer_frame(STEREO_TOPIC, "9", &Ok("taken".into())),
            r#"{"op":"publish","topic":"dj/stereo/result/9","payload":{"ok":true,"line":"taken"}}"#
        );
        assert_eq!(
            subscribe_frame(),
            r#"{"op":"subscribe","topics":["dj/rekordbox","dj/song","dj/stereo","dj/react","dj/lights"]}"#
        );
    }

    /// **The house's ask says how its lights stand**; one whose show does not
    /// read stands with none, and one that says nothing of them is no ask.
    #[test]
    fn a_lights_ask_says_how_they_stand() {
        let frame = |payload: Value| {
            json!({"op": "message", "topic": LIGHTS_TOPIC, "payload": payload}).to_string()
        };
        let said = |p: Value| {
            lights_asked(&frame(p)).map(|a| (a.id, a.wait, a.lights, a.staged.is_some(), a.trouble))
        };
        let two = Duration::from_secs(2);
        let whole =
            json!({"id": "a", "wait_ms": 2000, "lights": "off", "staged": Staged::default()});
        assert_eq!(
            said(whole),
            Some(("a".into(), two, Lights::Off, true, None))
        );
        let odd = json!({"id": "b", "wait_ms": 2000, "lights": "on", "staged": {"floor": 3},
            "trouble": "2 want the key"});
        let why = Some("2 want the key".to_string());
        assert_eq!(said(odd), Some(("b".into(), two, Lights::On, false, why)));
        assert_eq!(said(json!({"id": "c"})), None);
    }

    /// **A reaction ask is read with its id and how long it may be held**,
    /// at most twenty seconds; its answer is the music with the reactions
    /// beside it.
    #[test]
    fn a_reaction_ask_is_held_and_answered() {
        let frame = |topic: &str, payload: Value| {
            json!({"op": "message", "topic": topic, "payload": payload}).to_string()
        };
        assert_eq!(
            react_asked(&frame(REACT_TOPIC, json!({"id": "r1", "wait_ms": 8000}))),
            Some(("r1".into(), Duration::from_secs(8)))
        );
        assert_eq!(
            react_asked(&frame(REACT_TOPIC, json!({"id": "r2", "wait_ms": 999_999}))),
            Some(("r2".into(), REACT_WAIT_MOST))
        );
        assert_eq!(react_asked(&frame(REACT_TOPIC, json!({}))), None);
        assert_eq!(react_asked(&frame(SONG_TOPIC, json!({"id": "r3"}))), None);
        let took = [Reaction {
            at_ms: 5.0,
            act: Hand::HotCue { deck: 2 },
        }];
        let v = react_answer(music_answer(&Feed::Silent, &DecksView::default()), &took);
        assert_eq!(v["feed"], "silent");
        assert_eq!(
            v["reactions"],
            json!([{"at_ms": 5.0, "act": "hot_cue", "deck": 2}])
        );
    }

    /// **The stereo is asked to be taken or released**, by an ask with an id
    /// on its own topic; an ask on rekordbox's topic is not one.
    #[test]
    fn a_stereo_ask_is_take_or_release() {
        let frame = |topic: &str, payload: Value| {
            json!({"op": "message", "topic": topic, "payload": payload}).to_string()
        };
        assert_eq!(
            stereo_asked(&frame(STEREO_TOPIC, json!({"id": "1", "act": "take"}))),
            Some(("1".into(), Ok(Ask::Take)))
        );
        assert_eq!(
            stereo_asked(&frame(STEREO_TOPIC, json!({"id": "2", "act": "release"}))),
            Some(("2".into(), Ok(Ask::Release)))
        );
        assert_eq!(
            stereo_asked(&frame(STEREO_TOPIC, json!({"id": "3", "act": "open"}))),
            Some((
                "3".into(),
                Err("`\"open\"` is neither take nor release".into())
            ))
        );
        assert_eq!(
            stereo_asked(&frame(TOPIC, json!({"id": "4", "act": "take"}))),
            None
        );
    }

    /// **A song ask is read with its id and answered with the feed on its
    /// own reply topic**; an ask on the other topic is not one.
    #[test]
    fn a_song_ask_is_answered_with_the_feed() {
        let frame = |topic: &str, payload: Value| {
            json!({"op": "message", "topic": topic, "payload": payload}).to_string()
        };
        assert_eq!(
            song_asked(&frame(SONG_TOPIC, json!({"id": "7"}))),
            Some("7".into())
        );
        assert_eq!(song_asked(&frame(SONG_TOPIC, json!({}))), None);
        assert_eq!(song_asked(&frame(TOPIC, json!({"id": "7"}))), None);
        let answer = music_answer(&Feed::Silent, &DecksView::default());
        assert_eq!(
            song_frame("7", &answer),
            r#"{"op":"publish","topic":"dj/song/result/7","payload":{"feed":"silent","decks":{"decks":[],"next":null,"blind":null,"mixer_heard":false}}}"#
        );
    }

    /// **The answer is the feed, read back as itself, with the decks beside
    /// it**: the lights read the feed and pass over the decks.
    #[test]
    fn the_answer_is_the_feed_with_the_decks() {
        let decks = DecksView {
            next: Some("Next One (cued on deck 2)".into()),
            ..DecksView::default()
        };
        let v = music_answer(&Feed::Silent, &decks);
        assert_eq!(
            serde_json::from_value::<Feed>(v.clone()).unwrap(),
            Feed::Silent
        );
        assert_eq!(v["decks"]["next"], "Next One (cued on deck 2)");
    }

    #[test]
    fn the_bus_is_the_gateways_events_socket() {
        assert_eq!(
            Bus::at("http://127.0.0.1/", "code.tokera.com", "k").url,
            "ws://127.0.0.1/gateway/events"
        );
        assert_eq!(
            Bus::at("https://gw.example", "h", "k").url,
            "wss://gw.example/gateway/events"
        );
    }
}
