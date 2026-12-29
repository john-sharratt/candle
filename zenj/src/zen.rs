//! Asking Zen (§5.2, §9): one chat completion through the gateway, as the
//! service `zenj` (a service key, as yenbot acts as itself), on the night's
//! own conversation — so every choice and its reason stays before Zen through
//! the night. No tools, no thinking and nothing retrieved (`provenance` off):
//! Zen chooses from what it is given,
//! inside a deadline, and a call that misses it is not waited for. The
//! night's pick is asked over its knowledge base (`ascent::pick`); a plain
//! question (`ask`) is a system prompt and a user line.

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::sync::Mutex;
use std::time::{Duration, Instant};

use chrono::Local;
use cluster::gateway::PREFER_HOST_HEADER;
use reqwest::header::RETRY_AFTER;
use reqwest::StatusCode;
use serde::Deserialize;
use serde_json::{json, Value};
use sha2::{Digest, Sha256};

use crate::ascent::pick;
use crate::ascent::Question;
use crate::brain::mixing::turn::{self, Depth};
use crate::clock;
use crate::screens::asking::Question as Scenes;

/// What ZenJ needs to reach Zen.
#[derive(Debug, Clone, Deserialize)]
pub struct ZenCfg {
    /// The gateway, `http://127.0.0.1`.
    pub gateway: String,
    /// The site zend is served at, named in `Host`.
    pub host: String,
    /// The machine a turn would rather run on, by host name: it takes the turn
    /// while it has room, and another does when it has none
    /// (`docs/static_placement.md` §3.2).
    pub prefer_host: String,
    /// The service key's file (`web/secrets/zenj.key`).
    pub key_file: PathBuf,
    /// The night the conversation is kept for, `2026-12-31`: the conversation
    /// itself is [`conv_id`] of it.
    pub night: String,
    /// The minutes after its last turn that zend deletes a conversation of
    /// ZenJ's, whatever became of ZenJ (`docs/zenj.md` §5.2).
    #[serde(default = "an_hour")]
    pub delete_after_idle_min: u32,
}

fn an_hour() -> u32 {
    60
}

/// How long a plain question may take.
pub const DEADLINE: Duration = Duration::from_secs(90);
/// The least and the most a pick is waited for, and how long before the
/// playing track may be left it must be in, for the next to be loaded, slow as
/// the browser may be, and its mix laid out. Between them it is waited for as long as the track gives; when
/// the next is needed sooner the brain takes the shortlist's best without
/// waiting (`brain::run`).
const PICK_LEAST: Duration = Duration::from_secs(45);
const PICK_MOST: Duration = Duration::from_secs(240);
const PICK_READY: Duration = Duration::from_secs(90);
/// How long a refused turn waits to be asked again when it is not told, and at
/// most.
const AGAIN: Duration = Duration::from_secs(3);
const AGAIN_MOST: Duration = Duration::from_secs(20);
/// How long Zen is asked again while it refuses: a gateway restarting is back
/// within it, and a model still loading takes minutes the next has not got.
const REFUSED_MOST: Duration = Duration::from_secs(20);

/// How long a pick may take when the playing track may be left in `left`.
pub fn patience(left: Duration) -> Duration {
    left.saturating_sub(PICK_READY).clamp(PICK_LEAST, PICK_MOST)
}

pub struct Zen {
    cfg: ZenCfg,
    key: String,
    http: reqwest::Client,
    /// The night's own conversation.
    night: Talk,
}

/// A run of conversations, one after another as zend fails or loses them.
#[derive(Default)]
struct Talk {
    /// What it is about, for one that is not the night's own.
    about: Option<String>,
    /// How many of them were left, each for a fresh one.
    left: AtomicU32,
}

/// The identity the gateway gives a request bearing ZenJ's service key.
const PROVIDER: &str = "service-key";
const SUBJECT: &str = "service:zenj";

/// The key ZenJ's records are kept under, as zend derives a caller's: the
/// first 16 hex digits of `sha256(provider \0 subject)`.
pub fn owner_key() -> String {
    let digest = Sha256::digest(format!("{PROVIDER}\0{SUBJECT}").as_bytes());
    digest[..8].iter().map(|b| format!("{b:02x}")).collect()
}

/// The conversation `night` is kept on. It names ZenJ as its owner, because
/// zend opens a conversation to anyone below an admin only when its id names
/// them (`zend::mcp::ownership`), and `service:zenj` is a user.
pub fn conv_id(night: &str) -> String {
    format!("mcp:{}:zenj/{night}", owner_key())
}

/// The request's body.
pub fn body(conversation: &str, system: &str, user: &str) -> Value {
    json!({
        "model": "zen-code",
        "conv_id": conversation,
        "stream": false,
        "think": false,
        "tools": "none",
        "provenance": "off",
        "max_tokens": 200,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
    })
}

/// The reply's text: the first choice's message, with any thinking taken
/// out.
pub fn answer(text: &str) -> Result<String, String> {
    let v: Value = serde_json::from_str(text).map_err(|e| format!("{e}: {text}"))?;
    let content = v["choices"][0]["message"]["content"]
        .as_str()
        .ok_or_else(|| format!("no answer in {text}"))?;
    let content = match content.find("</think>") {
        Some(at) => &content[at + "</think>".len()..],
        None => content,
    };
    Ok(content.trim().to_string())
}

impl Zen {
    pub fn new(cfg: ZenCfg, base: &Path) -> Result<Zen, String> {
        let path = base.join(&cfg.key_file);
        let key = fs::read_to_string(&path)
            .map_err(|e| format!("{}: {e}", path.display()))?
            .trim()
            .to_string();
        Ok(Zen {
            cfg,
            key,
            http: reqwest::Client::new(),
            night: Talk::default(),
        })
    }

    /// The conversation the night is kept on; a rehearsal's is its own, so
    /// the night's never remembers what was only rehearsed; and once zend has
    /// failed a turn on it, the next: `2026-12-31-2`.
    pub fn conversation(&self) -> String {
        self.on(&self.night)
    }

    /// The conversation `talk` is on now.
    fn on(&self, talk: &Talk) -> String {
        let mut night = self.cfg.night.clone();
        if let Some(r) = clock::rehearsal() {
            night = format!("{night}-{r}");
        }
        if let Some(about) = &talk.about {
            night = format!("{night}-{about}");
        }
        match talk.left.load(Ordering::SeqCst) {
            0 => conv_id(&night),
            n => conv_id(&format!("{night}-{}", n + 1)),
        }
    }

    /// Zen's answer to `user` under `system`, or why there is none in time.
    pub async fn ask(&self, system: &str, user: &str) -> Result<String, String> {
        self.turn(&self.night, DEADLINE, |on| body(on, system, user))
            .await
    }

    /// Zen's pick for `q`, or why there is none `within` the time it has.
    pub async fn pick(&self, q: &Question, within: Duration) -> Result<String, String> {
        self.turn(&self.night, within, |on| pick::body(on, q)).await
    }

    /// Zen's choice for the mix `q`, or why there is none `within` the time it
    /// has, on a conversation of its own: one mix says nothing of another, and
    /// zend deletes it once idle.
    pub async fn mix(
        &self,
        q: &turn::Question,
        depth: Depth,
        within: Duration,
    ) -> Result<String, String> {
        let ms = Local::now().timestamp_millis();
        let talk = Talk {
            about: Some(match depth {
                Depth::Quick => format!("mix-{ms}"),
                Depth::Thought => format!("mix-{ms}-thought"),
            }),
            left: AtomicU32::new(0),
        };
        self.turn(&talk, within, |on| turn::body(on, q, depth))
            .await
    }

    /// Zen's scenes for the song `q`, or why there are none `within` the time
    /// it has, on a conversation of its own, as a mix is.
    pub async fn scenes(&self, q: &Scenes, within: Duration) -> Result<String, String> {
        let talk = Talk {
            about: Some(format!("scenes-{}", Local::now().timestamp_millis())),
            left: AtomicU32::new(0),
        };
        self.turn(&talk, within, |on| q.body(on)).await
    }

    /// The answer to the turn `body` makes of `talk`, whole
    /// `within` its time, on a conversation zend deletes once it is idle. One zend
    /// no longer has is left for the next, however many are gone. One it fails
    /// a turn on fails every turn after it, so the turn is asked once more on a
    /// fresh one, which the night then goes on with: each question carries
    /// what has played. One refused for now, or that reached no gateway, is
    /// asked again on the same conversation, when the refusal says or shortly,
    /// while there is time and for [`REFUSED_MOST`] at most.
    async fn turn(
        &self,
        talk: &Talk,
        within: Duration,
        body: impl Fn(&str) -> Value,
    ) -> Result<String, String> {
        let refused = Mutex::new(None);
        let began = Instant::now();
        let call = async {
            let mut failed = false;
            loop {
                let mut asked = body(&self.on(talk));
                asked["delete_after_idle_min"] = json!(self.cfg.delete_after_idle_min);
                let why = match self.post(&asked).await {
                    Err(Failed::Busy(why, wait)) => {
                        if began.elapsed() + wait > REFUSED_MOST {
                            return Err(Failed::Call(why));
                        }
                        *refused.lock().unwrap_or_else(|e| e.into_inner()) = Some(why);
                        tokio::time::sleep(wait).await;
                        continue;
                    }
                    Err(Failed::Gone(why)) => why,
                    Err(Failed::Turn(why)) if !failed => {
                        failed = true;
                        why
                    }
                    other => return other,
                };
                talk.left.fetch_add(1, Ordering::SeqCst);
                let on = self.on(talk);
                tracing::warn!("zenj: left Zen's conversation for {on}: {why}");
            }
        };
        let text = tokio::time::timeout(within, call)
            .await
            .map_err(|_| {
                let why = refused.lock().unwrap_or_else(|e| e.into_inner()).take();
                let why = why.map_or(String::new(), |w| format!(": {w}"));
                format!("Zen did not answer within {} s{why}", within.as_secs())
            })?
            .map_err(
                |(Failed::Gone(e) | Failed::Turn(e) | Failed::Call(e) | Failed::Busy(e, _))| e,
            )?;
        answer(&text)
    }

    /// The gateway's reply to the completion `body`.
    async fn post(&self, body: &Value) -> Result<String, Failed> {
        let url = format!(
            "{}/v1/chat/completions",
            self.cfg.gateway.trim_end_matches('/')
        );
        let sent = self
            .http
            .post(&url)
            .header("host", &self.cfg.host)
            .header(PREFER_HOST_HEADER, &self.cfg.prefer_host)
            .bearer_auth(&self.key)
            .json(body)
            .send()
            .await;
        let res = sent.map_err(|e| match e.is_connect() {
            true => Failed::Busy(format!("{url}: {e}"), AGAIN),
            false => Failed::Call(format!("{url}: {e}")),
        })?;
        let status = res.status();
        let after = res.headers().get(RETRY_AFTER);
        let after = after.and_then(|v| v.to_str().ok()?.trim().parse().ok());
        let wait = after.map_or(AGAIN, Duration::from_secs).min(AGAIN_MOST);
        let text = res.text().await.map_err(|e| Failed::Call(e.to_string()))?;
        let why = || format!("{url}: {status}: {text}");
        match status {
            s if s.is_success() => Ok(text),
            StatusCode::GONE => Err(Failed::Gone(why())),
            StatusCode::SERVICE_UNAVAILABLE => Err(Failed::Busy(why(), wait)),
            StatusCode::INTERNAL_SERVER_ERROR => Err(Failed::Turn(why())),
            _ => Err(Failed::Call(why())),
        }
    }
}

/// Why a turn has no answer.
enum Failed {
    /// The conversation is deleted or archived, and takes no more turns.
    Gone(String),
    /// zend took it and failed it: the conversation is broken.
    Turn(String),
    /// None was ready for it, or the gateway took no connection, as while it
    /// restarts: to be asked again after so long.
    Busy(String, Duration),
    /// It did not reach a model, or was refused.
    Call(String),
}

#[cfg(test)]
mod tests {
    use std::collections::HashMap;
    use std::io::{BufRead, BufReader, Read, Write};
    use std::net::TcpListener;
    use std::sync::mpsc::{channel, Receiver};
    use std::sync::Arc;
    use std::thread;

    use super::*;
    use crate::follow::frame::{taken, told};
    use crate::music::track::fixture::club;
    use crate::screens::asking::fixture::library;
    use crate::screens::picking::{asked, with};
    use crate::visual::moment::moment;
    use crate::visual::picked::Part;
    use crate::visual::playing::Playing;

    #[test]
    fn the_request_is_one_turn_on_the_nights_conversation() {
        assert_eq!(
            body(&conv_id("2026-12-31"), "S", "U").to_string(),
            r#"{"model":"zen-code","conv_id":"mcp:1f4a71d405ec76da:zenj/2026-12-31","stream":false,"think":false,"tools":"none","provenance":"off","max_tokens":200,"messages":[{"role":"system","content":"S"},{"role":"user","content":"U"}]}"#
        );
    }

    /// The key zend derives for `service:zenj` through the gateway's service
    /// key, read off a conversation it opened to ZenJ on BlackWorld.
    #[test]
    fn the_owner_key_is_zends_for_the_service() {
        assert_eq!(owner_key(), "1f4a71d405ec76da");
    }

    #[test]
    fn the_answer_is_the_first_choice_without_its_thinking() {
        let a = r#"{"choices": [{"message": {"role": "assistant", "content": "<think>hm</think>\n {\"pick\": 2} "}}]}"#;
        assert_eq!(answer(a).unwrap(), r#"{"pick": 2}"#);
        assert!(answer(r#"{"error": "x"}"#)
            .unwrap_err()
            .starts_with("no answer"));
    }

    /// A gateway that answers each request with the next of `replies`, and
    /// tells the conversation each was asked on.
    fn gateway(replies: Vec<(&'static str, &'static str)>) -> (String, Receiver<String>) {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = format!("http://{}", listener.local_addr().unwrap());
        (at, serve(move || listener, replies))
    }

    /// What the gateway `up` opens, in its own time, is asked.
    fn serve(
        up: impl FnOnce() -> TcpListener + Send + 'static,
        replies: Vec<(&'static str, &'static str)>,
    ) -> Receiver<String> {
        let (tell, asked) = channel();
        thread::spawn(move || {
            let listener = up();
            for (status, reply) in replies {
                let (mut s, _) = listener.accept().unwrap();
                let mut read = BufReader::new(s.try_clone().unwrap());
                let (mut line, mut len) = (String::new(), 0);
                let mut preferred = false;
                while read.read_line(&mut line).unwrap() > 2 {
                    if let Some(n) = line.to_lowercase().strip_prefix("content-length:") {
                        len = n.trim().parse().unwrap();
                    }
                    preferred |= line.trim() == "x-tokera-prefer-host: blackworld";
                    line.clear();
                }
                assert!(preferred, "every turn says where it would rather run");
                let mut body = vec![0; len];
                read.read_exact(&mut body).unwrap();
                let body: Value = serde_json::from_slice(&body).unwrap();
                assert_eq!(body["delete_after_idle_min"], 60);
                tell.send(body["conv_id"].as_str().unwrap().to_string())
                    .unwrap();
                let size = reply.len();
                write!(
                    s,
                    "HTTP/1.1 {status}\r\ncontent-length: {size}\r\nconnection: close\r\n\r\n{reply}"
                )
                .unwrap();
            }
        });
        asked
    }

    fn zen(gateway: String) -> Zen {
        Zen {
            cfg: ZenCfg {
                gateway,
                host: "zen".into(),
                prefer_host: "blackworld".into(),
                key_file: PathBuf::new(),
                night: "2026-12-31".into(),
                delete_after_idle_min: 60,
            },
            key: "k".into(),
            http: reqwest::Client::new(),
            night: Talk::default(),
        }
    }

    /// **A request's scenes reach every screen while it plays**: a song nobody
    /// picked for is shown what the screens choose, Zen is asked, and its
    /// picks go to a follower that has the song already and are what is shown.
    /// An answer that picks nothing leaves the song as it was.
    #[tokio::test]
    async fn a_requests_scenes_reach_every_screen() {
        const GOOD: &str = r#"{"choices":[{"message":{"content":"{\"why\":\"w\",\"edges\":1,\"build\":2,\"chorus\":3,\"high\":4,\"breakdown\":5}"}}]}"#;
        const BAD: &str = r#"{"choices":[{"message":{"content":"{\"edges\":99}"}}]}"#;
        let (at, conversations) = gateway(vec![("200 OK", BAD), ("200 OK", GOOD)]);
        let zen = zen(at);
        let song = club("a request", 128.0, "8A", 1.0);
        let on = vec![Arc::new(Playing::of(song.clone()))];
        let (ids, new) = told(&[], &on);
        let follower = taken(&[], &ids, new);
        let shown = |held: &[Arc<Playing>], beat| moment(Some(&held[0]), beat).picked;
        assert_eq!(shown(&follower, 0.0), None);
        let q = Scenes::of(&song, "A", &on[0], &library(), &HashMap::new()).unwrap();
        assert!(asked(&zen, &q).await.is_err());
        let picked = asked(&zen, &q).await.unwrap();
        let first = conversations.recv().unwrap();
        assert!(first.contains("scenes-"), "{first}");
        let now = with(&on, &song.id, &picked);
        let (ids, new) = told(&on, &now);
        assert_eq!(new.len(), 1, "told again of a song it has");
        let follower = taken(&follower, &ids, new);
        assert_eq!(shown(&follower, 0.0).as_ref(), Some(&picked.scenes[&Part::Edges]));
        assert_eq!(shown(&now, 0.0), shown(&follower, 0.0));
        assert_eq!(told(&now, &now).1, Vec::new(), "and once only");
    }

    /// **A gateway that is restarting is asked again until it is back**, on
    /// the same conversation; one that stays away is named when the time runs
    /// out.
    #[tokio::test]
    async fn a_gateway_that_is_restarting_is_asked_again() {
        let good = r#"{"choices": [{"message": {"content": "yes"}}]}"#;
        let port = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = port.local_addr().unwrap();
        drop(port);
        let zen = zen(format!("http://{at}"));
        let short = Duration::from_secs(4);
        let why = zen
            .turn(&zen.night, short, |on| body(on, "S", "U"))
            .await
            .unwrap_err();
        assert!(why.contains("error sending request"), "{why}");
        let back = move || {
            thread::sleep(Duration::from_secs(3));
            TcpListener::bind(at).unwrap()
        };
        let asked = serve(back, vec![("200 OK", good)]);
        assert_eq!(zen.ask("S", "U").await.unwrap(), "yes");
        let first = "mcp:1f4a71d405ec76da:zenj/2026-12-31";
        assert_eq!(asked.recv().unwrap(), first);
    }

    /// **A Zen that goes on refusing is not waited for**: twenty seconds, and
    /// the refusal is the answer, whatever time the track would give.
    #[tokio::test]
    async fn a_zen_that_goes_on_refusing_is_left() {
        let (gateway, asked) = gateway(vec![("503 Service Unavailable", "still loading"); 9]);
        let t0 = Instant::now();
        let why = zen(gateway).ask("S", "U").await.unwrap_err();
        assert!(why.ends_with("still loading"), "{why}");
        assert!(
            t0.elapsed() <= Duration::from_secs(21),
            "{:?}",
            t0.elapsed()
        );
        assert_eq!(asked.try_iter().count(), 7, "every 3 s");
    }

    /// **A pick is waited for as long as the playing track gives**, within
    /// bounds.
    #[test]
    fn a_pick_is_waited_for_as_long_as_the_track_gives() {
        let of = |s| patience(Duration::from_secs(s)).as_secs();
        assert_eq!([of(0), of(60), of(166), of(600)], [45, 45, 76, 240]);
    }

    /// **A conversation zend has deleted, or fails a turn on, is left for a
    /// fresh one**, every turn asking that it be deleted once idle, the
    /// turn asked again there and the night kept on it; one refused
    /// while no member is ready is asked again as it is, and says why if its
    /// time runs out.
    #[tokio::test]
    async fn a_broken_conversation_is_left_for_a_fresh_one() {
        let good = r#"{"choices": [{"message": {"content": "yes"}}]}"#;
        let (gateway, asked) = gateway(vec![
            ("503 Service Unavailable", "none ready"),
            ("410 Gone", "conversation_deleted"),
            ("410 Gone", "conversation_deleted"),
            ("500 Internal Server Error", "turn_failed"),
            ("200 OK", good),
            ("200 OK", good),
            ("503 Service Unavailable", "none ready"),
        ]);
        let zen = zen(gateway);
        assert_eq!(zen.ask("S", "U").await.unwrap(), "yes");
        assert_eq!(zen.ask("S", "U").await.unwrap(), "yes");
        let short = Duration::from_millis(500);
        let why = zen
            .turn(&zen.night, short, |on| body(on, "S", "U"))
            .await
            .unwrap_err();
        assert!(why.ends_with("none ready"), "{why}");
        let first = "mcp:1f4a71d405ec76da:zenj/2026-12-31";
        let on = |n: u32| format!("{first}-{n}");
        assert_eq!(
            asked.iter().collect::<Vec<_>>(),
            [
                first.into(),
                first.into(),
                on(2),
                on(3),
                on(4),
                on(4),
                on(4)
            ]
        );
    }
}
