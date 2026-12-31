//! The house's lights on the agent that owns them (`docs/house_lights.md`
//! §2): `POST /v1/lights`, keyed `lights/<world>` ([`LIGHTS_HEADER`]), so
//! every call about one world's show reaches the one agent holding that key.
//!
//! An agent serving a call claims the key ([`AppMember::claim`]) and holds it
//! ([`AppMember::hold`]) while its stage plays the show — never let go for
//! idleness between the world's calls — and lets it go when the show ends or
//! when a stop holds the agent ([`Owner::hand_back`]), so the next call is
//! claimed by another able agent at once. A member's call travels the job
//! stream with the key as its lineage, which the gateway gives to the agent
//! holding it while that agent is free; a call reaching any other agent is
//! refused `409` naming the holder ([`holder_named`]), and the member sends it
//! again to that one.
//!
//! The call is the world's whole show ([`Show`]) and, when the agent may not
//! hold it yet, the house's credentials: the WiZ key the changes are signed
//! with. An agent playing nothing that is sent no credentials answers that it
//! needs them ([`Taken::needs_key`]).

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Weak};

use axum::extract::State;
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use cluster::member::{AppMember, Check};
use effector_bridge::nets;
use effector_bridge::proto::wiz::{SigningKey, SIGNING_KEY};
use effector_bridge::show::player::Played;
use effector_bridge::show::stage::{stage, Key, Show, Taken};
use serde::{Deserialize, Serialize};
use serde_json::{json, Map, Value};
use tokio::task::spawn_blocking;

use crate::jobs::Jobs;

/// The route a show is sent on.
pub const LIGHTS_PATH: &str = "/v1/lights";

/// The header a show's key travels in: [`lights_key`] of its world.
pub const LIGHTS_HEADER: &str = "x-tokera-lights";

/// The key the agent owning world `world`'s lights holds.
pub fn lights_key(world: &str) -> String {
    format!("lights/{world}")
}

/// A show sent to the agent owning the lights.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct LightsCall {
    pub show: Show,
    /// What the house holds for its bulbs — the key changes are signed with —
    /// sent to an agent that may not hold it yet; `None` when it does.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub creds: Option<Map<String, Value>>,
}

impl LightsCall {
    /// The key its credentials hand over: none sent is the one the stage
    /// holds; credentials with no key are bulbs that take a change unsigned.
    pub fn key(&self) -> Result<Key, String> {
        let Some(creds) = &self.creds else {
            return Ok(Key::Kept);
        };
        match creds.get(SIGNING_KEY).and_then(Value::as_str) {
            Some(k) => SigningKey::parse(k)
                .map(|k| Key::Given(Some(k)))
                .map_err(|e| format!("the home's key: {e}")),
            None => Ok(Key::Given(None)),
        }
    }
}

/// Whether this process's stage plays a show its member began while cut off
/// from every cluster, unclaimed: handed back once calls reach the agents
/// again ([`played_cut_off`], [`back_in_reach`]).
static CUT_OFF: AtomicBool = AtomicBool::new(false);

/// This process's stage was sent a show while its member was cut off.
pub fn played_cut_off() {
    CUT_OFF.store(true, Ordering::SeqCst);
}

/// The member reaches the agents again: a show its stage began while cut off
/// is handed back, so the agent owning the lights is its only sender.
pub fn back_in_reach() {
    if CUT_OFF.swap(false, Ordering::SeqCst) {
        if let Some(world) = stage().hand_back() {
            tracing::info!(
                world,
                "back in reach: the show played while cut off is handed back"
            );
        }
    }
}

/// Play `call` on this machine's stage, `ended` told how a show it begins
/// comes out. Blocks while a first show reads the bulbs.
pub fn play_here(
    call: LightsCall,
    ended: impl FnOnce(Result<Played, String>) + Send + 'static,
) -> Result<Taken, String> {
    let key = call.key()?;
    stage().take(call.show, key, &nets(), ended)
}

/// Why an agent does not take the lights.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Unclaimed {
    /// A stop holds it: the lights are another's from now on.
    Stopping,
    /// This agent holds them, by node.
    Held(u64),
}

impl Unclaimed {
    /// The `409` it is answered with; one naming the holder lets the member
    /// send the call there ([`holder_named`]).
    fn refused(self) -> Response {
        match self {
            Unclaimed::Stopping => refusal(
                StatusCode::CONFLICT,
                "this agent is stopping: the lights are another's",
            ),
            Unclaimed::Held(holder) => held_by(holder),
        }
    }
}

/// This agent as the owner of the lights: its membership, which claims them,
/// and its jobs, whose hold says it is stopping.
#[derive(Clone)]
pub struct Owner {
    member: Weak<AppMember>,
    jobs: Weak<Jobs>,
}

impl Owner {
    pub fn new(member: &Arc<AppMember>, jobs: &Arc<Jobs>) -> Owner {
        Owner {
            member: Arc::downgrade(member),
            jobs: Arc::downgrade(jobs),
        }
    }

    /// Take `key` for this agent, or why not: it is stopping, or another
    /// agent holds it.
    fn claim(&self, key: &str) -> Result<(), Unclaimed> {
        if self.jobs.upgrade().is_some_and(|j| j.held()) {
            return Err(Unclaimed::Stopping);
        }
        let Some(m) = self.member.upgrade() else {
            return Ok(());
        };
        match m.claim(key.as_bytes()) {
            Check::Held(holder) => Err(Unclaimed::Held(holder)),
            Check::Mine | Check::Took(_) => {
                m.hold(key.as_bytes());
                Ok(())
            }
        }
    }

    /// Stop holding `key`, so the next call is claimed afresh.
    fn let_go(&self, key: &str) {
        if let Some(m) = self.member.upgrade() {
            // An agent writes no substrate: its claims let go through 0.
            m.let_go(key.as_bytes(), 0);
        }
    }

    /// Another agent took `key`: when it is the key of the world whose show
    /// plays here, the show stops here at once, putting nothing back — the
    /// agent holding the key is its only sender. Two agents a call each
    /// reached at once can both have taken the key before either heard the
    /// other; the claims' epochs decide which keeps it, and this is how the
    /// other learns.
    pub fn lost(key: &[u8]) {
        let Some(world) = stage().playing() else {
            return;
        };
        if key == lights_key(&world).as_bytes() && stage().hand_back().is_some() {
            tracing::info!(world, "the lights are another agent's: this one stops");
        }
    }

    /// Hand the lights back: stop the show here at once, putting nothing
    /// back, and let the claim go, so the next call is another agent's.
    pub fn hand_back(&self) {
        if let Some(world) = stage().hand_back() {
            tracing::info!(world, "the lights handed back: another agent plays on");
            self.let_go(&lights_key(&world));
        }
    }
}

/// Whether this machine's stage plays `world`'s show.
fn plays(world: &str) -> bool {
    stage().playing().as_deref() == Some(world)
}

fn refusal(status: StatusCode, why: &str) -> Response {
    (status, Json(json!({ "error": why }))).into_response()
}

/// The `409` a call reaching an agent that does not hold the lights is
/// answered: the agent that does, by node, to send it to.
fn held_by(holder: u64) -> Response {
    (
        StatusCode::CONFLICT,
        Json(json!({
            "error": format!("the lights are agent {holder:016x}'s"),
            HOLDER: format!("{holder:016x}"),
        })),
    )
        .into_response()
}

/// The holder a `409` names ([`held_by`]), by node.
pub fn holder_named(body: &[u8]) -> Option<u64> {
    let v: Value = serde_json::from_slice(body).ok()?;
    u64::from_str_radix(v.get(HOLDER)?.as_str()?, 16).ok()
}

/// Where a `409` names the agent holding the lights.
const HOLDER: &str = "holder";

/// `POST /v1/lights`: claim the world's lights and play its show.
pub async fn serve(
    State(owner): State<Owner>,
    headers: HeaderMap,
    Json(call): Json<LightsCall>,
) -> Response {
    let key = lights_key(&call.show.world);
    let named = headers.get(LIGHTS_HEADER).and_then(|v| v.to_str().ok());
    if named != Some(key.as_str()) {
        return refusal(
            StatusCode::BAD_REQUEST,
            &format!(
                "a show of {} is sent under `{LIGHTS_HEADER}: {key}`",
                call.show.world
            ),
        );
    }
    if let Err(unclaimed) = owner.claim(&key) {
        return unclaimed.refused();
    }
    let world = call.show.world.clone();
    let (o, k, w) = (owner.clone(), key.clone(), world.clone());
    let ended = move |came: Result<Played, String>| {
        match came {
            Ok(p) => tracing::info!(
                frames = p.frames,
                sent = p.sent,
                restored = p.restored,
                "a light show ended"
            ),
            Err(e) => tracing::warn!("a light show stopped: {e}"),
        }
        // A newer show of the world begun here meanwhile keeps the claim.
        if !plays(&w) {
            o.let_go(&k);
        }
    };
    let taken = spawn_blocking(move || play_here(call, ended)).await;
    match taken {
        Ok(Ok(t)) => {
            if !plays(&world) && !t.needs_key {
                owner.let_go(&key);
            }
            Json(t).into_response()
        }
        Ok(Err(why)) => {
            if !plays(&world) {
                owner.let_go(&key);
            }
            refusal(StatusCode::UNPROCESSABLE_ENTITY, &why)
        }
        Err(e) => {
            owner.let_go(&key);
            refusal(
                StatusCode::INTERNAL_SERVER_ERROR,
                &format!("the show panicked: {e}"),
            )
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use effector_bridge::show::timeline::Timeline;

    fn call(creds: Option<Value>) -> LightsCall {
        LightsCall {
            show: Show {
                world: "moon".into(),
                version: 7,
                lights: Vec::new(),
                timeline: Timeline::default(),
                before: None,
            },
            creds: creds.map(|c| c.as_object().unwrap().clone()),
        }
    }

    /// **The key a call hands over**: none sent is the one held; credentials
    /// with no key are bulbs that take a change unsigned; a bad key is
    /// refused.
    #[test]
    fn the_key_a_call_hands_over() {
        assert_eq!(call(None).key(), Ok(Key::Kept));
        assert_eq!(call(Some(json!({}))).key(), Ok(Key::Given(None)));
        let k = "00112233445566778899aabbccddeeff";
        assert_eq!(
            call(Some(json!({ "signing_key": k }))).key(),
            Ok(Key::Given(Some(SigningKey::parse(k).unwrap())))
        );
        assert!(call(Some(json!({ "signing_key": "nope" })))
            .key()
            .unwrap_err()
            .starts_with("the home's key: "));
    }

    /// **The lights taken by another agent stop here at once**: another
    /// world's key, or none, changes nothing.
    #[test]
    fn lights_taken_elsewhere_stop_here() {
        use effector_bridge::proto::wiz::SigningKey;
        use effector_bridge::proto::wiz_sim::{Behaviour, SimBulb};
        use effector_bridge::show::arrange::Planned;
        use effector_bridge::show::conductor::When;
        use effector_bridge::show::light::Light;
        use effector_bridge::show::stage::{now_ms, Placed};
        use effector_bridge::show::transition::Transition;

        let sim = SimBulb::start(Behaviour::new("a8bb5000f001")).unwrap();
        let placed = vec![Placed {
            light: Light {
                name: "wiz_f001".into(),
                angle: 0.0,
                depth: 0.0,
                run: "a".into(),
                at: [0.0, 0.0],
            },
            address: sim.addr().to_string(),
            rgb_only: false,
        }];
        let mut timeline = Timeline::default();
        let lights: Vec<Light> = placed.iter().map(|p| p.light.clone()).collect();
        timeline
            .ask(
                now_ms(),
                &Planned {
                    name: "red".into(),
                    score: "tempo 120\n1 bar: wash red".into(),
                    when: When::Now,
                    repeat: true,
                    transition: Transition::Cut,
                },
                &lights,
            )
            .unwrap();
        let show = Show {
            world: "harbour".into(),
            version: 1,
            lights: placed,
            timeline,
            before: None,
        };
        stage()
            .take_on(
                show,
                Key::Given(None::<SigningKey>),
                vec![sim.addr()],
                |_| {},
            )
            .unwrap();
        Owner::lost(b"lights/moon");
        Owner::lost(b"conversation/7");
        assert_eq!(
            stage().playing().as_deref(),
            Some("harbour"),
            "not this show's key"
        );
        Owner::lost(b"lights/harbour");
        assert_eq!(stage().playing(), None, "taken elsewhere: it stops here");
    }

    /// **A refusal names the agent holding the lights**, read back by node.
    #[test]
    fn a_refusal_names_the_holder() {
        let body = json!({"error": "the lights are agent 76c3a0f4d39bd9db's", "holder": "76c3a0f4d39bd9db"});
        assert_eq!(
            holder_named(body.to_string().as_bytes()),
            Some(0x76c3_a0f4_d39b_d9db)
        );
        assert_eq!(holder_named(br#"{"error":"this agent is stopping"}"#), None);
        assert_eq!(holder_named(b"not json"), None);
    }

    /// **A call is its JSON** — the show whole, credentials only when sent —
    /// and a world's lights are keyed by the world.
    #[test]
    fn a_call_is_its_json() {
        let v = serde_json::to_value(call(None)).unwrap();
        assert_eq!(
            v,
            json!({ "show": { "world": "moon", "version": 7, "lights": [],
                              "timeline": { "cues": [], "overlays": [], "trims": [], "rise": null },
                              "before": null } })
        );
        assert_eq!(serde_json::from_value::<LightsCall>(v).unwrap(), call(None));
        assert_eq!(lights_key("moon"), "lights/moon");
    }
}
