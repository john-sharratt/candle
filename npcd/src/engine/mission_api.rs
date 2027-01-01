//! The operator's half of the mission system: lodge a mission for a character,
//! and read how one turned out.
//!
//! `POST /v1/npc/:nid/mission` puts a mission on a character — queued for it to
//! collect at the command desk, or, with `start`, carried and read at once.
//! `GET /v1/npc/:nid/mission` reads what the character is carrying or last
//! finished, its outcome and its answer included. `POST .../mission/step` ticks
//! off or adds a step on the open one. The character's own half — collecting and
//! reporting — is the acts in [`crate::engine::mission_acts`], performed at the
//! desk.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use axum::extract::{Path, Query, State};
use axum::http::{HeaderMap, StatusCode};
use axum::response::{IntoResponse, Response};
use axum::Json;
use serde::Deserialize;
use serde_json::{json, Value};

use agent::wire::BridgeCall;

use crate::api::{err, owner_of, Authored};
use crate::authority::ops::{OpReply, WorldOp};
use crate::engine::bodies::{
    CancelReply, LodgeReply, LodgeRequest, MissionStatus, MissionView, ReportView, StepReply,
    StepRequest, StepView,
};
use crate::engine::event::{EventKind, Salience};
use crate::engine::mission::{Mission, Origin, Todo, TO_THE_TABLE};
use crate::engine::mission_gen::config::Config;
use crate::engine::mission_gen::run;
use crate::engine::runtime::Runtime;
use crate::engine::workspace::calls::Failed;
use crate::engine::workspace::lodging;
use crate::engine::workspace::mission_acts::MISSION_ADD;
use crate::engine::{no_engine, owned, owned_by, speaking_as, world_unreached};
use crate::sim::phone::Who;
use crate::world::Hosted;
use npc_map::route;

/// The command table's id on the channels it speaks on.
const COMMAND_ID: &str = "service:command";

/// `POST /v1/npc/:nid/mission` — lodge a mission for a character
/// ([`LodgeRequest`]): queued for it to collect at the command table, or, with
/// `start`, carried at once. A mission may be carried on its brief alone, and
/// the character may add steps as it discovers them.
///
/// Ownership is checked: a mission is a thing asked of somebody's character, so
/// it is a write to something they own.
pub async fn lodge(
    State(s): State<Arc<Authored>>,
    Path(nid): Path<String>,
    headers: HeaderMap,
    Json(body): Json<LodgeRequest>,
) -> Response {
    let (id, owner, nid) = match owned_by(&s, &headers, &nid).await {
        Ok(v) => v,
        Err(r) => return *r,
    };
    let prompt = body.prompt.trim().to_owned();
    if prompt.is_empty() {
        return err(
            StatusCode::BAD_REQUEST,
            "empty_mission",
            "a mission needs a brief — what is being asked",
        );
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("lodging a mission");
    };
    let Some((hosted, character)) = rt.body_of(nid) else {
        return err(
            StatusCode::CONFLICT,
            "not_in_a_world",
            "that character has no body in a world to carry a mission",
        );
    };
    // **An unordered character takes no missions**, from the table or from
    // anybody: its world gives it no orders (`Missions::set_unordered`). Talk
    // to it instead.
    if hosted.sim(|s| s.missions.is_unordered(&character)) {
        return takes_no_orders();
    }

    if rt.has_workspace(hosted.id()) {
        return lodge_with_world(rt, nid, hosted.id(), prompt, &body).await;
    }

    let todo = lodged_steps(&hosted, &character, &prompt, &body.todo);
    let steps = todo.len();
    let mission = Mission::new(
        &prompt,
        todo,
        Origin::Lodged {
            by: speaking_as(&id, &owner, &s.roles),
        },
    );

    let start = body.start;
    // Made where the world runs. When carried at once, the rendered standing
    // task goes on the character's inbox to rouse it now — otherwise it would
    // sit unread until the next idle nudge, up to a minute and a half off.
    let op = WorldOp::Lodge {
        npc: nid,
        mission: Box::new(mission),
        start,
    };
    match rt.world_write(hosted.id(), op).await {
        Err(e) => return world_unreached(&e),
        // The world's own word, which this member's copy may not have caught
        // up with.
        Ok(OpReply::Lodged { refused: true, .. }) => return takes_no_orders(),
        Ok(_) => {}
    }

    Json(LodgeReply {
        lodged: !start,
        carrying: start,
        prompt,
        steps,
    })
    .into_response()
}

/// The steps of a mission lodged as `prompt` for `character`, with `given` as what
/// its lodger wrote of them.
///
/// **A brief with no steps still names where to go and whom to find.** Lodged on
/// its ask alone, a mission gave the engine nothing to sign off and the character
/// nothing to be told next, and was given up as stuck within a minute. The rooms
/// the character can reach and the people in its world that the brief names become
/// its steps, in the order the brief names them, and the way back to the table the
/// last.
fn lodged_steps(
    hosted: &Hosted,
    character: &str,
    prompt: &str,
    given: &[String],
) -> Vec<Todo> {
    let mut todo: Vec<Todo> = given
        .iter()
        .filter(|step| !step.trim().is_empty())
        .map(Todo::new)
        .collect();
    if todo.is_empty() {
        let (rooms, places, people) = hosted.read(|w| {
            let Some(here) = w.actor(character).map(|a| a.at.clone()) else {
                return (Vec::new(), Vec::new(), Vec::new());
            };
            let reach: Vec<_> = std::iter::once(here.clone())
                .chain(route::reachable_from(w.map(), &here))
                .collect();
            let rooms: Vec<String> = reach
                .iter()
                .filter_map(|at| w.node(at).map(|n| n.name.clone()))
                .collect();
            let places: Vec<String> = reach
                .iter()
                .map(|at| format!("{}/{}", at.area, at.node))
                .collect();
            let people: Vec<String> = w
                .actors()
                .filter(|a| a.id != character)
                .map(|a| a.name.clone())
                .collect();
            (rooms, places, people)
        });
        let machines: Vec<String> = hosted.sim(|s| {
            s.devices
                .iter()
                .filter(|d| places.contains(&d.at))
                .map(|d| d.name.clone())
                .collect()
        });
        todo = steps_named_in(prompt, &rooms, &machines, &people);
    }
    close_with_report(&mut todo);
    todo
}

/// Lodge `prompt` where a world with a workspace keeps its missions
/// (`docs/world_workspace.md` §3), and rouse the character when it is to carry it at
/// once. The steps are the lodger's alone: npcd's rooms and its table are not where that
/// world's work is done.
async fn lodge_with_world(
    rt: &Runtime,
    nid: u64,
    world: &str,
    prompt: String,
    asked: &LodgeRequest,
) -> Response {
    let Some(ws) = rt.workspace_of(nid).await else {
        return worlds_own();
    };
    let fields = lodging::begun(&prompt, &asked.todo, asked.start);
    match ws.change_mission(MISSION_ADD.name, &fields).await {
        Ok(_) => {}
        Err(Failed::Refused(why)) => {
            return err(StatusCode::CONFLICT, "refused_by_its_world", &why)
        }
        Err(Failed::Away(e)) => return world_unreached(&anyhow::anyhow!("{e}")),
    }
    if asked.start {
        let op = WorldOp::Notice {
            npc: nid,
            text: lodging::told(&prompt),
        };
        if let Err(e) = rt.world_write(world, op).await {
            return world_unreached(&e);
        }
    }
    Json(LodgeReply {
        lodged: !asked.start,
        carrying: asked.start,
        steps: fields["steps"].as_array().map_or(0, Vec::len),
        prompt,
    })
    .into_response()
}

/// The answer to whoever asks npcd after a mission that the character's world keeps.
fn worlds_own() -> Response {
    err(
        StatusCode::CONFLICT,
        "its_worlds_own",
        "that character's missions are its world's to keep: they are read, changed and ended there",
    )
}

/// The refusal of a mission for a character that takes no orders.
fn takes_no_orders() -> Response {
    err(
        StatusCode::CONFLICT,
        "takes_no_orders",
        "that character takes no orders: nothing in its world sets it work, so it takes no \
         missions — talk to it instead",
    )
}

/// `GET /v1/npc/:nid/mission` — read a character's current or last mission.
///
/// The open one if it is on a mission, otherwise the last it finished — with its
/// outcome and answer, which is the point of asking after a character that has
/// reported and moved on.
pub async fn status(
    State(s): State<Arc<Authored>>,
    Path(nid): Path<String>,
    headers: HeaderMap,
) -> Response {
    let nid = match owned(&s, &headers, &nid).await {
        Ok(id) => id,
        Err(r) => return *r,
    };
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("reading a mission");
    };
    let Some((hosted, character)) = rt.body_of(nid) else {
        // No body is no mission, not an error: a character out of the world
        // simply has none, which is what a caller wants to know.
        return Json(MissionStatus {
            on_mission: false,
            mission: None,
            finished: None,
            lodged: 0,
        })
        .into_response();
    };
    if rt.has_workspace(hosted.id()) {
        return worlds_own();
    }
    // The last one it finished as well as the one in hand: a character that
    // reports and takes up the next at once would otherwise hide the outcome an
    // operator came to read behind the mission it has just started.
    let status = hosted.sim(|sim| MissionStatus {
        on_mission: sim.missions.is_on_mission(&character),
        mission: sim.missions.latest(&character).map(mission_view),
        finished: sim.missions.done(&character).map(mission_view),
        lodged: sim.missions.lodged_count(&character),
    });
    Json(status).into_response()
}

/// `POST /v1/npc/:nid/mission/step` — tick off or add a step on the character's
/// open mission ([`StepRequest`]). Either changes the steps its prompt section
/// lists, so the section is sealed again before its next turn.
pub async fn step(
    State(s): State<Arc<Authored>>,
    Path(nid): Path<String>,
    headers: HeaderMap,
    Json(body): Json<StepRequest>,
) -> Response {
    let nid = match owned(&s, &headers, &nid).await {
        Ok(id) => id,
        Err(r) => return *r,
    };
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("changing a mission's steps");
    };
    let Some((hosted, _)) = rt.body_of(nid) else {
        return err(
            StatusCode::CONFLICT,
            "not_in_a_world",
            "that character has no body in a world to carry a mission",
        );
    };
    if rt.has_workspace(hosted.id()) {
        return worlds_own();
    }
    if body.done.is_none() && body.add.is_none() {
        return err(
            StatusCode::BAD_REQUEST,
            "no_step",
            "say a step to tick off with `done`, or a step to add with `add`",
        );
    }
    let op = WorldOp::Step {
        npc: nid,
        done: body.done,
        outcome: body.outcome,
        add: body.add,
    };
    match rt.world_write(hosted.id(), op).await {
        Ok(OpReply::Stepped { ticked, added }) => Json(StepReply { ticked, added }).into_response(),
        Ok(other) => world_unreached(&anyhow::anyhow!("the world answered {other:?}")),
        Err(e) => world_unreached(&e),
    }
}

#[derive(Debug, Deserialize)]
pub struct TableBody {
    /// Open the command table, or shut it.
    open: bool,
}

/// `POST /v1/pulse/bridge` — an operator works a device directly through an
/// in-network agent (`docs/zen_moon_mind.md` §15), the admin path that needs no
/// character in the room. The body is a [`BridgeCall`] — `work` a device of a
/// profile at an address, or `wake` one — and the answer is the device's own
/// line. The job goes to whichever in-network agent the gateway picks, which
/// runs the `house-bridge` library and does the real network commands locally.
///
/// The address is the one a survey recorded, so the agent that runs it must be
/// on that address's network — true while every agent shares the one house LAN.
/// A deployment whose agents span more than one subnet would need the job
/// pinned to an agent on the device's subnet; not so here.
pub async fn bridge(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    Json(call): Json<BridgeCall>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("the house bridge");
    };
    let Some(agents) = rt.agents() else {
        return err(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_agent",
            "no agent in the house to run it",
        );
    };
    match agents.bridge(&call).await {
        Ok(b) => Json(json!({ "ok": b.ok, "line": b.line })).into_response(),
        Err(e) => err(StatusCode::BAD_GATEWAY, "agent", &e.to_string()),
    }
}

/// What a device-metadata write names and sets.
#[derive(serde::Deserialize)]
pub struct DeviceBody {
    /// The world the device stands in.
    pub world: String,
    /// The device's network address — how the part standing for it is found.
    pub address: String,
    /// Notes to set, replacing what was there.
    #[serde(default)]
    pub notes: Option<String>,
    /// Credentials to merge in — a webOS key, an Android TV cert and key, a token.
    #[serde(default)]
    pub creds: BTreeMap<String, String>,
}

/// `POST /v1/pulse/device` — set a device's notes and credentials on the world
/// part standing for it (`docs/zen_moon_mind.md` §15). The admin onboarding
/// path: the metadata lives on the world, replicated, and is folded into every
/// effector command so the stateless agent is handed what it needs. Admin.
pub async fn device(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    Json(body): Json<DeviceBody>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("the device metadata");
    };
    let op = WorldOp::AmendDevice {
        address: body.address,
        notes: body.notes,
        creds: body.creds,
    };
    match rt.world_write(&body.world, op).await {
        Ok(OpReply::Done { ok: true }) => Json(json!({ "ok": true })).into_response(),
        Ok(_) => err(
            StatusCode::NOT_FOUND,
            "no_device",
            "no device in that world stands at that address",
        ),
        Err(e) => world_unreached(&e),
    }
}

/// What a pairing request names.
#[derive(serde::Deserialize)]
pub struct PairBody {
    /// The world the device stands in.
    pub world: String,
    /// The device's bridge profile — `webos`, `androidtv`.
    pub profile: String,
    /// The device's network address.
    pub address: String,
    /// The code shown on the TV, on the second call of an Android TV pairing.
    #[serde(default)]
    pub code: Option<String>,
    /// The agent that started the pairing, echoed from the first call's answer
    /// so the second call reaches the same one — it alone holds the session.
    #[serde(default)]
    pub agent: Option<u64>,
}

/// `POST /v1/pulse/pair` — pair with a device through an in-network agent and
/// keep the credentials it grants on its world part (`docs/zen_moon_mind.md`
/// §15), the onboarding step. webOS pairs in one call (accept the prompt on the
/// TV); an Android TV takes two — the first shows a code on the TV, the second
/// carries that `code`. Admin.
pub async fn pair(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    Json(body): Json<PairBody>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("pairing");
    };
    let Some(agents) = rt.agents() else {
        return err(
            StatusCode::SERVICE_UNAVAILABLE,
            "no_agent",
            "no agent in the house to pair",
        );
    };
    let call = BridgeCall::Pair {
        profile: body.profile,
        address: body.address.clone(),
        code: body.code,
    };
    // Pin the second (code) call to the agent that started the pairing — only
    // that agent holds the open session.
    let (bridged, agent) = match agents.bridge_on(&call, body.agent).await {
        Ok(ba) => ba,
        Err(e) => return err(StatusCode::BAD_GATEWAY, "agent", &e.to_string()),
    };
    // Credentials earned — keep them on the device's world part so every later
    // command carries them and the agent never has to.
    if bridged.ok && !bridged.creds.is_empty() {
        let op = WorldOp::AmendDevice {
            address: body.address,
            notes: None,
            creds: bridged.creds,
        };
        if let Err(e) = rt.world_write(&body.world, op).await {
            return world_unreached(&e);
        }
    }
    Json(json!({ "ok": bridged.ok, "line": bridged.line, "agent": agent })).into_response()
}

/// `POST /v1/pulse/command-table` — open or shut the command table.
///
/// Opening it announces the table — over the chat channel and the tannoy —
/// and lets it give work: a character with no mission is handed one where it
/// stands (`Runtime::assign_work`), carries it out, reports at the table, and
/// is handed the next until the table shuts.
/// Shutting it stands the cast down: missions in hand are finished, no new ones
/// given. Admin, like `broadcast`: it reaches the whole cast.
pub async fn command_table(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    Json(body): Json<TableBody>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("the command table");
    };
    rt.set_table_open(body.open);

    let (line, salience) = if body.open {
        (
            "The command table is open. Any of you without a task in hand, come to the command \
             table and take one up."
                .to_string(),
            Salience::URGENT,
        )
    } else {
        (
            "The command table is closed. Finish the task you are holding; no new ones are being \
             given out."
                .to_string(),
            Salience::NORMAL,
        )
    };
    // The chat channel — a line on every world's standing channel.
    rt.say_to_all_channels(&Who::new(COMMAND_ID, "Command"), &line);
    // The tannoy — one announcement to everybody the table gives work to, loud
    // enough on opening to break a character off what it is doing. Each reads
    // it on its own clock. A character that takes no orders is not called
    // (`Missions::set_unordered`).
    let called: Vec<u64> = rt
        .scheduler
        .census()
        .into_iter()
        .map(|c| c.npc_id)
        .filter(|id| rt.takes_orders(*id))
        .collect();
    let mut when: HashMap<u64, u64> = HashMap::new();
    for id in &called {
        when.insert(*id, s.world_ms(*id));
    }
    let reached = called
        .iter()
        .filter(|id| {
            rt.scheduler.deliver(
                **id,
                when.get(id).copied().unwrap_or(0),
                salience,
                EventKind::Announcement { text: line.clone() },
            )
        })
        .count();

    Json(json!({ "open": body.open, "called": reached })).into_response()
}

/// `POST /v1/pulse/missions/cancel` — call off every character's mission.
///
/// The whole cast at once — for clearing the board before opening the table so
/// everyone is called to take a fresh one. Admin: it reaches characters the
/// caller does not own.
pub async fn cancel_all(State(s): State<Arc<Authored>>, headers: HeaderMap) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("cancelling missions");
    };
    // Every character of every world this member runs, wherever each one
    // thinks: the missions are the world's, and each member cancels the
    // missions of the worlds it runs.
    let mut when: HashMap<u64, u64> = HashMap::new();
    for world in rt.hosted.ids() {
        for (npc_id, _) in rt.bodies.in_world(&world) {
            when.insert(npc_id, s.world_ms(npc_id));
        }
    }
    let cancelled = rt.cancel_all_missions(|id| when.get(&id).copied().unwrap_or(0));
    Json(json!({ "cancelled": cancelled })).into_response()
}

/// `POST /v1/npc/:nid/mission/cancel` — call off one character's mission.
pub async fn cancel(
    State(s): State<Arc<Authored>>,
    Path(nid): Path<String>,
    headers: HeaderMap,
) -> Response {
    let nid = match owned(&s, &headers, &nid).await {
        Ok(id) => id,
        Err(r) => return *r,
    };
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("cancelling a mission");
    };
    let Some((hosted, _)) = rt.body_of(nid) else {
        return Json(CancelReply { cancelled: false }).into_response();
    };
    if rt.has_workspace(hosted.id()) {
        return worlds_own();
    }
    match rt
        .world_write(hosted.id(), WorldOp::Cancel { npc: nid })
        .await
    {
        Ok(OpReply::Done { ok }) => Json(CancelReply { cancelled: ok }).into_response(),
        Ok(other) => world_unreached(&anyhow::anyhow!("the world answered {other:?}")),
        Err(e) => world_unreached(&e),
    }
}

#[derive(Debug, Default, Deserialize)]
pub struct GenerateBody {
    /// Which generator to use; absent draws by weight.
    #[serde(default)]
    generator: Option<String>,
    /// Which hosted world; absent is every world with documents to work on.
    #[serde(default)]
    world: Option<String>,
}

/// `POST /v1/pulse/missions/generate` — write one mission now, whether or not
/// the table is open, and say what came of it.
pub async fn generate(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    body: Option<Json<GenerateBody>>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("generating a mission");
    };
    let body = body.map(|Json(b)| b).unwrap_or_default();
    let Some(mind) = rt.mind_files() else {
        return err(
            StatusCode::CONFLICT,
            "no_mind",
            "this daemon has no mind to work from",
        );
    };
    let config = match Config::load(&mind) {
        Ok(Some(c)) => c,
        Ok(None) => {
            return err(
                StatusCode::CONFLICT,
                "no_generator",
                "the mind has no missions.yaml — nothing configures the generator",
            )
        }
        Err(e) => return err(StatusCode::UNPROCESSABLE_ENTITY, "bad_generator", &e),
    };
    let mut out = Vec::new();
    for id in rt.hosted.ids() {
        if body.world.as_deref().is_some_and(|w| w != id) {
            continue;
        }
        // Each member writes for the worlds it runs.
        if !rt.standing.writes(&id) {
            continue;
        }
        let Some(hosted) = rt.hosted.get(&id) else {
            continue;
        };
        if !hosted.sim(|sim| sim.bench.has_root()) {
            continue;
        }
        match run::generate(rt, &hosted, &config, body.generator.as_deref()).await {
            Ok(g) => out.push(json!({ "world": id, "generation": g })),
            Err(e) => out.push(json!({ "world": id, "error": format!("{e:#}") })),
        }
    }
    Json(json!({ "generated": out })).into_response()
}

/// `GET /v1/pulse/missions/pool` — every world's generated missions waiting at
/// the table, and every target the generator has found with what became of it.
pub async fn pool(State(s): State<Arc<Authored>>, headers: HeaderMap) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("reading the pool");
    };
    let mut worlds = serde_json::Map::new();
    for id in rt.hosted.ids() {
        let Some(hosted) = rt.hosted.get(&id) else {
            continue;
        };
        let view = hosted.sim(|sim| {
            json!({
                "pool": sim.missions.pooled().iter().map(mission_view).collect::<Vec<MissionView>>(),
                "targets": sim.missions.targets(),
            })
        });
        worlds.insert(id, view);
    }
    Json(Value::Object(worlds)).into_response()
}

#[derive(Debug, Default, Deserialize)]
pub struct DiscardQuery {
    /// Forget the settled targets too, so all of the corpus can be found again.
    #[serde(default)]
    ledger: bool,
    /// Take every open order off the orders board as well, freeing whoever
    /// held it.
    #[serde(default)]
    orders: bool,
}

/// `DELETE /v1/pulse/missions/pool` — throw away every mission still waiting
/// on the table, generated or posted by a character, so the next are written
/// from the corpus as it now stands; with `?ledger=true`, forget every settled
/// target as well, and with `?orders=true`, clear the orders board.
pub async fn discard_pool(
    State(s): State<Arc<Authored>>,
    headers: HeaderMap,
    Query(q): Query<DiscardQuery>,
) -> Response {
    if let Err(r) = owner_of(&s, &headers).await {
        return *r;
    }
    let Some(rt) = s.runtime.as_ref() else {
        return no_engine("clearing the pool");
    };
    let (mut discarded, mut forgotten, mut cleared) = (0, 0, 0);
    let run_here = rt
        .hosted
        .ids()
        .into_iter()
        .filter(|id| rt.standing.writes(id));
    for hosted in run_here.filter_map(|id| rt.hosted.get(&id)) {
        hosted.with_sim(|sim| {
            discarded += sim.missions.discard_pool();
            if q.ledger {
                forgotten += sim.missions.forget_settled();
            }
            if q.orders {
                cleared += sim.ledger.clear_open();
            }
        });
    }
    Json(json!({ "discarded": discarded, "forgotten": forgotten, "orders": cleared }))
        .into_response()
}

/// End a lodged mission's steps with its report back.
///
/// **A last step that already reports is the report.** Given "… go back to the
/// table in the watch room and report it" as its last step, a mission was handed
/// a second "go back to the table and report it" after it: the carrier was told
/// to report twice, and the engine signed the report off only on the one it
/// appended. So a last step that speaks of reporting is marked as the report,
/// and only a mission whose steps never say so is given one. No steps, no
/// report: a mission carried on its ask alone has nothing to sign off.
fn close_with_report(todo: &mut Vec<Todo>) {
    let Some(last) = todo.last_mut() else {
        return;
    };
    if last.text.to_lowercase().contains("report") {
        last.reports = true;
        return;
    }
    todo.push(Todo::report(TO_THE_TABLE));
}

/// What a name in a brief is.
#[derive(Clone, Copy)]
enum Named {
    Room,
    Machine,
    Person,
}

/// The steps a brief names: a journey to each of `rooms`, a reading of each of
/// `machines` and a finding of each of `people` that appears in it, in the order
/// it names them. A name given twice, or inside a longer name also given, is
/// one step.
fn steps_named_in(
    brief: &str,
    rooms: &[String],
    machines: &[String],
    people: &[String],
) -> Vec<Todo> {
    let lower = brief.to_lowercase();
    let mut found: Vec<(usize, Todo)> = Vec::new();
    let mut taken: Vec<(usize, usize)> = Vec::new();
    let mut by_length: Vec<(&String, Named)> = rooms
        .iter()
        .map(|r| (r, Named::Room))
        .chain(machines.iter().map(|m| (m, Named::Machine)))
        .chain(people.iter().map(|p| (p, Named::Person)))
        .collect();
    by_length.sort_by_key(|(name, _)| std::cmp::Reverse(name.len()));
    for (name, kind) in by_length {
        let bare = name.trim().trim_start_matches("the ").to_lowercase();
        if bare.len() < 3 {
            continue;
        }
        let Some(at) = lower.find(&bare) else {
            continue;
        };
        let span = (at, at + bare.len());
        if taken.iter().any(|(a, b)| span.0 < *b && *a < span.1) {
            continue;
        }
        taken.push(span);
        let step = match kind {
            Named::Room => format!("go to {name}"),
            Named::Machine => format!("scan {name} and read what state it is in"),
            Named::Person => format!("find {name}"),
        };
        found.push((at, Todo::new(step)));
    }
    found.sort_by_key(|(at, _)| *at);
    found.into_iter().map(|(_, t)| t).collect()
}

/// One mission, as an operator reads it back.
fn mission_view(m: &Mission) -> MissionView {
    MissionView {
        prompt: m.mission_text(),
        open: m.is_open(),
        origin: serde_json::to_value(&m.origin).unwrap_or(Value::Null),
        work: serde_json::to_value(&m.work).unwrap_or(Value::Null),
        todo: m
            .todo
            .iter()
            .map(|t| StepView {
                text: t.text.clone(),
                done: t.done,
                outcome: t.outcome,
                reports: t.reports,
            })
            .collect(),
        answer: m.answer.clone(),
        observed: serde_json::to_value(&m.observed).unwrap_or(Value::Null),
        report: m.report.as_ref().map(|r| ReportView {
            outcome: r.outcome.as_str().to_string(),
            notes: r.notes.clone(),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::{close_with_report, mission_view, steps_named_in};

    /// **Steps that end in a report are given no second one**; steps that do
    /// not are closed with one, and no steps are left with none.
    #[test]
    fn a_mission_is_closed_with_one_report() {
        let mut given = vec![
            Todo::new("go to the dispatch room"),
            Todo::new("go back to the table in the watch room and report it"),
        ];
        close_with_report(&mut given);
        assert_eq!(given.len(), 2, "a second report was appended");
        assert!(given[1].reports, "the given report step is not the report");
        assert!(!given[0].reports);

        let mut drawn = vec![Todo::new("go to the plant room")];
        close_with_report(&mut drawn);
        assert_eq!(drawn.len(), 2);
        assert_eq!(drawn[1].text, "go back to the table and report it");
        assert!(drawn[1].reports);

        let mut none: Vec<Todo> = Vec::new();
        close_with_report(&mut none);
        assert!(none.is_empty());
    }

    /// A brief with no steps is given a journey to each room and a finding of
    /// each person it names, in its own order — the longer room name winning
    /// over one inside it, and nothing it does not name.
    #[test]
    fn a_brief_with_no_steps_is_given_the_rooms_and_people_it_names() {
        let rooms = [
            "the plant room".to_string(),
            "the room".to_string(),
            "the anteroom".to_string(),
        ];
        let people = ["Paxon Vael".to_string(), "Ione Valtiere".to_string()];
        let machines = ["the coolant valve".to_string()];
        let steps: Vec<String> = steps_named_in(
            "Ask Paxon Vael who was in the plant room, then read the coolant valve.",
            &rooms,
            &machines,
            &people,
        )
        .into_iter()
        .map(|t| t.text)
        .collect();
        assert_eq!(
            steps,
            vec![
                "find Paxon Vael",
                "go to the plant room",
                "scan the coolant valve and read what state it is in"
            ]
        );
        assert!(steps_named_in("Think it over.", &rooms, &machines, &people).is_empty());
    }
    use crate::engine::mission::{Mission, Origin, Outcome, StepOutcome, Todo};

    #[test]
    fn the_view_shows_the_ask_the_steps_and_a_filed_report() {
        let mut m = Mission::new(
            "Check the record.",
            vec![Todo::new("read it"), Todo::new("compare it")],
            Origin::Lodged {
                by: "u_op".to_string(),
            },
        );
        // Open: no report, no answer, steps not yet done.
        let open = serde_json::to_value(mission_view(&m)).unwrap();
        assert_eq!(open["prompt"], "Check the record.");
        assert_eq!(open["open"], true);
        assert_eq!(open["report"], serde_json::Value::Null);
        assert_eq!(open["answer"], serde_json::Value::Null);
        assert_eq!(open["todo"].as_array().unwrap().len(), 2);
        assert_eq!(open["todo"][0]["text"], "read it");
        assert_eq!(open["todo"][0]["done"], false);
        assert_eq!(open["todo"][0]["outcome"], serde_json::Value::Null);

        // Closed: the outcome and answer an operator is asking after.
        m.check_off("read it", StepOutcome::Achieved);
        m.check_off("compare it", StepOutcome::Thwarted);
        m.complete(
            Outcome::Pass,
            "it holds",
            Some("the date is wrong".to_string()),
        );
        let closed = serde_json::to_value(mission_view(&m)).unwrap();
        assert_eq!(closed["open"], false);
        assert_eq!(closed["answer"], "the date is wrong");
        assert_eq!(closed["report"]["outcome"], "pass");
        assert_eq!(closed["report"]["notes"], "it holds");
        assert_eq!(closed["todo"][0]["done"], true);
        assert_eq!(closed["todo"][0]["outcome"], "achieved");
        assert_eq!(closed["todo"][1]["done"], true);
        assert_eq!(closed["todo"][1]["outcome"], "thwarted");
    }
}
