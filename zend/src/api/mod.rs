//! zend's own HTTP routes.
//!
//! [`routes`] wires the OpenAI-compatible `/v1/chat/completions` endpoint plus
//! zend's own REST surface to per-resource submodules — `chat`,
//! `conversations`, `projections` (one projection point in full, for the
//! projection panel), `files` (conversation-attached uploads), `images` (images
//! kept for the turns that name them), `models`,
//! `repo_map`, `substrate` (zend's layer/timeline inspection and projection
//! debug, under `/v1/substrate/zend/`), `agents` (the machines its commands
//! run on, watched and switched by an admin), and `journals` (the memory's
//! journals, read and edited by the person they belong to).
//!
//! What both daemons serve — status, identity, telemetry, memory, the log
//! stream, the tool catalog, the substrate overview — is the host's, served
//! once for every tenant (`host::endpoints`), and the UI is served from disk by
//! the host (`zend/web/`). Nothing here overlaps either.

use std::sync::Arc;
use std::time::Duration;

use axum::middleware;
use candle_conversation::persistence::kept_objects::IMPORT_BODY_LIMIT;
use cluster::dispatch::{Derived, Dispatch, KeySource, Merge, Mirror};
use host::guard::{delete, get, post, put, Api, Guarded, Routes};
use mcp_server::http as mcp_http;
use mcp_server::refs::DIARY_HEADER;
use web::auth::{Role, Roles};

use crate::mcp;
use crate::session::ZendSession;

pub mod agents;
pub mod approvals;
pub mod calibrations;
pub mod chat;
mod chat_frames;
mod chat_shape;
mod compressed;
pub mod conversations;
pub mod deploys;
pub mod diag;
pub mod experience;
pub mod files;
pub mod images;
pub mod jobs;
pub mod journal;
pub mod journals;
pub mod kept_objects;
pub mod kv_census;
pub mod lock_score;
pub mod models;
pub mod placements;
pub mod probe_wire;
pub mod projections;
pub mod prompt_tokens;
mod repo_map;
pub mod restore;
pub mod resume;
pub mod scaffold_trial;
pub mod scan;
pub mod sealed_fresh;
pub mod sealed_fresh_sweep;
pub mod section_scores;
pub mod selection_probe;
pub mod substrate;
pub mod tuning;
pub mod worker_continue;

/// zend's routes, graded by `roles`, on `session` — every one behind the
/// ownership layer, which keeps a conversation MCP started to its owner
/// ([`mcp::ownership`]).
pub fn routes(session: Arc<ZendSession>, roles: Roles) -> Routes {
    // Built once the memory has opened, or failed to: it opens at start, a
    // fetch and a read long before the model is loaded.
    let serves_memory = session.mcp().memory().opened_within(MEMORY_OPEN_WAIT);
    let mut routes = table(roles).into_routes(Arc::clone(&session));
    routes.router = routes.router.layer(middleware::from_fn_with_state(
        session,
        mcp::ownership::guard,
    ));
    // The memory's routes are declared only by a member holding the journal
    // repository, so the gateway sends them only to one that serves them.
    if !serves_memory {
        routes.declared.retain(|g| !MEMORY_ROUTES.contains(&g.path));
    }
    routes
}

/// The longest the routes wait for the memory to open before they are
/// declared without it.
const MEMORY_OPEN_WAIT: Duration = Duration::from_secs(120);

/// Where zend's MCP server is reached for the memory's calls: the server at
/// `/v1/mcp`, declared only by the members that hold the journal repository.
pub const MEMORY_MCP_PATH: &str = "/v1/mcp/memory";

/// Where zend's MCP server is reached for a call that starts a model turn:
/// placed `Best`, so the turn runs on the card the machine table fills first.
pub const MODEL_MCP_PATH: &str = "/v1/mcp/model";

/// Where zend's MCP server is reached for diary calls: declared by the
/// members that hold the journal repository, and routed by each
/// conversation's diary key to the one holding what it unlocked
/// (`docs/private_mode.md` §5.4).
pub const DIARIES_MCP_PATH: &str = "/v1/mcp/diaries";

/// The routes only a member holding the journal repository declares: the
/// memory's MCP calls, the diaries', and the journals by hand.
const MEMORY_ROUTES: [&str; 5] = [
    MEMORY_MCP_PATH,
    DIARIES_MCP_PATH,
    "/v1/journals",
    "/v1/journals/tree",
    "/v1/journals/grep",
];

/// Every route zend serves, and the role each needs — the table the host
/// merges with its own and the other tenants' at start, read without a
/// session.
pub fn declared(roles: Roles) -> Vec<Guarded> {
    table(roles).declared().to_vec()
}

/// The header the zend GUI names its conversation in, so a gateway routes a
/// chat without buffering its body (`docs/replicated_substrate.md` §5.2).
pub const CONVERSATION_HEADER: &str = "x-tokera-conversation";

/// zend's route table.
///
/// The chat and conversation routes are the role table's people's — `User`
/// and up (`docs/guest_access.md`): chat runs the model, and the conversation
/// routes list, read and delete what people wrote. A stranger, or a guest
/// signed in but not listed, reaches neither. The model list runs nothing and
/// stays open, and `/v1/mcp` names its own caller. The substrate views are an
/// admin's: they read every conversation and name paths on this host. So are
/// the agents: they show every conversation's commands, and switch the
/// machines that run them.
///
/// Under a cluster a conversation is served by the member holding its claim;
/// the substrate's replicated state is read from any member, and what lives in
/// one member's memory — a layer's kill switch, a projection's selection — is
/// asked of each. A maintenance pass is the host's `maintain` command.
fn table(roles: Roles) -> Api<Arc<ZendSession>> {
    let conversation = || Dispatch::sticky_path("id");
    let each = || Dispatch::Aggregate(Merge::Envelope);
    Api::new(roles)
        .route(
            "/v1/chat/completions",
            Role::User,
            Dispatch::Sticky(vec![
                KeySource::Header(CONVERSATION_HEADER.into()),
                KeySource::Body("conv_id".into()),
                KeySource::Derived(Derived::Passthrough),
            ]),
            post(chat::completions).body_limit(images::CHAT_BODY_LIMIT),
        )
        // An image kept ahead of the turn that names it: read by the tower on
        // whichever member takes it, and replicated with the substrate.
        .route(
            "/v1/images",
            Role::User,
            Dispatch::Any,
            post(images::keep).body_limit(images::IMAGE_BYTES),
        )
        .route(
            "/v1/images/:id",
            Role::User,
            Dispatch::Any,
            get(images::original),
        )
        .route(
            "/v1/images/:id/thumb",
            Role::User,
            Dispatch::Any,
            get(images::thumb),
        )
        .route(
            "/v1/models",
            Role::Unauthenticated,
            Dispatch::Any,
            get(models::list),
        )
        // Every kept custom object out as text and back, for a substrate moved
        // aside under a new model key: an admin's, a full-estate read and a
        // bulk write. The substrate replicates, so any member exports it, and
        // the import's writes replicate from whichever member takes them.
        .route(
            "/v1/substrate/zend/objects/export",
            Role::Admin,
            Dispatch::Any,
            get(kept_objects::export),
        )
        .route(
            "/v1/substrate/zend/objects/import",
            Role::Admin,
            Dispatch::Any,
            post(kept_objects::import).body_limit(IMPORT_BODY_LIMIT),
        )
        // A dialogue's approvals, settled by its person (`docs/zen_tool_reach.md`
        // §5): records in the substrate, so any member reads and runs one.
        .route(
            "/v1/approvals/:id",
            Role::Admin,
            Dispatch::Any,
            get(approvals::read),
        )
        .route(
            "/v1/approvals/:id/grant",
            Role::Admin,
            Dispatch::Any,
            post(approvals::grant),
        )
        .route(
            "/v1/approvals/:id/refuse",
            Role::Admin,
            Dispatch::Any,
            post(approvals::refuse),
        )
        // A job a conversation started, read for its block in the GUI
        // (`docs/zend_ui_redesign.md` §1.4a): a task by the person who
        // started it, any other kind by an Admin.
        .route("/v1/jobs/view", Role::User, Dispatch::Any, get(jobs::view))
        .route(
            "/v1/jobs/lines",
            Role::User,
            Dispatch::Any,
            get(jobs::lines),
        )
        .route(
            "/v1/repo_map",
            Role::User,
            Dispatch::Any,
            get(repo_map::completeness),
        )
        // Each member's own substrate: pinned to a member by its node.
        .route(
            "/v1/kv/census",
            Role::User,
            Dispatch::Any,
            get(kv_census::get),
        )
        // By shape: each member maps its own checkouts (§3.8).
        .mirror(Mirror::Shape)
        .route(
            "/v1/substrate/zend/system-prompt",
            Role::Admin,
            Dispatch::Any,
            get(substrate::system_prompt),
        )
        .route(
            "/v1/substrate/zend/system-prompt",
            Role::Admin,
            Dispatch::Best,
            delete(substrate::retire_system_prompt),
        )
        .route(
            "/v1/substrate/zend/files/crowded",
            Role::Admin,
            Dispatch::Any,
            get(substrate::crowded_listings),
        )
        .route(
            "/v1/substrate/zend/files/crowded",
            Role::Admin,
            Dispatch::Best,
            delete(substrate::retire_crowded_listings),
        )
        // Every calibration read back for review, from the replicated
        // substrate; the files a review names retired for their seal and
        // calibration again, a write one member takes.
        .route(
            "/v1/substrate/zend/calibrations",
            Role::Admin,
            Dispatch::Any,
            get(calibrations::review),
        )
        // Sections drafted under other framings on the member asked: its card
        // decodes them.
        .route(
            "/v1/substrate/zend/calibrations/probe",
            Role::Admin,
            Dispatch::Best,
            post(calibrations::probe),
        )
        .route(
            "/v1/substrate/zend/calibrations/retire",
            Role::Admin,
            Dispatch::Best,
            post(calibrations::recalibrate),
        )
        .route(
            "/v1/substrate/zend/files/reseal",
            Role::Admin,
            Dispatch::Best,
            post(calibrations::reseal),
        )
        .route(
            "/v1/substrate/zend/layer/:name",
            Role::Admin,
            Dispatch::Any,
            get(substrate::layer),
        )
        .route(
            "/v1/substrate/zend/layer/:name/path",
            Role::Admin,
            Dispatch::Any,
            get(substrate::layer_path),
        )
        .route(
            "/v1/substrate/zend/layer/:name/unit",
            Role::Admin,
            Dispatch::Any,
            get(substrate::layer_unit),
        )
        .route(
            "/v1/substrate/zend/layer/:name/toggle",
            Role::Admin,
            each(),
            post(substrate::toggle_layer),
        )
        .route("/v1/tuning", Role::Admin, Dispatch::Any, get(tuning::list))
        .route("/v1/tuning", Role::Admin, each(), put(tuning::set))
        .route(
            "/v1/substrate/zend/timeline/:tl",
            Role::Admin,
            Dispatch::Any,
            get(substrate::timeline),
        )
        .route(
            "/v1/substrate/zend/timeline/:tl",
            Role::Admin,
            Dispatch::Best,
            delete(substrate::delete_timeline),
        )
        .route(
            "/v1/substrate/zend/timeline/:tl/selection",
            Role::Admin,
            Dispatch::Aggregate(Merge::FirstFound),
            get(substrate::selection),
        )
        .route(
            "/v1/substrate/zend/project",
            Role::Admin,
            Dispatch::Best,
            post(substrate::project),
        )
        .route(
            "/v1/substrate/zend/probe-q",
            Role::Admin,
            Dispatch::Best,
            post(substrate::probe_q),
        )
        // This member's card scores the whole knowledge base: the pool is
        // made resident in its own gallery for the launch.
        .route(
            "/v1/substrate/zend/lock-score",
            Role::Admin,
            Dispatch::Best,
            post(lock_score::lock_score),
        )
        // This member's card and host run the three phases of selection over
        // its own resident pool and its own log.
        .route(
            "/v1/substrate/zend/selection-probe",
            Role::Admin,
            Dispatch::Best,
            post(selection_probe::selection_probe),
        )
        // One member's arena scores it: the votes depend only on the replicated
        // gallery, so any one answers.
        .route(
            "/v1/substrate/zend/scan",
            Role::Admin,
            Dispatch::Best,
            post(scan::scan).body_limit(scan::BODY_LIMIT),
        )
        // The knowledge base's sections scored for a fit, likewise on any one
        // member's arena.
        .route(
            "/v1/substrate/zend/section-scores",
            Role::Admin,
            Dispatch::Best,
            post(section_scores::section_scores).body_limit(section_scores::BODY_LIMIT),
        )
        // One question decoded sealed and fresh over the same tokens, on the
        // member asked: its card does both. A user's, as the diagnostic
        // decode is: it reads nothing of anyone else's.
        .route(
            "/v1/substrate/zend/sealed-fresh",
            Role::User,
            Dispatch::Best,
            post(sealed_fresh::run),
        )
        // The same, swept over how much of each placed section's ends is
        // kept fresh over sealed K/V.
        .route(
            "/v1/substrate/zend/sealed-fresh/anchors",
            Role::User,
            Dispatch::Best,
            post(sealed_fresh_sweep::run),
        )
        // One question over the same placed files, stored and read each way
        // asked for.
        .route(
            "/v1/substrate/zend/scaffold-trial",
            Role::User,
            Dispatch::Best,
            post(scaffold_trial::run),
        )
        // A calibration set's conversations, ended and read back.
        .route(
            "/v1/substrate/zend/experience/end",
            Role::User,
            Dispatch::Best,
            post(experience::end),
        )
        .route(
            "/v1/substrate/zend/experience/sets/:set",
            Role::User,
            Dispatch::Best,
            get(experience::read),
        )
        .route(
            "/v1/substrate/zend/experience/replay",
            Role::User,
            Dispatch::Best,
            post(experience::replay),
        )
        // Every member reaches every agent through its gateway, so any one
        // answers for them.
        .route("/v1/agents", Role::Admin, Dispatch::Any, get(agents::list))
        .route(
            "/v1/agents/:node",
            Role::Admin,
            Dispatch::Any,
            put(agents::switch),
        )
        .route(
            "/v1/agents/:node/jobs/:id",
            Role::Admin,
            Dispatch::Any,
            delete(agents::cancel),
        )
        .route(
            "/v1/agents/:node/jobs/:id/stream",
            Role::Admin,
            Dispatch::Any,
            get(agents::stream),
        )
        .route(
            "/v1/conversations",
            Role::User,
            // Every member's list, merged by id: a member rejoining lists the
            // conversations it wrote cut off, which no other member holds yet.
            Dispatch::Aggregate(Merge::Union),
            get(conversations::list),
        )
        // Exactly: the list is replicated state, the same on every member —
        // but for a turn landing between the two calls.
        .mirror(Mirror::Exact(vec![
            "updated_ms".into(),
            "turn_count".into(),
        ]))
        .route(
            "/v1/conversations/:id",
            Role::User,
            conversation(),
            get(conversations::get).delete(conversations::delete),
        )
        .route(
            "/v1/conversations/:id/files",
            Role::User,
            conversation(),
            get(files::list).post(files::upload),
        )
        .route(
            "/v1/conversations/:id/files/:file_id",
            Role::User,
            conversation(),
            get(files::content).delete(files::delete),
        )
        .route(
            "/v1/conversations/:id/archive",
            Role::User,
            conversation(),
            post(conversations::archive),
        )
        .route(
            "/v1/conversations/:id/stop",
            Role::User,
            conversation(),
            post(conversations::stop),
        )
        .route(
            "/v1/conversations/:id/live",
            Role::User,
            conversation(),
            get(conversations::live),
        )
        .route(
            "/v1/conversations/:id/projections/:turn/:event",
            Role::User,
            conversation(),
            get(projections::get),
        )
        .route(
            "/v1/conversations/:id/placements",
            Role::User,
            conversation(),
            get(placements::get),
        )
        .route(
            "/v1/conversations/:id/projection-context",
            Role::User,
            conversation(),
            post(projections::context),
        )
        .route(
            "/v1/conversations/:id/diag/decode",
            Role::User,
            conversation(),
            post(diag::start),
        )
        .route(
            "/v1/conversations/:id/diag/decode/:run",
            Role::User,
            conversation(),
            get(diag::dump),
        )
        .route(
            "/v1/conversations/:id/restore",
            Role::User,
            conversation(),
            post(restore::restore),
        )
        // A request a stop cut off, resumed — asked again from its opening
        // message when its resume entries were retracted.
        .route(
            "/v1/conversations/:id/resume",
            Role::User,
            conversation(),
            post(resume::resume),
        )
        .route(
            "/v1/conversations/:id/prompt-tokens",
            Role::User,
            conversation(),
            get(prompt_tokens::get),
        )
        .route(
            "/v1/conversations/:id/journal",
            Role::User,
            conversation(),
            get(journal::get),
        )
        .route(
            "/v1/conversations/:id/journal/draft",
            Role::User,
            conversation(),
            post(journal::draft),
        )
        .route(
            "/v1/conversations/:id/journal/:eid",
            Role::User,
            conversation(),
            delete(journal::forget),
        )
        .route(
            "/v1/conversations/:id/journal/:eid/turns",
            Role::User,
            conversation(),
            get(journal::turns),
        )
        // The memory's journals (`journals`): the caller's, read and written
        // as their AIs read and write them, by the role table's people as
        // `/v1/mcp`'s tools are. A member that does not serve the memory
        // answers 503 and the client asks again, as the aggregator does of
        // the tools; the store keeps the members in step through origin.
        .route(
            "/v1/journals",
            Role::User,
            Dispatch::Any,
            get(journals::read::read)
                .post(journals::write::write)
                .body_limit(journals::write::BODY_LIMIT),
        )
        .route(
            "/v1/journals/tree",
            Role::User,
            Dispatch::Any,
            get(journals::read::tree),
        )
        .route(
            "/v1/journals/grep",
            Role::User,
            Dispatch::Any,
            get(journals::read::grep),
        )
        // zend's MCP server (`crate::mcp::server`). Open, because the server
        // names its own caller from the gateway's identity and refuses nobody
        // with the challenge that starts a sign-in at the gateway. What it
        // keeps is replicated records, so any member answers.
        .route(
            "/v1/mcp",
            Role::Unauthenticated,
            Dispatch::Any,
            post(mcp_http::post::<ZendSession>)
                .get(mcp_http::get)
                .delete(mcp_http::delete::<ZendSession>),
        )
        // The same server, for the memory's calls: declared only where the
        // journal repository is held ([`routes`]), so the gateway deals them
        // only among the members that serve them.
        .route(
            MEMORY_MCP_PATH,
            Role::Unauthenticated,
            Dispatch::Any,
            post(mcp_http::post::<ZendSession>)
                .get(mcp_http::get)
                .delete(mcp_http::delete::<ZendSession>),
        )
        // The same server, for the calls that start a model turn — a chat's
        // send, a task's start or reply. The turn runs on the member that took
        // the call (`docs/claude_zend_gateway.md` §6.3), so the call is placed
        // as a conversation's turn is, by the machine table: the fast card
        // first, the slower one when it is full.
        .route(
            MODEL_MCP_PATH,
            Role::Unauthenticated,
            Dispatch::Best,
            post(mcp_http::post::<ZendSession>),
        )
        // The same server, for diary calls: what a conversation unlocked is
        // held in one member's memory alone, so each call goes by the
        // conversation's diary key to the member holding it, which keeps the
        // key while the diaries are open (`crate::mcp::diaries::placement`).
        .route(
            DIARIES_MCP_PATH,
            Role::Unauthenticated,
            Dispatch::Sticky(vec![KeySource::Header(DIARY_HEADER.into())]),
            post(mcp_http::post::<ZendSession>),
        )
        // A worker a slower member hands to this one at a round boundary
        // (`crate::worker_hop`). Open at the gateway, because a member asks it,
        // addressed by node; the handler believes only a member's stamp.
        .route(
            "/v1/mcp/worker/continue",
            Role::Unauthenticated,
            Dispatch::Any,
            post(worker_continue::post).body_limit(worker_continue::BODY_LIMIT),
        )
        // A gateway's word that a repository's `main` moved
        // (`docs/battlecities_app.md` §4.4). Open at the gateway, because the
        // gateway itself asks; the handler believes only a gateway's mark.
        .route(
            "/v1/deploys/pushed",
            Role::Unauthenticated,
            Dispatch::Any,
            post(deploys::post).body_limit(deploys::BODY_LIMIT),
        )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The route table is what we think it is.** Each path and the role it
    /// needs, in order: a route that drifts open or shut fails here, by name.
    #[test]
    fn zends_route_table_is_what_we_think_it_is() {
        let got: Vec<(&str, &str)> = table(Roles::default())
            .declared()
            .iter()
            .map(|g| (g.path, g.min.as_str()))
            .collect();
        assert_eq!(
            got,
            [
                ("/v1/chat/completions", "user"),
                ("/v1/images", "user"),
                ("/v1/images/:id", "user"),
                ("/v1/images/:id/thumb", "user"),
                ("/v1/models", "unauthenticated"),
                ("/v1/substrate/zend/objects/export", "admin"),
                ("/v1/substrate/zend/objects/import", "admin"),
                ("/v1/approvals/:id", "admin"),
                ("/v1/approvals/:id/grant", "admin"),
                ("/v1/approvals/:id/refuse", "admin"),
                ("/v1/jobs/view", "user"),
                ("/v1/jobs/lines", "user"),
                ("/v1/repo_map", "user"),
                ("/v1/kv/census", "user"),
                ("/v1/substrate/zend/system-prompt", "admin"),
                ("/v1/substrate/zend/system-prompt", "admin"),
                ("/v1/substrate/zend/files/crowded", "admin"),
                ("/v1/substrate/zend/files/crowded", "admin"),
                ("/v1/substrate/zend/calibrations", "admin"),
                ("/v1/substrate/zend/calibrations/probe", "admin"),
                ("/v1/substrate/zend/calibrations/retire", "admin"),
                ("/v1/substrate/zend/files/reseal", "admin"),
                ("/v1/substrate/zend/layer/:name", "admin"),
                ("/v1/substrate/zend/layer/:name/path", "admin"),
                ("/v1/substrate/zend/layer/:name/unit", "admin"),
                ("/v1/substrate/zend/layer/:name/toggle", "admin"),
                ("/v1/tuning", "admin"),
                ("/v1/tuning", "admin"),
                ("/v1/substrate/zend/timeline/:tl", "admin"),
                ("/v1/substrate/zend/timeline/:tl", "admin"),
                ("/v1/substrate/zend/timeline/:tl/selection", "admin"),
                ("/v1/substrate/zend/project", "admin"),
                ("/v1/substrate/zend/probe-q", "admin"),
                ("/v1/substrate/zend/lock-score", "admin"),
                ("/v1/substrate/zend/selection-probe", "admin"),
                ("/v1/substrate/zend/scan", "admin"),
                ("/v1/substrate/zend/section-scores", "admin"),
                ("/v1/substrate/zend/sealed-fresh", "user"),
                ("/v1/substrate/zend/sealed-fresh/anchors", "user"),
                ("/v1/substrate/zend/scaffold-trial", "user"),
                ("/v1/substrate/zend/experience/end", "user"),
                ("/v1/substrate/zend/experience/sets/:set", "user"),
                ("/v1/substrate/zend/experience/replay", "user"),
                ("/v1/agents", "admin"),
                ("/v1/agents/:node", "admin"),
                ("/v1/agents/:node/jobs/:id", "admin"),
                ("/v1/agents/:node/jobs/:id/stream", "admin"),
                ("/v1/conversations", "user"),
                ("/v1/conversations/:id", "user"),
                ("/v1/conversations/:id/files", "user"),
                ("/v1/conversations/:id/files/:file_id", "user"),
                ("/v1/conversations/:id/archive", "user"),
                ("/v1/conversations/:id/stop", "user"),
                ("/v1/conversations/:id/live", "user"),
                ("/v1/conversations/:id/projections/:turn/:event", "user"),
                ("/v1/conversations/:id/placements", "user"),
                ("/v1/conversations/:id/projection-context", "user"),
                ("/v1/conversations/:id/diag/decode", "user"),
                ("/v1/conversations/:id/diag/decode/:run", "user"),
                ("/v1/conversations/:id/restore", "user"),
                ("/v1/conversations/:id/resume", "user"),
                ("/v1/conversations/:id/prompt-tokens", "user"),
                ("/v1/conversations/:id/journal", "user"),
                ("/v1/conversations/:id/journal/draft", "user"),
                ("/v1/conversations/:id/journal/:eid", "user"),
                ("/v1/conversations/:id/journal/:eid/turns", "user"),
                ("/v1/journals", "user"),
                ("/v1/journals/tree", "user"),
                ("/v1/journals/grep", "user"),
                ("/v1/mcp", "unauthenticated"),
                ("/v1/mcp/memory", "unauthenticated"),
                ("/v1/mcp/model", "unauthenticated"),
                ("/v1/mcp/diaries", "unauthenticated"),
                // Open at the gateway; its handler believes a member's stamp
                // alone (`worker_continue`).
                ("/v1/mcp/worker/continue", "unauthenticated"),
                // Open at the gateway; its handler believes a gateway's mark
                // alone (`deploys`).
                ("/v1/deploys/pushed", "unauthenticated"),
            ]
        );
    }

    /// **Every route dispatches as §5.2 says**, method by method: a
    /// conversation by its claim, a chat by its header ahead of its body, the
    /// substrate's reads anywhere and its writes to one member.
    #[test]
    fn zends_dispatch_table_follows_the_design() {
        let table = host::guard::dispatch_table(table(Roles::default()).declared()).unwrap();
        let conversation = Dispatch::sticky_path("id");
        assert_eq!(
            table.dispatch("POST", "/v1/chat/completions"),
            Dispatch::Sticky(vec![
                KeySource::Header("x-tokera-conversation".into()),
                KeySource::Body("conv_id".into()),
                KeySource::Derived(Derived::Passthrough),
            ])
        );
        for (method, path) in [
            ("GET", "/v1/conversations/c-1"),
            ("DELETE", "/v1/conversations/c-1"),
            ("POST", "/v1/conversations/c-1/files"),
            ("GET", "/v1/conversations/c-1/files/f-2"),
            ("POST", "/v1/conversations/c-1/archive"),
            ("POST", "/v1/conversations/c-1/stop"),
            ("GET", "/v1/conversations/c-1/live"),
            ("GET", "/v1/conversations/c-1/projections/3/4"),
            ("GET", "/v1/conversations/c-1/placements"),
            ("POST", "/v1/conversations/c-1/projection-context"),
            ("POST", "/v1/conversations/c-1/diag/decode"),
            ("GET", "/v1/conversations/c-1/diag/decode/1"),
            ("POST", "/v1/conversations/c-1/restore"),
            ("GET", "/v1/conversations/c-1/prompt-tokens"),
            ("GET", "/v1/conversations/c-1/journal"),
            ("POST", "/v1/conversations/c-1/journal/draft"),
            ("DELETE", "/v1/conversations/c-1/journal/5"),
            ("GET", "/v1/conversations/c-1/journal/5/turns"),
        ] {
            assert_eq!(
                table.dispatch(method, path),
                conversation,
                "{method} {path}"
            );
        }
        for (method, path, want) in [
            (
                "GET",
                "/v1/conversations",
                Dispatch::Aggregate(Merge::Union),
            ),
            ("GET", "/v1/models", Dispatch::Any),
            ("GET", "/v1/repo_map", Dispatch::Any),
            ("GET", "/v1/kv/census", Dispatch::Any),
            ("GET", "/v1/agents", Dispatch::Any),
            ("PUT", "/v1/agents/00000000000000a1", Dispatch::Any),
            (
                "DELETE",
                "/v1/agents/00000000000000a1/jobs/j",
                Dispatch::Any,
            ),
            (
                "GET",
                "/v1/agents/00000000000000a1/jobs/j/stream",
                Dispatch::Any,
            ),
            ("GET", "/v1/substrate/zend/timeline/7", Dispatch::Any),
            ("GET", "/v1/substrate/zend/objects/export", Dispatch::Any),
            ("POST", "/v1/substrate/zend/objects/import", Dispatch::Any),
            ("GET", "/v1/journals", Dispatch::Any),
            ("POST", "/v1/journals", Dispatch::Any),
            ("GET", "/v1/journals/tree", Dispatch::Any),
            ("GET", "/v1/journals/grep", Dispatch::Any),
            ("POST", "/v1/mcp", Dispatch::Any),
            ("POST", "/v1/mcp/memory", Dispatch::Any),
            // A call that starts a model turn is placed by the machine table.
            ("POST", "/v1/mcp/model", Dispatch::Best),
            (
                "POST",
                "/v1/mcp/diaries",
                Dispatch::Sticky(vec![KeySource::Header("x-tokera-diary".into())]),
            ),
            ("DELETE", "/v1/substrate/zend/timeline/7", Dispatch::Best),
            ("POST", "/v1/substrate/zend/scan", Dispatch::Best),
            ("POST", "/v1/substrate/zend/section-scores", Dispatch::Best),
            ("POST", "/v1/substrate/zend/sealed-fresh", Dispatch::Best),
            ("POST", "/v1/substrate/zend/scaffold-trial", Dispatch::Best),
            (
                "POST",
                "/v1/substrate/zend/sealed-fresh/anchors",
                Dispatch::Best,
            ),
            ("GET", "/v1/substrate/zend/system-prompt", Dispatch::Any),
            ("DELETE", "/v1/substrate/zend/system-prompt", Dispatch::Best),
            ("GET", "/v1/substrate/zend/files/crowded", Dispatch::Any),
            ("DELETE", "/v1/substrate/zend/files/crowded", Dispatch::Best),
            ("GET", "/v1/substrate/zend/calibrations", Dispatch::Any),
            (
                "POST",
                "/v1/substrate/zend/calibrations/probe",
                Dispatch::Best,
            ),
            (
                "POST",
                "/v1/substrate/zend/calibrations/retire",
                Dispatch::Best,
            ),
            ("POST", "/v1/substrate/zend/files/reseal", Dispatch::Best),
            (
                "GET",
                "/v1/substrate/zend/timeline/7/selection",
                Dispatch::Aggregate(Merge::FirstFound),
            ),
            (
                "POST",
                "/v1/substrate/zend/layer/repo_map/toggle",
                Dispatch::Aggregate(Merge::Envelope),
            ),
        ] {
            assert_eq!(table.dispatch(method, path), want, "{method} {path}");
        }
    }
}
