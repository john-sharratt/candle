//! The page's routes (§14.1), each with the least [`Role`] it is for:
//!
//! | Route | For | |
//! |---|---|---|
//! | `GET /` | anyone | the page itself |
//! | `GET /common/lib/:name`, `GET /brand/:name` | anyone | the site switcher and its marks |
//! | `GET /files/:name` | anyone | its files |
//! | `GET /api/live` | whoever signed in | the night, twice a second, as server-sent events; who waits is told only that |
//! | `GET /api/lights` | a viewer | each light's colour as it changes, as server-sent events |
//! | `GET /api/floor` | a viewer | where the lights hang; the walls and furniture for a contributor |
//! | `GET /api/decks/:n/wave` | a viewer | the waveform of the song on a deck |
//! | `GET /api/app` | a viewer | ZenJ itself, for another computer of the house (§14.1) |
//! | `GET /api/listen` | a viewer | the mix as it plays, as MP3, while a set is on |
//! | `GET /api/songs?q=` | a contributor | the songs that may be asked for |
//! | `POST /api/requests` | a contributor | ask for one, by its id |
//! | `DELETE /api/requests/:id` | whoever asked, or an admin | let one go |
//! | `POST /api/set` | an admin | the set worked (`page::set`) |
//! | `POST /api/votes` | an admin | a thumbs up or down on a song on a deck, or neither |
//! | `POST /api/lights` | an admin | the lights off, dim, bright, or following the music |
//! | `POST /api/stereo` | an admin | the stereo switched on or off, or its volume |
//! | `POST /api/tv` | an admin | the television switched to the scenes or the game |
//! | `GET /api/mixes` | an admin | the sets recorded |
//! | `GET /api/mixes/:name` | an admin | one of them, as far as it has come |
//! | `GET`, `POST /api/people` | an admin | who has signed in, and what each may do |
//!
//! Every write is JSON or a `DELETE`, which no other site's page can send
//! here for a person without this one's leave.

use std::collections::HashMap;
use std::convert::Infallible;
use std::sync::Arc;
use std::time::{Duration, Instant};

use axum::body::Body;
use axum::extract::{Path, Query, Request, State};
use axum::http::header::{CACHE_CONTROL, CONTENT_DISPOSITION, CONTENT_TYPE};
use axum::http::{HeaderMap, HeaderValue, StatusCode};
use axum::response::sse::{Event, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{delete, get, post};
use axum::{Json, Router};
use chrono::Local;
use effector_bridge::show::floor::{Floor, Lights};
use effector_bridge::show::stage::now_ms;
use futures_util::stream::{unfold, Stream};
use serde::Deserialize;
use serde_json::{json, Value};
use tokio::sync::oneshot;
use tokio::time::{interval, MissedTickBehavior};
use web::auth::forwarded::identify;
use web::auth::session::Identity;

use super::asked::Came;
use super::mixes::NOWHERE;
use super::people::{key, Role};
use super::set::Set;
use super::{feed, files, held, mixes, Page};
use super::{PAGE_FILES, PAGE_PATH};
use crate::brain::run::{Ask, Hit};
use crate::brain::votes::{Vote, Voted, Votes};
use crate::clock;
use crate::control::Knob;
use crate::music::TrackId;
use crate::room::air::Off;

/// How often the night is told.
const TOLD: Duration = Duration::from_millis(500);

/// How often the lights are looked at: over twice a sixteenth at 128 BPM.
const LIT: Duration = Duration::from_millis(50);

/// The longest search read.
const QUERY: usize = 100;

/// The longest name shown.
const SHOWN: usize = 24;

/// Why a request is not carried out.
#[derive(Debug)]
pub(super) struct No(pub(super) StatusCode, pub(super) String);

impl IntoResponse for No {
    fn into_response(self) -> Response {
        (self.0, Json(json!({"error": self.1}))).into_response()
    }
}

fn not_kept(e: String) -> No {
    tracing::warn!("page: not kept: {e}");
    let said = "ZenJ could not write that down.";
    No(StatusCode::INTERNAL_SERVER_ERROR, said.into())
}

/// Refused for `why`, by the night as it stands.
pub(super) fn refused(why: impl Into<String>) -> No {
    No(StatusCode::CONFLICT, why.into())
}

type Said = Result<Json<Value>, No>;

/// The name a person is shown by: their first.
fn first_name(name: &str) -> String {
    let first = name.split_whitespace().next().unwrap_or("Someone");
    first.chars().take(SHOWN).collect()
}

/// `floor` as `role` sees it: a viewer need not know the house, and is shown where
/// the lights hang and not the home they hang in.
fn seen_by(floor: Floor, role: Role) -> Floor {
    match role {
        Role::Waiting | Role::Viewer => Floor {
            lights: floor.lights,
            ..Floor::default()
        },
        _ => floor,
    }
}

impl Page {
    /// Whoever sent a request with `headers`, when they may do what `least`
    /// may.
    fn caller(&self, headers: &HeaderMap, least: Role) -> Result<(Identity, Role), No> {
        let Ok(p) = identify(headers) else {
            return Err(No(StatusCode::UNAUTHORIZED, "Sign in first.".into()));
        };
        let role = held(&self.people).role(&p);
        if role >= least {
            return Ok((p, role));
        }
        // Who waits is not told whose house it is.
        let said = match role {
            Role::Waiting => "You have not been let in yet.",
            _ => "Ask John or Yen to let you do that.",
        };
        Err(No(StatusCode::FORBIDDEN, said.into()))
    }

    /// Whether `p` may still look and listen.
    fn is_in(&self, p: &Identity) -> bool {
        held(&self.people).role(p) > Role::Waiting
    }

    /// The night as `p` sees it: none of it for who waits.
    fn night(&self, p: &Identity) -> Value {
        let (role, asking) = {
            let people = held(&self.people);
            let role = people.role(p);
            (role, (role == Role::Admin).then(|| people.waiting()))
        };
        let you = json!({"name": first_name(&p.name), "role": role});
        if role == Role::Waiting {
            return json!({ "you": you });
        }
        let (live, snap, mixer) = (self.dj.live.load(), self.snapshot.load(), self.mixer.load());
        let account = key(p);
        let waiting = held(&self.requests).waiting(Local::now());
        let requests = waiting.iter().map(|r| {
            json!({
                "id": r.id,
                "title": r.title,
                "artist": r.artist,
                "by": r.by,
                "mine": r.account == account,
            })
        });
        let votes: HashMap<String, Vote> = {
            let kept = held(&self.votes);
            let on = snap.decks.iter().filter_map(|d| d.track.as_ref());
            on.filter_map(|t| Some((feed::seed(t).to_string(), kept.all().on(t)?)))
                .collect()
        };
        let stereo = self.stereo.as_ref().and_then(|s| {
            let sound = s.sound()?;
            Some(json!({"on": sound.on, "db": sound.db, "input": sound.input, "loudest": s.loudest()}))
        });
        json!({
            "you": you,
            "asking": asking,
            "live": live.live,
            "rekordbox": live.rekordbox,
            "hands": live.holder.name(),
            "lent": live.lent,
            "set": self.dj.party.phase(),
            "paused": self.dj.party.paused(),
            "rehearsal": clock::rehearsal().is_some(),
            "to_midnight_s": live.to_midnight_s,
            "banner": live.banner,
            "decks": feed::decks(&live, &snap, &mixer),
            "crossfader": mixer.knob(Knob::Crossfader).unwrap_or(0.5),
            "votes": votes,
            "next": live.next,
            "mix": live.mix,
            "requests": requests.collect::<Vec<Value>>(),
            "stereo": stereo,
            "lights": self.dj.house.stands(Instant::now()),
            "listen": self.air.on(),
            "aloud": self.dj.party.aloud(),
            "tv_scenes": self.dj.party.shown.scenes(clock::now()),
            "music": feed::music(&snap, &mixer, &self.playing.load()),
        })
    }

    /// What the brain answers `make`'s ask; none when it is not running.
    pub(super) async fn brain<T>(
        &self,
        make: impl FnOnce(oneshot::Sender<T>) -> Ask,
    ) -> Result<T, No> {
        let (tx, rx) = oneshot::channel();
        let gone = || No(StatusCode::SERVICE_UNAVAILABLE, "ZenJ is starting.".into());
        self.dj.asks.send(make(tx)).await.map_err(|_| gone())?;
        rx.await.map_err(|_| gone())
    }

    /// The brain told the votes.
    pub(super) async fn tell_votes(&self, votes: Votes) {
        if let Err(No(_, why)) = self.brain(|reply| Ask::Votes { votes, reply }).await {
            tracing::warn!("page: the votes were not told: {why}");
        }
    }

    async fn suggest(&self, query: String) -> Result<Vec<Hit>, No> {
        self.brain(|reply| Ask::Suggest { query, reply }).await
    }

    /// `track` asked of the brain for `by`.
    pub(super) async fn place(&self, track: &str, by: &str, note: &str) {
        let ask = |reply| Ask::Request {
            query: track.into(),
            by: by.into(),
            note: note.into(),
            urgency: 0.5,
            now: false,
            reply,
        };
        if let Err(No(_, why)) = self.brain(ask).await {
            tracing::warn!("page: a request was not placed: {why}");
        }
    }
}

/// `next` sent every `every`, when it is not what was sent last, until there
/// is none.
fn told(
    every: Duration,
    next: impl FnMut() -> Option<String> + Send + 'static,
) -> Sse<impl Stream<Item = Result<Event, Infallible>>> {
    let mut tick = interval(every);
    tick.set_missed_tick_behavior(MissedTickBehavior::Skip);
    let stream = unfold(
        (tick, String::new(), next),
        |(mut tick, last, mut next)| async move {
            loop {
                tick.tick().await;
                let now = next()?;
                if now != last {
                    return Some((Ok(Event::default().data(&now)), (tick, now, next)));
                }
            }
        },
    );
    Sse::new(stream).keep_alive(KeepAlive::default())
}

async fn live(State(page): State<Arc<Page>>, headers: HeaderMap) -> Result<Response, No> {
    let (p, _) = page.caller(&headers, Role::Waiting)?;
    // Not kept, they are told all the same.
    if let Err(e) = held(&page.people).arrive(&p, Local::now()) {
        tracing::warn!("page: the people are not kept: {e}");
    }
    Ok(told(TOLD, move || Some(page.night(&p).to_string())).into_response())
}

async fn lit(State(page): State<Arc<Page>>, headers: HeaderMap) -> Result<Response, No> {
    let (p, _) = page.caller(&headers, Role::Viewer)?;
    let colours = move || {
        let seen = page.is_in(&p);
        seen.then(|| json!(page.dj.house.colours(now_ms())).to_string())
    };
    Ok(told(LIT, colours).into_response())
}

async fn floor(State(page): State<Arc<Page>>, headers: HeaderMap) -> Said {
    let (_, role) = page.caller(&headers, Role::Viewer)?;
    let floor = page.dj.house.floor().map(|f| seen_by(f, role));
    Ok(Json(json!(floor)))
}

async fn wave(State(page): State<Arc<Page>>, Path(n): Path<u8>, headers: HeaderMap) -> Said {
    page.caller(&headers, Role::Viewer)?;
    let track = page.snapshot.load().deck(n).and_then(|d| d.track.clone());
    let playing = page.playing.load();
    let on = playing.iter().find(|p| Some(&p.track) == track.as_ref());
    Ok(Json(json!(on.map(|p| feed::wave(p)))))
}

/// This program as it runs here: one file, which on a computer that has
/// nothing else is a follower ([`crate::follow`]).
async fn app(State(page): State<Arc<Page>>, headers: HeaderMap) -> Result<Response, No> {
    page.caller(&headers, Role::Viewer)?;
    let read = async { tokio::fs::read(std::env::current_exe()?).await };
    let bytes = read.await.map_err(|e| {
        tracing::warn!("page: this program does not read itself: {e}");
        let said = "ZenJ cannot be downloaded just now.";
        No(StatusCode::INTERNAL_SERVER_ERROR, said.into())
    })?;
    let head = [
        (CONTENT_TYPE, "application/octet-stream"),
        (CONTENT_DISPOSITION, "attachment; filename=\"ZenJ.exe\""),
    ];
    Ok((head, bytes).into_response())
}

/// The mix as it plays, for as long as they listen, may, and the set lasts.
async fn listen(State(page): State<Arc<Page>>, headers: HeaderMap) -> Result<Response, No> {
    let (p, _) = page.caller(&headers, Role::Viewer)?;
    let hears = page.air.listen().map_err(|off| match off {
        Off::Quiet => refused("No set is on."),
        Off::Full => {
            let said = "As many people as can are listening already.";
            No(StatusCode::SERVICE_UNAVAILABLE, said.into())
        }
    })?;
    let mix = unfold((hears, page, p), |(mut hears, page, p)| async move {
        let piece = hears.next().await.filter(|_| page.is_in(&p))?;
        Some((Ok::<_, Infallible>(piece), (hears, page, p)))
    });
    let head = [
        (CONTENT_TYPE, HeaderValue::from_static("audio/mpeg")),
        (CACHE_CONTROL, NOWHERE),
    ];
    Ok((head, Body::from_stream(mix)).into_response())
}

/// The recordings, and which one is being written: the newest, during a set.
async fn recorded(State(page): State<Arc<Page>>, headers: HeaderMap) -> Said {
    page.caller(&headers, Role::Admin)?;
    let on = page.air.on();
    let all = mixes::all(&page.mixes).into_iter().enumerate();
    let all = all.map(|(i, r)| {
        let recording = on && i == 0;
        json!({"name": r.name, "bytes": r.bytes, "recording": recording})
    });
    Ok(Json(all.collect()))
}

async fn taken(
    State(page): State<Arc<Page>>,
    Path(name): Path<String>,
    req: Request,
) -> Result<Response, No> {
    let (p, _) = page.caller(req.headers(), Role::Admin)?;
    let gone = || No(StatusCode::NOT_FOUND, "There is no such recording.".into());
    let file = mixes::file(&page.mixes, &name).ok_or_else(gone)?;
    tracing::info!("page: {} takes {name}", first_name(&p.name));
    Ok(mixes::send(&file, req).await)
}

async fn songs(
    State(page): State<Arc<Page>>,
    Query(q): Query<HashMap<String, String>>,
    headers: HeaderMap,
) -> Said {
    page.caller(&headers, Role::Contributor)?;
    let query = q.get("q").map(String::as_str).unwrap_or("");
    let hits = page.suggest(query.chars().take(QUERY).collect()).await?;
    Ok(Json(json!(hits)))
}

#[derive(Deserialize)]
struct Wanted {
    id: String,
}

async fn request(State(page): State<Arc<Page>>, headers: HeaderMap, Json(w): Json<Wanted>) -> Said {
    let (p, _) = page.caller(&headers, Role::Contributor)?;
    let hits = page.suggest(w.id.clone()).await?;
    let song = hits
        .into_iter()
        .find(|h| h.id == w.id)
        .ok_or_else(|| refused("That song is not in tonight's library."))?;
    if song.played {
        return Err(refused(format!("{} has played tonight.", song.title)));
    }
    let (account, by) = (key(&p), first_name(&p.name));
    {
        let mut requests = held(&page.requests);
        let now = Local::now();
        requests.may(&account, &song, now).map_err(refused)?;
        requests.add(&account, &by, &song, now).map_err(not_kept)?;
    }
    page.place(&song.id, &by, "").await;
    Ok(Json(json!({"title": song.title})))
}

async fn withdraw(State(page): State<Arc<Page>>, Path(id): Path<u64>, headers: HeaderMap) -> Said {
    let (p, role) = page.caller(&headers, Role::Contributor)?;
    let found = held(&page.requests).find(id, Local::now());
    let r = found
        .filter(|r| role == Role::Admin || r.account == key(&p))
        .ok_or_else(|| refused("That request is not waiting."))?;
    let track = TrackId(r.track);
    page.brain(|reply| Ask::Withdraw { track, reply }).await?;
    held(&page.requests)
        .settle(id, Came::Withdrawn)
        .map_err(not_kept)?;
    Ok(Json(json!({})))
}

async fn set(State(page): State<Arc<Page>>, headers: HeaderMap, Json(s): Json<Set>) -> Said {
    let (p, _) = page.caller(&headers, Role::Admin)?;
    tracing::info!("page: {} asks: {s:?}", first_name(&p.name));
    let said = page.work(s).await?;
    Ok(Json(json!({"said": said})))
}

/// A vote on the song numbered `song`, as the decks are told ([`feed::seed`]);
/// none takes back what was given.
#[derive(Deserialize)]
struct Given {
    song: u32,
    vote: Option<Vote>,
}

async fn vote(State(page): State<Arc<Page>>, headers: HeaderMap, Json(g): Json<Given>) -> Said {
    let (p, _) = page.caller(&headers, Role::Admin)?;
    let (snap, live) = (page.snapshot.load(), page.dj.live.load());
    let on = snap.decks.iter().find_map(|d| {
        let track = d.track.as_ref().filter(|t| feed::seed(t) == g.song)?;
        let shown = live.decks.iter().find(|v| v.number == d.number)?;
        Some((track.clone(), shown.title.clone(), shown.artist.clone()))
    });
    let (track, title, artist) = on.ok_or_else(|| refused("That song is on no deck now."))?;
    let votes = {
        let mut kept = held(&page.votes);
        let mut votes = kept.all().clone();
        match g.vote {
            Some(vote) => votes.give(Voted {
                track,
                title: title.clone(),
                artist,
                vote,
                by: first_name(&p.name),
            }),
            None => votes.take_back(&track),
        }
        kept.keep(votes.clone()).map_err(not_kept)?;
        votes
    };
    page.tell_votes(votes).await;
    Ok(Json(json!({"title": title})))
}

#[derive(Deserialize)]
struct Switch {
    to: Lights,
}

async fn lights(State(page): State<Arc<Page>>, headers: HeaderMap, Json(s): Json<Switch>) -> Said {
    page.caller(&headers, Role::Admin)?;
    page.dj.house.wish(s.to, Instant::now()).map_err(refused)?;
    Ok(Json(json!({})))
}

/// What is asked of the stereo: `{"on": true}` or `{"db": -30}`.
#[derive(Deserialize)]
#[serde(rename_all = "snake_case")]
enum Aloud {
    On(bool),
    Db(f32),
}

async fn stereo(State(page): State<Arc<Page>>, headers: HeaderMap, Json(a): Json<Aloud>) -> Said {
    page.caller(&headers, Role::Admin)?;
    let db = match a {
        Aloud::On(on) => {
            let said = page.dj.party.switch_stereo(on).await.map_err(refused)?;
            return Ok(Json(json!({"said": said})));
        }
        Aloud::Db(db) => db,
    };
    let Some(stereo) = &page.stereo else {
        return Err(refused("ZenJ knows no stereo."));
    };
    let sound = stereo.set_volume(db).await.map_err(refused)?;
    Ok(Json(json!(sound)))
}

/// What the television is to show.
#[derive(Deserialize)]
struct Tv {
    scenes: bool,
}

async fn tv(State(page): State<Arc<Page>>, headers: HeaderMap, Json(t): Json<Tv>) -> Said {
    page.caller(&headers, Role::Admin)?;
    page.dj.party.show(t.scenes);
    Ok(Json(json!({})))
}

async fn people(State(page): State<Arc<Page>>, headers: HeaderMap) -> Said {
    page.caller(&headers, Role::Admin)?;
    Ok(Json(json!(held(&page.people).list())))
}

#[derive(Deserialize)]
/// What somebody who signed in is to be.
struct Placed {
    id: String,
    role: Role,
}

async fn place(State(page): State<Arc<Page>>, headers: HeaderMap, Json(m): Json<Placed>) -> Said {
    page.caller(&headers, Role::Admin)?;
    let mut people = held(&page.people);
    people.place(&m.id, m.role).map_err(refused)?;
    Ok(Json(json!(people.list())))
}

/// The page's routes.
pub fn router(page: Arc<Page>) -> Router {
    Router::new()
        .route(PAGE_PATH, get(files::page))
        .route(PAGE_FILES, get(files::file))
        .route("/common/lib/:name", get(files::shared))
        .route("/brand/:name", get(files::mark))
        .route("/api/live", get(live))
        .route("/api/lights", get(lit).post(lights))
        .route("/api/floor", get(floor))
        .route("/api/decks/:n/wave", get(wave))
        .route("/api/app", get(app))
        .route("/api/listen", get(listen))
        .route("/api/mixes", get(recorded))
        .route("/api/mixes/:name", get(taken))
        .route("/api/songs", get(songs))
        .route("/api/requests", post(request))
        .route("/api/requests/:id", delete(withdraw))
        .route("/api/set", post(set))
        .route("/api/votes", post(vote))
        .route("/api/stereo", post(stereo))
        .route("/api/tv", post(tv))
        .route("/api/people", get(people).post(place))
        .with_state(page)
}

#[cfg(test)]
pub(super) mod tests {
    use arc_swap::ArcSwap;
    use axum::body::to_bytes;
    use effector_bridge::show::floor::{Hung, Outline};
    use tempfile::TempDir;
    use tokio::sync::mpsc::Receiver;
    use tower::ServiceExt;
    use web::auth::role::{NamedPrincipal, Principal};

    use super::*;
    use crate::deck::Snapshot;
    use crate::page::{PageCfg, Parts};
    use crate::tools::fixture::{dj, person};

    /// The page over an empty night, whose admin is john; the folder it keeps
    /// its files in, and the brain's end of what it asks.
    pub(in crate::page) fn page() -> (Arc<Page>, TempDir, Receiver<Ask>) {
        let (dj, asks) = dj();
        let folder = tempfile::tempdir().unwrap();
        let cfg = PageCfg {
            admins: vec![NamedPrincipal(Principal::Email("john@example.com".into()))],
        };
        let parts = Parts {
            dj: Arc::new(dj),
            snapshot: Arc::new(ArcSwap::from_pointee(Snapshot::blind("nothing read"))),
            mixer: Arc::default(),
            playing: Arc::default(),
            stereo: None,
            air: Arc::default(),
            mixes: folder.path().join("mixes"),
        };
        let page = Page::open(&cfg, folder.path(), parts).unwrap();
        (Arc::new(page), folder, asks)
    }

    /// What `who` — none signed out — is answered: the status, and the JSON.
    async fn asked(
        page: &Arc<Page>,
        who: Option<&str>,
        method: &str,
        path: &str,
        body: Value,
    ) -> (u16, Value) {
        let mut r = Request::builder()
            .method(method)
            .uri(path)
            .header("content-type", "application/json");
        if let Some(who) = who {
            r = r
                .header("x-tokera-user", who)
                .header("x-tokera-provider", "google")
                .header("x-tokera-email", format!("{who}@example.com"))
                .header("x-tokera-name", format!("{who} Smith"));
        }
        let req = r.body(Body::from(body.to_string())).unwrap();
        let res = router(page.clone()).oneshot(req).await.unwrap();
        let status = res.status().as_u16();
        let bytes = to_bytes(res.into_body(), usize::MAX).await.unwrap();
        (
            status,
            serde_json::from_slice(&bytes).unwrap_or(Value::Null),
        )
    }

    /// **Every route is for whom the table says**: signed out nobody is told
    /// anything, who waits no more than that, a viewer changes nothing, a
    /// contributor works no house.
    #[tokio::test]
    async fn every_route_is_for_whom_it_says() {
        let (page, _folder, mut asks) = page();
        tokio::spawn(async move {
            while let Some(ask) = asks.recv().await {
                if let Ask::Suggest { reply, .. } = ask {
                    let _ = reply.send(Vec::new());
                }
            }
        });
        for who in ["new", "guest", "yen"] {
            let p = person(&format!("{who}@example.com"), who);
            let p = Identity {
                sub: who.into(),
                ..p
            };
            held(&page.people).arrive(&p, Local::now()).unwrap();
        }
        for (id, role) in [
            ("google:guest", Role::Viewer),
            ("google:yen", Role::Contributor),
        ] {
            held(&page.people).place(id, role).unwrap();
        }
        let dim = json!({"to": "dim"});
        let up = json!({"song": 1, "vote": "up"});
        let place = json!({"id": "google:guest", "role": "viewer"});
        // Signed out, waiting, a viewer, a contributor, an admin.
        let table = [
            ("GET", "/api/floor", json!({}), [401, 403, 200, 200, 200]),
            ("GET", "/api/app", json!({}), [401, 403, 200, 200, 200]),
            (
                "GET",
                "/api/decks/1/wave",
                json!({}),
                [401, 403, 200, 200, 200],
            ),
            ("GET", "/api/listen", json!({}), [401, 403, 409, 409, 409]),
            ("GET", "/api/mixes", json!({}), [401, 403, 403, 403, 200]),
            (
                "GET",
                "/api/mixes/x.flac",
                json!({}),
                [401, 403, 403, 403, 404],
            ),
            (
                "GET",
                "/api/songs?q=x",
                json!({}),
                [401, 403, 403, 200, 200],
            ),
            (
                "POST",
                "/api/requests",
                json!({"id": "x"}),
                [401, 403, 403, 409, 409],
            ),
            (
                "DELETE",
                "/api/requests/9",
                json!({}),
                [401, 403, 403, 409, 409],
            ),
            ("POST", "/api/lights", dim, [401, 403, 403, 403, 409]),
            ("POST", "/api/votes", up, [401, 403, 403, 403, 409]),
            (
                "POST",
                "/api/set",
                json!({"do": "back"}),
                [401, 403, 403, 403, 409],
            ),
            (
                "POST",
                "/api/stereo",
                json!({"db": -30.0}),
                [401, 403, 403, 403, 409],
            ),
            (
                "POST",
                "/api/stereo",
                json!({"on": true}),
                [401, 403, 403, 403, 409],
            ),
            (
                "POST",
                "/api/tv",
                json!({"scenes": true}),
                [401, 403, 403, 403, 200],
            ),
            ("GET", "/api/people", json!({}), [401, 403, 403, 403, 200]),
            ("POST", "/api/people", place, [401, 403, 403, 403, 200]),
        ];
        for (method, path, body, want) in table {
            let who = [None, Some("new"), Some("guest"), Some("yen"), Some("john")];
            for (who, want) in who.into_iter().zip(want) {
                let (got, said) = asked(&page, who, method, path, body.clone()).await;
                assert_eq!(got, want, "{method} {path} for {who:?}: {said}");
            }
        }
        for path in ["/api/live", "/api/lights"] {
            assert_eq!(asked(&page, None, "GET", path, json!({})).await.0, 401);
        }
        for path in [
            "/",
            "/files/zen.png",
            "/common/lib/estate.js",
            "/common/lib/estate.css",
            "/brand/zenj.svg",
        ] {
            let got = asked(&page, None, "GET", path, json!({})).await.0;
            assert_eq!(got, 200, "{path}");
        }
        let other = asked(&page, None, "GET", "/files/zenj.yaml", json!({}));
        assert_eq!(other.await.0, 404);
    }

    /// **A song asked for reaches the brain, by the asker's first name; it is
    /// theirs, or an admin's, to let go**, and the brain is told of that too.
    #[tokio::test]
    async fn a_song_is_asked_for_and_let_go() {
        let (page, _folder, mut asks) = page();
        let (told, mut heard) = tokio::sync::mpsc::unbounded_channel();
        tokio::spawn(async move {
            while let Some(ask) = asks.recv().await {
                match ask {
                    Ask::Suggest { query, reply } => {
                        let hit = Hit {
                            id: "t1".into(),
                            title: "Sandstorm".into(),
                            artist: "Darude".into(),
                            played: query == "old",
                        };
                        let _ = reply.send(vec![hit]);
                    }
                    Ask::Request {
                        query, by, reply, ..
                    } => {
                        told.send(format!("{by} wants {query}")).unwrap();
                        let _ = reply.send(String::new());
                    }
                    Ask::Withdraw { track, reply } => {
                        told.send(format!("not {track}")).unwrap();
                        let _ = reply.send(true);
                    }
                    _ => panic!("not the page's"),
                }
            }
        });
        let want = json!({"id": "t1"});
        let (ok, said) = asked(&page, Some("john"), "POST", "/api/requests", want.clone()).await;
        assert_eq!((ok, said), (200, json!({"title": "Sandstorm"})));
        assert_eq!(heard.recv().await.unwrap(), "john wants t1");
        let again = asked(&page, Some("john"), "POST", "/api/requests", want).await;
        assert_eq!(
            again.1["error"],
            "Sandstorm is on its way: john asked for it."
        );
        let p = person("john@example.com", "John S");
        let night = page.night(&p);
        assert_eq!(night["you"], json!({"name": "John", "role": "admin"}));
        assert_eq!(night["requests"][0]["title"], "Sandstorm");
        assert_eq!(night["requests"][0]["mine"], false, "another account");
        let gone = asked(&page, Some("john"), "DELETE", "/api/requests/1", json!({}));
        assert_eq!(gone.await.0, 200);
        assert_eq!(heard.recv().await.unwrap(), "not t1");
        assert_eq!(page.night(&p)["requests"], json!([]));
    }

    /// **Who waits is told that and nothing of the night, and is told the
    /// whole of it once let in; let go again, their music stops.**
    #[tokio::test]
    async fn who_waits_is_told_nothing_until_let_in() {
        let (page, _folder, _asks) = page();
        let (p, john) = (
            person("new@example.com", "New Guest"),
            person("john@example.com", "John S"),
        );
        held(&page.people).arrive(&p, Local::now()).unwrap();
        let told = json!({"you": {"name": "New", "role": "waiting"}});
        assert_eq!((page.night(&p), page.is_in(&p)), (told, false));
        assert_eq!(page.night(&john)["asking"], 1);
        held(&page.people).place(&key(&p), Role::Viewer).unwrap();
        let night = page.night(&p);
        assert_eq!(night["you"]["role"], "viewer");
        assert!(night["decks"].is_array() && night["asking"].is_null());
        assert_eq!(page.night(&john)["asking"], 0);
        assert!(page.is_in(&p));
        held(&page.people).place(&key(&p), Role::Waiting).unwrap();
        assert!(!page.is_in(&p));
        let (_, said) = asked(&page, Some("other"), "GET", "/api/floor", json!({})).await;
        assert_eq!(said["error"], "You have not been let in yet.");
    }

    /// **A viewer sees where the lights hang and not the home.**
    #[test]
    fn the_home_is_not_shown_to_anyone_who_signs_in() {
        let whole = Floor {
            walls: Vec::new(),
            items: vec![Outline::Circle([1.0, 2.0, 3.0])],
            lights: vec![Hung {
                name: "a".into(),
                at: [0.0, 1.0],
                bearing: None,
            }],
        };
        let seen = seen_by(whole.clone(), Role::Viewer);
        assert_eq!((seen.items.len(), seen.lights.len()), (0, 1));
        assert_eq!(seen_by(whole.clone(), Role::Contributor), whole);
    }
}
