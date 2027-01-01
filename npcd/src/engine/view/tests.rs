//! Looking at a small world of the test's own, over HTTP.

use std::collections::{HashMap, VecDeque};
use std::sync::{Arc, Mutex};
use std::time::Duration;

use axum::extract::State;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::post;
use axum::{Json, Router};
use serde_json::{json, Value};
use tokio::net::TcpListener;
use tokio::sync::Semaphore;
use tokio::task::JoinHandle;

use super::*;

/// A world that answers what the test says, in order, and keeps what it was asked.
#[derive(Clone)]
struct World {
    asked: Arc<Mutex<Vec<Value>>>,
    says: Arc<Mutex<VecDeque<(StatusCode, Value)>>>,
    /// A permit for each answer: none, and it is slow.
    may_answer: Arc<Semaphore>,
}

impl World {
    async fn start() -> (Self, String, JoinHandle<()>) {
        let world = Self {
            asked: Arc::default(),
            says: Arc::default(),
            may_answer: Arc::new(Semaphore::new(1000)),
        };
        let listener = TcpListener::bind("127.0.0.1:0").await.unwrap();
        let base = format!("http://{}/game", listener.local_addr().unwrap());
        let router = Router::new()
            .route("/game/perceive", post(answer))
            .with_state(world.clone());
        let serving = tokio::spawn(async move { axum::serve(listener, router).await.unwrap() });
        (world, base, serving)
    }

    fn says(&self, answer: Value) {
        self.says
            .lock()
            .unwrap()
            .push_back((StatusCode::OK, answer));
    }

    fn asked(&self) -> Vec<Value> {
        self.asked.lock().unwrap().clone()
    }
}

async fn answer(State(world): State<World>, Json(asked): Json<Value>) -> Response {
    world.asked.lock().unwrap().push(asked);
    world.may_answer.acquire().await.unwrap().forget();
    let says = world.says.lock().unwrap().pop_front();
    let (status, says) = says.unwrap_or((StatusCode::INTERNAL_SERVER_ERROR, Value::Null));
    (status, Json(says)).into_response()
}

fn slots() -> Vec<Slot> {
    [("ground", 2), ("now", 1)]
        .map(|(name, spots)| Slot {
            name: name.into(),
            from: "http://local/perceive".into(),
            spots,
        })
        .to_vec()
}

fn attached(base: &str) -> Views {
    let views = Views::default();
    views.attach("w", Some(base)).unwrap();
    views
}

/// What each slot reads.
fn texts(seen: &Seen) -> HashMap<&str, Vec<Option<&str>>> {
    seen.slots
        .iter()
        .map(|(name, spots)| {
            let texts = spots.iter().map(|s| s.as_ref().map(|s| s.text.as_str()));
            (name.as_str(), texts.collect())
        })
        .collect()
}

/// **One call fills every slot, and the next says what npcd has**: what is unchanged
/// comes back as its hash and reads as it did, and what has changed is read anew.
#[tokio::test]
async fn a_look_takes_what_changed_and_keeps_the_rest() {
    let (world, base, _serving) = World::start().await;
    let views = attached(&base);
    world.says(json!({
        "ground": [{"hash": "g1", "knot": "north", "text": "hills"}, null],
        "now": [{"hash": "n1", "text": "noon", "names": ["Ann"]}]
    }));
    let seen = views.look(7, "w", &slots()).await.unwrap();
    assert_eq!(texts(&seen)["ground"], [Some("hills"), None]);
    assert!(seen.stale.is_none());

    world.says(json!({
        "ground": [{"hash": "g1"}, null],
        "now": [{"hash": "n2", "text": "dusk"}]
    }));
    let seen = views.look(7, "w", &slots()).await.unwrap();
    assert_eq!(texts(&seen)["ground"], [Some("hills"), None]);
    assert_eq!(texts(&seen)["now"], [Some("dusk")]);
    assert_eq!(
        world.asked(),
        [
            json!({"for": "7", "have": {"ground": [null, null], "now": [null]}}),
            json!({"for": "7", "have": {"ground": ["g1", null], "now": ["n1"]}}),
        ]
    );
}

/// **What a world tells once is told to whoever listens, again until it was told**, and
/// a look beside it neither asks for it nor takes it. What npcd does not know of is no
/// reason to be blind.
#[tokio::test]
async fn news_are_repeated_until_they_were_told() {
    let (world, base, _serving) = World::start().await;
    let views = attached(&base);
    let says = json!({
        "now": [{"hash": "n", "text": "noon"}],
        "weather": "fine",
        "ended": [{"name": "The wall", "how": "finished: it stands"}],
        "heard": {
            "news": [{"number": 8, "at_ms": 7, "kind": "letter", "text": "Ann wrote", "pressing": true}],
            "newest": 8, "missed": false
        }
    });
    for _ in 0..4 {
        world.says(says.clone());
    }
    let aside = views.look(7, "w", &slots()).await.unwrap();
    assert_eq!(texts(&aside)["now"], [Some("noon")]);
    assert_eq!(aside.news, News::default());
    let first = views.listen(7, "w", &slots()).await.unwrap().news;
    assert!(first.presses());
    let again = views.listen(7, "w", &slots()).await.unwrap().news;
    assert_eq!((again.ended.len(), &again), (1, &first));
    views.was_told(7, "w", &again);
    let after = views.listen(7, "w", &slots()).await.unwrap().news;
    assert!(after.ended.is_empty());
    let asked: Vec<(Value, Value)> = world
        .asked()
        .iter()
        .map(|a| (a["told"].clone(), a["heard_to"].clone()))
        .collect();
    assert_eq!(asked[1], (Value::Null, Value::Null));
    assert_eq!(asked[3], (json!(["The wall"]), json!(8)));
    assert!(world.asked()[0].get("heard_to").is_none());
    assert!(world.asked()[1].get("heard_to").is_some());
}

/// **A slow world is waited for, and holds up nobody else's look.**
#[tokio::test]
async fn a_slow_world_is_waited_for() {
    let (world, base, _serving) = World::start().await;
    let (quick, other, _serving_too) = World::start().await;
    let views = Arc::new(attached(&base));
    views.attach("quick", Some(&other)).unwrap();
    world.may_answer.forget_permits(1000);
    world.says(json!({"now": [{"hash": "n", "text": "late"}]}));
    quick.says(json!({"now": [{"hash": "n", "text": "early"}]}));

    let waiting = {
        let views = Arc::clone(&views);
        tokio::spawn(async move { views.look(7, "w", &slots()).await.unwrap() })
    };
    while world.asked().is_empty() {
        tokio::task::yield_now().await;
    }
    let seen = views.look(8, "quick", &slots()).await.unwrap();
    assert_eq!(texts(&seen)["now"], [Some("early")]);
    assert!(!waiting.is_finished());
    world.may_answer.add_permits(1);
    let seen = waiting.await.unwrap();
    assert_eq!(texts(&seen)["now"], [Some("late")]);
    assert!(seen.stale.is_none());
}

/// **A world that is away leaves what it said, and the character is told how old that
/// is**: gone, answering nonsense, refusing, or silent for too long.
#[tokio::test]
async fn a_world_away_leaves_what_it_said() {
    let (world, base, serving) = World::start().await;
    let views = attached(&base);
    let never = views.look(7, "w", &slots()).await.unwrap();
    assert!(never.stale.unwrap().contains("have not seen it before"));
    assert_eq!(
        never.slots[1],
        ("now".to_string(), Vec::new()),
        "nothing stands there: its blank is read"
    );

    world.says(json!({"now": [{"hash": "n", "text": "noon"}]}));
    views.look(7, "w", &slots()).await.unwrap();
    world.says(json!("nonsense"));
    let refusals = [
        views.look(7, "w", &slots()).await.unwrap(),
        // It has nothing to say, which is a 500.
        views.look(7, "w", &slots()).await.unwrap(),
    ];
    serving.abort();
    let _ = serving.await;
    let gone = views.look(7, "w", &slots()).await.unwrap();
    for seen in refusals.into_iter().chain([gone]) {
        assert_eq!(texts(&seen)["now"], [Some("noon")]);
        assert_eq!(
            seen.stale.unwrap(),
            "You cannot see how things stand now. What you see is as it was 1 second ago."
        );
    }
}

/// **A character whose world keeps refusing it is called blind, with the reason**, and
/// no longer once it is answered. Once or twice is no more than a restart.
#[tokio::test]
async fn a_character_refused_again_and_again_is_blind() {
    let (world, base, _serving) = World::start().await;
    let views = attached(&base);
    for _ in 0..2 {
        views.look(7, "w", &slots()).await.unwrap();
    }
    assert_eq!(views.blind(7), None);
    views.look(7, "w", &slots()).await.unwrap();
    let (times, why) = views.blind(7).unwrap();
    assert_eq!(times, 3);
    assert!(why.contains("500"), "{why}");
    assert_eq!(views.blind(8), None, "nobody else is");
    world.says(json!({}));
    views.look(7, "w", &slots()).await.unwrap();
    assert_eq!(views.blind(7), None);
}

/// A world that never answers is away once it has had its time.
#[tokio::test]
async fn a_silent_world_is_away() {
    let (world, base, _serving) = World::start().await;
    world.may_answer.forget_permits(1000);
    let views = Views::default();
    let soon = AttachedWorld::answering_within(&base, Duration::from_millis(50)).unwrap();
    views.set("w", Some(soon));
    let seen = views.look(7, "w", &slots()).await.unwrap();
    assert!(seen.stale.is_some());
}

/// **Two characters on one block read one text**, each asked for by its own name, and
/// what one has is not said for the other.
#[tokio::test]
async fn two_characters_read_one_block() {
    let (world, base, _serving) = World::start().await;
    let views = attached(&base);
    let block = json!({"ground": [{"hash": "g", "knot": "north", "text": "hills"}]});
    world.says(block.clone());
    world.says(block);
    let one = views.look(7, "w", &slots()).await.unwrap();
    let two = views.look(8, "w", &slots()).await.unwrap();
    assert_eq!(one.slots[0], two.slots[0]);
    let asked = world.asked();
    assert_eq!(
        (&asked[0]["for"], &asked[1]["for"]),
        (&json!("7"), &json!("8"))
    );
    assert_eq!(asked[1]["have"]["ground"], json!([null, null]));
    // Gone, it is asked about as if for the first time.
    views.forget(7);
    world.says(json!({}));
    views.look(7, "w", &slots()).await.unwrap();
    assert_eq!(world.asked()[2]["have"]["ground"], json!([null, null]));
}

/// **An address is one world's**: another is asked nothing and keeps its `situation`,
/// and so does a mind whose schema has no slot.
#[tokio::test]
async fn a_world_that_is_not_attached_is_not_asked() {
    let (world, base, _serving) = World::start().await;
    let views = attached(&base);
    assert!(views.fills("w", &slots()) && !views.fills("moon", &slots()));
    assert!(!views.fills("w", &[]));
    assert!(views.look(7, "moon", &slots()).await.is_none());
    assert!(views.look(7, "w", &[]).await.is_none());
    views.attach("w", None).unwrap();
    assert!(views.look(7, "w", &slots()).await.is_none());
    assert!(views.attach("w", Some("nowhere")).is_err());
    assert!(!views.fills("w", &slots()));
    assert!(world.asked().is_empty());
}

/// **The worlds' files say which are attached, each time they are read**: one that no
/// longer names an address, and one that is gone, are npcd's own again, and a bad
/// address leaves the others as they are.
#[test]
fn the_worlds_files_say_which_are_attached() {
    let views = Views::default();
    let named = json!({"attached": "http://127.0.0.1:8095"});
    let (plain, bad, number) = (
        json!({}),
        json!({"attached": "nowhere"}),
        json!({"attached": 8095}),
    );
    let attached = |views: &Views| ["a", "b", "c", "d"].map(|w| views.fills(w, &slots()));
    views.follow([("a", &named), ("b", &plain), ("c", &bad), ("d", &number)]);
    assert_eq!(attached(&views), [true, false, false, false]);
    views.follow([("a", &plain), ("b", &named), ("c", &named)]);
    assert_eq!(attached(&views), [false, true, true, false]);
    views.follow([("b", &named)]);
    assert_eq!(attached(&views), [false, true, false, false]);
}

/// A length of time is said in its largest whole unit.
#[test]
fn an_age_is_said_in_one_unit() {
    let says = [0, 1, 59, 60, 3599, 3600, 90_000, 200_000].map(|s| spoken(Duration::from_secs(s)));
    assert_eq!(
        says,
        [
            "1 second",
            "1 second",
            "59 seconds",
            "1 minute",
            "59 minutes",
            "1 hour",
            "1 day",
            "2 days"
        ]
    );
}
