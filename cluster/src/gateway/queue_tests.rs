//! The queue through the hub (`docs/static_placement.md` §3.4, §4): a unit
//! that fits on no card waits, is placed the moment an answer ends there; a
//! conversation waits as long as its client, any other unit the hold; and a
//! draw waiting for a card holds it from new units.

use std::sync::Arc;
use std::time::Duration;

use super::hub::Hub;
use super::queue::{Placing, RouteAt, HOLD, RESERVE_FOR, TURN_ROUTE};
use super::registry::{MemberView, Pick};
use crate::dispatch::{Dispatch, KeySource, Route, RouteTable};
use crate::frame::{BuildId, Capacity, Epoch, MemberState};
use crate::handshake::GroupKey;
use crate::machines::MachineTable;

/// A ready member of `app` on `host`'s card `card`.
fn member(app: &str, node: u64, host: &str, card: u64) -> MemberView {
    MemberView {
        node,
        host: host.into(),
        card,
        app: app.into(),
        build: BuildId {
            count: 1,
            hash: "h".into(),
            local: String::new(),
        },
        weight: 100,
        session: node,
        repos: Vec::new(),
        capacity: None,
        routes: None,
        high_water: 0,
        applied: Vec::new(),
        lagging: false,
        syncing: false,
        behind: false,
        silent: false,
        in_flight: 0,
        drawing: 0,
        unfollowed: 0,
        handed: 0,
        closing: false,
    }
}

/// A hub over `table`, with each of `members` ready, reaching `reach`.
fn hub(table: &str, members: Vec<MemberView>, reach: u32) -> Arc<Hub> {
    let hub = Hub::new(GroupKey::from_bytes([1; 32]), "gw");
    hub.set_machines(MachineTable::from_yaml(table).unwrap());
    {
        let mut s = hub.state();
        for m in members {
            let (app, node) = (m.app.clone(), m.node);
            s.registry.join(m);
            s.registry.capacity(
                &app,
                node,
                Capacity {
                    state: MemberState::Ready,
                    guest_reach: reach,
                    ..Capacity::default()
                },
            );
        }
    }
    hub
}

/// One machine that takes two units, its zend member on card 7.
fn narrow() -> Arc<Hub> {
    hub(
        "m1:\n  conversations: {rank: 1, min: 2}\n",
        vec![member("zend", 1, "m1", 7)],
        0,
    )
}

fn unit(app: &str) -> Placing {
    Placing {
        req: 1,
        app: app.into(),
        dispatch: Dispatch::Best,
        draw: None,
        key: None,
        pinned: None,
        sender: None,
        route: None,
        prefer_host: None,
    }
}

fn draw(area: u64) -> Placing {
    Placing {
        draw: Some(area),
        ..unit("npcd")
    }
}

/// A client's conversation turn: zend's turn route.
fn turn() -> Placing {
    Placing {
        dispatch: Dispatch::Sticky(Vec::new()),
        route: Some(RouteAt {
            method: TURN_ROUTE.0.into(),
            path: TURN_ROUTE.1.into(),
        }),
        ..unit("zend")
    }
}

/// **Only a client's conversation turn and a client's draw wait as long as
/// their client**: a zend request routed otherwise — an MCP tool call, a read
/// under a conversation — and a member's ask for a peer have no person waiting
/// on a turn behind them.
#[test]
fn only_a_clients_turn_or_draw_waits_unbounded() {
    assert!(turn().waits_for_its_client());
    assert!(draw(512 * 512).waits_for_its_client());
    assert!(!unit("zend").waits_for_its_client(), "a Best zend request");
    assert!(!unit("npcd").waits_for_its_client());
    let journal = Placing {
        dispatch: Dispatch::sticky_path("id"),
        route: Some(RouteAt {
            method: "GET".into(),
            path: "/v1/conversations/c-1/journal".into(),
        }),
        ..unit("zend")
    };
    assert!(
        !journal.waits_for_its_client(),
        "a read under a conversation is no turn"
    );
    let asked = Placing {
        sender: Some(9),
        ..turn()
    };
    assert!(!asked.waits_for_its_client(), "a member's ask for a peer");
    let asked_draw = Placing {
        sender: Some(9),
        ..draw(512 * 512)
    };
    assert!(!asked_draw.waits_for_its_client());
}

/// **A unit that fits nowhere waits, and is placed the moment an answer ends
/// on its card.** Two units fill the machine; the third waits until the first
/// is answered, then takes its place.
#[tokio::test(start_paused = true)]
async fn a_waiting_unit_is_placed_when_an_answer_ends() {
    let hub = narrow();
    let first = hub.place(unit("zend")).await.expect("room");
    let second = hub.place(unit("zend")).await.expect("room");
    assert_eq!(
        (first.pick.clone(), second.pick.clone()),
        (Pick::Member(1), Pick::Member(1))
    );
    assert_eq!(
        hub.pick("zend", &Dispatch::Best, None, None, None).pick,
        Pick::Wait
    );

    let waiting = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(unit("zend")).await }
    });
    tokio::time::sleep(Duration::from_secs(5)).await;
    assert!(!waiting.is_finished(), "the machine is full");
    drop(first);
    let third = waiting.await.unwrap().expect("released, not refused");
    assert_eq!(third.pick, Pick::Member(1));
    assert!(
        third.load.is_some(),
        "counted against the card like any unit"
    );
}

/// **A unit goes to the machine it would rather run on up to that machine's
/// `max`**, past the `min` where others go round; full, it goes where any unit
/// would; and once there is room again, back. A machine nobody knows is no
/// preference.
#[tokio::test(start_paused = true)]
async fn a_unit_goes_to_the_machine_it_prefers_while_that_has_room() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 1, max: 3}\nm2:\n  conversations: {rank: 2, min: 1, max: 2}\n",
        vec![member("zend", 1, "M1", 7), member("zend", 2, "M2", 8)],
        0,
    );
    let on = |host: &str| Placing {
        prefer_host: Some(host.into()),
        ..turn()
    };
    let mut held = Vec::new();
    for expected in [1, 1, 1, 2] {
        let placed = hub.place(on("m1")).await.expect("room");
        assert_eq!(placed.pick, Pick::Member(expected));
        held.push(placed);
    }
    held.remove(0);
    let back = hub.place(on("m1")).await.expect("room");
    assert_eq!(back.pick, Pick::Member(1));
    drop((back, held));

    let second = hub.place(on("m2")).await.expect("room");
    assert_eq!(second.pick, Pick::Member(2), "whatever its rank");
    let unknown = hub.place(on("m9")).await.expect("room");
    assert_eq!(unknown.pick, Pick::Member(1));
    let plain = hub.place(turn()).await.expect("room");
    assert_eq!(plain.pick, Pick::Member(1), "the preference was the unit's");
}

/// **A unit that waited is placed by its preference still.**
#[tokio::test(start_paused = true)]
async fn a_waiting_unit_keeps_its_preference() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 1}\nm2:\n  conversations: {rank: 2, min: 1}\n",
        vec![member("zend", 1, "m1", 7), member("zend", 2, "m2", 8)],
        0,
    );
    let first = hub.place(turn()).await.expect("room");
    let second = hub.place(turn()).await.expect("room");
    let waiting = tokio::spawn({
        let hub = Arc::clone(&hub);
        let ask = Placing {
            prefer_host: Some("m2".into()),
            ..turn()
        };
        async move { hub.place(ask).await }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!waiting.is_finished(), "both are full");
    let wider =
        "m1:\n  conversations: {rank: 1, min: 2}\nm2:\n  conversations: {rank: 2, min: 2}\n";
    hub.set_machines(MachineTable::from_yaml(wider).unwrap());
    hub.release_waiting();
    let placed = waiting.await.unwrap().expect("placed");
    assert_eq!(placed.pick, Pick::Member(2), "not the fill's first");
    drop((first, second));
}

/// **A sticky request whose key nobody holds goes only to a member declaring
/// its route**, as an `Any` one does; once a member holds the key, it goes
/// there.
#[tokio::test(start_paused = true)]
async fn an_unheld_sticky_key_goes_to_a_member_declaring_its_route() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 8}\nm2:\n  conversations: {rank: 1, min: 8}\n",
        vec![member("zend", 1, "m1", 7), member("zend", 2, "m2", 7)],
        0,
    );
    let header = Dispatch::Sticky(vec![KeySource::Header("x-tokera-diary".into())]);
    {
        let mut s = hub.state();
        let plain = RouteTable::new(vec![Route::new(&["POST"], "/v1/mcp", Dispatch::Any)]).unwrap();
        let diaries = RouteTable::new(vec![
            Route::new(&["POST"], "/v1/mcp", Dispatch::Any),
            Route::new(&["POST"], "/v1/mcp/diaries", header.clone()),
        ])
        .unwrap();
        s.registry.routes("zend", 1, plain);
        s.registry.routes("zend", 2, diaries);
    }
    let diary = || Placing {
        dispatch: header.clone(),
        key: Some("diary-0123456789abcdef".into()),
        route: Some(RouteAt {
            method: "POST".into(),
            path: "/v1/mcp/diaries".into(),
        }),
        ..unit("zend")
    };
    for _ in 0..4 {
        assert_eq!(
            hub.place(diary()).await.expect("room").pick,
            Pick::Member(2)
        );
    }
    hub.state()
        .registry
        .claims("zend")
        .claim(b"diary-0123456789abcdef", Epoch { ms: 1, node: 1 });
    assert_eq!(
        hub.place(diary()).await.expect("room").pick,
        Pick::Member(1),
        "the holder takes it"
    );
}

/// **A conversation turn waits as long as its client does**: past the hold it
/// is still queued, and is placed once there is room.
#[tokio::test(start_paused = true)]
async fn a_conversation_waits_past_the_hold() {
    let hub = narrow();
    let first = hub.place(turn()).await.expect("room");
    let _second = hub.place(turn()).await.expect("room");
    let waiting = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(turn()).await }
    });
    tokio::time::sleep(HOLD * 3).await;
    assert!(!waiting.is_finished(), "still queued past the hold");
    assert_eq!(hub.waiting(), 1);
    drop(first);
    assert_eq!(
        waiting.await.unwrap().expect("placed").pick,
        Pick::Member(1)
    );
}

/// **Any other unit that waits the whole hold is refused**, and leaves nothing
/// queued: an npcd request, a zend request that is no conversation turn, a
/// member's ask for a peer.
#[tokio::test(start_paused = true)]
async fn a_unit_that_is_no_conversation_is_refused_after_the_hold() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 1}\n",
        vec![member("npcd", 1, "m1", 7), member("zend", 2, "m1", 7)],
        0,
    );
    let _first = hub.place(unit("npcd")).await.expect("room");
    let asked = Placing {
        sender: Some(1),
        ..turn()
    };
    for unit in [unit("npcd"), unit("zend"), asked] {
        let started = tokio::time::Instant::now();
        assert!(hub.place(unit).await.is_none());
        assert_eq!(started.elapsed(), HOLD);
        assert_eq!(hub.waiting(), 0);
    }
}

/// **A draw holds its card for a bound, then takes it as it stands**: the
/// turn on the card never ends, and once the draw has waited [`RESERVE_FOR`]
/// the next release places it there.
#[tokio::test(start_paused = true)]
async fn a_draw_waits_its_bound_then_takes_its_card() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 4}\n  pictures: 1\n",
        vec![member("zend", 1, "m1", 7), member("npcd", 2, "m1", 7)],
        1024,
    );
    let _turn = hub.place(turn()).await.expect("room");
    let drawing = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(draw(512 * 512)).await }
    });
    tokio::time::sleep(RESERVE_FOR - Duration::from_secs(1)).await;
    hub.release_waiting();
    tokio::time::sleep(Duration::from_millis(10)).await;
    assert!(!drawing.is_finished(), "within its bound");
    tokio::time::sleep(Duration::from_secs(2)).await;
    hub.release_waiting();
    assert_eq!(
        drawing.await.unwrap().expect("drawn").pick,
        Pick::Member(2),
        "past its bound, beside the turn"
    );
}

/// **A draw does not wait for work nobody follows**: with a measurement on the only
/// card that reaches it, it is placed there at once, beside it.
#[tokio::test(start_paused = true)]
async fn a_draw_goes_ahead_of_a_measurement() {
    const TRIAL: &str = "/v1/substrate/zend/scaffold-trial";
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 4}\n  pictures: 1\n",
        vec![member("zend", 1, "m1", 7), member("npcd", 2, "m1", 7)],
        1024,
    );
    let declared = RouteTable::new(vec![Route::new(&["POST"], TRIAL, Dispatch::Best)]).unwrap();
    hub.state().registry.routes("zend", 1, declared);
    let trial = || Placing {
        route: Some(RouteAt {
            method: "POST".into(),
            path: TRIAL.into(),
        }),
        ..unit("zend")
    };
    let _first = hub.place(trial()).await.expect("room");
    let asked = tokio::time::Instant::now();
    let drew = hub.place(draw(512 * 512)).await.expect("drawn");
    assert_eq!(drew.pick, Pick::Member(2));
    assert_eq!(asked.elapsed(), Duration::ZERO);
    drop(drew);
    // With a turn beside it, the draw waits for the turn, and only for it.
    let turn = hub.place(turn()).await.expect("room");
    let drawing = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(draw(512 * 512)).await }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!drawing.is_finished(), "a turn is in flight");
    drop(turn);
    assert_eq!(drawing.await.unwrap().expect("drawn").pick, Pick::Member(2));
}

/// **A draw only one card reaches waits for that card's turns to end, and
/// holds it meanwhile.** The card's machine takes four units and has one in
/// flight; the draw queues, and the next conversation — which would have fit —
/// waits too, until the turn ends: then the draw goes first, and the
/// conversation after it.
#[tokio::test(start_paused = true)]
async fn a_waiting_draw_holds_its_card() {
    let hub = hub(
        "m1:\n  conversations: {rank: 1, min: 4}\n  pictures: 1\n",
        vec![member("zend", 1, "m1", 7), member("npcd", 2, "m1", 7)],
        1024,
    );
    let held = hub.place(unit("zend")).await.expect("room");
    let drawing = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(draw(512 * 512)).await }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!drawing.is_finished(), "the card has a turn in flight");
    let chat = tokio::spawn({
        let hub = Arc::clone(&hub);
        async move { hub.place(unit("zend")).await }
    });
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!chat.is_finished(), "the card is held for the draw");
    drop(held);
    let drew = drawing.await.unwrap().expect("drawn");
    assert_eq!(drew.pick, Pick::Member(2));
    tokio::time::sleep(Duration::from_secs(1)).await;
    assert!(!chat.is_finished(), "the card is drawing");
    drop(drew);
    assert_eq!(chat.await.unwrap().expect("placed").pick, Pick::Member(1));
}
