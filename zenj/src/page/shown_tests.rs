//! The page served over a night that is made up, to be looked at in a browser
//! with no decks, no house and no gateway. From `zenj`:
//!
//! `cargo test --release --lib the_page_is_shown -- --ignored --nocapture`
//!
//! then `http://127.0.0.1:8098/`, for ten minutes. Whoever looks is its
//! admin; at `http://localhost:8098/` they are a guest, who waits to be let in.

use std::f64::consts::TAU;
use std::path::PathBuf;
use std::sync::atomic::{AtomicBool, AtomicU32};
use std::sync::Arc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use arc_swap::ArcSwap;
use axum::extract::Request;
use axum::http::header::HOST;
use axum::http::HeaderValue;
use axum::middleware::{from_fn, Next};
use axum::response::Response;
use chrono::Local;
use effector_bridge::show::arrange::Planned;
use effector_bridge::show::conductor::When;
use effector_bridge::show::floor::{Floor, Hung, Lights, Outline, Staged, Wall};
use effector_bridge::show::library::named;
use effector_bridge::show::light::Light;
use effector_bridge::show::palette::of_key;
use effector_bridge::show::timeline::Timeline;
use effector_bridge::show::transition::Transition;
use rtrb::RingBuffer;
use tokio::net::TcpListener;
use web::auth::role::{NamedPrincipal, Principal};

use super::api::router;
use super::{held, Page, PageCfg, Parts};
use crate::brain::run::{Ask, Hit};
use crate::control::{Band, Knob};
use crate::deck::lamps::Lamps;
use crate::deck::{Deck, Snapshot};
use crate::hands::Holder;
use crate::live::{DeckView, Live, MixView, NextView};
use crate::mixer::Mixer;
use crate::music::sound::{BeatSound, Sound};
use crate::music::track::fixture::club;
use crate::music::{PhraseKind, TrackId};
use crate::room::air::{Air, Cast};
use crate::room::tape::Tape;
use crate::tools::fixture::dj;
use crate::visual::playing::Playing;

const BPM: f32 = 126.0;
/// What the made-up set is heard at.
const RATE: u32 = 48_000;

fn track(id: &str, key: &str) -> Arc<Playing> {
    let mut p = club(id, BPM, key, 0.8);
    let kinds: Vec<PhraseKind> = (0..256u32)
        .map(|b| {
            let on = p.phrases.iter().find(|ph| b < ph.end);
            on.map_or(PhraseKind::Outro, |ph| ph.kind)
        })
        .collect();
    let beat = |(i, k): (usize, &PhraseKind)| {
        let (low, mid, high) = match k {
            PhraseKind::Chorus => (235, 170, 140),
            PhraseKind::Up => (120, 150, 90 + (i % 32) as u8 * 4),
            PhraseKind::Down => (20, 190, 50),
            _ => (170, 60, 70),
        };
        let off = [0, 40, 12, 55][i % 4];
        BeatSound {
            low: low - off.min(low),
            mid: mid - off / 2,
            high,
            held: mid,
        }
    };
    p.sound = Sound::from_beats(kinds.iter().enumerate().map(beat).collect());
    Arc::new(Playing::of(p))
}

/// Deck 1 on air from its chorus, deck 2 loaded behind it, `t` seconds in.
fn decks(t: f64) -> Snapshot {
    let deck = |number, id: &str, beat: f64, playing| Deck {
        number,
        loaded: true,
        track: Some(TrackId(id.into())),
        song: None,
        bpm: BPM,
        position_ms: beat * 60_000.0 / f64::from(BPM),
        beat: Some(beat),
        playing,
        looping: None,
        lamps: Lamps::default(),
    };
    let beat = (70.0 + t * f64::from(BPM) / 60.0) % 250.0;
    Snapshot {
        decks: vec![
            deck(1, "one", beat, true),
            deck(2, "two", beat % 128.0, beat >= 96.0),
        ],
        master: Some(1),
        blind: None,
    }
}

/// The mixer as a blend of 64 beats from beat 96 has it: the next faded up
/// with its bass out, the basses swapped half way, the first faded out.
fn mixed(s: &Snapshot) -> Mixer {
    let beat = s.decks[0].beat.unwrap_or(0.0) as f32;
    let share = |from: f32, to: f32| ((beat - from) / (to - from)).clamp(0.0, 1.0);
    let swapped = beat >= 128.0;
    let bass = |up| if up { 0.5 } else { 0.0 };
    let mut m = Mixer::default();
    m.moved(Knob::Fader(1), 1.0 - share(136.0, 160.0));
    m.moved(Knob::Fader(2), share(96.0, 112.0));
    m.moved(Knob::Eq(1, Band::Low), bass(!swapped));
    m.moved(Knob::Eq(2, Band::Low), bass(swapped));
    m.moved(Knob::Eq(2, Band::High), 0.2 + 0.3 * share(120.0, 136.0));
    m
}

fn night() -> Live {
    let deck = |number, title: &str, artist: &str, on_air| DeckView {
        number,
        loaded: true,
        title: title.into(),
        artist: artist.into(),
        bpm: BPM,
        beat: Some(0.0),
        bars_left: Some(24.0),
        length_ms: Some(121_900),
        playing: on_air,
        on_air,
        ..DeckView::default()
    };
    Live {
        holder: Holder::Zenj,
        live: true,
        rekordbox: true,
        decks: vec![
            deck(1, "A Song of the Night", "Somebody", true),
            DeckView {
                playing: true,
                ..deck(2, "The One After It", "Somebody Else", false)
            },
        ],
        next: Some(NextView {
            title: "The One After It".into(),
            artist: "Somebody Else".into(),
            why: "The same key, and its chorus lands where this one breaks down.".into(),
            requested_by: Some("Yen".into()),
            style: None,
        }),
        mix: Some(MixView {
            from: 1,
            to: 2,
            start: 96.0,
            end: 160.0,
            style: "blend",
        }),
        to_midnight_s: 5_025,
        ..Live::default()
    }
}

/// Six lights over a made-up room, playing one look of the library's.
fn staged(unix_ms: f64) -> Staged {
    let spots = [
        ("a", 120.0, 120.0),
        ("b", 420.0, 120.0),
        ("c", 700.0, 160.0),
        ("d", 700.0, 480.0),
        ("e", 400.0, 520.0),
        ("f", 120.0, 460.0),
    ];
    let lights: Vec<Light> = spots
        .iter()
        .enumerate()
        .map(|(i, (name, _, _))| Light {
            name: (*name).into(),
            angle: 60.0 * i as f64,
            depth: 0.5,
            run: "room".into(),
            at: [0.0, 0.0],
        })
        .collect();
    let wall = |kind: &str, from, to| Wall {
        kind: kind.into(),
        from,
        to,
    };
    let look = named("two-step").expect("a look of the library's");
    let mut timeline = Timeline::default();
    let planned = Planned {
        name: look.name.into(),
        score: look.score(f64::from(BPM), of_key(Some("8A"))),
        when: When::Now,
        repeat: true,
        transition: Transition::Cut,
    };
    timeline.ask(unix_ms, &planned, &lights).unwrap();
    Staged {
        floor: Floor {
            walls: vec![
                wall("wall", [0.0, 0.0], [820.0, 0.0]),
                wall("glass", [820.0, 0.0], [820.0, 620.0]),
                wall("wall", [820.0, 620.0], [220.0, 620.0]),
                wall("door", [220.0, 620.0], [120.0, 620.0]),
                wall("wall", [120.0, 620.0], [0.0, 620.0]),
                wall("wall", [0.0, 620.0], [0.0, 0.0]),
            ],
            items: vec![
                Outline::Rect([250.0, 240.0, 230.0, 90.0]),
                Outline::Circle([620.0, 320.0, 60.0]),
            ],
            lights: spots
                .iter()
                .map(|(name, x, y)| Hung {
                    name: (*name).into(),
                    at: [*x, *y],
                    bearing: (*name == "c").then_some(200.0),
                })
                .collect(),
        },
        lights,
        timeline,
    }
}

fn unix_ms() -> f64 {
    let since = SystemTime::now().duration_since(UNIX_EPOCH).unwrap();
    since.as_secs_f64() * 1_000.0
}

async fn as_somebody(mut req: Request, next: Next) -> Response {
    let h = req.headers_mut();
    let guest = h
        .get(HOST)
        .is_some_and(|h| h.as_bytes().starts_with(b"localhost"));
    let (id, email, name) = match guest {
        true => ("2", "sam@example.com", "Sam Guest"),
        false => ("1", "john@example.com", "John"),
    };
    h.insert("x-tokera-user", HeaderValue::from_static(id));
    h.insert("x-tokera-provider", HeaderValue::from_static("google"));
    h.insert("x-tokera-email", HeaderValue::from_static(email));
    h.insert("x-tokera-name", HeaderValue::from_static(name));
    next.run(req).await
}

/// A set that is on, recorded in `mixes` and heard live: a chord that swells
/// on every beat.
fn put_on(mixes: PathBuf) -> Arc<Air> {
    let (on, rate) = (
        Arc::new(AtomicBool::new(true)),
        Arc::new(AtomicU32::new(RATE)),
    );
    let (mut to_tape, heard) = RingBuffer::new(RATE as usize);
    let (mut to_air, aired) = RingBuffer::new(RATE as usize);
    let (air, stop) = (Arc::new(Air::default()), Arc::new(AtomicBool::new(false)));
    let tape = Tape {
        dir: mixes,
        on: on.clone(),
        rate: rate.clone(),
        events: Arc::default(),
        heard,
    };
    let cast = Cast {
        air: air.clone(),
        on,
        rate,
        heard: aired,
    };
    let stops = stop.clone();
    thread::spawn(move || tape.run(&stops));
    thread::spawn(move || cast.run(&stop));
    thread::spawn(move || {
        let began = Instant::now();
        for i in 0..=u64::MAX {
            let t = i as f64 / f64::from(RATE);
            let swell = 1.0 - (t * f64::from(BPM) / 60.0).fract();
            let tone = |hz: f64| (0.2 * swell * (t * hz * TAU).sin()) as f32;
            let _ = to_tape.push([tone(220.0), tone(277.2)]);
            let _ = to_air.push([tone(220.0), tone(277.2)]);
            if i % 480 == 0 {
                let due = began + Duration::from_secs_f64(t);
                thread::sleep(due.saturating_duration_since(Instant::now()));
            }
        }
    });
    air
}

#[tokio::test]
#[ignore = "serves the page for ten minutes, to be looked at"]
async fn the_page_is_shown() {
    let (dj, mut asks) = dj();
    dj.live.store(Arc::new(night()));
    let snapshot = Arc::new(ArcSwap::from_pointee(decks(0.0)));
    let mixer = Arc::new(ArcSwap::from_pointee(mixed(&decks(0.0))));
    let house = dj.house.clone();
    let folder = tempfile::tempdir().unwrap();
    let cfg = PageCfg {
        admins: vec![NamedPrincipal(Principal::Email("john@example.com".into()))],
    };
    let parts = Parts {
        dj: Arc::new(dj),
        snapshot: snapshot.clone(),
        mixer: mixer.clone(),
        playing: Arc::new(ArcSwap::from_pointee(vec![
            track("one", "8A"),
            track("two", "3B"),
        ])),
        stereo: None,
        air: put_on(folder.path().join("mixes")),
        mixes: folder.path().join("mixes"),
    };
    let page = Arc::new(Page::open(&cfg, folder.path(), parts).unwrap());
    let hit = |id: &str, title: &str, played| Hit {
        id: id.into(),
        title: title.into(),
        artist: "Somebody".into(),
        played,
    };
    held(&page.requests)
        .add(
            "google:2",
            "Yen",
            &hit("two", "The One After It", false),
            Local::now(),
        )
        .unwrap();
    tokio::spawn(async move {
        while let Some(ask) = asks.recv().await {
            match ask {
                Ask::Suggest { reply, .. } => {
                    let hits = vec![
                        hit("three", "A Third Song", false),
                        hit("one", "A Song of the Night", true),
                    ];
                    let _ = reply.send(hits);
                }
                Ask::Request { reply, .. } => {
                    let _ = reply.send(String::new());
                }
                Ask::Withdraw { reply, .. } => {
                    let _ = reply.send(true);
                }
                _ => {}
            }
        }
    });
    let show = staged(unix_ms());
    tokio::spawn(async move {
        let mut lights = Lights::On;
        loop {
            house.hear(lights, Some(show.clone()), None, Instant::now());
            if let Some(want) = house.wait(Duration::from_secs(2)).await {
                lights = want;
            }
        }
    });
    let began = Instant::now();
    tokio::spawn(async move {
        loop {
            let now = decks(began.elapsed().as_secs_f64());
            mixer.store(Arc::new(mixed(&now)));
            snapshot.store(Arc::new(now));
            tokio::time::sleep(Duration::from_millis(20)).await;
        }
    });
    let listener = TcpListener::bind("127.0.0.1:8098").await.unwrap();
    println!("http://127.0.0.1:8098/");
    let app = router(page).layer(from_fn(as_somebody));
    let serving = async { axum::serve(listener, app).await };
    let _ = tokio::time::timeout(Duration::from_secs(600), serving).await;
}
