//! The show end to end against simulated bulbs over real UDP
//! (`docs/house_lights.md` §6.9): a DJ track's map arranged and played live,
//! its drop landing on its beat; live music's mood played and interrupted
//! when it moves; and the room put back after each — with bulbs late as the
//! real ones are and one of them switched off at the wall.

use std::collections::BTreeMap;
use std::net::{Ipv4Addr, SocketAddrV4, UdpSocket};
use std::sync::mpsc;
use std::thread;
use std::time::{Duration, Instant, SystemTime, UNIX_EPOCH};

use crate::proto::wiz::{Pilot, SigningKey};
use crate::proto::wiz_sim::{Behaviour, SimBulb};

use super::arrange::{arrange, for_mood, Mood, SectionMap, SongMap};
use super::light::Light;
use super::player::Played;
use super::stage::{now_ms, Stage};

const KEY: &str = "00112233445566778899aabbccddeeff";

/// Six simulated bulbs round a room, warm white before the show, the first
/// switched off at the wall.
fn room() -> (Vec<SimBulb>, Vec<Light>, Vec<SocketAddrV4>, SigningKey) {
    let key = SigningKey::parse(KEY).unwrap();
    let sims: Vec<SimBulb> = (0..6)
        .map(|i| {
            SimBulb::start(Behaviour {
                key: Some(key),
                reply: Duration::from_millis(12),
                apply: Duration::from_millis(20),
                ..Behaviour::new(&format!("a8bb5100{i:04}"))
            })
            .unwrap()
        })
        .collect();
    let socket = UdpSocket::bind((Ipv4Addr::LOCALHOST, 0)).unwrap();
    let warm = Pilot::White {
        kelvin: 2700,
        dimming: 80,
    };
    for b in &sims {
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_secs();
        socket
            .send_to(warm.signed(&key, ts).as_bytes(), b.addr())
            .unwrap();
    }
    for b in &sims {
        b.await_kelvin(2700);
    }
    sims[0].set_silent(true);
    let lights = (0..6)
        .map(|i| Light {
            name: format!("wiz_{i:06}"),
            angle: f64::from(i) * 60.0,
            depth: f64::from(i % 3) / 2.0,
            run: ["lounge", "desk", "kitchen"][i as usize % 3].into(),
        })
        .collect();
    let addrs = sims.iter().map(SimBulb::addr).collect();
    (sims, lights, addrs, key)
}

fn section(kind: &str, beat: f64, beats: f64) -> SectionMap {
    SectionMap {
        kind: kind.into(),
        beat,
        beats: Some(beats),
        energy: None,
        transition: None,
    }
}

/// **A DJ's track plays live: every section on its beat, the drop's hit on
/// the drop, and the room back to how it was once the show is stopped** —
/// the bulb that was off left alone.
#[test]
fn a_djs_track_plays_with_its_drop_on_the_beat() {
    let (sims, lights, addrs, key) = room();
    // 200 BPM: a beat is 300 ms. The first beat lands two seconds from now,
    // after the stage has read the bulbs.
    let first = now_ms() + 2_000.0;
    let started = Instant::now();
    let map = SongMap {
        bpm: 200.0,
        first_beat_ms: first,
        genre: Some("house".into()),
        key: Some("8A".into()),
        track: Some("harness".into()),
        transitions: BTreeMap::new(),
        sections: vec![
            section("intro", 0.0, 8.0),
            section("up", 8.0, 8.0),
            section("drop", 16.0, 8.0),
            section("outro", 24.0, 8.0),
        ],
    };
    let plan = arrange(&map).unwrap();
    let stage = Stage::default();
    let (tx, rx) = mpsc::channel::<Result<Played, String>>();
    stage
        .play(lights, addrs, Some(key), &plan, Some(first), move |c| {
            let _ = tx.send(c);
        })
        .unwrap();
    // The drop is beat 16: 4.8 s after the first beat.
    let drop_at = started + Duration::from_millis(2_000 + 16 * 300);
    thread::sleep(drop_at - Instant::now() + Duration::from_millis(1_200));
    let white = sims[3]
        .shown()
        .into_iter()
        .find(|s| {
            s.light.rgb == Some((255, 255, 255)) && s.at >= drop_at - Duration::from_millis(400)
        })
        .expect("the drop's hit");
    let off_by = if white.at > drop_at {
        white.at - drop_at
    } else {
        drop_at - white.at
    };
    assert!(
        off_by < Duration::from_millis(250),
        "the hit {off_by:?} from the drop"
    );
    let before_drop: Vec<_> = sims[3]
        .shown()
        .into_iter()
        .filter(|s| s.at < drop_at - Duration::from_millis(400) && s.at > started)
        .collect();
    assert!(
        before_drop.iter().any(|s| s.light.rgb.is_some()),
        "the intro and the build played before it"
    );
    stage.stop(super::transition::Transition::Cut).unwrap();
    let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    thread::sleep(Duration::from_millis(500));
    assert_eq!(came.restored, 5, "every bulb that answered");
    for b in &sims[1..] {
        assert_eq!(b.light().kelvin, Some(2700), "warm white again");
        assert!(b.refused().is_empty(), "every change signed");
    }
    assert!(
        sims[0].shown().iter().all(|s| s.light.rgb.is_none()),
        "the bulb that was off"
    );
}

/// **Live music plays its mood, and a mood that moves interrupts it for the
/// next** — the room changes look, then goes back when stopped.
#[test]
fn live_music_plays_its_mood_and_moves() {
    let (sims, lights, addrs, key) = room();
    let stage = Stage::default();
    let (tx, rx) = mpsc::channel::<Result<Played, String>>();
    let calm = for_mood(
        &Mood {
            bpm: Some(80.0),
            energy: 0.15,
            genre: Some("R&B".into()),
            key: Some("5B".into()),
        },
        1,
    )
    .unwrap();
    stage
        .play(
            lights.clone(),
            addrs.clone(),
            Some(key),
            &[calm],
            None,
            move |c| {
                let _ = tx.send(c);
            },
        )
        .unwrap();
    thread::sleep(Duration::from_millis(2_500));
    let calm_seen = sims[2].light();
    assert!(calm_seen.rgb.is_some(), "the calm look plays");
    assert!(
        calm_seen.dimming < 60,
        "a calm look is dim: {}",
        calm_seen.dimming
    );
    let peak = for_mood(
        &Mood {
            bpm: Some(128.0),
            energy: 0.95,
            genre: Some("house".into()),
            key: Some("5B".into()),
        },
        2,
    )
    .unwrap();
    stage
        .play(lights, addrs, Some(key), &[peak], None, |_| {})
        .unwrap();
    thread::sleep(Duration::from_millis(3_000));
    let brightest = sims
        .iter()
        .skip(1)
        .flat_map(|b| b.shown())
        .filter(|s| s.at > Instant::now() - Duration::from_millis(2_000))
        .map(|s| s.light.dimming)
        .max()
        .unwrap();
    assert!(brightest >= 80, "the peak look goes bright: {brightest}");
    stage
        .stop(super::transition::Transition::Fade(1.0))
        .unwrap();
    let came = rx.recv_timeout(Duration::from_secs(5)).unwrap().unwrap();
    thread::sleep(Duration::from_millis(500));
    assert_eq!(came.restored, 5);
    assert_eq!(sims[4].light().kelvin, Some(2700));
}
