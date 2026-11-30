//! Play a light show from a machine in the house, without the world: the
//! score in the show's dialect, the room's plan for where every light stands,
//! and the home's key — each bulb found by WiZ's broadcast question, the show
//! played, and every bulb put back as it was.
//!
//! ```text
//! cargo run --release -p effector-bridge --example play_show -- \
//!     <score.txt> <room.json> <key file> [broadcast address, 192.168.1.255]
//! ```

use std::env;
use std::fs;
use std::net::{Ipv4Addr, SocketAddrV4};
use std::time::Duration;

use effector_bridge::proto::wiz::{SigningKey, PORT};
use effector_bridge::proto::wiz_discover::{ask_at, name};
use effector_bridge::show::plan::lights;
use effector_bridge::show::player::play;
use effector_bridge::show::render::{end_ms, render};
use effector_bridge::show::score::parse;

fn main() -> Result<(), String> {
    let args: Vec<String> = env::args().skip(1).collect();
    let [score, plan, key, rest @ ..] = args.as_slice() else {
        return Err("play_show <score.txt> <room.json> <key file> [broadcast address]".into());
    };
    let read = |p: &str| fs::read_to_string(p).map_err(|e| format!("{p}: {e}"));
    let score = parse(&read(score)?)?;
    let room = lights(plan, &read(plan)?)?;
    let key = SigningKey::parse(read(key)?.trim()).map_err(|e| e.to_string())?;
    let broadcast: Ipv4Addr = rest
        .first()
        .map_or("192.168.1.255", String::as_str)
        .parse()
        .map_err(|e| format!("the broadcast address: {e}"))?;
    let found = ask_at(
        Ipv4Addr::UNSPECIFIED,
        &[SocketAddrV4::new(broadcast, PORT)],
        Duration::from_millis(1500),
    )
    .map_err(|e| format!("the bulbs could not be asked: {e}"))?;
    let mut placed = Vec::new();
    let mut bulbs = Vec::new();
    for light in room {
        match found.iter().find(|(_, mac)| name(mac) == light.name) {
            Some((addr, _)) => {
                bulbs.push(*addr);
                placed.push(light);
            }
            None => println!("{} did not answer: left out", light.name),
        }
    }
    let frames = render(&score, &placed)?;
    println!(
        "playing {:.0} seconds on {} lights, {} frames",
        score.seconds(),
        placed.len(),
        frames.len()
    );
    let played = play(&frames, end_ms(&score), &bulbs, Some(&key)).map_err(|e| e.to_string())?;
    println!(
        "done: {} changes sent, {} lights put back as they were",
        played.sent, played.restored
    );
    Ok(())
}
