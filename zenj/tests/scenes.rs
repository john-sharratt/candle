//! Every scene of a preset library drawn off screen to a steady beat, as the
//! screens feed it (`docs/zenj.md` §8), and what it looks like measured: how
//! bright, how much it moves, how much with the beat, its colour, and how long
//! a frame of it takes. It writes the scenes' list the screens choose from,
//! `kb/nye/scenes.tsv`. It wants a GPU and the packs, so it is run by hand,
//! with the folder the two are in as `presets` and `textures`:
//!
//! `ZENJ_SCENES=<folder> cargo test --release --test scenes -- --ignored --nocapture`
//!
//! What is measured is kept as it goes in that folder's `measured.tsv`, so a
//! run stopped goes on from where it was.

mod drawn;

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use drawn::{Clock, Gpu};
use lactea::Transition;
use zenj::music::sound::Bands;
use zenj::screens::catalogue::{named, presets, written};
use zenj::screens::look::Look;
use zenj::screens::pictures::Pictures;

/// What a scene is timed at: BlackWorld's screen, half its monitor.
const FULL: (u32, u32) = (2560, 1380);
/// What it is looked at at: a quarter of that.
const SMALL: (u32, u32) = (1280, 690);
/// Thirty frames a beat, at 60 a second.
const BPM: f64 = 120.0;
const BANDS: Bands = Bands {
    low: 0.8,
    mid: 0.6,
    high: 0.5,
};
/// The frames a scene is given to come up, and those it is looked at over:
/// three beats.
const SETTLE: u32 = 30;
const LOOKED: u32 = 90;
/// A look every this many frames: ten a beat.
const EVERY: u32 = 3;
/// The frames it is timed over, drawn one after another with no wait between:
/// a card given little to do slows its clock, and a frame waited for alone is
/// timed at that. Drawn twice, the first to build what the second uses and to
/// bring the clock up.
const TIMED: u32 = 24;
/// How far along the library the next measured is, so a run stopped has some
/// of every folder: a prime, which no library is a multiple of.
const STRIDE: usize = 7919;
/// How often the list is written.
const WRITTEN: usize = 200;
/// One pixel in this many each way is looked at.
const APART: usize = 16;

/// The scenes measured by a run before, by name; one that did not load has no
/// look.
fn before(file: &Path) -> BTreeMap<String, Option<Look>> {
    let text = fs::read_to_string(file).unwrap_or_default();
    text.lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(name, look)| (name.to_string(), Look::read(look)))
        .collect()
}

#[test]
#[ignore = "wants a GPU and the preset packs"]
fn every_scene_is_measured() {
    let packs = PathBuf::from(env::var("ZENJ_SCENES").expect("ZENJ_SCENES: the packs' folder"));
    let dir = packs.join("presets");
    let library = presets(&dir);
    let pictures = Pictures::read(&packs.join("textures"));
    assert!(!library.is_empty() && pictures.count() > 0);
    let kept = packs.join("measured.tsv");
    let mut measured = before(&kept);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&kept)
        .unwrap();

    let gpu = Gpu::open(SMALL);
    let (small, full) = (gpu.target(SMALL), gpu.target(FULL));
    let mut engine = gpu.engine();
    engine.set_texture_provider(Box::new(pictures));
    let mut clock = Clock::default();
    let list = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb/nye/scenes.tsv");
    let write = |measured: &BTreeMap<String, Option<Look>>| {
        let fit: BTreeMap<String, Look> = measured
            .iter()
            .filter_map(|(name, l)| Some((name.clone(), l.filter(Look::fit)?)))
            .collect();
        fs::write(&list, written(&fit)).unwrap();
        fit.len()
    };
    let started = Instant::now();
    let mixed = (0..library.len()).map(|k| &library[k * STRIDE % library.len()]);
    for path in mixed {
        let name = named(&dir, path);
        if measured.contains_key(&name) {
            continue;
        }
        let bytes = fs::read(path).unwrap();
        let look = engine
            .load_preset(&bytes, &name, Transition::Cut)
            .ok()
            .map(|_| {
                for _ in 0..SETTLE {
                    clock.draw(&gpu, &mut engine, &small, BPM, BANDS);
                }
                let mut seen = Vec::new();
                for k in 0..LOOKED {
                    clock.draw(&gpu, &mut engine, &small, BPM, BANDS);
                    if k % EVERY == EVERY - 1 {
                        seen.push(gpu.seen(&small, APART));
                    }
                }
                engine.resize(FULL.0, FULL.1).unwrap();
                let mut ms = 0.0;
                for _ in 0..2 {
                    gpu.done();
                    let started = Instant::now();
                    for _ in 0..TIMED {
                        clock.draw(&gpu, &mut engine, &full, BPM, BANDS);
                    }
                    gpu.done();
                    ms = started.elapsed().as_secs_f32() * 1000.0 / TIMED as f32;
                }
                engine.resize(SMALL.0, SMALL.1).unwrap();
                Look::of(&seen, 30 / EVERY as usize, ms)
            });
        let line = look.map_or("unread".into(), |l| l.line());
        writeln!(file, "{name}\t{line}").unwrap();
        measured.insert(name, look);
        if measured.len().is_multiple_of(WRITTEN) {
            let fit = write(&measured);
            let s = started.elapsed().as_secs();
            println!("{} measured, {fit} fit, {s} s", measured.len());
        }
    }
    let unread = measured.values().filter(|l| l.is_none()).count();
    let fit = write(&measured);
    println!("{fit} of {} fit, {unread} unread", library.len());
    assert!(fit * 2 > library.len());
}
