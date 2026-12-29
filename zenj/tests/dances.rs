//! Every scene of the scenes' list drawn off screen to a beat at two tempos
//! and then with the kick taken away, and how it moves measured
//! (`docs/zenj.md` §8): how closely it follows the beat and how late, what it
//! does when the beat stops, how smoothly it goes and what shape it is. It
//! writes the dances' list, `kb/nye/dances.tsv`, its look in the scenes' list
//! as it is to that beat, and sheets of the scenes' pictures to look at. It
//! wants a GPU and the packs, so it is run by hand:
//!
//! `ZENJ_SCENES=<folder> cargo test --test dances -- --ignored --nocapture`
//!
//! What is measured is kept as it goes in that folder's `danced.tsv`, so a run
//! stopped goes on from where it was: those that did not flash before are the
//! first.

mod drawn;

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use drawn::{Clock, Gpu, FPS};
use image::{Rgb, RgbImage};
use lactea::Transition;
use zenj::music::sound::Bands;
use zenj::screens::catalogue::written;
use zenj::screens::dance::{Dance, Picture, QUICK, SLOW};
use zenj::screens::look::Look;
use zenj::screens::pictures::Pictures;

const SIZE: (u32, u32) = (640, 360);
/// One pixel in this many each way is looked at.
const APART: usize = 8;
/// The frames a scene is given to come up, and to come to rest with no kick.
const SETTLE: u32 = 45;
const REST: u32 = 30;
/// The frames it is looked at: four beats at each tempo, and a second without
/// the kick.
const SLOWLY: u32 = 160;
const QUICKLY: u32 = 120;
const WITHOUT: u32 = 60;
/// Its look is of every this many frames: ten a beat at the quicker.
const EVERY: usize = 3;
const BANDS: Bands = Bands {
    low: 0.9,
    mid: 0.6,
    high: 0.5,
};
/// A sheet is this many pictures each way.
const SHEET: (u32, u32) = (8, 6);
/// How far along the scenes the next measured is, so a run stopped has some of
/// every folder.
const STRIDE: usize = 7919;

/// The colours of the pixels looked at.
type Seen = Vec<[u8; 3]>;

fn picture(seen: &Seen) -> Picture {
    let light = |p: &[u8; 3]| p.iter().map(|x| f32::from(*x)).sum::<f32>() / 765.0;
    Picture {
        wide: SIZE.0 as usize / APART,
        light: seen.iter().map(light).collect(),
    }
}

/// What a run before wrote: a scene a line, its name, its look and its dance.
fn before(file: &Path) -> BTreeMap<String, (Look, Dance)> {
    let text = fs::read_to_string(file).unwrap_or_default();
    text.lines()
        .filter_map(|l| {
            let (name, rest) = l.split_once('\t')?;
            let (at, _) = rest.match_indices('\t').nth(5)?;
            let look = Look::read(&rest[..at])?;
            Some((name.to_string(), (look, Dance::read(&rest[at + 1..])?)))
        })
        .collect()
}

#[test]
#[ignore = "wants a GPU and the preset packs"]
fn every_scene_is_danced() {
    let packs = PathBuf::from(env::var("ZENJ_SCENES").expect("ZENJ_SCENES: the packs' folder"));
    let dir = packs.join("presets");
    let kb = Path::new(env!("CARGO_MANIFEST_DIR")).join("kb/nye");
    let list = fs::read_to_string(kb.join("scenes.tsv")).unwrap();
    let mut looks: BTreeMap<String, Look> = list
        .lines()
        .filter_map(|l| l.split_once('\t'))
        .map(|(name, look)| (name.to_string(), Look::read(look).unwrap()))
        .collect();
    let every: Vec<(String, Look)> = looks.clone().into_iter().collect();
    assert!(!every.is_empty());
    let mixed = (0..every.len()).map(|k| every[k * STRIDE % every.len()].clone());
    let (flash, calm): (Vec<_>, Vec<_>) = mixed.partition(|s| s.1.flashes());
    let all = [calm, flash].concat();
    let sheets = packs.join("sheets");
    fs::create_dir_all(&sheets).unwrap();
    let kept = packs.join("danced.tsv");
    let mut danced = before(&kept);
    let mut file = OpenOptions::new()
        .create(true)
        .append(true)
        .open(&kept)
        .unwrap();
    let gpu = Gpu::open(SIZE);
    let target = gpu.target(SIZE);
    let mut engine = gpu.engine();
    engine.set_texture_provider(Box::new(Pictures::read(&packs.join("textures"))));
    let mut clock = Clock::default();
    let points = (SIZE.0 / APART as u32, SIZE.1.div_ceil(APART as u32));
    let on_a_sheet = (SHEET.0 * SHEET.1) as usize;
    let mut sheet = RgbImage::new(points.0 * SHEET.0, points.1 * SHEET.1);
    let mut on: Vec<String> = Vec::new();
    let started = Instant::now();
    for (name, was) in &all {
        if danced.contains_key(name) {
            continue;
        }
        let bytes = fs::read(dir.join(name)).unwrap();
        if engine.load_preset(&bytes, name, Transition::Cut).is_err() {
            continue;
        }
        for _ in 0..SETTLE {
            clock.draw(&gpu, &mut engine, &target, QUICK, BANDS);
        }
        let mut see = |bpm, bands, frames: u32| -> Vec<Seen> {
            clock.on_a_beat();
            (0..frames)
                .map(|_| {
                    clock.draw(&gpu, &mut engine, &target, bpm, bands);
                    gpu.seen(&target, APART)
                })
                .collect()
        };
        let slow = see(SLOW, BANDS, SLOWLY);
        let quick = see(QUICK, BANDS, QUICKLY);
        let hushed = Bands { low: 0.0, ..BANDS };
        see(QUICK, hushed, REST);
        let without = see(QUICK, hushed, WITHOUT);
        let of = |v: &[Seen]| v.iter().map(picture).collect::<Vec<_>>();
        let dance = Dance::of(&of(&slow), &of(&quick), &of(&without), FPS);
        let some: Vec<Seen> = quick.iter().step_by(EVERY).cloned().collect();
        let look = Look::of(&some, QUICKLY as usize / 4 / EVERY, was.ms);
        let line = format!("{}\t{}", look.line(), dance.line());
        writeln!(file, "{name}\t{line}").unwrap();
        let n = on.len() as u32;
        let (x0, y0) = (n % SHEET.0 * points.0, n / SHEET.0 * points.1);
        for (i, p) in quick[QUICKLY as usize - 1].iter().enumerate() {
            let i = i as u32;
            sheet.put_pixel(x0 + i % points.0, y0 + i / points.0, Rgb(*p));
        }
        on.push(format!("{name}\t{line}"));
        danced.insert(name.clone(), (look, dance));
        if on.len() == on_a_sheet {
            let at = sheets.join(format!("{:04}", danced.len()));
            sheet.save(at.with_extension("png")).unwrap();
            fs::write(at.with_extension("txt"), on.join("\n")).unwrap();
            on.clear();
            let s = started.elapsed().as_secs();
            println!("{} of {} danced, {s} s", danced.len(), all.len());
        }
    }
    let dances = danced
        .iter()
        .map(|(n, d)| format!("{n}\t{}\n", d.1.line()));
    fs::write(kb.join("dances.tsv"), dances.collect::<String>()).unwrap();
    looks.extend(danced.iter().map(|(n, d)| (n.clone(), d.0)));
    looks.retain(|_, l| l.fit());
    fs::write(kb.join("scenes.tsv"), written(&looks)).unwrap();
    println!("{} of {} danced", danced.len(), all.len());
    assert!(danced.len() * 10 >= all.len() * 9);
}
