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

use std::collections::BTreeMap;
use std::env;
use std::fs::{self, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::Instant;

use lactea::{Engine, EngineConfig, FrameClock, Transition};
use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Device, DeviceDescriptor,
    Extent3d, Instance, InstanceDescriptor, MapMode, PollType, PowerPreference, Queue,
    RequestAdapterOptions, TexelCopyBufferInfo, TexelCopyBufferLayout, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use zenj::music::sound::Bands;
use zenj::screens::catalogue::{named, presets, written};
use zenj::screens::look::Look;
use zenj::screens::pictures::Pictures;
use zenj::visual::tone::Tone;

/// What a scene is timed at: BlackWorld's screen, half its monitor.
const FULL: (u32, u32) = (2560, 1380);
/// What it is looked at at: a quarter of that.
const SMALL: (u32, u32) = (1280, 690);
const RATE: u32 = 48_000;
/// Thirty frames a beat, at 60 a second.
const BPM: f64 = 120.0;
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

struct Gpu {
    device: Device,
    queue: Queue,
}

impl Gpu {
    fn target(&self, (width, height): (u32, u32)) -> Texture {
        self.device.create_texture(&TextureDescriptor {
            label: None,
            size: Extent3d {
                width,
                height,
                depth_or_array_layers: 1,
            },
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::Bgra8UnormSrgb,
            usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
            view_formats: &[],
        })
    }

    /// Some of the pixels of `t`, a [`SMALL`] target, by way of `buffer`.
    fn seen(&self, t: &Texture, buffer: &Buffer, row: u32) -> Vec<[u8; 3]> {
        let mut enc = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            TexelCopyBufferInfo {
                buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            t.size(),
        );
        self.queue.submit(Some(enc.finish()));
        buffer.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        self.device.poll(PollType::wait_indefinitely()).unwrap();
        let mut out = Vec::new();
        {
            let bytes = buffer.slice(..).get_mapped_range().unwrap();
            for line in bytes.chunks(row as usize).step_by(APART) {
                let pixels = line[..SMALL.0 as usize * 4].chunks(4).step_by(APART);
                out.extend(pixels.map(|p| [p[2], p[1], p[0]]));
            }
        }
        buffer.unmap();
        out
    }
}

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

    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    println!("on {}", adapter.get_info().name);
    let (device, queue) =
        pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    let gpu = Gpu { device, queue };
    let (small, full) = (gpu.target(SMALL), gpu.target(FULL));
    let row = (SMALL.0 * 4).div_ceil(256) * 256;
    let buffer = gpu.device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(row * SMALL.1),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut engine = Engine::new(
        &gpu.device,
        &gpu.queue,
        EngineConfig {
            width: SMALL.0,
            height: SMALL.1,
            output_format: TextureFormat::Bgra8UnormSrgb,
            sample_rate: RATE,
            ..EngineConfig::default()
        },
    )
    .unwrap();
    engine.set_texture_provider(Box::new(pictures));
    let bands = Bands {
        low: 0.8,
        mid: 0.6,
        high: 0.5,
    };
    let (mut tone, mut pcm, mut frame) = (Tone::default(), Vec::new(), 0u32);
    // One more frame of the scene, onto `target`.
    let mut draw = |engine: &mut Engine, target: &Texture| {
        let time = f64::from(frame) / 60.0;
        pcm.clear();
        tone.sound(
            (time * BPM / 60.0, BPM),
            RATE,
            RATE as usize / 60,
            |_| bands,
            &mut pcm,
        );
        engine.push_pcm_f32(&pcm, 1);
        let view = target.create_view(&TextureViewDescriptor::default());
        let mut enc = gpu
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        engine.render(&mut enc, &view, FrameClock { time, frame });
        gpu.queue.submit(Some(enc.finish()));
        frame += 1;
    };
    // The milliseconds a frame takes, of `TIMED` drawn on end.
    let done = || gpu.device.poll(PollType::wait_indefinitely()).unwrap();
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
                (0..SETTLE).for_each(|_| {
                    draw(&mut engine, &small);
                });
                let mut seen = Vec::new();
                for k in 0..LOOKED {
                    draw(&mut engine, &small);
                    if k % EVERY == EVERY - 1 {
                        seen.push(gpu.seen(&small, &buffer, row));
                    }
                }
                engine.resize(FULL.0, FULL.1).unwrap();
                let mut ms = 0.0;
                for _ in 0..2 {
                    done();
                    let started = Instant::now();
                    (0..TIMED).for_each(|_| draw(&mut engine, &full));
                    done();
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
