//! Every scene of a preset library drawn off screen, to a track's beat as the
//! screens hear it (`docs/zenj.md` §8): which do not load, which stay black,
//! which are too slow to draw. It wants a GPU and the packs, so it is run by
//! hand, with the folder the two are in as `presets` and `textures`:
//!
//! `ZENJ_SCENES=<folder> cargo test --release --test scenes -- --ignored --nocapture`

use std::env;
use std::fs;
use std::path::PathBuf;
use std::time::Instant;

use lactea::{Engine, EngineConfig, FrameClock, Transition};
use wgpu::{
    BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Device, DeviceDescriptor, Extent3d,
    Instance, InstanceDescriptor, MapMode, PollType, PowerPreference, Queue, RequestAdapterOptions,
    TexelCopyBufferInfo, TexelCopyBufferLayout, Texture, TextureDescriptor, TextureDimension,
    TextureFormat, TextureUsages, TextureViewDescriptor,
};
use zenj::music::sound::Bands;
use zenj::screens::pictures::Pictures;
use zenj::screens::scene::presets;
use zenj::visual::tone::Tone;

/// What a scene is drawn at: BlackWorld's screen beside the decks.
const W: u32 = 3292;
const H: u32 = 1388;
const RATE: u32 = 48_000;
const BPM: f64 = 128.0;
/// How long each is drawn, in frames at 60 a second: about four beats.
const FRAMES: u32 = 120;
/// A picture no brighter than this on average, of 255, at every look is black.
const BLACK: f64 = 2.0;
/// Milliseconds a frame may take, on average, at 60 a second.
const SLOW: f64 = 16.0;

/// The mean of `t`'s colours, 0 to 255.
fn brightness(device: &Device, queue: &Queue, t: &Texture) -> f64 {
    let row = (W * 4).div_ceil(256) * 256;
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(row * H),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let mut enc = device.create_command_encoder(&CommandEncoderDescriptor::default());
    enc.copy_texture_to_buffer(
        t.as_image_copy(),
        TexelCopyBufferInfo {
            buffer: &buffer,
            layout: TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(row),
                rows_per_image: None,
            },
        },
        t.size(),
    );
    queue.submit(Some(enc.finish()));
    buffer.slice(..).map_async(MapMode::Read, |r| r.unwrap());
    device.poll(PollType::wait_indefinitely()).unwrap();
    let bytes = buffer.slice(..).get_mapped_range().unwrap();
    let (mut sum, mut n) = (0u64, 0u64);
    // One pixel in 16 of one row in 16.
    for line in bytes.chunks(row as usize).step_by(16) {
        for p in line[..W as usize * 4].chunks(4).step_by(16) {
            sum += p[..3].iter().map(|x| u64::from(*x)).sum::<u64>();
            n += 3;
        }
    }
    sum as f64 / n as f64
}

#[test]
#[ignore = "wants a GPU and the preset packs"]
fn every_scene_is_drawn() {
    let packs = PathBuf::from(env::var("ZENJ_SCENES").expect("ZENJ_SCENES: the packs' folder"));
    let library = presets(&packs.join("presets"));
    let pictures = Pictures::read(&packs.join("textures"));
    assert!(!library.is_empty() && pictures.count() > 0);
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    println!("on {}", adapter.get_info().name);
    let (device, queue) =
        pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    let format = TextureFormat::Bgra8UnormSrgb;
    let target = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: W,
            height: H,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let view = target.create_view(&TextureViewDescriptor::default());
    let mut engine = Engine::new(
        &device,
        &queue,
        EngineConfig {
            width: W,
            height: H,
            output_format: format,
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
    let (mut unread, mut black, mut slow) = (Vec::new(), Vec::new(), Vec::new());
    for (n, path) in library.iter().enumerate() {
        let name = path.file_stem().unwrap().to_string_lossy().into_owned();
        let bytes = fs::read(path).unwrap();
        if let Err(e) = engine.load_preset(&bytes, &name, Transition::Cut) {
            unread.push(format!("{name}: {e}"));
            continue;
        }
        let (mut brightest, mut took) = (0.0f64, 0.0);
        for k in 0..FRAMES {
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
            let started = Instant::now();
            let mut enc = device.create_command_encoder(&CommandEncoderDescriptor::default());
            engine.render(&mut enc, &view, FrameClock { time, frame });
            queue.submit(Some(enc.finish()));
            device.poll(PollType::wait_indefinitely()).unwrap();
            // The first frames build what the rest use.
            if k >= FRAMES / 2 {
                took += started.elapsed().as_secs_f64() * 1000.0;
            }
            frame += 1;
            if k % 30 == 29 {
                brightest = brightest.max(brightness(&device, &queue, &target));
            }
        }
        let ms = took / f64::from(FRAMES / 2);
        if brightest <= BLACK {
            black.push(format!("{brightest:.1}: {name}"));
        }
        if ms > SLOW {
            slow.push(format!("{ms:.0} ms: {name}"));
        }
        if n % 200 == 199 {
            let (u, b, s) = (unread.len(), black.len(), slow.len());
            println!("{} drawn: {u} unread, {b} black, {s} slow", n + 1);
        }
    }
    for (what, which) in [("unread", &unread), ("black", &black), ("slow", &slow)] {
        println!("{what}: {} of {}", which.len(), library.len());
        which.iter().for_each(|w| println!("  {w}"));
    }
    let bad = unread.len() + black.len() + slow.len();
    assert!(bad * 10 < library.len(), "{bad} of {}", library.len());
}
