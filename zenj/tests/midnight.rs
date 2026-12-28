//! Midnight as the screens draw it (`docs/zenj.md` §8), off screen on this
//! machine's GPU: each moment written as a picture to look at, and timed. By
//! hand, with the folder the pictures go to:
//!
//! `ZENJ_PICTURES=<folder> cargo test --release --test midnight -- --ignored --nocapture`

use std::env;
use std::path::PathBuf;
use std::time::Instant;

use glyphon::{FontSystem, SwashCache};
use image::RgbaImage;
use wgpu::{
    BufferDescriptor, BufferUsages, Color, CommandEncoderDescriptor, DeviceDescriptor, Extent3d,
    Instance, InstanceDescriptor, LoadOp, MapMode, Operations, PollType, PowerPreference,
    RenderPassColorAttachment, RenderPassDescriptor, RequestAdapterOptions, StoreOp,
    TexelCopyBufferInfo, TexelCopyBufferLayout, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureViewDescriptor,
};
use zenj::screens::midnight::Midnight;

/// BlackWorld's screen, half its monitor.
const SIZE: (u32, u32) = (2560, 1380);
/// The most a frame may take, a display drawing 60 a second: its scene has
/// the rest.
const MOST_MS: f64 = 8.0;

#[test]
#[ignore = "wants a GPU, and somebody to look at the pictures"]
fn midnight_is_drawn_in_time() {
    let to = PathBuf::from(env::var("ZENJ_PICTURES").expect("ZENJ_PICTURES: a folder"));
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
        power_preference: PowerPreference::HighPerformance,
        ..Default::default()
    }))
    .unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    let format = TextureFormat::Rgba8UnormSrgb;
    let target = device.create_texture(&TextureDescriptor {
        label: None,
        size: Extent3d {
            width: SIZE.0,
            height: SIZE.1,
            depth_or_array_layers: 1,
        },
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let row = (SIZE.0 * 4).div_ceil(256) * 256;
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(row * SIZE.1),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let (mut fonts, mut swash) = (FontSystem::new(), SwashCache::new());
    let mut m = Midnight::new(&device, format);
    let view = target.create_view(&TextureViewDescriptor::default());
    let year = "HAPPY\nNEW YEAR\n2027";
    let moments = [
        ("a-count", "42", 41.7),
        ("b-ten", "10", 9.92),
        ("c-three", "3", 2.5),
        ("d-midnight", year, -0.25),
        ("e-fireworks", year, -4.0),
        ("f-later", year, -21.3),
    ];
    for (name, words, to_s) in moments {
        let set = Instant::now();
        m.prepare(
            (&device, &queue),
            (&mut fonts, &mut swash),
            words,
            to_s,
            SIZE,
        );
        let set = set.elapsed().as_secs_f64() * 1000.0;
        let frames = 20;
        let start = Instant::now();
        for _ in 0..frames {
            let mut enc = device.create_command_encoder(&CommandEncoderDescriptor::default());
            {
                let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                    color_attachments: &[Some(RenderPassColorAttachment {
                        view: &view,
                        depth_slice: None,
                        resolve_target: None,
                        ops: Operations {
                            load: LoadOp::Clear(Color {
                                r: 0.05,
                                g: 0.08,
                                b: 0.12,
                                a: 1.0,
                            }),
                            store: StoreOp::Store,
                        },
                    })],
                    ..RenderPassDescriptor::default()
                });
                m.render(&mut pass);
            }
            queue.submit(Some(enc.finish()));
        }
        device.poll(PollType::wait_indefinitely()).unwrap();
        let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(frames);
        println!("{name}: words {set:.1} ms, a frame {ms:.2} ms");

        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            target.size(),
        );
        queue.submit(Some(enc.finish()));
        buffer.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        let bytes: Vec<u8> = {
            let seen = buffer.slice(..).get_mapped_range().unwrap();
            seen.chunks(row as usize)
                .flat_map(|l| l[..SIZE.0 as usize * 4].to_vec())
                .collect()
        };
        buffer.unmap();
        let picture = RgbaImage::from_raw(SIZE.0, SIZE.1, bytes).unwrap();
        picture.save(to.join(format!("{name}.png"))).unwrap();
        assert!(ms <= MOST_MS, "{name}: {ms:.2} ms a frame");
    }
}
