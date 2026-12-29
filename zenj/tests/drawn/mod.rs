//! Scenes drawn off screen on this machine's GPU to a beat, as the screens
//! feed it, and read back: what the scenes are measured by (`scenes.rs`,
//! `dances.rs`).

use wgpu::{
    Buffer, BufferDescriptor, BufferUsages, CommandEncoderDescriptor, Device, DeviceDescriptor,
    Extent3d, Instance, InstanceDescriptor, MapMode, PollType, PowerPreference, Queue,
    RequestAdapterOptions, TexelCopyBufferInfo, TexelCopyBufferLayout, Texture, TextureDescriptor,
    TextureDimension, TextureFormat, TextureUsages, TextureViewDescriptor,
};
use zenj::music::sound::Bands;
use zenj::visual::tone::Tone;

use lactea::{Engine, EngineConfig, FrameClock};

pub const RATE: u32 = 48_000;
/// Frames a second.
pub const FPS: f64 = 60.0;

pub struct Gpu {
    device: Device,
    queue: Queue,
    /// What a picture is read back by way of, and the size it is.
    buffer: Buffer,
    size: (u32, u32),
}

fn row(size: (u32, u32)) -> u32 {
    (size.0 * 4).div_ceil(256) * 256
}

impl Gpu {
    /// This machine's, reading back pictures of `size`.
    pub fn open(size: (u32, u32)) -> Gpu {
        let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
        let adapter = pollster::block_on(instance.request_adapter(&RequestAdapterOptions {
            power_preference: PowerPreference::HighPerformance,
            ..Default::default()
        }))
        .unwrap();
        println!("on {}", adapter.get_info().name);
        let (device, queue) =
            pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
        let buffer = device.create_buffer(&BufferDescriptor {
            label: None,
            size: u64::from(row(size) * size.1),
            usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
            mapped_at_creation: false,
        });
        Gpu {
            device,
            queue,
            buffer,
            size,
        }
    }

    /// An engine drawing at the size read back.
    pub fn engine(&self) -> Engine {
        Engine::new(
            &self.device,
            &self.queue,
            EngineConfig {
                width: self.size.0,
                height: self.size.1,
                output_format: TextureFormat::Bgra8UnormSrgb,
                sample_rate: RATE,
                ..EngineConfig::default()
            },
        )
        .unwrap()
    }

    pub fn target(&self, (width, height): (u32, u32)) -> Texture {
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

    /// Wait for all that was drawn.
    pub fn done(&self) {
        self.device.poll(PollType::wait_indefinitely()).unwrap();
    }

    /// One pixel in `apart` each way of `t`, a target of the size read back.
    pub fn seen(&self, t: &Texture, apart: usize) -> Vec<[u8; 3]> {
        let row = row(self.size);
        let mut enc = self
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        enc.copy_texture_to_buffer(
            t.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &self.buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(row),
                    rows_per_image: None,
                },
            },
            t.size(),
        );
        self.queue.submit(Some(enc.finish()));
        self.buffer
            .slice(..)
            .map_async(MapMode::Read, |r| r.unwrap());
        self.done();
        let mut out = Vec::new();
        {
            let bytes = self.buffer.slice(..).get_mapped_range().unwrap();
            for line in bytes.chunks(row as usize).step_by(apart) {
                let pixels = line[..self.size.0 as usize * 4].chunks(4).step_by(apart);
                out.extend(pixels.map(|p| [p[2], p[1], p[0]]));
            }
        }
        self.buffer.unmap();
        out
    }
}

/// The time and the sound the scenes are drawn to, running on from scene to
/// scene.
#[derive(Default)]
pub struct Clock {
    frame: u32,
    beat: f64,
    tone: Tone,
    pcm: Vec<f32>,
}

impl Clock {
    /// Go on to the next whole beat: the next frame is drawn on it.
    #[allow(dead_code)]
    pub fn on_a_beat(&mut self) {
        self.beat = self.beat.ceil();
    }

    /// One more frame of the scene, onto `target`, at `bpm` and sounding as
    /// `bands`.
    pub fn draw(&mut self, gpu: &Gpu, e: &mut Engine, target: &Texture, bpm: f64, bands: Bands) {
        self.pcm.clear();
        self.tone.sound(
            (self.beat, bpm),
            RATE,
            RATE as usize / FPS as usize,
            |_| bands,
            &mut self.pcm,
        );
        e.push_pcm_f32(&self.pcm, 1);
        let view = target.create_view(&TextureViewDescriptor::default());
        let mut enc = gpu
            .device
            .create_command_encoder(&CommandEncoderDescriptor::default());
        let clock = FrameClock {
            time: f64::from(self.frame) / FPS,
            frame: self.frame,
        };
        e.render(&mut enc, &view, clock);
        gpu.queue.submit(Some(enc.finish()));
        self.frame += 1;
        self.beat += bpm / 60.0 / FPS;
    }
}
