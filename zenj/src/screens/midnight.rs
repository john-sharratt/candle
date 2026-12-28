//! Midnight over the scene (§8): the last minute's numerals engraved inside a
//! clock of turning rings, and the new year in gold under fireworks, all
//! drawn by one shader (`midnight.wgsl`) from the time and the words' field
//! of distances ([`super::glyphs`]).

use std::borrow::Cow;

use glyphon::{FontSystem, SwashCache};
use wgpu::{
    BindGroup, BindGroupDescriptor, BindGroupEntry, BindingResource, BlendState, Buffer,
    BufferDescriptor, BufferUsages, ColorTargetState, ColorWrites, Device, Extent3d, FilterMode,
    FragmentState, MultisampleState, PipelineCompilationOptions, PrimitiveState, Queue, RenderPass,
    RenderPipeline, RenderPipelineDescriptor, Sampler, SamplerDescriptor, ShaderModuleDescriptor,
    ShaderSource, TexelCopyBufferLayout, TextureDescriptor, TextureDimension, TextureFormat,
    TextureUsages, TextureViewDescriptor, VertexState,
};

use super::glyphs::{words, Field};

/// The countdown's field, two numerals wide.
const COUNT: (u32, u32) = (576, 384);
/// The new year's, a line to each of its words.
const YEAR: (u32, u32) = (960, 576);

/// What is said, and how large it is set in how large a field.
fn set(text: &str) -> (f32, (u32, u32)) {
    match text.lines().count() > 1 {
        true => (176.0, YEAR),
        false => (372.0, COUNT),
    }
}

/// The shader's numbers: the picture's size, the seconds to midnight, and how
/// wide the field is for its height.
fn numbers((w, h): (u32, u32), to_s: f32, field: (u32, u32)) -> [u8; 16] {
    let v = [w as f32, h as f32, to_s, field.0 as f32 / field.1 as f32];
    let mut out = [0; 16];
    for (o, x) in out.as_chunks_mut::<4>().0.iter_mut().zip(v) {
        *o = x.to_le_bytes();
    }
    out
}

/// One screen's midnight.
pub struct Midnight {
    pipeline: RenderPipeline,
    uniform: Buffer,
    sampler: Sampler,
    /// The words up, and what the shader reads them from.
    up: Option<(String, BindGroup)>,
}

impl Midnight {
    /// Ready to draw on a target of `format`.
    pub fn new(device: &Device, format: TextureFormat) -> Midnight {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("zenj-midnight"),
            source: ShaderSource::Wgsl(Cow::Borrowed(include_str!("midnight.wgsl"))),
        });
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("zenj-midnight"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("corners"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("paint"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState::PREMULTIPLIED_ALPHA_BLENDING),
                    write_mask: ColorWrites::ALL,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            cache: None,
            multiview_mask: None,
        });
        Midnight {
            pipeline,
            uniform: device.create_buffer(&BufferDescriptor {
                label: Some("zenj-midnight"),
                size: 16,
                usage: BufferUsages::UNIFORM | BufferUsages::COPY_DST,
                mapped_at_creation: false,
            }),
            sampler: device.create_sampler(&SamplerDescriptor {
                mag_filter: FilterMode::Linear,
                min_filter: FilterMode::Linear,
                ..SamplerDescriptor::default()
            }),
            up: None,
        }
    }

    /// `field` where the shader reads it.
    fn bound(&self, device: &Device, queue: &Queue, field: &Field) -> BindGroup {
        let size = Extent3d {
            width: field.width,
            height: field.height,
            depth_or_array_layers: 1,
        };
        let texture = device.create_texture(&TextureDescriptor {
            label: Some("zenj-midnight-words"),
            size,
            mip_level_count: 1,
            sample_count: 1,
            dimension: TextureDimension::D2,
            format: TextureFormat::R8Unorm,
            usage: TextureUsages::TEXTURE_BINDING | TextureUsages::COPY_DST,
            view_formats: &[],
        });
        queue.write_texture(
            texture.as_image_copy(),
            &field.bytes,
            TexelCopyBufferLayout {
                offset: 0,
                bytes_per_row: Some(field.width),
                rows_per_image: None,
            },
            size,
        );
        let view = texture.create_view(&TextureViewDescriptor::default());
        device.create_bind_group(&BindGroupDescriptor {
            label: Some("zenj-midnight"),
            layout: &self.pipeline.get_bind_group_layout(0),
            entries: &[
                BindGroupEntry {
                    binding: 0,
                    resource: self.uniform.as_entire_binding(),
                },
                BindGroupEntry {
                    binding: 1,
                    resource: BindingResource::TextureView(&view),
                },
                BindGroupEntry {
                    binding: 2,
                    resource: BindingResource::Sampler(&self.sampler),
                },
            ],
        })
    }

    /// Put `text` up, `to_s` seconds before midnight, on a picture of `size`.
    pub fn prepare(
        &mut self,
        (device, queue): (&Device, &Queue),
        (fonts, swash): (&mut FontSystem, &mut SwashCache),
        text: &str,
        to_s: f32,
        size: (u32, u32),
    ) {
        let (tall, wide) = set(text);
        if self.up.as_ref().is_none_or(|(up, _)| up != text) {
            let field = words(text, tall, wide, fonts, swash);
            self.up = Some((text.to_string(), self.bound(device, queue, &field)));
        }
        queue.write_buffer(&self.uniform, 0, &numbers(size, to_s, wide));
    }

    /// Draw what was last put up.
    pub fn render(&self, pass: &mut RenderPass<'_>) {
        if let Some((_, bound)) = &self.up {
            pass.set_pipeline(&self.pipeline);
            pass.set_bind_group(0, bound, &[]);
            pass.draw(0..3, 0..1);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_shader_is_given_the_time_and_the_shapes() {
        let b = numbers((2560, 1380), 9.5, COUNT);
        assert_eq!(b[..4], [0, 0, 0x20, 0x45], "2560 across");
        assert_eq!(b[4..8], [0, 0x80, 0xac, 0x44], "1380 down");
        assert_eq!(b[8..12], [0, 0, 0x18, 0x41], "9.5 s to go");
        assert_eq!(b[12..], [0, 0, 0xc0, 0x3f], "half as wide again");
        assert_eq!(set("10").1, COUNT);
        assert_eq!(set("HAPPY\nNEW YEAR\n2027").1, YEAR);
    }
}
