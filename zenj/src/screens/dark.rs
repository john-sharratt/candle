//! The picture taken down to black (§8), before a drop
//! ([`crate::visual::hush`]): what is under it times what is left of it, drawn
//! over the scene and the words.

use std::borrow::Cow;

use wgpu::{
    BlendComponent, BlendFactor, BlendOperation, BlendState, Color, ColorTargetState, ColorWrites,
    Device, FragmentState, MultisampleState, PipelineCompilationOptions, PrimitiveState,
    RenderPass, RenderPipeline, RenderPipelineDescriptor, ShaderModuleDescriptor, ShaderSource,
    TextureFormat, VertexState,
};

const SHADER: &str = "
@vertex
fn corners(@builtin(vertex_index) i: u32) -> @builtin(position) vec4f {
    let p = vec2f(f32((i << 1u) & 2u), f32(i & 2u));
    return vec4f(p * 2.0 - 1.0, 0.0, 1.0);
}

@fragment
fn nothing() -> @location(0) vec4f {
    return vec4f(0.0);
}
";

/// What takes one screen's picture down.
pub struct Dark {
    pipeline: RenderPipeline,
}

impl Dark {
    /// Ready to draw on a target of `format`.
    pub fn new(device: &Device, format: TextureFormat) -> Dark {
        let shader = device.create_shader_module(ShaderModuleDescriptor {
            label: Some("zenj-dark"),
            source: ShaderSource::Wgsl(Cow::Borrowed(SHADER)),
        });
        let left = BlendComponent {
            src_factor: BlendFactor::Zero,
            dst_factor: BlendFactor::Constant,
            operation: BlendOperation::Add,
        };
        let pipeline = device.create_render_pipeline(&RenderPipelineDescriptor {
            label: Some("zenj-dark"),
            layout: None,
            vertex: VertexState {
                module: &shader,
                entry_point: Some("corners"),
                buffers: &[],
                compilation_options: PipelineCompilationOptions::default(),
            },
            fragment: Some(FragmentState {
                module: &shader,
                entry_point: Some("nothing"),
                targets: &[Some(ColorTargetState {
                    format,
                    blend: Some(BlendState {
                        color: left,
                        alpha: left,
                    }),
                    write_mask: ColorWrites::COLOR,
                })],
                compilation_options: PipelineCompilationOptions::default(),
            }),
            primitive: PrimitiveState::default(),
            depth_stencil: None,
            multisample: MultisampleState::default(),
            cache: None,
            multiview_mask: None,
        });
        Dark { pipeline }
    }

    /// Take what is drawn `down`, `0..=1`; at 0 nothing is done.
    pub fn render(&self, pass: &mut RenderPass<'_>, down: f32) {
        if down <= 0.0 {
            return;
        }
        let left = f64::from((1.0 - down).max(0.0));
        pass.set_pipeline(&self.pipeline);
        pass.set_blend_constant(Color {
            r: left,
            g: left,
            b: left,
            a: 1.0,
        });
        pass.draw(0..3, 0..1);
    }
}
