//! The black before a drop (`docs/zenj.md` §8) drawn over a white picture on
//! this machine's GPU, and read back. By hand:
//!
//! `cargo test --test dark -- --ignored`

use wgpu::{
    BufferDescriptor, BufferUsages, Color, CommandEncoderDescriptor, DeviceDescriptor, Extent3d,
    Instance, InstanceDescriptor, LoadOp, MapMode, Operations, PollType, RenderPassColorAttachment,
    RenderPassDescriptor, RequestAdapterOptions, StoreOp, TexelCopyBufferInfo,
    TexelCopyBufferLayout, TextureDescriptor, TextureDimension, TextureFormat, TextureUsages,
    TextureViewDescriptor,
};
use zenj::screens::dark::Dark;

const SIDE: u32 = 64;

/// **At 0 the picture is as it was, halfway half its light is left, and at 1
/// it is black.**
#[test]
#[ignore = "wants a GPU"]
fn the_picture_goes_down_to_black() {
    let instance = Instance::new(InstanceDescriptor::new_without_display_handle());
    let adapter =
        pollster::block_on(instance.request_adapter(&RequestAdapterOptions::default())).unwrap();
    let (device, queue) =
        pollster::block_on(adapter.request_device(&DeviceDescriptor::default())).unwrap();
    let format = TextureFormat::Bgra8UnormSrgb;
    let size = Extent3d {
        width: SIDE,
        height: SIDE,
        depth_or_array_layers: 1,
    };
    let target = device.create_texture(&TextureDescriptor {
        label: None,
        size,
        mip_level_count: 1,
        sample_count: 1,
        dimension: TextureDimension::D2,
        format,
        usage: TextureUsages::RENDER_ATTACHMENT | TextureUsages::COPY_SRC,
        view_formats: &[],
    });
    let buffer = device.create_buffer(&BufferDescriptor {
        label: None,
        size: u64::from(SIDE * SIDE * 4),
        usage: BufferUsages::COPY_DST | BufferUsages::MAP_READ,
        mapped_at_creation: false,
    });
    let dark = Dark::new(&device, format);
    let view = target.create_view(&TextureViewDescriptor::default());
    let seen = |down: f32| -> Vec<[u8; 4]> {
        let mut enc = device.create_command_encoder(&CommandEncoderDescriptor::default());
        {
            let mut pass = enc.begin_render_pass(&RenderPassDescriptor {
                color_attachments: &[Some(RenderPassColorAttachment {
                    view: &view,
                    depth_slice: None,
                    resolve_target: None,
                    ops: Operations {
                        load: LoadOp::Clear(Color::WHITE),
                        store: StoreOp::Store,
                    },
                })],
                ..RenderPassDescriptor::default()
            });
            dark.render(&mut pass, down);
        }
        enc.copy_texture_to_buffer(
            target.as_image_copy(),
            TexelCopyBufferInfo {
                buffer: &buffer,
                layout: TexelCopyBufferLayout {
                    offset: 0,
                    bytes_per_row: Some(SIDE * 4),
                    rows_per_image: None,
                },
            },
            size,
        );
        queue.submit(Some(enc.finish()));
        buffer.slice(..).map_async(MapMode::Read, |r| r.unwrap());
        device.poll(PollType::wait_indefinitely()).unwrap();
        let out = {
            let bytes = buffer.slice(..).get_mapped_range().unwrap();
            bytes.as_chunks::<4>().0.to_vec()
        };
        buffer.unmap();
        out
    };
    // Half the light is 188 of 255 as sRGB writes it.
    for (down, is) in [(0.0, 255), (0.5, 188), (1.0, 0)] {
        let got = seen(down);
        assert!(
            got.iter().all(|p| *p == [is, is, is, 255]),
            "{down}: {:?}",
            got[0]
        );
    }
}
