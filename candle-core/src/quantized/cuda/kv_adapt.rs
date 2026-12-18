//! The reading adapter's V convert (`docs/kv_reading_adapter.md` §3.3).
//!
//! A palette-4 conversion of the value side alone, each staged chunk
//! multiplied through `I + B·A` of its KV head before it is encoded:
//! `v' = v + B·(A·v)`, over the head's logical dims. The descriptors are the
//! convert's own ([`PalHeadDesc`]), one per `(chunk, head)` job: a placed
//! section's V read from its stored bands and written, adapted, into bands of
//! the same formats, palette maps and outer scales that a reader's slot owns.
//! Its K fields name the stored K and are neither read nor written.

use super::super::pinned_staging::Generation;
use super::kv_palette::{stage_palette4_descs, Palette4ConvertLayout};
use super::*;
use candle_kernels::simple::quantized::run_palette4_adapt_v;

/// The widest adapter the kernel applies: its per-token rows `A·v` are
/// staged in shared memory, 32 tokens × this many floats.
pub const ADAPTER_MAX_RANK: usize = 64;

/// The floats one layer's adapter holds for `n_kv_head` heads of `head_dim`
/// at `rank`: per head, A (`rank × head_dim`) then B (`head_dim × rank`).
pub fn adapter_len(n_kv_head: usize, head_dim: usize, rank: usize) -> usize {
    n_kv_head * 2 * rank * head_dim
}

/// Convert `descs`' value side — `num_jobs × num_kv_heads` of them, each one
/// chunk — through `adapter`, laid out as [`adapter_len`] says, at `rank`.
/// One launch for every job; the upload and the launch are ordered on
/// `stream`, and `adapter` is read by the launch alone.
#[allow(clippy::too_many_arguments)]
pub fn palette4_adapt_v_buffered(
    head_dim: usize,
    descs: &[PalHeadDesc],
    num_kv_heads: usize,
    num_jobs: usize,
    adapter: &CudaSlice<f32>,
    rank: usize,
    generation: &Generation,
    stream: &Arc<CudaStream>,
) -> Result<()> {
    if num_kv_heads == 0 || num_jobs == 0 {
        return Ok(());
    }
    if !(1..=ADAPTER_MAX_RANK).contains(&rank) {
        crate::bail!("palette4_adapt_v_buffered: rank {rank} is outside 1..={ADAPTER_MAX_RANK}");
    }
    let want = adapter_len(num_kv_heads, head_dim, rank);
    if adapter.len() != want {
        crate::bail!(
            "palette4_adapt_v_buffered: an adapter of {} floats, {num_kv_heads} heads of \
             {head_dim} at rank {rank} take {want}",
            adapter.len()
        );
    }
    let staged = stage_palette4_descs(head_dim, descs, num_kv_heads, num_jobs, 1, generation)?;
    let layout = Palette4ConvertLayout::new(head_dim, num_jobs * num_kv_heads);
    let base = staged.dev_ptr();
    let ranges = (base + layout.ranges_off() as u64) as *const i32;
    let (adapter_ptr, _guard) = adapter.device_ptr(stream);
    crate::set_kernel_breadcrumb("run_palette4_adapt_v", file!(), line!());
    // SAFETY: `staged` holds `layout.n` records and windows, uploaded on
    // `stream` ahead of this launch and dropped stream-ordered after it;
    // `adapter` holds `want` floats, checked above; every band a record names
    // is a live band of its format, the destinations the caller's own.
    let rc = unsafe {
        run_palette4_adapt_v(
            base as *const u8,
            ranges,
            layout.n as i32,
            num_kv_heads as i32,
            num_jobs as i32,
            1,
            head_dim as i32,
            adapter_ptr as *const f32,
            rank as i32,
            stream.cu_stream() as *mut _,
        )
    };
    if rc != 0 {
        crate::bail!("run_palette4_adapt_v: the launch was refused ({rc})");
    }
    Ok(())
}
