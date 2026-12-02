//! The version-2 signature capture (`docs/provenance_selection_v2.md` §9.1):
//! which layers are signed and how, and the launch that reads a block's
//! signature layer parts from its R16 Q.
//!
//! A model's signature parameters live above this crate; the session hands
//! down only what the kernel reads — each layer's place table, the level
//! layout and the threshold — as a [`SigCapture`]. The gap uses it to save the
//! parts of a block it is about to convert, and the seal and the probe use it
//! to read the parts of a block still R16.

#[cfg(feature = "cuda")]
use candle::cuda_backend::kernels::simple::prov_sig_layer::PART_BYTES;
#[cfg(feature = "cuda")]
use candle::cuda_backend::staged::segment;
#[cfg(feature = "cuda")]
use candle::{Device, Result};

#[cfg(feature = "cuda")]
use super::backing::ChunkedKvBacking;
use super::types::{CHUNK_SIZE, SIG_PART_BYTES};
#[cfg(feature = "cuda")]
use crate::kv_cache::arena_table::N_PALETTE;

/// What the capture kernel reads of a model's signature parameters.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SigCapture {
    /// For each backing (capture) layer, the place table its parts are taken
    /// with, or `None` for a layer that is not signed.
    pub table_of: Vec<Option<u8>>,
    /// The place tables, `[table][dim]`: a dim's place in that layer's
    /// importance order.
    pub places: Vec<u16>,
    /// KV heads a layer.
    pub n_kv_head: usize,
    /// Dims a head.
    pub head_dim: usize,
    /// The level layout's rotary pairs.
    pub pairs: usize,
    /// The level layout's singles.
    pub singles: usize,
    /// The level threshold in quarters of the layer's mean |q|.
    pub tau_q: i32,
}

impl SigCapture {
    /// The place table backing layer `layer` is signed with, or `None`.
    pub fn table(&self, layer: usize) -> Option<u8> {
        self.table_of.get(layer).copied().flatten()
    }

    /// The signed backing layers, ascending.
    pub fn signed_layers(&self) -> Vec<usize> {
        (0..self.table_of.len())
            .filter(|&l| self.table_of[l].is_some())
            .collect()
    }

    /// Bytes of one block's parts on one layer.
    pub const fn block_bytes() -> usize {
        CHUNK_SIZE * SIG_PART_BYTES
    }
}

// The parts this crate lays out are the ones the kernel writes.
#[cfg(feature = "cuda")]
const _: () = assert!(SIG_PART_BYTES == PART_BYTES);

#[cfg(feature = "cuda")]
impl ChunkedKvBacking {
    /// Every job's signature layer parts, `[job][slot]` of [`SIG_PART_BYTES`]:
    /// one launch over `q_ptrs` (`[job][head][palette]` R16 band addresses)
    /// with each job's place table in `job_table`, one upload, one readback.
    /// Every backing of a session shares one device, so any can launch for a
    /// scope's every layer. Empty when there are no jobs.
    pub fn run_prov_sig_layer(
        &self,
        cap: &SigCapture,
        q_ptrs: &[i64],
        job_table: &[u8],
    ) -> Result<Vec<u8>> {
        use candle::cuda_backend::cudarc::driver::result::memcpy_dtoh_async;
        use candle::cuda_backend::kernels::simple::prov_sig_layer::run_prov_sig_layer;

        let Device::Cuda(cuda_dev) = &self.inner.device else {
            candle::bail!("signature capture: the kernel runs on a CUDA device");
        };
        let n_jobs = job_table.len();
        if n_jobs == 0 {
            return Ok(Vec::new());
        }
        let bands = cap.n_kv_head * N_PALETTE;
        if q_ptrs.len() != n_jobs * bands {
            candle::bail!(
                "signature capture: {} band addresses for {n_jobs} jobs of {bands}",
                q_ptrs.len()
            );
        }
        let out_len = n_jobs * SigCapture::block_bytes();
        let mut out = vec![0u8; out_len];
        let stream = cuda_dev.cuda_stream();
        let mut declined = 0;
        cuda_dev.with_synced_upload(
            &stream,
            &[segment(q_ptrs), segment(&cap.places), job_table],
            out_len,
            |at, room| {
                candle::set_kernel_breadcrumb("run_prov_sig_layer", file!(), line!());
                // SAFETY: `at` holds the uploaded addresses, place tables and
                // job tables, and `room` the parts' space, all held until this
                // returns; the kernel writes every byte of every job's parts,
                // and the readback is ordered behind it and waited for.
                unsafe {
                    declined = run_prov_sig_layer(
                        at[0] as *const i64,
                        at[1] as *const u16,
                        at[2] as *const u8,
                        room as *mut std::ffi::c_void,
                        n_jobs as i32,
                        cap.n_kv_head as i32,
                        N_PALETTE as i32,
                        cap.head_dim as i32,
                        cap.pairs as i32,
                        cap.singles as i32,
                        cap.tau_q,
                        stream.cu_stream() as *mut _,
                    );
                    if declined == 0 {
                        memcpy_dtoh_async(&mut out, room, stream.cu_stream())
                            .map_err(candle::Error::wrap)?;
                    }
                }
                stream.synchronize().map_err(candle::Error::wrap)
            },
        )?;
        if declined != 0 {
            candle::bail!(
                "signature capture: the kernel holds no geometry of {} heads × {} dims",
                cap.n_kv_head,
                cap.head_dim
            );
        }
        Ok(out)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cap() -> SigCapture {
        SigCapture {
            table_of: vec![None, Some(0), None, Some(1), Some(2)],
            places: vec![0; 3 * 256],
            n_kv_head: 2,
            head_dim: 256,
            pairs: 32,
            singles: 64,
            tau_q: 6,
        }
    }

    /// **A layer's table is its own, and the signed layers are the ones with
    /// a table**; a layer past the stack has none.
    #[test]
    fn the_signed_layers_are_the_ones_with_a_table() {
        let c = cap();
        assert_eq!(c.table(1), Some(0));
        assert_eq!(c.table(0), None);
        assert_eq!(c.table(9), None);
        assert_eq!(c.signed_layers(), vec![1, 3, 4]);
        assert_eq!(SigCapture::block_bytes(), 32 * 88);
    }
}
