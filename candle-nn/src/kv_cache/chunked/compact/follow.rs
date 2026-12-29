//! Rewrites, on the card, the band addresses the resident `KvHead` records hold.
//!
//! A record names its bands by absolute address, and every holder of its chunk
//! reads that one record. All of them name one piece, wherever it stands, so one
//! word is right for all of them, and a band that moves is followed by writing it in
//! place: one launch over the record arenas looks each address up in the table of
//! what moved (`kv_record_rebase.cu`). An arena that moves whole is one row of that
//! table, and so is a slot that moves alone; they differ in the bytes a row covers.

use candle::cuda_backend::kernels::simple::kv_record_rebase::{run_kv_record_rebase, REBASE_WORDS};
use candle::cuda_backend::staged::segment;
use candle::{Device, Result};

use super::super::backing::ChunkedKvBacking;

/// The bytes a slot's row covers: a record names a slot by its first byte, so that
/// address alone is the slot's.
pub(super) const SLOT_EXTENT: u64 = 1;

/// The table `run_kv_record_rebase` reads: each `(from, to)` as its address before
/// the move and the difference, ascending by the first.
pub(super) fn rebase_words(moves: impl Iterator<Item = (u64, u64)>) -> Vec<i64> {
    let mut words: Vec<[i64; REBASE_WORDS]> = moves
        .map(|(from, to)| [from as i64, to.wrapping_sub(from) as i64])
        .collect();
    words.sort_unstable_by_key(|w| w[0]);
    words.concat()
}

impl ChunkedKvBacking {
    /// Have every resident record that names a band inside `extent` bytes of a move's
    /// `from` name it at the same distance from its `to`. Enqueued on the device's
    /// stream, behind the copies that put the bytes there.
    ///
    /// Every record arena there is, live slots and free: a record that moved itself is
    /// there twice, and both copies are rewritten.
    pub(super) fn follow_in_records(
        &self,
        moves: impl Iterator<Item = (u64, u64)>,
        extent: u64,
    ) -> Result<()> {
        let Device::Cuda(cuda) = self.device() else {
            return Ok(());
        };
        if !self.records_are_resident() {
            return Ok(());
        }
        let layout = self.record_layout()?;
        let info = self.resolve_arena_info()?;
        let bases: Vec<u64> = self
            .compaction_load(layout.key)?
            .iter()
            .map(|load| info[load.arena_idx].base_ptr)
            .collect();
        let words = rebase_words(moves);
        if bases.is_empty() || words.is_empty() {
            return Ok(());
        }
        let stream = cuda.cuda_stream();
        cuda.with_staged_segments(&[segment(&bases), segment(&words)], |at| {
            candle::set_kernel_breadcrumb("run_kv_record_rebase", file!(), line!());
            // SAFETY: `at` names the two uploaded tables; every base is a live record
            // arena of this geometry, and no launch in flight reads a record.
            unsafe {
                run_kv_record_rebase(
                    at[0] as *const u64,
                    at[1] as *const std::ffi::c_void,
                    bases.len() as i32,
                    (words.len() / REBASE_WORDS) as i32,
                    layout.key.chunks() as i32,
                    layout.key.slot_stride() as i32,
                    extent,
                    layout.n_kv_head as i32,
                    layout.head_dim as i32,
                    layout.n_palette as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
            Ok(())
        })
    }
}

#[cfg(test)]
mod tests {
    use candle::cuda_backend::cudarc::driver::DevicePtr;

    use super::super::super::gpu_test_lock::gpu_serial;
    use super::*;

    /// **The table ascends by the old address**, whatever order the moves were made
    /// in, and a move down is a negative difference.
    #[test]
    fn the_table_ascends_by_where_each_stood() {
        let words = rebase_words([(0x3000, 0x1000), (0x2000, 0x500)].into_iter());
        assert_eq!(words, vec![0x2000, -0x1B00, 0x3000, -0x2000]);
    }

    /// The kernel over two record arenas of three slots, two heads of four bands,
    /// whose addresses cycle over `cases` `(before, after)`: every address is what its
    /// case says after, and every other byte is untouched.
    fn follows(moved: &[(u64, u64)], extent: u64, cases: &[(u64, u64)]) {
        let _gpu = gpu_serial();
        let dev = Device::new_cuda(0).unwrap();
        let Device::Cuda(cuda) = &dev else {
            unreachable!()
        };
        let (heads, head_dim, bands, slots, stride) = (2usize, 128usize, 4usize, 3usize, 512usize);
        let head_sz = head_dim / 2 + bands * 26;
        let arena = |seed: usize, after: bool| -> Vec<u8> {
            let mut bytes: Vec<u8> = (0..slots * stride).map(|i| (i * 31 + seed) as u8).collect();
            for i in 0..slots * heads * bands * 2 {
                let (slot, rest) = (i / (heads * bands * 2), i % (heads * bands * 2));
                let (h, p) = (rest / (bands * 2), rest % (bands * 2));
                let at = slot * stride + h * head_sz + head_dim / 2 + p * 8;
                let (was, is) = cases[(i + seed) % cases.len()];
                let v = if after { is } else { was };
                bytes[at..at + 8].copy_from_slice(&v.to_le_bytes());
            }
            bytes
        };
        let on_device = [0, 3].map(|s| cuda.memcpy_stod(&arena(s, false)).unwrap());
        let stream = cuda.cuda_stream();
        let bases: Vec<u64> = on_device.iter().map(|a| a.device_ptr(&stream).0).collect();
        let words = rebase_words(moved.iter().copied());
        cuda.with_staged_segments(&[segment(&bases), segment(&words)], |at| {
            // SAFETY: two arenas of `slots * stride` bytes and `moved.len()` moves.
            unsafe {
                run_kv_record_rebase(
                    at[0] as *const u64,
                    at[1] as *const std::ffi::c_void,
                    2,
                    moved.len() as i32,
                    slots as i32,
                    stride as i32,
                    extent,
                    heads as i32,
                    head_dim as i32,
                    bands as i32,
                    stream.cu_stream() as *mut std::ffi::c_void,
                );
            }
            Ok(())
        })
        .unwrap();
        for (a, seed) in on_device.iter().zip([0, 3]) {
            assert_eq!(
                cuda.memcpy_dtov(a).unwrap(),
                arena(seed, true),
                "seed {seed}"
            );
        }
    }

    /// **An arena's difference is added to the addresses inside it and to no other**:
    /// one below the first moved arena, the first and last byte of each, one just past
    /// each, and null. The second moves to where the first stood, and what was in it is
    /// followed once.
    #[test]
    fn the_kernel_follows_moved_arenas_and_nothing_else() {
        follows(
            &[(0x5_0000, 0x1_0000), (0x8_0000, 0x5_0000)],
            0x1000,
            &[
                (0x4_FFFF, 0x4_FFFF),
                (0x5_0000, 0x1_0000),
                (0x5_0FFF, 0x1_0FFF),
                (0x5_1000, 0x5_1000),
                (0x8_0000, 0x5_0000),
                (0x8_0FFF, 0x5_0FFF),
                (0x8_1000, 0x8_1000),
                (0, 0),
            ],
        );
    }

    /// **A slot that moved alone is followed and its neighbours are not**: three slots
    /// of one arena go to three places, up as well as down, and the ones between and
    /// beyond them stay.
    #[test]
    fn the_kernel_follows_single_slots() {
        follows(
            &[
                (0x8_0440, 0x1_0000),
                (0x8_0000, 0x9_0880),
                (0x8_0CC0, 0x1_0440),
            ],
            SLOT_EXTENT,
            &[
                (0x8_0000, 0x9_0880),
                (0x8_0440, 0x1_0000),
                (0x8_0880, 0x8_0880),
                (0x8_0CC0, 0x1_0440),
                (0x8_1100, 0x8_1100),
                (0x7_FBC0, 0x7_FBC0),
                (0, 0),
            ],
        );
    }
}
