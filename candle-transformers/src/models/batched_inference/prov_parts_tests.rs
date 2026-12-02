//! A scope's signature layer parts: a block read from its R16 Q takes the
//! capture kernel's parts, a block the gap converted takes the parts it
//! saved, and both land in the one table-major order the seal reads.

use std::sync::Arc;

use candle_nn::kv_cache::{ProvSource, SigCapture, CHUNK_SIZE, SIG_PART_BYTES};

use super::{lay_out_sig_parts, ProvSigParts};

/// One block's parts, every byte `tag`.
fn block(tag: u8) -> Vec<u8> {
    vec![tag; SigCapture::block_bytes()]
}

fn q() -> ProvSource {
    ProvSource::Q(vec![0])
}

fn signed(tag: u8) -> ProvSource {
    ProvSource::Signed(Arc::new(block(tag)))
}

/// **Read and saved blocks interleave in table, then block, order.**
#[test]
fn read_and_saved_blocks_interleave_in_table_then_block_order() {
    // Two signed layers of three blocks; the middle block of each was
    // converted.
    let layers = vec![vec![q(), signed(50), q()], vec![q(), signed(70), q()]];
    // The kernel's output: every Q block's parts, table by table.
    let read: Vec<u8> = [10, 20, 30, 40].into_iter().flat_map(block).collect();
    let got = lay_out_sig_parts(&layers, &read).unwrap();
    let want: Vec<u8> = [10, 50, 20, 30, 70, 40]
        .into_iter()
        .flat_map(block)
        .collect();
    assert_eq!(got, want);
}

/// **A scope wholly converted needs no kernel.**
#[test]
fn a_scope_wholly_converted_needs_no_kernel() {
    let layers = vec![vec![signed(1), signed(2)]];
    let got = lay_out_sig_parts(&layers, &[]).unwrap();
    assert_eq!(got, [block(1), block(2)].concat());
}

/// **A kernel output that is not the Q blocks' parts is refused**: a block
/// short, a block over, or not whole blocks.
#[test]
fn a_kernel_output_not_the_q_blocks_parts_is_refused() {
    let layers = vec![vec![q(), q()]];
    assert!(lay_out_sig_parts(&layers, &block(0)).is_none());
    let three: Vec<u8> = [0, 1, 2].into_iter().flat_map(block).collect();
    assert!(lay_out_sig_parts(&layers, &three).is_none());
    assert!(lay_out_sig_parts(&layers, &vec![0; SigCapture::block_bytes() * 2 + 1]).is_none());
}

/// **Saved parts of another size are refused.**
#[test]
fn saved_parts_of_another_size_are_refused() {
    let short = ProvSource::Signed(Arc::new(vec![0; SigCapture::block_bytes() - 1]));
    assert!(lay_out_sig_parts(&[vec![short]], &[]).is_none());
}

/// **A part is addressed by table, block and slot**, table-major.
#[test]
fn a_part_is_addressed_by_table_block_and_slot() {
    let mut parts = vec![0u8; 2 * 3 * CHUNK_SIZE * SIG_PART_BYTES];
    let at = ((3 + 2) * CHUNK_SIZE + 7) * SIG_PART_BYTES;
    parts[at] = 9;
    parts[at + SIG_PART_BYTES - 1] = 8;
    let p = ProvSigParts {
        parts,
        block_indices: vec![4, 5, 6],
        n_tables: 2,
    };
    let part = p.part(1, 2, 7);
    assert_eq!(part.len(), SIG_PART_BYTES);
    assert_eq!((part[0], part[SIG_PART_BYTES - 1]), (9, 8));
}
