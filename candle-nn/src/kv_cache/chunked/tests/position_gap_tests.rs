//! Holes in a slot's position space (`sequence_ops::position_gap`): each chunk's
//! RoPE base, the position frontier and the token count, against exact values.

use candle::{DType, Device};

use crate::kv_cache::chunked::ChunkedKvBacking;

fn backing() -> ChunkedKvBacking {
    ChunkedKvBacking::new(2, 1, 32, DType::BF16, &Device::Cpu, 256).unwrap()
}

/// Every chunk's RoPE base, as the decode serialiser derives it.
fn rope_bases(backing: &ChunkedKvBacking, slot: usize) -> Vec<i32> {
    let state = backing.state.read().expect("lock");
    let seq = state.sequences[slot].as_ref().expect("slot");
    (0..seq.block_count()).map(|b| seq.rope_pos(b)).collect()
}

/// Every chunk's `(lead, usage)`.
fn shape(backing: &ChunkedKvBacking, slot: usize) -> Vec<(u32, u32)> {
    let state = backing.state.read().expect("lock");
    let seq = state.sequences[slot].as_ref().expect("slot");
    seq.chunks_slice()
        .iter()
        .map(|c| (c.lead, c.usage))
        .collect()
}

/// **A hole on an empty slot is pending until a chunk takes it.**
#[test]
fn a_hole_on_an_empty_slot_waits_for_the_first_chunk() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.push_position_gap(0, 10).unwrap();
    assert_eq!(b.lead_total(0).unwrap(), 10);
    assert_eq!(b.position_frontier(0).unwrap(), 10);
    b.reserve_glue_gap_chunk(0, 5).unwrap();
    // The 5-token chunk takes the hole: it is read at 10..15; the empty
    // writer after it starts at 15.
    assert_eq!(shape(&b, 0), vec![(10, 5), (0, 0)]);
    assert_eq!(rope_bases(&b, 0), vec![10, 15]);
    assert_eq!(b.position_frontier(0).unwrap(), 15);
    assert_eq!(b.lead_total(0).unwrap(), 10);
}

/// **A hole after tokens closes the tail and opens a writer behind the hole.**
#[test]
fn a_hole_after_tokens_opens_a_writer_behind_it() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.reserve_glue_gap_chunk(0, 3).unwrap(); // [0, 3), then an empty writer
    b.reserve_glue_gap_chunk(0, 4).unwrap(); // [3, 7), then an empty writer
    b.push_position_gap(0, 100).unwrap();
    // The empty writer tail takes the hole as it stands.
    assert_eq!(shape(&b, 0), vec![(0, 3), (0, 0), (0, 4), (100, 0)]);
    assert_eq!(rope_bases(&b, 0), vec![0, 3, 3, 107]);
    assert_eq!(b.position_frontier(0).unwrap(), 107);
    b.reserve_glue_gap_chunk(0, 2).unwrap(); // [107, 109)
    assert_eq!(
        shape(&b, 0),
        vec![(0, 3), (0, 0), (0, 4), (100, 0), (0, 2), (0, 0)]
    );
    assert_eq!(rope_bases(&b, 0), vec![0, 3, 3, 107, 107, 109]);
    assert_eq!(b.position_frontier(0).unwrap(), 109);
    assert_eq!(b.lead_total(0).unwrap(), 100);
}

/// **Holes add up, and a truncate drops the hole pending after the old tail.**
#[test]
fn holes_add_up_and_a_truncate_drops_the_pending_one() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.push_position_gap(0, 7).unwrap();
    b.push_position_gap(0, 9).unwrap();
    assert_eq!(b.position_frontier(0).unwrap(), 16);
    {
        let mut state = b.state.write().expect("lock");
        state.sequences[0]
            .as_mut()
            .expect("slot")
            .truncate_chunks(0);
    }
    // Nothing to truncate: the pending hole stands.
    assert_eq!(b.position_frontier(0).unwrap(), 16);
    b.reserve_glue_gap_chunk(0, 1).unwrap();
    assert_eq!(rope_bases(&b, 0), vec![16, 17]);
    {
        let mut state = b.state.write().expect("lock");
        let seq = state.sequences[0].as_mut().expect("slot");
        seq.push_lead(4); // the empty writer takes it: [17 + 4)
        seq.truncate_chunks(1);
    }
    assert_eq!(shape(&b, 0), vec![(16, 1)]);
    assert_eq!(b.position_frontier(0).unwrap(), 17);
}

/// **A slot's holes read back as they are set, and setting them back puts
/// every position where it was**: holes of 100, 20 and 6 on the empty
/// writers at blocks 3, 5 and 7 — a hole after tokens opens one — read;
/// cleared as a rebuilt layer loses them; set back from the read — the same
/// RoPE bases and frontier.
#[test]
fn a_slots_holes_read_back_and_set_back() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.reserve_glue_gap_chunk(0, 3).unwrap();
    b.reserve_glue_gap_chunk(0, 4).unwrap(); // [0, 7)
    b.push_position_gap(0, 100).unwrap();
    b.reserve_glue_gap_chunk(0, 2).unwrap(); // [107, 109)
    b.push_position_gap(0, 20).unwrap();
    b.reserve_glue_gap_chunk(0, 1).unwrap(); // [129, 130)
    b.trim_empty_tail(0).unwrap();
    b.push_position_gap(0, 6).unwrap();
    let bases = rope_bases(&b, 0);
    let read = b.position_leads(0).unwrap();
    assert_eq!(read, (8, vec![(3, 100), (5, 20), (7, 6)], 0));
    let (blocks, leads, pending) = read;
    let zero: Vec<(usize, u32)> = leads.iter().map(|&(blk, _)| (blk, 0)).collect();
    b.set_position_leads(0, blocks, &zero, 0).unwrap();
    assert_eq!(b.position_frontier(0).unwrap(), 10);
    b.set_position_leads(0, blocks, &leads, pending).unwrap();
    assert_eq!(rope_bases(&b, 0), bases);
    assert_eq!(b.position_frontier(0).unwrap(), 136);
    assert!(b.position_leads(9).is_err());
}

/// **Trimming an empty tail keeps its holes pending at the new tail.**
#[test]
fn trimming_an_empty_tail_keeps_its_holes() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.reserve_glue_gap_chunk(0, 3).unwrap(); // [0, 3), then an empty writer
    b.push_position_gap(0, 20).unwrap(); // the empty writer takes it
    b.push_empty_writer_chunk(0).unwrap();
    b.push_position_gap(0, 5).unwrap(); // the second empty writer takes it
    assert_eq!(shape(&b, 0), vec![(0, 3), (20, 0), (5, 0)]);
    assert_eq!(b.position_frontier(0).unwrap(), 28);

    assert_eq!(b.trim_empty_tail(0).unwrap(), 2);
    assert_eq!(shape(&b, 0), vec![(0, 3)]);
    assert_eq!(b.position_frontier(0).unwrap(), 28);
    assert_eq!(b.lead_total(0).unwrap(), 25);

    b.reserve_glue_gap_chunk(0, 4).unwrap();
    assert_eq!(shape(&b, 0), vec![(0, 3), (25, 4), (0, 0)]);
    assert_eq!(rope_bases(&b, 0), vec![0, 28, 32]);
}

/// **The position runs turn a position past a hole into its token.** Two
/// holes — 100 after the first seven tokens, 20 after the next two — and one
/// pending at the tail: each opens a run at the first position past it, and the
/// tokens at 107 and 129 are the 7th and 9th.
#[test]
fn position_runs_open_past_each_hole() {
    let b = backing();
    b.alloc_sequence().unwrap();
    assert_eq!(b.position_runs(0).unwrap(), vec![[0, 0]]);
    b.reserve_glue_gap_chunk(0, 3).unwrap();
    b.reserve_glue_gap_chunk(0, 4).unwrap(); // [0, 7)
    b.push_position_gap(0, 100).unwrap();
    b.reserve_glue_gap_chunk(0, 2).unwrap(); // [107, 109)
    b.push_position_gap(0, 20).unwrap();
    b.reserve_glue_gap_chunk(0, 1).unwrap(); // [129, 130)
    assert_eq!(
        b.position_runs(0).unwrap(),
        vec![[0, 0], [107, 100], [129, 120]]
    );
    // A hole left at the tail opens its run at the frontier.
    {
        let mut state = b.state.write().expect("lock");
        state.sequences[0].as_mut().expect("slot").push_lead(6);
    }
    assert_eq!(b.position_frontier(0).unwrap(), 136);
    assert_eq!(
        b.position_runs(0).unwrap(),
        vec![[0, 0], [107, 100], [129, 120], [136, 126]]
    );
    // An unallocated slot is one run with nothing skipped.
    assert_eq!(b.position_runs(5).unwrap(), vec![[0, 0]]);

    // And back: each token at its position, the next one past the tail's hole.
    let runs = b.position_runs(0).unwrap();
    let at: Vec<usize> = [0, 6, 7, 8, 9, 10]
        .iter()
        .map(|&t| ChunkedKvBacking::token_position(t, &runs))
        .collect();
    assert_eq!(at, vec![0, 6, 107, 108, 129, 136]);
}

/// **No hole, no change: positions are the running token count.**
#[test]
fn without_a_hole_positions_are_the_token_count() {
    let b = backing();
    b.alloc_sequence().unwrap();
    b.reserve_glue_gap_chunk(0, 3).unwrap();
    b.reserve_glue_gap_chunk(0, 7).unwrap();
    assert_eq!(rope_bases(&b, 0), vec![0, 3, 3, 10]);
    assert_eq!(b.position_frontier(0).unwrap(), 10);
    assert_eq!(b.lead_total(0).unwrap(), 0);
}
