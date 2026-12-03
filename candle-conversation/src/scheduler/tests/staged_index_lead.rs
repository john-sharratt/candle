//! **A state staged on a fresh slot opens its K/V where its index opens.**
//!
//! A prefix's exported state carries its index's live tail — the rows of the
//! tokens since its last page — restored into an index covering those tokens
//! from zero, on a slot holding no K/V for them. The state pass leaves the
//! same positions empty on the K/V, or the first hole closes those rows into a
//! page and opens the index past the K/V by their count: every file member
//! sealed after a restored one queried a hole 5 positions short. These run the
//! scheduler on the CPU double.

use super::*;

fn staged_with(scheduler: &mut Scheduler, index_tokens: u32) -> usize {
    let seq = scheduler.session.create_sequence().expect("slot");
    let state = SharedState {
        schedule_hash: 0,
        layers: Vec::new().into(),
        aux: ToyIndex {
            tokens: index_tokens,
        }
        .encode()
        .into(),
    };
    scheduler.stage_state(seq, &state).expect("staged");
    seq
}

#[test]
fn a_staged_index_tail_is_left_empty_on_the_kv() {
    let (mut scheduler, _tx, probe) = make_test_scheduler_recurrent();
    let seq = staged_with(&mut scheduler, 5);
    assert_eq!(
        probe.get_pages(seq).indexed(),
        5,
        "the staged tail covers 5"
    );

    scheduler
        .lead_kv_past_staged_index(seq)
        .expect("the K/V leads");

    assert_eq!(
        scheduler.session.sequence_position(seq),
        Some(5),
        "the K/V's next token is read where the index's is"
    );
}

/// A state whose index ended on a page boundary carries no tail and moves
/// nothing.
#[test]
fn a_staged_index_with_no_tail_moves_nothing() {
    let (mut scheduler, _tx, _probe) = make_test_scheduler_recurrent();
    let seq = staged_with(&mut scheduler, 0);
    scheduler
        .lead_kv_past_staged_index(seq)
        .expect("nothing to lead");
    assert_eq!(scheduler.session.sequence_position(seq), Some(0));
}
