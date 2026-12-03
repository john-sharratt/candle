//! **A prefix section borrowed cut goes in as a gap of the tokens borrowed, not
//! under its page.**
//!
//! A section whose layers were sealed over different windows is borrowed as
//! their common prefix. Its page describes the sealed window, so pushed beside
//! the cut K/V it would end past the K/V by the tokens the cut lost, and every
//! query of the section ingested behind it would land in a hole the index made
//! and the K/V did not: the repo-map listings behind the system prefix failed
//! on every unit, 5 positions short, until the member cooled down for good.
//! These run the scheduler's prefix indexing on the CPU double.

use super::*;

/// A conversation holding `section` against `stream`, its readable page
/// registered, and a slot bound to it.
fn with_page(
    scheduler: &mut Scheduler,
    section: SectionId,
    stream: StreamId,
    page: &[u8],
) -> SequenceId {
    let conversation = Conversation::new();
    conversation.update(|substrate| {
        substrate.restore_section(
            section,
            stream,
            0,
            Vec::new(),
            Vec::new(),
            Arc::new(Vec::new()),
        )
    });
    let seq = SequenceId(7);
    scheduler
        .slot_conversations
        .insert(seq, conversation.clone());
    scheduler.section_positional.insert(
        stream,
        &conversation,
        Arc::new(StoredPages::new(page.to_vec())),
    );
    seq
}

fn pushed(probe: &RecurrentProbe, seq: SequenceId) -> Vec<Pushed> {
    probe
        .pushed
        .lock()
        .unwrap()
        .get(&seq.0)
        .cloned()
        .unwrap_or_default()
}

#[test]
fn a_prefix_section_borrowed_cut_is_a_gap_of_the_tokens_borrowed() {
    let (mut scheduler, _tx, probe) = make_test_scheduler_recurrent();
    let (section, stream) = (SectionId::new(4), StreamId(14));
    let page = [TOY_PAGE, b"-sealed-over-45"].concat();
    let seq = with_page(&mut scheduler, section, stream, &page);

    // Sealed over 45, borrowed as the 40 every layer agrees on.
    scheduler.push_prefix_section_index(seq, section, Some(stream), 40, Some(45));

    assert_eq!(
        pushed(&probe, seq),
        vec![Pushed::Gap(40)],
        "the index steps over exactly the K/V borrowed, not the page's 45"
    );
}

/// The same section borrowed whole goes in under its page.
#[test]
fn a_prefix_section_borrowed_whole_is_pushed_under_its_page() {
    let (mut scheduler, _tx, probe) = make_test_scheduler_recurrent();
    let (section, stream) = (SectionId::new(5), StreamId(15));
    let page = [TOY_PAGE, b"-sealed-over-45"].concat();
    let seq = with_page(&mut scheduler, section, stream, &page);

    scheduler.push_prefix_section_index(seq, section, Some(stream), 45, None);

    assert_eq!(pushed(&probe, seq), vec![Pushed::Page(page)]);
}
