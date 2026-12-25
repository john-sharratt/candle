//! **A member whose quantize fails is quantized again, never forgotten.**
//!
//! A member is sealed in its native form and flagged, and the persistence
//! thread leaves a flagged section alone until its quantize has run. Dropped
//! from the queue by one failed launch, a member kept the flag with nothing
//! left to lift it: its chunks were never written, search never found it, and
//! it was gone at the next start. The CPU double has no device to quantize on,
//! so every drain here fails the way a refused launch does.

use super::*;
use crate::files::member_stream_name;
use crate::persistence::content_hash::ContentHash;
use crate::persistence::streams::ContentAddress;
use crate::substrate::residence::PENDING_QUANTIZE;

/// A member sealed into `conversation` and queued as its seal queues it, its
/// K/V native when `hot`.
fn seal_member(
    scheduler: &mut Scheduler,
    conversation: &Conversation,
    n: u64,
    hot: bool,
) -> SectionId {
    let address = ContentAddress {
        prefix_hash: ContentHash { lo: 1, hi: 0 },
        section_hash: ContentHash { lo: n, hi: 0 },
    };
    let stream = conversation
        .declare_section_stream(
            address,
            &member_stream_name(&format!("candle/{n}.rs@b#1-9")),
        )
        .unwrap();
    let src = scheduler.session.create_sequence().expect("scratch slot");
    let sealed = match hot {
        true => scheduler
            .session
            .snapshot_sequence_per_layer(src)
            .expect("snapshot"),
        false => Vec::new(),
    };
    let section = conversation.allocate_owned_section().unwrap();
    conversation.update(|s| {
        let r = s.set_section_full(section, stream, 9, sealed.clone(), Arc::new(vec![0; 9]));
        s.mark_section_pending_quantize(r);
    });
    scheduler
        .pending_section_quantize
        .push(PendingSectionQuantize {
            substrate: conversation.substrate_ref(),
            section_id: section,
            seal: SectionSeal::Member { level: 2 },
        });
    section
}

fn owed(scheduler: &Scheduler) -> Vec<SectionId> {
    let mut ids: Vec<SectionId> = scheduler
        .pending_section_quantize
        .iter()
        .map(|p| p.section_id)
        .collect();
    ids.sort_unstable_by_key(|s| s.raw());
    ids
}

/// The failed drain leaves both members owed, and the next seal's drain, and
/// a turn's, leave them owed again while the card refuses.
#[test]
fn a_member_whose_quantize_failed_stays_owed() {
    let (mut scheduler, _tx) = make_test_scheduler();
    let conversation = Conversation::new();
    let a = seal_member(&mut scheduler, &conversation, 1, true);
    let b = seal_member(&mut scheduler, &conversation, 2, true);

    scheduler.quantize_shared_at_seal(&[(conversation.clone(), a), (conversation.clone(), b)]);
    assert_eq!(owed(&scheduler), vec![a, b]);
    assert_eq!(
        conversation.read().pending_section_cold_count(),
        0,
        "nothing writes the native form while its quantize is owed"
    );

    let c = seal_member(&mut scheduler, &conversation, 3, true);
    scheduler.quantize_shared_at_seal(&[(conversation.clone(), c)]);
    assert_eq!(owed(&scheduler), vec![a, b, c]);

    assert!(scheduler.quantize_pending_sections(&conversation).is_err());
    assert_eq!(owed(&scheduler), vec![a, b, c]);
}

/// A member with no hot copy has nothing to quantize: it leaves the queue with
/// its flag, and one released since leaves it too.
#[test]
fn a_member_with_nothing_to_quantize_is_owed_nothing() {
    let (mut scheduler, _tx) = make_test_scheduler();
    let conversation = Conversation::new();
    let cold = seal_member(&mut scheduler, &conversation, 1, false);
    let gone = seal_member(&mut scheduler, &conversation, 2, true);
    conversation.release_member(gone);

    scheduler
        .quantize_shared_at_seal(&[(conversation.clone(), cold), (conversation.clone(), gone)]);

    assert_eq!(owed(&scheduler), vec![]);
    let view = conversation.read();
    let residence = view.section_residence(cold).unwrap();
    assert!(!view.residence(residence).has_flag(PENDING_QUANTIZE));
}
