//! A section retired and sealed again in one process: the retire ends the
//! generations it names and no later one, whoever sealed them, and the earlier
//! seal's entry neither outlives its name nor writes over the later one.

use super::tests_timeline_meta::tests::minimal_sealed_layer;
use super::*;
use crate::files::files_owner;
use crate::persistence::streams::{ContentAddress, SectionDecl};

const STREAM: StreamId = StreamId(700);
const NAME: &str = "candle/a.rs@aa#1-9";
const STREAM_NAME: &str = "shared/files/candle/a.rs@aa#1-9";

fn id(origin: u64, oseq: u64, epoch: u64) -> RecordIdentity {
    RecordIdentity {
        origin,
        oseq,
        gen: 0,
        epoch,
        hlc: oseq,
    }
}

fn stamped(writer: u64, oseq: u64) -> StandingGeneration {
    StandingGeneration::Stamped(SectionGeneration { writer, oseq })
}

/// Declare [`STREAM`] a member's as `origin`'s record `oseq`, which starts a
/// generation, and commit it one chunk-less value.
fn declare(sub: &mut Substrate, origin: u64, oseq: u64) {
    sub.apply_stream_decl(
        STREAM,
        StreamDecl::PromptSection(SectionDecl {
            address: ContentAddress::default(),
            debug_name: STREAM_NAME.to_string(),
        }),
        id(origin, oseq, 0),
    );
    sub.apply_commit_through(STREAM, 0, id(origin, oseq + 1, oseq));
}

/// A member sealed on [`STREAM`], hot, under an id of its own.
fn seal(sub: &mut Substrate) -> (SectionId, ResidenceIndex) {
    let section = sub.allocate_owned_section().unwrap();
    let r = sub.set_section_full(
        section,
        STREAM,
        10,
        vec![minimal_sealed_layer()],
        Arc::new(vec![1u32]),
    );
    (section, r)
}

/// **Retiring a stream already retired ends nothing more.** The second call
/// finds no generation standing: it names none, and leaves no unstamped mark
/// for every rewrite to carry.
#[test]
fn a_second_retire_ends_nothing() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    assert_eq!(sub.retire_section_generation(STREAM), vec![stamped(7, 10)]);
    assert_eq!(sub.retire_section_generation(STREAM), vec![]);
    assert_eq!(sub.ended_unstamped_sections().count(), 0);
    assert_eq!(sub.ended_section_generations().count(), 1);
}

/// **A stream declared before identities is still retired**, once, by the
/// unstamped mark its declaration can lift.
#[test]
fn an_unstamped_generation_is_retired_once() {
    let mut sub = Substrate::new();
    sub.apply_stream_decl(
        STREAM,
        StreamDecl::PromptSection(SectionDecl {
            address: ContentAddress::default(),
            debug_name: STREAM_NAME.to_string(),
        }),
        RecordIdentity::NONE,
    );
    assert_eq!(
        sub.retire_section_generation(STREAM),
        vec![StandingGeneration::Unstamped]
    );
    assert!(sub.is_section_tombstoned(STREAM));
    assert_eq!(sub.retire_section_generation(STREAM), vec![]);
}

/// **A retire ends every member's generation**: two members sealed the
/// section, and with only the later ended the stream resolved to the earlier
/// seal, which the next seal restored instead of prefilling.
#[test]
fn a_retire_ends_every_writers_generation() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    declare(&mut sub, 9, 20);
    assert_eq!(
        sub.section_generations(STREAM),
        vec![stamped(7, 10), stamped(9, 20)]
    );
    assert_eq!(
        sub.retire_section_generation(STREAM),
        vec![stamped(7, 10), stamped(9, 20)]
    );
    assert!(sub.is_section_tombstoned(STREAM));
    assert!(sub.stream_of(STREAM).is_none(), "nothing is left to read");
}

/// **A retire decided before a new seal leaves the new seal standing.**
#[test]
fn a_retire_of_what_was_seen_leaves_a_later_seal() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    let seen = sub.section_generations(STREAM);
    sub.retire_section_generation(STREAM);
    declare(&mut sub, 7, 30);
    assert_eq!(sub.retire_section_generations(STREAM, &seen), vec![]);
    assert_eq!(sub.section_generations(STREAM), vec![stamped(7, 30)]);
    assert!(!sub.is_section_tombstoned(STREAM));
}

/// **A copy names the generation it was sealed in, while that stands**: the
/// first seal's copy names none once its section is sealed again, so a fault
/// found in it ends nothing.
#[test]
fn a_copy_names_its_own_generation_while_it_stands() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    let (old, _) = seal(&mut sub);
    assert_eq!(sub.section_sealed_in(old), Some((STREAM, stamped(7, 10))));
    sub.retire_section_generation(STREAM);
    assert_eq!(sub.section_sealed_in(old), None);
    declare(&mut sub, 7, 30);
    let (new, _) = seal(&mut sub);
    assert_eq!(sub.section_sealed_in(old), None);
    assert_eq!(sub.section_sealed_in(new), Some((STREAM, stamped(7, 30))));
}

/// **A retired copy is not written over the seal that replaced it.** The first
/// seal, never yet written, waits on its write until its section is sealed
/// again; from then on only the second does.
#[test]
fn a_replaced_copy_is_not_written_under_the_new_generation() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    let (_, old) = seal(&mut sub);
    assert_eq!(sub.pending_section_cold_count(), 1);
    sub.retire_section_generation(STREAM);
    declare(&mut sub, 7, 30);
    let (_, new) = seal(&mut sub);
    let pending: Vec<ResidenceIndex> = sub
        .snapshot_pending_section_cold()
        .into_iter()
        .map(|(r, _, _)| r)
        .collect();
    assert_eq!(pending, vec![new]);
    assert_ne!(old, new);
    assert_eq!(sub.pending_section_cold_count(), 1);
}

/// **A member sealed again takes its name's earlier entry with it**: the
/// entry, its tokens and its resident K/V go, the stream and the new copy stay.
#[test]
fn a_member_named_again_releases_the_copy_it_replaces() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    let (old, old_r) = seal(&mut sub);
    assert_eq!(sub.register_member(NAME, old), None);
    sub.install_warm(old_r, vec![minimal_sealed_layer()]);
    let (new, new_r) = seal(&mut sub);
    assert_eq!(sub.section_token_total, 20);

    assert_eq!(sub.register_member(NAME, new), Some(old));
    assert_eq!(sub.owned_section_named(files_owner(), NAME), Some(new));
    assert_eq!(sub.section_stream(old), None);
    assert_eq!(sub.section_token_total, 10);
    assert!(!sub.residence(old_r).has_hot() && !sub.residence(old_r).has_warm());
    assert!(sub.residence(new_r).has_hot());
    assert_eq!(sub.section_generations(STREAM), vec![stamped(7, 10)]);

    assert_eq!(
        sub.register_member(NAME, new),
        None,
        "named as it is already"
    );
    assert!(sub.residence(new_r).has_hot());
}

/// **A shared section stays every reader's between its retire and its next
/// seal**: one reader leaving then ends nothing, and another's resident copy
/// stays.
#[test]
fn a_reader_leaving_a_retired_shared_section_ends_nothing() {
    let mut sub = Substrate::new();
    let (one, two) = (
        TimelineId::from_raw(1).unwrap(),
        TimelineId::from_raw(2).unwrap(),
    );
    declare(&mut sub, 7, 10);
    let (a, _) = seal(&mut sub);
    let (b, rb) = seal(&mut sub);
    sub.register_owned_section(one, "a", a);
    sub.register_owned_section(two, "b", b);
    sub.retire_section_generation(STREAM);

    assert_eq!(sub.release_owned_section(one, a), None);
    assert!(sub.residence(rb).has_hot(), "the other reader reads on");
    assert_eq!(sub.ended_unstamped_sections().count(), 0);
}

/// **A quantize that finds another copy than it read still ends**: the copy
/// the residence holds is kept, and waits on its write like any other.
#[test]
fn a_refused_quantize_leaves_the_copy_to_be_written() {
    let mut sub = Substrate::new();
    declare(&mut sub, 7, 10);
    let (_, r) = seal(&mut sub);
    sub.mark_section_pending_quantize(r);
    let read = sub.residence(r).hot().unwrap();
    sub.install_hot(r, vec![minimal_sealed_layer()]);
    assert_eq!(sub.pending_section_cold_count(), 0);

    assert!(!sub.settle_section_quantize(r, &read, vec![minimal_sealed_layer()]));
    assert!(!sub.residence(r).has_flag(PENDING_QUANTIZE));
    assert_eq!(sub.pending_section_cold_count(), 1);
}
