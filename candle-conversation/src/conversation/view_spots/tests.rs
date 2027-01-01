//! Holding, sharing and letting go of view spots, against a scheduler that
//! answers a spot's prefill when the test says so.

use std::sync::{Arc, Mutex};
use std::time::Duration;

use flume::Receiver;

use super::*;
use crate::handle::SealResult;
use crate::persistence::content_hash::section_stream_id;
use crate::persistence::streams::StreamId;
use crate::sequence_handle::SequenceId;

/// A store over a fresh substrate holding one prompt section, and the requests
/// it sends.
struct Bench {
    spots: ViewSpots,
    substrate: Conversation,
    frames: Arc<Mutex<PlainPromptFrames>>,
    requests: Receiver<SchedulerRequest>,
}

const PROMPT: u32 = 900;

fn bench() -> Bench {
    let substrate = Conversation::new();
    substrate.update(|s| {
        s.restore_section(
            SectionId::new(PROMPT),
            StreamId(u64::from(PROMPT)),
            2,
            Vec::new(),
            Vec::new(),
            Arc::new(vec![9_101, 9_102]),
        )
    });
    let (tx, requests) = flume::unbounded();
    let frames = Arc::new(Mutex::new(PlainPromptFrames::default()));
    Bench {
        spots: ViewSpots::new(tx, substrate.clone(), Arc::clone(&frames)),
        substrate,
        frames,
        requests,
    }
}

fn spec(text: &[u32], behind: Vec<PrefixItem>) -> SpotSpec {
    SpotSpec {
        name: "ground/0".into(),
        tokens: TokenBuffer::from(text),
        recurrence: Vec::new(),
        behind,
        level: 2,
        band: DecodePriority::High,
        knot: None,
    }
}

fn prompt() -> Vec<PrefixItem> {
    vec![PrefixItem::Section(SectionId::new(PROMPT))]
}

/// One request the store sent, in the order it was sent.
fn next(bench: &Bench) -> SchedulerRequest {
    bench
        .requests
        .recv_timeout(Duration::from_secs(10))
        .expect("a request")
}

/// Answer the prefill of one spot with `outcome`, returning the section and
/// what it was sealed behind.
fn seal_next(
    bench: &Bench,
    outcome: Result<(), &'static str>,
) -> (SectionId, Vec<PrefixItem>, String) {
    let SchedulerRequest::NewSequence { response_tx, .. } = next(bench) else {
        panic!("a prefill opens with a slot");
    };
    response_tx.send(Ok(SequenceId(41))).unwrap();
    let SchedulerRequest::IngestSection {
        section_id,
        prefix,
        tokens,
        address,
        debug_name,
        continued,
        response_tx,
        ..
    } = next(bench)
    else {
        panic!("then its ingest");
    };
    assert!(
        !continued,
        "a spot drops the state it ends on, so none is read back"
    );
    if outcome.is_ok() {
        bench.substrate.update(|s| {
            s.set_section_full(
                section_id,
                section_stream_id(address),
                tokens.len(),
                Vec::new(),
                Arc::new(tokens.to_vec()),
            )
        });
    }
    response_tx
        .send(
            outcome
                .map(|()| SealResult {
                    block_count: 1,
                    block_from: 0,
                    block_to: 1,
                    turn_token_count: tokens.len(),
                    chunk_size: 32,
                    turn_index: None,
                    end_state: None,
                })
                .map_err(|e| ConversationError::Other(e.into())),
        )
        .unwrap();
    assert!(matches!(
        next(bench),
        SchedulerRequest::FreeSequence { sequence_id } if sequence_id == SequenceId(41)
    ));
    (section_id, prefix, debug_name)
}

/// Run the next request, which must retire exactly one section, as the wave
/// thread does.
fn retire_next(bench: &Bench) -> SectionId {
    let SchedulerRequest::RetireSections { sections, .. } = next(bench) else {
        panic!("a retirement");
    };
    let [section] = sections[..] else {
        panic!("one section");
    };
    bench.substrate.retire_section(section);
    section
}

/// **Two that want one spot at once wait for one prefill**, read one section,
/// and it goes with the second of them.
#[test]
fn one_prefill_serves_everyone_who_wants_the_spot() {
    let bench = bench();
    let a = bench.spots.hold(spec(&[1, 2, 3], prompt())).unwrap();
    let b = bench.spots.hold(spec(&[1, 2, 3], prompt())).unwrap();
    assert_eq!(a.section(), b.section());
    assert!(bench.substrate.is_section_transient(a.section()));

    let (sealed, behind, name) = seal_next(&bench, Ok(()));
    assert_eq!(sealed, a.section());
    assert_eq!(behind, prompt());
    assert!(is_view_spot_name(&name), "{name}");
    a.wait().unwrap();
    b.wait().unwrap();

    drop(a);
    assert_eq!(bench.spots.held_count(), 1);
    // A later arrival shares it with no prefill of its own.
    let c = bench.spots.hold(spec(&[1, 2, 3], prompt())).unwrap();
    c.wait().unwrap();
    drop(b);
    drop(c);
    assert_eq!(retire_next(&bench), sealed);
    assert_eq!(bench.spots.held_count(), 0);
    assert!(!bench.substrate.read().section_exists(sealed));
    assert!(bench.requests.is_empty(), "one prefill, one retirement");
}

/// Another text, and the same text behind another prompt, are other spots.
#[test]
fn a_spot_is_its_text_and_what_it_is_sealed_behind() {
    let bench = bench();
    let here = bench.spots.hold(spec(&[1, 2], prompt())).unwrap();
    let _ = seal_next(&bench, Ok(()));
    let other = bench.spots.hold(spec(&[1, 3], prompt())).unwrap();
    let _ = seal_next(&bench, Ok(()));
    let mut further = prompt();
    further.push(PrefixItem::Hole(64));
    let elsewhere = bench.spots.hold(spec(&[1, 2], further)).unwrap();
    let _ = seal_next(&bench, Ok(()));
    assert_ne!(here.section(), other.section());
    assert_ne!(here.section(), elsewhere.section());
}

/// **A spot let go while it is prefilled is retired after its seal, never
/// under it**: the seal would find its mark gone and write it to the log.
#[test]
fn a_spot_let_go_early_is_retired_after_its_seal() {
    let bench = bench();
    let spot = bench.spots.hold(spec(&[5, 6], prompt())).unwrap();
    let section = spot.section();
    drop(spot);
    assert!(bench.substrate.is_section_transient(section));
    let (sealed, ..) = seal_next(&bench, Ok(()));
    assert_eq!(sealed, section);
    assert_eq!(retire_next(&bench), section);
}

/// **A failed prefill is told to everyone who waited**, and the next to want
/// the spot has it prefilled again.
#[test]
fn a_failed_spot_is_told_and_prefilled_again() {
    let bench = bench();
    let a = bench.spots.hold(spec(&[7, 8], prompt())).unwrap();
    let b = bench.spots.hold(spec(&[7, 8], prompt())).unwrap();
    let _ = seal_next(&bench, Err("no ground"));
    for spot in [a, b] {
        assert!(spot.wait().unwrap_err().to_string().contains("no ground"));
    }
    retire_next(&bench);
    let again = bench.spots.hold(spec(&[7, 8], prompt())).unwrap();
    let _ = seal_next(&bench, Ok(()));
    again.wait().unwrap();
}

/// **A seal whose thread panics is told as a failed one**: who waited for the
/// spot is let go, and the next to want it has it prefilled again.
#[test]
fn a_seal_that_panics_fails_its_spot() {
    let bench = bench();
    let section = bench.substrate.allocate_owned_section().unwrap();
    let spot = Arc::new(bench.spots.held(section, SpotSeal::new()));
    let job = SealJob {
        scheduler_tx: bench.spots.store.scheduler_tx.clone(),
        substrate: bench.substrate.clone(),
        spot: Arc::clone(&spot),
        debug_name: "ground/0".into(),
        address: ContentAddress {
            prefix_hash: hash_tokens(&[1]),
            section_hash: hash_tokens(&[2]),
        },
        spec: spec(&[7, 8], prompt()),
        restore: false,
    };
    let waiting = Arc::clone(&spot);
    let waiter = thread::spawn(move || waiting.wait());
    let sealer = thread::spawn(move || {
        let _job = job;
        panic!("a seal that stops half way");
    });
    assert!(sealer.join().is_err());
    let told = waiter.join().unwrap().unwrap_err().to_string();
    assert!(told.contains("stopped before it was sealed"), "{told}");
    assert!(spot.has_failed());
}

/// **A spot wanted again while its retirement is queued takes another
/// section**, so the retirement never reaches what the new holder reads.
#[test]
fn a_spot_wanted_mid_retirement_takes_another_section() {
    let bench = bench();
    let first = bench.spots.hold(spec(&[3, 4], prompt())).unwrap();
    let (gone, ..) = seal_next(&bench, Ok(()));
    first.wait().unwrap();
    // The prefill's own hold goes as its thread ends.
    while bench.frames.lock().unwrap().holders(gone) > 1 {
        std::thread::yield_now();
    }
    drop(first);
    let again = bench.spots.hold(spec(&[3, 4], prompt())).unwrap();
    assert_ne!(again.section(), gone);
    assert_eq!(retire_next(&bench), gone);
    let (sealed, ..) = seal_next(&bench, Ok(()));
    assert_eq!(sealed, again.section());
}

/// **A spot's knot is the scheduler's before anyone hears the spot is sealed**, read
/// behind the prompt the spot is sealed behind.
#[test]
fn a_spots_knot_is_sent_before_its_seal_settles() {
    let bench = bench();
    let knot = |bench: &Bench, text: &[u32]| {
        let spot = bench
            .spots
            .hold(SpotSpec {
                knot: Some(2),
                ..spec(text, prompt())
            })
            .unwrap();
        let _ = seal_next(bench, Ok(()));
        spot.wait().unwrap();
        let SchedulerRequest::SetViewKnot {
            section,
            root,
            tokens,
            ..
        } = bench.requests.try_recv().expect("sent already")
        else {
            panic!("its knot");
        };
        assert_eq!((section, tokens), (spot.section(), 2));
        assert_eq!(root.prefix, prompt());
        (spot, root.key)
    };
    let (_a, one) = knot(&bench, &[1, 2, 3]);
    let (_b, two) = knot(&bench, &[1, 2, 4]);
    assert_eq!(one, two, "the spots of a slot are read in one run");
}

/// A text of no tokens is refused before anything is claimed.
#[test]
fn a_spot_of_no_tokens_is_refused() {
    let bench = bench();
    assert!(bench.spots.hold(spec(&[], prompt())).is_err());
    assert_eq!(bench.spots.held_count(), 0);
}
