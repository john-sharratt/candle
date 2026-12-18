//! The handoff's judgment: which finished prefills are checkpointed, and when
//! a checkpointed turn resumes.

use std::time::{Duration, Instant};

use super::super::tests_wave_admission::wave_chunk_tests::dialogue_prefill;
use super::*;
use crate::scheduler::tests_fixtures::tests::make_test_scheduler_recurrent;

/// Prefill `tokens` on `slot` as a prefill unit does, and write their K/V into
/// every layer's backing — the toy model advances the recurrent state but
/// writes no K/V of its own.
fn prefill(s: &mut Scheduler, slot: usize, tokens: &[u32]) {
    let from = s.session.sequence_offset(slot).unwrap();
    s.session.ensure_capacity(&[slot], tokens.len()).unwrap();
    let input = Tensor::new(tokens, &s.device)
        .unwrap()
        .unsqueeze(0)
        .unwrap();
    let nl = s.model.num_layers().max(1);
    s.model
        .forward_wave(
            &mut s.session,
            &[],
            &[],
            &[slot],
            &[input],
            &[],
            &[],
            0,
            nl,
            None,
        )
        .unwrap();
    let n = tokens.len();
    let data: Vec<f32> = (0..n * 16)
        .map(|i| ((from * 16 + i) as f32) * 0.001)
        .collect();
    let kv = Tensor::from_vec(data, (1, 1, n, 16), &Device::Cpu).unwrap();
    for backing in s.session.backings() {
        backing.write_contiguous(slot, from, &kv, &kv).unwrap();
        backing.set_len(slot, from + n);
    }
    s.session.advance_sequence(slot, n).unwrap();
}

/// A turn view carved over all of `parent`, its state forked from the parent's,
/// as an admitted turn's is.
fn turn_view(s: &mut Scheduler, parent: SequenceId) -> (SequenceId, ViewState) {
    let (view, borrowed) = s.carve_view(parent, &[]).expect("carve");
    s.model.fork_recurrent(parent.0, view.0).expect("fork");
    let state = ViewState {
        parent_id: parent,
        original_borrowed: borrowed,
        turn_start_parent_blocks: borrowed.0,
        question_tokens: 0,
        applied_identity: None,
        state_forked: true,
        holds_parent_state: false,
    };
    s.turn_views.insert(view, state);
    (view, state)
}

/// The turn on `view` as its prefill finished it, its first token drawn.
fn finished_turn(
    s: &mut Scheduler,
    view: SequenceId,
    tokens: Vec<u32>,
) -> (FinishedPrefill, FirstSampled, flume::Receiver<TurnEvent>) {
    let mut work = dialogue_prefill(view, tokens).work;
    let (event_tx, event_rx) = flume::unbounded();
    work.event_tx = event_tx;
    work.seal_action = SealAction::Turn;
    work.max_decode_tokens = 4;
    work.sampling = SamplingConfig::default();
    let sampling_state = s
        .sampling_states
        .remove(&view)
        .expect("the carve seeded one");
    let finished = FinishedPrefill {
        work,
        prefill_ms: 0.0,
        turn_start: Instant::now(),
    };
    let sampled = FirstSampled {
        first: FirstSample {
            context_depth: s.session.sequence_offset(view.0).unwrap_or(0),
            sampling_state,
            sampling: SamplingConfig::default(),
            turn_driver: None,
        },
        token: Ok(7),
    };
    (finished, sampled, event_rx)
}

/// **A checkpointed turn gives its view and K/V up, and comes back whole.**
/// Parked, the view is gone, the parent is cut back to where the turn began
/// and its recurrent store is parked; resumed, a new view carries the turn at
/// the depth it was prefilled to, holding the parent's state as the turn's
/// prefill left it, and the turn decodes from its first token.
#[test]
fn a_checkpointed_turn_resumes_with_its_kv_and_state() {
    let (mut s, _tx, probe) = make_test_scheduler_recurrent();
    let parent = SequenceId(s.session.create_sequence().unwrap());
    prefill(&mut s, parent.0, &(1..=40).collect::<Vec<u32>>());
    let parent_depth = s.session.sequence_offset(parent.0).unwrap();
    let (view, state) = turn_view(&mut s, parent);
    prefill(&mut s, view.0, &[5; 70]);
    let depth = s.session.sequence_offset(view.0).unwrap();
    let prefilled = probe
        .get(view.0)
        .expect("the view carries the turn's state");
    let (finished, sampled, events) = finished_turn(&mut s, view, vec![5; 70]);

    assert!(
        s.checkpoint_turn(finished, sampled, state).is_ok(),
        "the turn is checkpointed"
    );
    assert!(s.parked_on(parent), "the turn waits on its parent");
    assert!(
        !s.turn_views.contains_key(&view),
        "its view is unregistered"
    );
    assert!(
        s.session.sequence_offset(view.0).is_none(),
        "its view's slot is freed"
    );
    assert_eq!(
        s.session.sequence_offset(parent.0),
        Some(parent_depth),
        "the parent is cut back to where the turn began"
    );
    assert!(
        s.model.recurrent_parked(parent.0),
        "the parent's store is parked"
    );
    assert!(
        !s.slot_doing(parent).is_empty(),
        "a parent whose turn is checkpointed is not idle"
    );

    // Nothing decodes, so the oldest resumes whatever the floor says.
    s.resume_parked_turns();
    assert!(s.parked_turns.is_empty(), "the turn resumed");
    let (&resumed, resumed_state) = s
        .turn_views
        .iter()
        .find(|(_, v)| v.parent_id == parent)
        .expect("a view carries the turn again");
    assert!(resumed_state.holds_parent_state);
    assert_eq!(
        s.session.sequence_offset(resumed.0),
        Some(depth),
        "the turn stands at the depth it was prefilled to"
    );
    assert_eq!(
        probe.get(resumed.0),
        Some(prefilled),
        "the view holds the state the turn's prefill left"
    );
    assert!(
        s.active_decodes.contains_key(&resumed),
        "the turn decodes from its first token"
    );
    assert!(
        matches!(events.try_recv(), Ok(TurnEvent::Token(7))),
        "its first token reaches the caller"
    );
}

/// **A checkpointed turn's caller is told it still waits**, and that the work
/// ahead moved when a prefill window ran — so a background wait does not give
/// it up as stalled while it waits for a decode phase.
#[test]
fn a_checkpointed_turns_caller_is_told_it_waits() {
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    let parent = SequenceId(s.session.create_sequence().unwrap());
    prefill(&mut s, parent.0, &(1..=40).collect::<Vec<u32>>());
    let (view, state) = turn_view(&mut s, parent);
    prefill(&mut s, view.0, &[5; 70]);
    let (finished, sampled, events) = finished_turn(&mut s, view, vec![5; 70]);
    assert!(s.checkpoint_turn(finished, sampled, state).is_ok());

    s.report_prefill_waits();
    assert!(events.try_recv().is_err(), "just seen: not yet told");
    s.prefill_waits.window_ran();
    std::thread::sleep(Duration::from_millis(1_100));
    s.report_prefill_waits();
    assert!(
        matches!(
            events.try_recv(),
            Ok(TurnEvent::PrefillQueued {
                ahead_moved: true,
                ..
            })
        ),
        "told it waits, behind work that moved"
    );
}

/// A large background turn finished on a fresh parent, ready to be judged.
fn background_turn(
    s: &mut Scheduler,
    band: DecodePriority,
) -> (SequenceId, FinishedPrefill, FirstSampled) {
    let parent = SequenceId(s.session.create_sequence().unwrap());
    s.slot_bands.insert(parent, band);
    prefill(s, parent.0, &[1; 40]);
    let (view, _) = turn_view(s, parent);
    prefill(s, view.0, &[5; 70]);
    let (finished, sampled, _events) = finished_turn(s, view, vec![5; 70]);
    (parent, finished, sampled)
}

/// **A prefill phase checkpoints every background turn**, whatever its size
/// and the floor — its backlog is what the decode phase runs.
#[test]
fn a_prefill_phase_checkpoints_a_background_turn() {
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    s.background_phase.phase = Phase::Prefill;
    let (parent, finished, sampled) = background_turn(&mut s, DecodePriority::Low);
    assert!(s.park_at_handoff(finished, sampled).is_ok());
    assert!(s.parked_on(parent));
}

/// **A `High` or `Urgent` turn crosses into decode without delay**, even in a
/// prefill phase — and so does one whose band the engine cannot read.
#[test]
fn an_urgent_turn_is_never_checkpointed() {
    for band in [DecodePriority::High, DecodePriority::Urgent] {
        let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
        s.background_phase.phase = Phase::Prefill;
        let (parent, finished, sampled) = background_turn(&mut s, band);
        assert!(s.park_at_handoff(finished, sampled).is_err(), "{band:?}");
        assert!(!s.parked_on(parent));
    }
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    s.background_phase.phase = Phase::Prefill;
    let (parent, finished, sampled) = background_turn(&mut s, DecodePriority::Low);
    s.slot_bands.remove(&parent);
    assert!(
        s.park_at_handoff(finished, sampled).is_err(),
        "an unread band is taken as High"
    );
}

/// **Background admission is held in a decode phase, and while blending
/// behind a backlog** — never in a prefill phase.
#[test]
fn background_admission_is_held_by_the_decode_phase_and_a_backlog() {
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    assert!(!s.holds_background_admission(), "blending, nothing parked");
    s.background_phase.phase = Phase::Decode;
    assert!(s.holds_background_admission());
    s.background_phase.phase = Phase::Prefill;
    let (_, finished, sampled) = background_turn(&mut s, DecodePriority::Normal);
    assert!(s.park_at_handoff(finished, sampled).is_ok());
    assert!(!s.holds_background_admission(), "a prefill phase builds it");
    s.background_phase.phase = Phase::Blend;
    assert!(s.holds_background_admission(), "blending behind a backlog");
    assert!(is_background(DecodePriority::Normal) && is_background(DecodePriority::Low));
    assert!(!is_background(DecodePriority::High) && !is_background(DecodePriority::Urgent));
}

/// **A prefill phase resumes nothing**: it is building the backlog.
#[test]
fn a_prefill_phase_resumes_nothing() {
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    s.background_phase.phase = Phase::Prefill;
    let (parent, finished, sampled) = background_turn(&mut s, DecodePriority::Low);
    assert!(s.park_at_handoff(finished, sampled).is_ok());
    s.resume_in_phase();
    assert!(s.parked_on(parent), "nothing decodes, and still it waits");
    s.background_phase.phase = Phase::Decode;
    s.resume_in_phase();
    assert!(!s.parked_on(parent), "the decode phase resumes it");
}

/// The inputs of a phase step, at a backlog target of 8.
fn inputs() -> phase::PhaseInputs {
    phase::PhaseInputs {
        backlog_target: 8,
        drain_decodes: 2,
        max_ms: 60_000,
        parked: 0,
        decodes: 0,
        prefill_work: true,
        prefilling: false,
        finishes: false,
        refill_below: None,
        held_ms: 0,
        timed: None,
        urgent: false,
    }
}

/// **A timed decode period drained below half the best width refills while
/// the cache misses**: on WhiteWorld (2026-12-18) a 14.6 s decode period
/// drained 22 decodes to 4 while 69 prompts waited. At 12 of a best width
/// of 24 — past the 2 s prefill period — it flips at 3 s; not before the
/// prefill period's length, not with a turn still checkpointed, not with
/// nothing to prefill, not at 12 decodes, and never on a card that misses
/// nothing.
#[test]
fn a_drained_decode_period_refills_while_the_cache_misses() {
    use phase::{next_phase, refill_below};
    assert_eq!(refill_below(Some(24), true), Some(12));
    assert_eq!(
        refill_below(Some(24), false),
        None,
        "a card that misses nothing"
    );
    assert_eq!(refill_below(None, true), None, "no width measured");
    let i = phase::PhaseInputs {
        timed: Some((2_000, 14_632)),
        backlog_target: 0,
        held_ms: 3_000,
        decodes: 11,
        refill_below: Some(12),
        ..inputs()
    };
    assert_eq!(next_phase(Phase::Decode, i), Phase::Prefill);
    let held = |j: phase::PhaseInputs, why: &str| {
        assert_eq!(next_phase(Phase::Decode, j), Phase::Decode, "{why}");
    };
    held(
        phase::PhaseInputs {
            held_ms: 1_999,
            ..i
        },
        "before the prefill period's length",
    );
    held(
        phase::PhaseInputs { parked: 1, ..i },
        "a turn still checkpointed",
    );
    held(
        phase::PhaseInputs {
            prefill_work: false,
            ..i
        },
        "nothing to prefill",
    );
    held(
        phase::PhaseInputs { decodes: 12, ..i },
        "at half the best width",
    );
    held(
        phase::PhaseInputs {
            refill_below: None,
            ..i
        },
        "a card that misses nothing",
    );
}

/// **A timed prefill period past its time finishes what it admitted while
/// the cache misses**: at 7 s of a 7 s period with a prompt still
/// prefilling it holds on; with none left, or on a card that misses nothing,
/// or at the phase cap, it ends on the clock.
#[test]
fn a_prefill_period_finishes_what_it_admitted_while_the_cache_misses() {
    use phase::next_phase;
    let i = phase::PhaseInputs {
        timed: Some((7_000, 17_000)),
        backlog_target: 0,
        held_ms: 7_000,
        prefilling: true,
        finishes: true,
        ..inputs()
    };
    assert_eq!(next_phase(Phase::Prefill, i), Phase::Prefill);
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                prefilling: false,
                ..i
            }
        ),
        Phase::Decode,
        "nothing left prefilling"
    );
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                finishes: false,
                ..i
            }
        ),
        Phase::Decode,
        "a card that misses nothing"
    );
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                held_ms: 60_000,
                ..i
            }
        ),
        Phase::Decode,
        "the phase cap"
    );
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                held_ms: 6_999,
                finishes: false,
                ..i
            }
        ),
        Phase::Prefill,
        "before its time, as ever"
    );
}

/// **An `Urgent` turn ignores the forward mode**: whatever the periods or
/// the backlog, and in every phase, the engine blends while one is in flight.
#[test]
fn an_urgent_turn_blends_in_every_mode() {
    use phase::next_phase;
    for timed in [None, Some((2_000, 15_000))] {
        let i = phase::PhaseInputs {
            timed,
            urgent: true,
            parked: 3,
            ..inputs()
        };
        for p in [Phase::Blend, Phase::Prefill, Phase::Decode] {
            assert_eq!(next_phase(p, i), Phase::Blend, "{p:?} with {timed:?}");
        }
    }
}

/// **Timed periods flip on the clock**: a prefill period of 3 s ends at 3 s
/// whatever its backlog, and a decode period of 2 s at 2 s whatever is still
/// parked or decoding; each ends sooner only with nothing left to run in it.
#[test]
fn timed_periods_flip_on_the_clock() {
    use phase::next_phase;
    let i = phase::PhaseInputs {
        timed: Some((3_000, 2_000)),
        backlog_target: 0,
        ..inputs()
    };
    assert_eq!(next_phase(Phase::Blend, i), Phase::Prefill);
    let prefill = |held_ms, parked, prefill_work| phase::PhaseInputs {
        held_ms,
        parked,
        prefill_work,
        ..i
    };
    assert_eq!(
        next_phase(Phase::Prefill, prefill(2_999, 8, true)),
        Phase::Prefill,
        "a backlog does not end it"
    );
    assert_eq!(
        next_phase(Phase::Prefill, prefill(3_000, 0, true)),
        Phase::Decode
    );
    assert_eq!(
        next_phase(Phase::Prefill, prefill(10, 0, false)),
        Phase::Decode,
        "nothing left to prefill"
    );
    let decode = |held_ms, parked, decodes| phase::PhaseInputs {
        held_ms,
        parked,
        decodes,
        ..i
    };
    assert_eq!(
        next_phase(Phase::Decode, decode(1_999, 1, 0)),
        Phase::Decode,
        "a checkpoint still to resume"
    );
    assert_eq!(
        next_phase(Phase::Decode, decode(1_999, 0, 1)),
        Phase::Decode,
        "a turn still decoding"
    );
    assert_eq!(
        next_phase(Phase::Decode, decode(2_000, 5, 40)),
        Phase::Prefill
    );
    assert_eq!(
        next_phase(Phase::Decode, decode(10, 0, 0)),
        Phase::Prefill,
        "nothing left to decode"
    );
}

/// **Only a timed prefill period with a prompt prefilling holds background
/// decode rows out**: not a backlog-driven prefill phase, not a decode phase or
/// blending, and not while nothing prefills.
#[test]
fn only_a_timed_prefill_period_holds_decodes() {
    use phase::holds_decodes;
    assert!(holds_decodes(Phase::Prefill, true, true));
    assert!(!holds_decodes(Phase::Prefill, true, false));
    assert!(!holds_decodes(Phase::Prefill, false, true));
    assert!(!holds_decodes(Phase::Decode, true, true));
    assert!(!holds_decodes(Phase::Blend, true, true));
}

/// **The phases alternate**: blending starts a prefill phase; a prefill phase
/// ends at its backlog, when nothing is left to prefill, or when it expires; a
/// decode phase ends once the backlog has resumed and the decodes have drained,
/// or when it expires.
#[test]
fn the_phases_alternate() {
    use phase::next_phase;
    let i = inputs();
    assert_eq!(next_phase(Phase::Blend, i), Phase::Prefill);
    assert_eq!(
        next_phase(Phase::Prefill, phase::PhaseInputs { parked: 7, ..i }),
        Phase::Prefill
    );
    assert_eq!(
        next_phase(Phase::Prefill, phase::PhaseInputs { parked: 8, ..i }),
        Phase::Decode
    );
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                prefill_work: false,
                ..i
            }
        ),
        Phase::Decode
    );
    assert_eq!(
        next_phase(
            Phase::Prefill,
            phase::PhaseInputs {
                held_ms: 60_000,
                ..i
            }
        ),
        Phase::Decode
    );
    assert_eq!(
        next_phase(Phase::Decode, phase::PhaseInputs { parked: 1, ..i }),
        Phase::Decode
    );
    assert_eq!(
        next_phase(Phase::Decode, phase::PhaseInputs { decodes: 3, ..i }),
        Phase::Decode
    );
    assert_eq!(
        next_phase(Phase::Decode, phase::PhaseInputs { decodes: 2, ..i }),
        Phase::Prefill
    );
    assert_eq!(
        next_phase(
            Phase::Decode,
            phase::PhaseInputs {
                parked: 5,
                held_ms: 60_000,
                ..i
            }
        ),
        Phase::Prefill
    );
}

/// **At a backlog of 0 there are no phases**: every phase falls back to
/// blending.
#[test]
fn a_backlog_of_zero_blends() {
    use phase::next_phase;
    let i = phase::PhaseInputs {
        backlog_target: 0,
        ..inputs()
    };
    for p in [Phase::Blend, Phase::Prefill, Phase::Decode] {
        assert_eq!(next_phase(p, i), Phase::Blend);
    }
}

/// **A parent wound down resumes its checkpointed turn into a decode first**,
/// so it is refused or wound down as a decode is rather than lost.
#[test]
fn a_parent_wound_down_resumes_its_checkpoint_first() {
    let (mut s, _tx, _probe) = make_test_scheduler_recurrent();
    let parent = SequenceId(s.session.create_sequence().unwrap());
    prefill(&mut s, parent.0, &[1; 40]);
    let (view, state) = turn_view(&mut s, parent);
    prefill(&mut s, view.0, &[5; 70]);
    let (finished, sampled, _events) = finished_turn(&mut s, view, vec![5; 70]);
    assert!(s.checkpoint_turn(finished, sampled, state).is_ok());

    s.resume_parked_of(parent);
    assert!(!s.parked_on(parent));
    assert!(
        s.turn_views.values().any(|v| v.parent_id == parent),
        "the turn is a view again, for the wind-down to find"
    );
}

/// **A large prefill the floor cannot carry is checkpointed when the draw
/// falls under the chance.**
#[test]
fn a_large_prefill_below_the_floor_parks_under_the_chance() {
    assert!(parks(8192, 4096, 0.5, false, 0.25));
    assert!(
        !parks(8192, 4096, 0.5, false, 0.75),
        "the draw is over the chance"
    );
}

/// **At chance 0 nothing parks** — the default, every turn straight to decode.
#[test]
fn chance_zero_never_parks() {
    assert!(!parks(1 << 20, 32, 0.0, false, 0.0));
}

/// **At chance 1 every judged turn parks**, the draw being below 1 always.
#[test]
fn chance_one_always_parks_a_judged_turn() {
    assert!(parks(4096, 4096, 1.0, false, 0.999_999));
}

/// **A small prefill is never checkpointed**: its tail frees too little.
#[test]
fn a_small_prefill_never_parks() {
    assert!(!parks(4095, 4096, 1.0, false, 0.0));
}

/// **A turn the floor carries goes straight to decode.**
#[test]
fn a_turn_the_floor_carries_never_parks() {
    assert!(!parks(1 << 20, 32, 1.0, true, 0.0));
}

/// **A checkpointed turn resumes once the floor holds with its bytes back and
/// the decode set has room.**
#[test]
fn resumes_when_the_floor_holds_and_decode_has_room() {
    assert!(resumes(true, 10, 64));
    assert!(!resumes(false, 10, 64), "the floor does not hold");
    assert!(!resumes(true, 64, 64), "the decode set is full");
}

/// **The decode ceiling is the cap unless the cache missed**: BlackWorld, no
/// miss, keeps 64 whatever it measured; WhiteWorld, missing, gets its best
/// width of 19 and half again (28); a narrow best still gets eight to explore;
/// nothing measured, or the ceiling past the cap, keeps the cap.
#[test]
fn the_decode_ceiling_is_the_cap_unless_the_cache_missed() {
    assert_eq!(decode_ceiling(Some(46), false, 64), 64);
    assert_eq!(decode_ceiling(Some(10), false, 64), 64);
    assert_eq!(decode_ceiling(Some(19), true, 64), 28);
    assert_eq!(decode_ceiling(Some(4), true, 64), 12);
    assert_eq!(decode_ceiling(None, true, 64), 64);
    assert_eq!(decode_ceiling(Some(50), true, 64), 64);
}

/// **Under the ceiling a turn resumes; at it, the turn waits** — unless
/// nothing decodes at all.
#[test]
fn a_turn_resumes_under_the_ceiling_and_waits_at_it() {
    assert!(resumes(true, 27, 28));
    assert!(!resumes(true, 28, 28));
    assert!(resumes(true, 0, 0), "nothing decodes");
}

/// **With nothing decoding, the oldest resumes whatever the floor says** —
/// nothing else is left to free the ground it waits for.
#[test]
fn with_nothing_decoding_it_resumes_regardless() {
    assert!(resumes(false, 0, 64));
}
