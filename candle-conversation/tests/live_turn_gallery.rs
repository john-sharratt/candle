//! Regression: a turn recorded LIVE (in the current session, no reload) must
//! be visible to tag-scoped belief galleries immediately.
//!
//! `record_turn` persists the `TurnDecl` (carrying the gather-scope tags) to
//! the redo log AND mirrors it into the in-memory substrate. The gallery reads
//! tags from the in-memory decl — when the mirror is missing, every turn
//! sealed in the current session (notably a startup calibration corpus on a
//! fresh substrate) is invisible to the belief scan until the next daemon
//! restart's walker pass installs the decls from disk. Symptom: all-zero
//! belief scores and catalog-order tool selection despite a healthy on-disk
//! corpus.

use candle_conversation::normalization::Phase;
use candle_conversation::persistence::content_hash::turn_stream_id;
use candle_conversation::persistence::streams::StreamDecl;
use candle_conversation::projection::{GroupId, LayerId, TimelineId};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::SIG_BYTES;
use candle_conversation::provenance::{encode_history, SigRecord};
use candle_conversation::substrate::TurnPartWrite;
use candle_conversation::turn::Role;
use candle_conversation::turn_layout::{phase_span_of, KvSpan, TurnLayout, TurnSegment};

mod common;
use common::open_conversation;

#[test]
fn live_recorded_turn_feeds_tag_scoped_gallery_without_reload() {
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());

    let timeline = TimelineId::from_raw(42).expect("timeline id");
    conv.register_timeline(
        timeline,
        LayerId::from_raw(1).expect("layer id"),
        GroupId::from_raw(1).expect("group id"),
    );

    // Record a tool-tagged turn exactly as a calibration seal does — live, in
    // this session, with no reopen afterwards.
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            TurnPartWrite {
                token_count: 4,
                tags: vec!["tool".to_string(), "calculator".to_string()],
                // A real segment layout, as the calibration seal writes: the
                // phase lens reads its sub-ranges straight off this.
                layout: TurnLayout::new(vec![
                    TurnSegment::User {
                        text: "what is 2+2".into(),
                        kv: KvSpan::new(0, 2),
                    },
                    TurnSegment::Assistant {
                        text: Some("4".into()),
                        kv: KvSpan::new(2, 2),
                    },
                ]),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .expect("record_turn");
    let stream_id = turn_stream_id(timeline.raw(), idx.0);

    // Attach a non-empty signature history, as the seal's provenance capture
    // does.
    let sig = SigRecord([1; SIG_BYTES]);
    conv.persist_wide_q_sigs(stream_id, &encode_history(&qwen4exp::params(), &[sig]))
        .expect("persist sigs");

    // The decl (and its tags) must be in the LIVE substrate — not only on disk.
    {
        let read = conv.read();
        let entry = read.stream_of(stream_id).expect("stream entry exists");
        let decl = entry.decl.as_ref().expect(
            "live-recorded turn must carry its decl in the in-memory substrate \
             (tag-scoped galleries read tags from it)",
        );
        match decl {
            StreamDecl::Turn(t) => {
                assert_eq!(t.tags, vec!["tool".to_string(), "calculator".to_string()]);
                // The decl must carry the turn's SEGMENTS too, not just its
                // tags. The offline analysis path reads phase spans straight off
                // these (`substrate_inspect --probe-phase user`), so a turn
                // sealed without a real user segment is invisible to it while
                // every other assertion here still passes.
                let user = phase_span_of(&t.segments, Phase::User)
                    .expect("a live-sealed turn carries a real user segment");
                assert!(user.start < user.end, "the user span must be non-empty");
            }
            other => panic!("expected a Turn decl, got {other:?}"),
        }
    }

    // And the tag-scoped gallery admits it immediately.
    // Seven members ahead of it, so the calculator is slot 7.
    let mut members: Vec<String> = (0..7).map(|i| format!("other_{i}")).collect();
    members.push("calculator".to_string());
    let (windows, slots, _sids) = conv.belief_gallery("tools", &["tool".to_string()], &members);
    assert_eq!(
        windows.len(),
        1,
        "the live-sealed turn must enter the gallery without a restart"
    );
    assert_eq!(slots, vec![7], "slot resolves from the tool-name tag");

    // The same collection under another member list — a builder for a
    // different tool mode — numbers its slots its own way, even with the
    // first list's gallery cached at the same epoch.
    let restricted = vec!["calculator".to_string()];
    let (_, slots, _) = conv.belief_gallery("tools", &["tool".to_string()], &restricted);
    assert_eq!(
        slots,
        vec![0],
        "a cached gallery answered for other members"
    );
    let (_, slots, _) = conv.belief_gallery("tools", &["tool".to_string()], &members);
    assert_eq!(slots, vec![7]);
}
