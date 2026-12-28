//! The turn-level signature scan: `score_belief_groups` scores a belief-driven
//! turn group's own turns by self-match (identity slot map), so a probe drawn
//! from one turn's stored signature scores that turn highest.
//!
//! This is the turn-axis analogue of the tool-catalog belief scan: where a
//! collection scans a tag gallery of past turns → section slots, a turn group's
//! retrieval target IS the turn, so each candidate turn is its own slot.
//!
//! The scan is the GPU's alone, so every test that scores runs on the card and
//! skips without one. A turn's signature is a seeded record
//! ([`seeded_record`]); the probe drawn from it is the same seed's live rows
//! ([`seeded_rows`]).
//!
//! Every competition reads its candidates as robust z-scores among themselves
//! and has no z below eight scoring candidates
//! (`docs/provenance_selection_v2.md` §4.5), so the fixtures hold nine turns,
//! and a probe drawn from one turn carries every turn's token once
//! ([`probe_at`]): each turn takes a vote, and the drawn one takes the most.

use candle::Device;
use candle_conversation::normalization::{pooled_band, robust_band, Pool};
use candle_conversation::persistence::content_hash::turn_stream_id;
use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::{
    Builder, Conversation, GalleryPreload, GroupId, LayerId, ProjectionTarget, TimelineId,
    TurnIndex,
};
use candle_conversation::provenance::gallery_arena::{
    BeliefArena, GroupSet, Holder, PagedSegment, PagedWindow,
};
use candle_conversation::provenance::sig_v2::fixtures::{
    activate, history, seeded_record, seeded_rows,
};
use candle_conversation::provenance::{GalleryArena, ProbeRows, SigRecord, SIG_LAYERS};
use candle_conversation::substrate::{ProjectionScores, TurnPartWrite};
use candle_conversation::turn::Role;

mod common;
use common::open_conversation;

const SCAN_YAML: &str = r#"
system_prompt:
  sections:
    - id: frame
      content: "frame"
layers:
  - name: mem
    window: 8000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 40
    groups:
      - id: clusters
        selection: { kind: top_k, k: 2 }
"#;

/// Seeds of nine distinct one-token turns: one past the eight scoring
/// candidates a competition reads a z from.
const SEEDS: [u64; 9] = [0xA0, 0xB0, 0xC0, 0xD0, 0xE0, 0xF0, 0x100, 0x110, 0x120];

/// A probe drawn from `seeds[at]`'s turn: every seed's token once, so every
/// turn takes a vote and the competition has its sample, and `at`'s three
/// more times, so its turn takes the most — among filler ([`with_filler`]).
fn probe_at(seeds: &[u64], at: usize) -> Vec<ProbeRows> {
    let mut rows: Vec<ProbeRows> = seeds.iter().map(|&s| seeded_rows(s)).collect();
    rows.extend((0..3).map(|_| seeded_rows(seeds[at])));
    with_filler(rows)
}

/// `strong` among three times as many tokens no gallery holds. The tally's
/// needle gate keeps the top quarter of a probe's tokens by vote
/// (`tally::NEEDLE_KEEP_FRAC`), so the strong tokens — each its own turn's
/// exact match — are what it keeps, as a live probe's few telling tokens
/// stand among its many ordinary ones.
fn with_filler(mut strong: Vec<ProbeRows>) -> Vec<ProbeRows> {
    let filler = 3 * strong.len() as u64;
    strong.extend((0..filler).map(|i| seeded_rows(0x5EED_0000 + i)));
    strong
}

/// The fixtures' turn indices.
fn turn_indices() -> impl Iterator<Item = TurnIndex> {
    (0..SEEDS.len() as u32).map(TurnIndex)
}

/// A gallery arena on the card; `None` without one.
fn arena() -> Option<GalleryArena> {
    let device = Device::new_cuda(0).ok()?;
    activate();
    Some(GalleryArena::new(&device).expect("a gallery arena"))
}

/// Record one user turn on `timeline` whose signature is `sigs`.
fn write_turn(
    conv: &Conversation,
    timeline: TimelineId,
    tags: &[&str],
    sigs: &[SigRecord],
) -> StreamId {
    let idx = conv
        .record_turn(
            timeline,
            Role::User,
            TurnPartWrite {
                token_count: 4,
                tags: tags.iter().map(|t| t.to_string()).collect(),
                ..Default::default()
            },
            |seqs| Ok(seqs.to_vec()),
        )
        .expect("record_turn");
    let sid = turn_stream_id(timeline.raw(), idx.0);
    conv.persist_wide_q_sigs(sid, &history(sigs))
        .expect("persist sigs");
    sid
}

/// One one-token turn a seed, in order.
fn write_seeded(conv: &Conversation, timeline: TimelineId, tags: &[&str], seeds: &[u64]) {
    for &s in seeds {
        write_turn(conv, timeline, tags, &[seeded_record(s)]);
    }
}

#[test]
fn score_belief_groups_self_matches_the_probed_turn() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());

    let builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(7).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    write_seeded(&conv, timeline, &["repo_map"], &SEEDS);

    // Probe = turn 1's own token: the self-match must rank turn 1 highest.
    let probe = probe_at(&SEEDS, 1);
    let mut scores = ProjectionScores::new();
    let target = ProjectionTarget {
        layer,
        group,
        timeline,
    };
    let candidates = conv.score_belief_groups(
        &builder.schema().layers[0],
        target,
        &probe,
        None,
        &mut scores,
        Some(&arena),
    );

    assert_eq!(candidates.len(), 1, "one belief-driven group scanned");
    assert_eq!(candidates[0].0, group);
    assert_eq!(
        candidates[0].1.len(),
        SEEDS.len(),
        "every turn is a candidate"
    );
    let s0 = scores.turn(timeline, TurnIndex(0));
    let s1 = scores.turn(timeline, TurnIndex(1));
    let s2 = scores.turn(timeline, TurnIndex(2));
    assert!(
        s1 > s0 && s1 > s2,
        "probed turn 1 must score highest (self-match): s0={s0}, s1={s1}, s2={s2}"
    );
}

/// A nine-turn `clusters` conversation for the preload tests, with the
/// builder whose schema scans it.
fn preload_fixture(dir: &std::path::Path) -> (Conversation, Builder) {
    let conv = open_conversation(dir);
    let builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(7).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    write_seeded(&conv, timeline, &["repo_map"], &SEEDS);
    (conv, builder)
}

/// Without an arena the preload still walks every scanned group's turns —
/// their signatures decoded, nothing placed.
#[test]
fn a_preload_without_an_arena_walks_the_scanned_turns() {
    let dir = tempfile::tempdir().unwrap();
    let (conv, builder) = preload_fixture(dir.path());
    assert_eq!(
        conv.preload_galleries(builder.schema(), None),
        GalleryPreload {
            turns: SEEDS.len(),
            resident: 0,
            tokens: 0,
            skipped: false,
        }
    );
}

/// **A card under 64 GiB preloads nothing**: the 24 GB card's arena is left
/// empty, so the expert zone keeps the ground, and the first scan uploads
/// what it reads. Skips without CUDA.
#[test]
fn a_card_under_64_gib_preloads_nothing() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (conv, builder) = preload_fixture(dir.path());
    let arena = GalleryArena::sized_for(&device, 24 << 30, 64 << 30).unwrap();
    assert_eq!(
        conv.preload_galleries(builder.schema(), Some(&arena)),
        GalleryPreload {
            skipped: true,
            ..GalleryPreload::default()
        }
    );
    assert_eq!(arena.resident_turns(), 0);
}

/// **A preloaded gallery is the one the first scan reads.** Every turn the
/// scan touches is already resident under the scan's own fingerprint, so the
/// scan uploads nothing — and it scores exactly as on an arena nothing was
/// preloaded into. Skips without CUDA.
#[test]
fn the_first_scan_after_a_preload_uploads_nothing_and_scores_the_same() {
    let Ok(device) = Device::new_cuda(0) else {
        return;
    };
    let dir = tempfile::tempdir().unwrap();
    let (conv, builder) = preload_fixture(dir.path());
    let target = ProjectionTarget {
        layer: builder.id_for_layer("mem").unwrap(),
        group: builder.id_for_group("clusters").unwrap(),
        timeline: TimelineId::from_raw(7).unwrap(),
    };
    let probe = probe_at(&SEEDS, 1);
    let scan = |arena: &GalleryArena| {
        let mut scores = ProjectionScores::new();
        conv.score_belief_groups(
            &builder.schema().layers[0],
            target,
            &probe,
            None,
            &mut scores,
            Some(arena),
        );
        turn_indices()
            .map(|i| scores.turn(target.timeline, i).to_bits())
            .collect::<Vec<u32>>()
    };

    // On the 72 GB card and its 189 GB host, whatever machine runs the test: the
    // preload's own.
    let preloaded = GalleryArena::sized_for(&device, 72 << 30, 189 << 30).unwrap();
    assert_eq!(
        conv.preload_galleries(builder.schema(), Some(&preloaded)),
        GalleryPreload {
            turns: SEEDS.len(),
            resident: SEEDS.len(),
            tokens: SEEDS.len(),
            skipped: false,
        }
    );
    assert_eq!(preloaded.resident_turns(), SEEDS.len());
    let resident_bytes = preloaded.resident_bytes();
    let got = scan(&preloaded);
    assert_eq!(
        preloaded.resident_turns(),
        SEEDS.len(),
        "the scan found every turn resident"
    );
    assert_eq!(
        preloaded.resident_bytes(),
        resident_bytes,
        "and uploaded nothing"
    );

    let fresh = GalleryArena::new(&device).unwrap();
    assert_eq!(got, scan(&fresh));
}

/// Regression: `code_reading`/`repo_map` are marked `gathered = false` so no
/// OTHER conversation draws from them (`zend`'s provenance-injection
/// exclusion) — but their OWN conversations still need to score their OWN
/// earlier turns via self-local belief scoring. Before the fix,
/// `score_belief_groups` declined this layer's candidates unconditionally on
/// `!layer.gathered`, with no exemption for the layer scoring itself as its
/// own projection target. Same fixture and probe as
/// `score_belief_groups_self_matches_the_probed_turn`, with `gathered` off.
#[test]
fn score_belief_groups_still_scores_its_own_target_layer_when_not_gathered() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());

    let mut builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    assert!(builder.set_layer_gathered("mem", false));
    let timeline = TimelineId::from_raw(7).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    write_seeded(&conv, timeline, &["repo_map"], &SEEDS);

    let probe = probe_at(&SEEDS, 1);
    let mut scores = ProjectionScores::new();
    let target = ProjectionTarget {
        layer,
        group,
        timeline,
    };
    let candidates = conv.score_belief_groups(
        &builder.schema().layers[0],
        target,
        &probe,
        None,
        &mut scores,
        Some(&arena),
    );

    assert_eq!(
        candidates.len(),
        1,
        "the layer being scored IS the projection's own target, so it must \
         still be scored despite gathered = false"
    );
    assert_eq!(
        candidates[0].1.len(),
        SEEDS.len(),
        "all of its own turns are candidates"
    );
    let s0 = scores.turn(timeline, TurnIndex(0));
    let s1 = scores.turn(timeline, TurnIndex(1));
    let s2 = scores.turn(timeline, TurnIndex(2));
    assert!(
        s1 > s0 && s1 > s2,
        "self-match still ranks the probed turn highest when not gathered: \
         s0={s0}, s1={s1}, s2={s2}"
    );
}

/// A coupled tool round-trip (a code-read scope) must be scored as ONE
/// exchange: the call turn and its response turn share a single normalized
/// score, so provenance selecting either half brings in the whole pair. Turn 0
/// is coupled to turn 1 (its response); a probe drawn from turn 0 must lift
/// BOTH to the same score, above the uncoupled turn 2. Nine turns, so eight
/// exchanges compete.
#[test]
fn score_belief_groups_scores_a_coupled_pair_as_one_exchange() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(13).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    write_seeded(&conv, timeline, &["repo_map"], &SEEDS);
    // Couple turn 0 → turn 1: they are the two halves of one round-trip.
    conv.couple_turn(timeline, 0)
        .expect("couple turn 0 to its response");

    // Probe drawn from the CALL turn. Its response is another token, so on
    // its own it would score as any other turn; grouping lifts it to turn 0's.
    let probe = probe_at(&SEEDS, 0);
    let mut scores = ProjectionScores::new();
    let target = ProjectionTarget {
        layer,
        group,
        timeline,
    };
    let candidates = conv.score_belief_groups(
        &builder.schema().layers[0],
        target,
        &probe,
        None,
        &mut scores,
        Some(&arena),
    );

    assert_eq!(candidates.len(), 1);
    assert_eq!(
        candidates[0].1.len(),
        SEEDS.len(),
        "both halves + the uncoupled turns"
    );
    let s0 = scores.turn(timeline, TurnIndex(0));
    let s1 = scores.turn(timeline, TurnIndex(1));
    let s2 = scores.turn(timeline, TurnIndex(2));
    assert_eq!(
        s0, s1,
        "the coupled call and response share one exchange score: s0={s0}, s1={s1}"
    );
    assert!(
        s0 > s2 && s0 > 0.0,
        "the matched exchange must outscore the uncoupled turn: s0={s0}, s2={s2}"
    );
}

const TWO_LAYER_YAML: &str = r#"
system_prompt:
  sections:
    - id: frame
      content: "frame"
layers:
  - name: mem
    window: 8000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 40
    groups:
      - id: clusters
        selection: { kind: top_k, k: 2 }
  - name: dialogue
    window: 8000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 100
    groups:
      - id: convo
        selection: { kind: conversation, recent: 4, historical_top_k: 8 }
"#;

/// The `clusters` group and the `dialogue` target of [`TWO_LAYER_YAML`]:
/// `(builder, mem layer, clusters, dialogue layer, convo)`.
fn two_layers() -> (Builder, LayerId, GroupId, LayerId, GroupId) {
    let builder = Builder::from_yaml(TWO_LAYER_YAML).unwrap();
    let mem = builder.id_for_layer("mem").unwrap();
    let clusters = builder.id_for_group("clusters").unwrap();
    let dialogue = builder.id_for_layer("dialogue").unwrap();
    let convo = builder.id_for_group("convo").unwrap();
    (builder, mem, clusters, dialogue, convo)
}

/// Regression: `score_beliefs` must score belief-driven turn groups in EVERY
/// layer, not just the target layer. The `clusters` group lives in the `mem`
/// layer while the projection target is the `dialogue` layer; before the fix
/// the scan only covered the target layer, leaving `clusters` on all-zero
/// scores.
#[test]
fn score_beliefs_scores_a_group_in_a_non_target_layer() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    let mem_tl = TimelineId::from_raw(11).unwrap();
    conv.register_timeline(mem_tl, mem_layer, clusters);
    write_seeded(&conv, mem_tl, &[], &SEEDS);

    let dlg_tl = TimelineId::from_raw(22).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };
    let probe = probe_at(&SEEDS, 1);
    let (scores, cands) = conv.score_beliefs(builder.schema(), target, &probe, None, Some(&arena));

    let s0 = scores.turn(mem_tl, TurnIndex(0));
    let s1 = scores.turn(mem_tl, TurnIndex(1));
    let s2 = scores.turn(mem_tl, TurnIndex(2));
    assert!(
        s1 > s0 && s1 > s2 && s1 > 0.0,
        "non-target clusters group must be scored: s0={s0}, s1={s1}, s2={s2}"
    );
    assert!(
        cands.iter().any(|(gid, _)| *gid == clusters),
        "clusters candidates must be reported for the challenger",
    );
}

/// Self-local ingest gate: when the projection TARGET is on an append-only
/// ingest layer, every belief group — including non-target cross-layer ones —
/// is masked to the target's own timeline, so the clusters group (which HAS
/// matching turns on `mem_tl`) scores NOTHING.
#[test]
fn append_only_target_masks_belief_groups_self_local() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    let mem_tl = TimelineId::from_raw(11).unwrap();
    conv.register_timeline(mem_tl, mem_layer, clusters);
    write_seeded(&conv, mem_tl, &[], &SEEDS);

    let dlg_tl = TimelineId::from_raw(22).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    conv.mark_layer_append_only(dialogue_layer);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };
    let probe = probe_at(&SEEDS, 1);
    let (scores, cands) = conv.score_beliefs(builder.schema(), target, &probe, None, Some(&arena));

    for i in turn_indices() {
        assert_eq!(scores.turn(mem_tl, i), 0.0);
    }
    assert!(
        !cands.iter().any(|(gid, _)| *gid == clusters),
        "append-only target: cross-layer clusters group must NOT be scored",
    );
}

/// Regression: a belief-driven group holding MANY conversations
/// (`code_reading` declares one timeline per file) must have EVERY
/// conversation scored, not just the first-registered one. Both files carry
/// the same nine tokens, so their turn indices collide — the ambiguity the
/// (timeline, index) key resolves.
#[test]
fn score_belief_groups_scores_every_conversation_in_a_multi_file_group() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    let file_a = TimelineId::from_raw(201).unwrap();
    let file_b = TimelineId::from_raw(202).unwrap();
    for tl in [file_a, file_b] {
        conv.register_timeline(tl, mem_layer, clusters);
        write_seeded(&conv, tl, &["repo_map"], &SEEDS);
    }

    let dlg_tl = TimelineId::from_raw(299).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };
    let probe = probe_at(&SEEDS, 1);
    let (scores, cands) = conv.score_beliefs(builder.schema(), target, &probe, None, Some(&arena));

    for (label, tl) in [("file_a", file_a), ("file_b", file_b)] {
        let s0 = scores.turn(tl, TurnIndex(0));
        let s1 = scores.turn(tl, TurnIndex(1));
        let s2 = scores.turn(tl, TurnIndex(2));
        assert!(
            s1 > 0.0 && s1 > s0 && s1 > s2,
            "{label}: probed turn 1 must be scored highest, not left at 0: \
             s0={s0}, s1={s1}, s2={s2}",
        );
    }
    let cluster_cands = cands
        .iter()
        .find(|(g, _)| *g == clusters)
        .map(|(_, c)| c)
        .expect("clusters group reported candidates");
    assert_eq!(
        cluster_cands.len(),
        2 * SEEDS.len(),
        "every turn from each of the two files"
    );
    assert!(cluster_cands.iter().any(|(k, _)| k.timeline == file_a));
    assert!(cluster_cands.iter().any(|(k, _)| k.timeline == file_b));
}

/// **A group's assembled files are kept between scans and gathered afresh
/// once the substrate moves.** A second scan with nothing changed scores every
/// turn exactly as the first did. A file registered between scans is scored by
/// the next one.
#[test]
fn a_kept_group_assembly_scores_alike_and_a_new_file_is_seen() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();
    let write_file = |tl: TimelineId| {
        conv.register_timeline(tl, mem_layer, clusters);
        write_seeded(&conv, tl, &["repo_map"], &SEEDS);
    };
    let file_a = TimelineId::from_raw(211).unwrap();
    write_file(file_a);
    let dlg_tl = TimelineId::from_raw(298).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };
    let probe = probe_at(&SEEDS, 1);
    let scan = || conv.score_beliefs(builder.schema(), target, &probe, None, Some(&arena));
    let (first, _) = scan();
    let (second, _) = scan();
    for i in turn_indices() {
        assert_eq!(
            first.turn(file_a, i).to_bits(),
            second.turn(file_a, i).to_bits(),
            "turn {i:?} scored alike from the kept assembly",
        );
    }
    let file_b = TimelineId::from_raw(212).unwrap();
    write_file(file_b);
    let (third, cands) = scan();
    assert!(
        third.turn(file_b, TurnIndex(1)) > 0.0,
        "the file written between scans is scored",
    );
    let cluster_cands = cands
        .iter()
        .find(|(g, _)| *g == clusters)
        .map(|(_, c)| c)
        .expect("clusters group reported candidates");
    assert_eq!(cluster_cands.len(), 2 * SEEDS.len(), "both files' turns");
}

/// **Documents of one exchange compete with each other, and a probe reads
/// the same however often it is scored.** A group of one-turn conversations is
/// one score competition: the document a probe is drawn from wins, every
/// document it carries a token of scores, and the one document it carries
/// nothing of reads 0. Nothing is learned between scans, so the three scans
/// are bit for bit alike.
#[test]
fn one_exchange_documents_compete_as_one_pool() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    // Nine documents the probe carries a token of, and a tenth it does not.
    let seeds: Vec<u64> = SEEDS.iter().copied().chain([0x7777]).collect();
    let docs: Vec<TimelineId> = (0..seeds.len())
        .map(|i| TimelineId::from_raw(301 + i as u64).unwrap())
        .collect();
    for (tl, &seed) in docs.iter().zip(&seeds) {
        conv.register_timeline(*tl, mem_layer, clusters);
        write_seeded(&conv, *tl, &["repo_map"], &[seed]);
    }
    let dlg_tl = TimelineId::from_raw(399).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };

    let probe = probe_at(&SEEDS, 2);
    let scan = || {
        let (scores, _) = conv.score_beliefs(builder.schema(), target, &probe, None, Some(&arena));
        docs.iter()
            .map(|tl| scores.turn(*tl, TurnIndex(0)))
            .collect::<Vec<f32>>()
    };
    let got = scan();
    for (i, s) in got.iter().enumerate().take(SEEDS.len()) {
        assert!(*s > 0.0, "document {i} holds a probe token: {got:?}");
        if i != 2 {
            assert!(got[2] > *s, "the drawn document wins: {got:?}");
        }
    }
    assert_eq!(got[SEEDS.len()], 0.0, "no token of it: {got:?}");
    for _ in 0..2 {
        let again = scan();
        assert_eq!(
            got.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            again.iter().map(|s| s.to_bits()).collect::<Vec<_>>(),
            "a rescan learns nothing and reads alike"
        );
    }
}

/// **A rescan reads the resident gallery and scores bit for bit alike.** The
/// resolver's whole path — build, cache, segmented scan, per-file split,
/// normalize — twice: the second scan finds every turn of both files resident
/// and uploads nothing. Skips without CUDA.
#[test]
fn a_rescan_reads_the_resident_gallery_and_scores_alike() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    let file_a = TimelineId::from_raw(401).unwrap();
    let file_b = TimelineId::from_raw(402).unwrap();
    for tl in [file_a, file_b] {
        conv.register_timeline(tl, mem_layer, clusters);
        write_seeded(&conv, tl, &["repo_map"], &SEEDS);
    }
    let dlg_tl = TimelineId::from_raw(499).unwrap();
    conv.register_timeline(dlg_tl, dialogue_layer, convo);
    let target = ProjectionTarget {
        layer: dialogue_layer,
        group: convo,
        timeline: dlg_tl,
    };
    let probe = probe_at(&SEEDS, 1);
    let all_scores = |arena: &dyn BeliefArena| {
        let mut scores = ProjectionScores::new();
        conv.score_belief_groups(
            &builder.schema().layers[0],
            target,
            &probe,
            None,
            &mut scores,
            Some(arena),
        );
        let mut v = Vec::new();
        for tl in [file_a, file_b] {
            for i in turn_indices() {
                v.push(scores.turn(tl, i).to_bits());
            }
        }
        v
    };

    let first = all_scores(&arena);
    let bytes = arena.resident_bytes();
    let second = all_scores(&arena);
    assert_eq!(first, second, "the resident-hit scan equals the first");
    assert_eq!(
        arena.resident_turns(),
        2 * SEEDS.len(),
        "both files' turns resident"
    );
    assert_eq!(arena.resident_bytes(), bytes, "and nothing re-uploaded");
    assert!(
        first.iter().any(|&s| f32::from_bits(s) > 0.0),
        "the scan scored something"
    );
}

const COLLECTION_YAML: &str = r#"
system_prompt:
  items:
    - kind: section
      id: frame
      content: "frame"
    - kind: collection
      name: tools
      selection: { kind: top_k, k: 2 }
      policy:
        tags: ["alpha", "beta", "delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"]
      sections:
        - id: alpha
          content: "alpha tool"
        - id: beta
          content: "beta tool"
        - id: gamma
          content: "gamma tool"
        - id: delta
          content: "delta tool"
        - id: epsilon
          content: "epsilon tool"
        - id: zeta
          content: "zeta tool"
        - id: eta
          content: "eta tool"
        - id: theta
          content: "theta tool"
        - id: iota
          content: "iota tool"
        - id: kappa
          content: "kappa tool"
layers:
  - name: mem
    window: 8000
    summary:
      turns:
        max_tokens: 256
        user:
          system_prompt: compress
          user_prompt: compress
        assistant:
          system_prompt: compress
          user_prompt: compress
    score_formula: max
    budget:
      priority: 40
    groups:
      - id: clusters
        selection: { kind: top_k, k: 2 }
"#;

/// A window of `len` seeded tokens from `from` on.
fn run(from: u64, len: usize) -> Vec<SigRecord> {
    (0..len as u64).map(|t| seeded_record(from + t)).collect()
}

/// [`COLLECTION_YAML`]'s exemplars as `(member, first seed, tokens)`: windows
/// of 40, 17, 33 and 8 tokens for alpha and beta, across arena pages, and one
/// of 5 for each of the seven members after gamma; gamma has none.
fn collection_exemplars() -> Vec<(&'static str, u64, usize)> {
    let mut exemplars: Vec<(&'static str, u64, usize)> = vec![
        ("alpha", 0x1_0000, 40),
        ("alpha", 0x2_0000, 17),
        ("beta", 0x3_0000, 33),
        ("beta", 0x4_0000, 8),
    ];
    let rest = ["delta", "epsilon", "zeta", "eta", "theta", "iota", "kappa"];
    exemplars.extend(
        rest.iter()
            .enumerate()
            .map(|(i, &m)| (m, 0x10_0000 * (i as u64 + 1), 5)),
    );
    exemplars
}

/// Record [`collection_exemplars`] as tagged turns: each exemplar's member,
/// stream id and window, in recording order.
fn record_collection(
    conv: &Conversation,
    builder: &Builder,
) -> Vec<(&'static str, StreamId, Vec<SigRecord>)> {
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(21).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    collection_exemplars()
        .into_iter()
        .map(|(member, from, len)| {
            let window = run(from, len);
            let sid = write_turn(conv, timeline, &[member], &window);
            (member, sid, window)
        })
        .collect()
}

/// A probe drawn from alpha's first exemplar — six of its tokens — carrying
/// the first token of every other exemplar, so nine members take a vote,
/// among filler ([`with_filler`]).
fn collection_probe() -> Vec<ProbeRows> {
    let mut probe: Vec<ProbeRows> = (0..6).map(|t| seeded_rows(0x1_0000 + 3 * t)).collect();
    probe.extend(
        collection_exemplars()
            .iter()
            .skip(1)
            .map(|&(_, from, _)| seeded_rows(from)),
    );
    with_filler(probe)
}

/// **The collection scan ranks the member a probe is drawn from first.** The
/// gallery is tag-scoped turns whose tag names a section; a probe drawn from
/// an alpha exemplar puts alpha first, and gamma, with no exemplar, reads
/// zero. A second scan hits the arena's index cache and scores bit for bit
/// alike.
#[test]
fn the_collection_scan_ranks_the_member_a_probe_is_drawn_from_first() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(COLLECTION_YAML).unwrap();
    record_collection(&conv, &builder);
    let probe = collection_probe();
    let sp = &builder.schema().system_prompt;
    let coll = sp.collection_named("tools").expect("tools collection");
    let scores = conv.score_belief_collections(sp, &probe, None, Some(&arena));
    let of = |name: &str| {
        let s = coll.sections.iter().find(|s| s.name == name).unwrap();
        scores.section(s.id)
    };
    for s in coll.sections.iter().filter(|s| s.name != "alpha") {
        assert!(
            of("alpha") > of(&s.name),
            "alpha must dominate: alpha={}, {}={}",
            of("alpha"),
            s.name,
            of(&s.name)
        );
    }
    assert_eq!(of("gamma"), 0.0, "gamma has no gallery exemplars");
    let again = conv.score_belief_collections(sp, &probe, None, Some(&arena));
    for s in &coll.sections {
        assert_eq!(
            scores.section(s.id).to_bits(),
            again.section(s.id).to_bits(),
            "cached collection scan must be bit-identical"
        );
    }
}

/// **A collection's members read as robust z-scores among themselves on the
/// probe, cut to the pool** — bit for bit `robust_band` and `pooled_band` over
/// the arena's own raw scan of the gallery, built here from the public pieces
/// (`docs/provenance_selection_v2.md` §4.5).
#[test]
fn a_collection_reads_its_members_as_robust_z_among_themselves() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(COLLECTION_YAML).unwrap();
    let corpus = record_collection(&conv, &builder);
    let probe = collection_probe();
    let sp = &builder.schema().system_prompt;
    let coll = sp.collection_named("tools").expect("tools collection");
    let names: Vec<&str> = coll.sections.iter().map(|s| s.name.as_str()).collect();
    let case = |m: &str| names.iter().position(|n| *n == m).unwrap();
    let weights = &coll.policy.layer_weights;
    let segment = PagedSegment {
        windows: corpus
            .iter()
            .map(|(m, sid, w)| PagedWindow {
                sid: *sid,
                fingerprint: sid.0,
                turn: w.into(),
                start: 0,
                end: w.len(),
                case: case(m),
            })
            .collect(),
        n_cases: names.len(),
        holder: Holder::Shared,
        groups: GroupSet::weighed(weights, SIG_LAYERS),
        keep: coll.policy.scan.gallery_keep,
        law: coll.policy.scan.law,
    };
    let raw = arena
        .scan_weighted(&[segment], &[&probe], weights)
        .expect("the reference scan")
        .remove(0);
    assert!(
        raw.iter().filter(|&&r| r > 0.0).count() >= 8,
        "the fixture gives the competition its sample: {raw:?}"
    );
    let want = pooled_band(&robust_band::<&str>(&raw, None), &raw, Pool::START);

    let got = conv.score_belief_collections(sp, &probe, None, Some(&arena));
    for (s, want) in coll.sections.iter().zip(&want) {
        assert_eq!(
            got.section(s.id).to_bits(),
            want.to_bits(),
            "section {}: {} against the robust band's {want}",
            s.name,
            got.section(s.id)
        );
    }
}

#[test]
fn score_belief_groups_ignores_recency_groups_and_empty_probe() {
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(9).expect("timeline id");
    conv.register_timeline(timeline, layer, group);

    // An empty probe scores nothing and reports no candidates.
    let mut scores = ProjectionScores::new();
    let target = ProjectionTarget {
        layer,
        group,
        timeline,
    };
    let candidates = conv.score_belief_groups(
        &builder.schema().layers[0],
        target,
        &[],
        None,
        &mut scores,
        None,
    );
    assert!(candidates.is_empty(), "empty probe → no scan");
}
