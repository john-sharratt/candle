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

use candle::Device;
use candle_conversation::normalization::{ChildKey, NormalizationCache, ScopeKey};
use candle_conversation::persistence::content_hash::turn_stream_id;
use candle_conversation::persistence::streams::StreamId;
use candle_conversation::projection::{
    Builder, CollectionWarm, Conversation, GalleryPreload, GroupId, LayerId, Observe,
    ProjectionTarget, TimelineId, TurnIndex,
};
use candle_conversation::provenance::gallery_arena::{
    BeliefArena, GroupSet, Holder, Keep, PagedSegment, PagedWindow,
};
use candle_conversation::provenance::sig_v2::fixtures::{
    activate, history, seeded_record, seeded_rows,
};
use candle_conversation::provenance::sig_v2::stored_probe;
use candle_conversation::provenance::{GalleryArena, ProbeRows, SigRecord, VoteLaw, SIG_LAYERS};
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

/// How many of a file's exchanges the ingest warm-up probes.
const WARM_INGEST_PROBES: usize = 8;

/// Seeds of three distinct one-token turns.
const SEEDS: [u64; 3] = [0xA0, 0xB0, 0xC0];

/// Eleven one-token turns' seeds: enough self-probes that the ingest warm-up
/// teaches a background past the eight samples it needs.
fn warm_seeds() -> [u64; 11] {
    std::array::from_fn(|i| 0x3000 + i as u64)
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
    let probe = vec![seeded_rows(SEEDS[1])];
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
        Observe::No,
        Some(&arena),
    );

    assert_eq!(candidates.len(), 1, "one belief-driven group scanned");
    assert_eq!(candidates[0].0, group);
    assert_eq!(candidates[0].1.len(), 3, "all three turns are candidates");
    let s0 = scores.turn(timeline, TurnIndex(0));
    let s1 = scores.turn(timeline, TurnIndex(1));
    let s2 = scores.turn(timeline, TurnIndex(2));
    assert!(
        s1 > s0 && s1 > s2,
        "probed turn 1 must score highest (self-match): s0={s0}, s1={s1}, s2={s2}"
    );
}

/// A three-turn `clusters` conversation for the preload tests, with the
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
            turns: 3,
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
    let arena = GalleryArena::sized_for(&device, 24 << 30).unwrap();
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
    let probe = vec![seeded_rows(SEEDS[1])];
    let scan = |arena: &GalleryArena| {
        let mut scores = ProjectionScores::new();
        conv.score_belief_groups(
            &builder.schema().layers[0],
            target,
            &probe,
            None,
            &mut scores,
            Observe::No,
            Some(arena),
        );
        (0..3)
            .map(|i| scores.turn(target.timeline, TurnIndex(i)).to_bits())
            .collect::<Vec<u32>>()
    };

    // On the 72 GB card, whatever card runs the test: the preload's own.
    let preloaded = GalleryArena::sized_for(&device, 72 << 30).unwrap();
    assert_eq!(
        conv.preload_galleries(builder.schema(), Some(&preloaded)),
        GalleryPreload {
            turns: 3,
            resident: 3,
            tokens: 3,
            skipped: false,
        }
    );
    assert_eq!(preloaded.resident_turns(), 3);
    let resident_bytes = preloaded.resident_bytes();
    let got = scan(&preloaded);
    assert_eq!(
        preloaded.resident_turns(),
        3,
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

    let probe = vec![seeded_rows(SEEDS[1])];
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
        Observe::No,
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
        3,
        "all three of its own turns are candidates"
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

/// Regression, the other half of the same fix: the ingest warm-up used to skip
/// any layer with `gathered = false` before it ever checked whether the layer
/// was an append-only ingest layer — so `code_reading` / `repo_map`, the ONLY
/// layers it ever warms, matched that skip the moment they were taken out of
/// cross-layer gather. Proven by effect: the warm-up's work names the layer,
/// and the SAME probe against the SAME turn scores differently once warming
/// has taught the layer's level.
#[test]
fn the_ingest_warm_up_still_warms_an_append_only_layer_when_not_gathered() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());

    let mut builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    conv.mark_layer_append_only(layer);
    assert!(builder.set_layer_gathered("mem", false));
    let timeline = TimelineId::from_raw(7).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    let seeds = warm_seeds();
    write_seeded(&conv, timeline, &["repo_map"], &seeds);

    let probe = vec![seeded_rows(seeds[1])];
    let target = ProjectionTarget {
        layer,
        group,
        timeline,
    };
    let score_of = |conv: &Conversation| {
        let mut scores = ProjectionScores::new();
        conv.score_belief_groups(
            &builder.schema().layers[0],
            target,
            &probe,
            None,
            &mut scores,
            Observe::No,
            Some(&arena),
        );
        scores.turn(timeline, TurnIndex(1))
    };

    let cold = score_of(&conv);
    let work = conv.ingest_warm_work(builder.schema());
    assert_eq!(
        work,
        vec![(layer, group, vec![timeline])],
        "the not-gathered ingest layer is warm work"
    );
    let warmed = conv.warm_ingest_timelines(builder.schema(), layer, group, &[timeline], &arena);
    assert_eq!(warmed, 1);
    let after = score_of(&conv);
    assert_ne!(
        cold, after,
        "the warm-up must have taught this layer's level despite gathered = false \
         (cold={cold}, warmed={after})"
    );
}

/// The raw scores `query` takes against `exchanges` with the exchanges at
/// `left_out` dropped, one case an exchange, on `arena` — the scan the ingest
/// warm-up and the live read make of one file, built from the public pieces.
fn file_scan(
    arena: &GalleryArena,
    timeline: TimelineId,
    exchanges: &[Vec<SigRecord>],
    query: &[ProbeRows],
    left_out: Option<usize>,
) -> Vec<f32> {
    let n = exchanges.len();
    let segment = PagedSegment {
        windows: (0..n)
            .filter(|&j| Some(j) != left_out)
            .map(|j| PagedWindow {
                sid: turn_stream_id(timeline.raw(), j as u32),
                fingerprint: j as u64,
                turn: (&exchanges[j]).into(),
                start: 0,
                end: exchanges[j].len(),
                case: j,
            })
            .collect(),
        n_cases: n,
        holder: Holder::Shared,
        groups: GroupSet::all(SIG_LAYERS),
        keep: Keep::All,
        law: VoteLaw::SINGLE,
    };
    arena
        .scan_weighted(&[segment], &[query], &[])
        .expect("the reference scan")
        .remove(0)
}

/// **The ingest warm-up scores each self-probe without its own exchange** —
/// bit for bit what the arena gives over the file's other exchanges, folded
/// with the probe's exchange as its answer.
///
/// A self-probe scored against a gallery that holds it matches itself on every
/// token, so every other exchange's background sample is exactly 0 and a live
/// hit reads past the whole background. The reference is built from the
/// arena's own scan and a fresh cache, then read with a probe that is none of
/// the turns, so a warm-up that left the exchange in reads a different level.
#[test]
fn the_ingest_warm_up_scores_each_probe_without_its_own_exchange() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(SCAN_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    conv.mark_layer_append_only(layer);
    let timeline = TimelineId::from_raw(9).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    let seeds = warm_seeds();
    let exchanges: Vec<Vec<SigRecord>> = seeds.iter().map(|&s| vec![seeded_record(s)]).collect();
    let sources: Vec<u64> = exchanges
        .iter()
        .map(|sigs| write_turn(&conv, timeline, &[], sigs).0)
        .collect();

    let n = exchanges.len();
    let scored = |query: &[ProbeRows], left_out: Option<usize>| -> Vec<(ChildKey, f32)> {
        let raw = file_scan(&arena, timeline, &exchanges, query, left_out);
        (0..n).map(|j| ChildKey::turn(j as u64)).zip(raw).collect()
    };
    let reference = NormalizationCache::default();
    let scope = ScopeKey::turn_group(group.raw() as u64, timeline.raw());
    // The warm-up self-probes a file's first `WARM_INGEST_PROBES` exchanges,
    // each teaching every other exchange; the rest are taught, never probed.
    for (k, sigs) in exchanges.iter().enumerate().take(WARM_INGEST_PROBES) {
        let query = stored_probe(sigs);
        reference.observe(
            &scope,
            sources[k],
            &scored(&query, Some(k)),
            Some(&ChildKey::turn(k as u64)),
            query.len(),
        );
    }
    let probe = vec![seeded_rows(0xD00D)];
    let want = reference.normalize(&scope, &scored(&probe, None), probe.len());

    let warmed = conv.warm_ingest_timelines(builder.schema(), layer, group, &[timeline], &arena);
    assert_eq!(warmed, 1);
    let mut scores = ProjectionScores::new();
    conv.score_belief_groups(
        &builder.schema().layers[0],
        ProjectionTarget {
            layer,
            group,
            timeline,
        },
        &probe,
        None,
        &mut scores,
        Observe::No,
        Some(&arena),
    );
    for (k, (_, want)) in want.iter().enumerate() {
        let got = scores.turn(timeline, TurnIndex(k as u32));
        assert_eq!(
            got.to_bits(),
            want.to_bits(),
            "turn {k}: the warm-up learned a different level ({got} vs {want})"
        );
    }
}

/// A coupled tool round-trip (a code-read scope) must be scored as ONE
/// exchange: the call turn and its response turn share a single normalized
/// score, so provenance selecting either half brings in the whole pair. Turn 0
/// is coupled to turn 1 (its response); a probe drawn from turn 0 must lift
/// BOTH to the same score, above the uncoupled turn 2.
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

    // Probe = the CALL turn's token. Its response is another token, so on its
    // own it would score near zero; grouping must lift it to turn 0's.
    let probe = vec![seeded_rows(SEEDS[0])];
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
        Observe::No,
        Some(&arena),
    );

    assert_eq!(candidates.len(), 1);
    assert_eq!(candidates[0].1.len(), 3, "both halves + the uncoupled turn");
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
    let probe = vec![seeded_rows(SEEDS[1])];
    let (scores, cands) = conv.score_beliefs(
        builder.schema(),
        target,
        &probe,
        None,
        Observe::No,
        Some(&arena),
    );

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
    let probe = vec![seeded_rows(SEEDS[1])];
    let (scores, cands) = conv.score_beliefs(
        builder.schema(),
        target,
        &probe,
        None,
        Observe::No,
        Some(&arena),
    );

    for i in 0..3 {
        assert_eq!(scores.turn(mem_tl, TurnIndex(i)), 0.0);
    }
    assert!(
        !cands.iter().any(|(gid, _)| *gid == clusters),
        "append-only target: cross-layer clusters group must NOT be scored",
    );
}

/// Regression: a belief-driven group holding MANY conversations
/// (`code_reading` declares one timeline per file) must have EVERY
/// conversation scored, not just the first-registered one. Both files carry
/// the same three tokens, so their turn indices collide — the ambiguity the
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
    let probe = vec![seeded_rows(SEEDS[1])];
    let (scores, cands) = conv.score_beliefs(
        builder.schema(),
        target,
        &probe,
        None,
        Observe::No,
        Some(&arena),
    );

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
        6,
        "three turns from each of the two files"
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
    let probe = vec![seeded_rows(SEEDS[1])];
    let scan = || {
        conv.score_beliefs(
            builder.schema(),
            target,
            &probe,
            None,
            Observe::No,
            Some(&arena),
        )
    };
    let (first, _) = scan();
    let (second, _) = scan();
    for i in 0..3 {
        assert_eq!(
            first.turn(file_a, TurnIndex(i)).to_bits(),
            second.turn(file_a, TurnIndex(i)).to_bits(),
            "turn {i} scored alike from the kept assembly",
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
    assert_eq!(cluster_cands.len(), 6, "both files' three turns");
}

/// **Documents of one exchange compete with each other.** A group of
/// one-turn conversations is one score competition: the document a probe is
/// drawn from wins, and a document it is not drawn from scores nothing —
/// scored, taught at seal, and scored again on the levels the pool learned.
#[test]
fn one_exchange_documents_compete_as_one_pool() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let (builder, mem_layer, clusters, dialogue_layer, convo) = two_layers();

    let seeds = [0x10u64, 0x20, 0x30, 0x40];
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

    let probe = vec![seeded_rows(seeds[2])];
    for observe in [
        Observe::No,
        Observe::Yes {
            tags: &[],
            source: 1,
        },
        Observe::No,
    ] {
        let (scores, _) = conv.score_beliefs(
            builder.schema(),
            target,
            &probe,
            None,
            observe,
            Some(&arena),
        );
        let got: Vec<f32> = docs
            .iter()
            .map(|tl| scores.turn(*tl, TurnIndex(0)))
            .collect();
        assert!(
            got[2] > 0.0,
            "the document the probe is drawn from: {got:?}"
        );
        for (i, s) in got.iter().enumerate().filter(|(i, _)| *i != 2) {
            assert_eq!(
                *s, 0.0,
                "document {i} is not what the probe is about: {got:?}"
            );
        }
    }
}

/// **A rescan reads the resident gallery and scores bit for bit alike.** The
/// resolver's whole path — build, cache, segmented scan, per-file split,
/// normalize — twice: the second scan finds all six turns resident and
/// uploads nothing. Skips without CUDA.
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
    let probe = vec![seeded_rows(SEEDS[1]), seeded_rows(SEEDS[2])];
    let all_scores = |arena: &dyn BeliefArena| {
        let mut scores = ProjectionScores::new();
        conv.score_belief_groups(
            &builder.schema().layers[0],
            target,
            &probe,
            None,
            &mut scores,
            Observe::No,
            Some(arena),
        );
        let mut v = Vec::new();
        for tl in [file_a, file_b] {
            for i in 0..3 {
                v.push(scores.turn(tl, TurnIndex(i)).to_bits());
            }
        }
        v
    };

    let first = all_scores(&arena);
    let bytes = arena.resident_bytes();
    let second = all_scores(&arena);
    assert_eq!(first, second, "the resident-hit scan equals the first");
    assert_eq!(arena.resident_turns(), 6, "six turns resident");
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
        tags: ["alpha", "beta"]
      sections:
        - id: alpha
          content: "alpha tool"
        - id: beta
          content: "beta tool"
        - id: gamma
          content: "gamma tool"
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

/// **The collection scan ranks the member a probe is drawn from first.** The
/// gallery is tag-scoped turns whose tag names a section — windows of 40, 17,
/// 33 and 8 tokens, across arena pages; a probe drawn from an alpha exemplar
/// puts alpha first, and gamma, with no exemplar, reads zero. A second scan
/// hits the arena's index cache and scores bit for bit alike.
#[test]
fn the_collection_scan_ranks_the_member_a_probe_is_drawn_from_first() {
    let Some(arena) = arena() else { return };
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let builder = Builder::from_yaml(COLLECTION_YAML).unwrap();
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(21).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    let exemplars: [(&str, u64, usize); 4] = [
        ("alpha", 0x1_0000, 40),
        ("alpha", 0x2_0000, 17),
        ("beta", 0x3_0000, 33),
        ("beta", 0x4_0000, 8),
    ];
    for (tag, from, len) in exemplars {
        write_turn(&conv, timeline, &[tag], &run(from, len));
    }

    let probe: Vec<ProbeRows> = (0..6).map(|t| seeded_rows(0x1_0000 + 3 * t)).collect();
    let sp = &builder.schema().system_prompt;
    let coll = sp.collection_named("tools").expect("tools collection");
    let scores = conv.score_belief_collections(sp, &probe, None, Observe::No, Some(&arena));
    let of = |name: &str| {
        let s = coll.sections.iter().find(|s| s.name == name).unwrap();
        scores.section(s.id)
    };
    assert!(
        of("alpha") > of("beta") && of("alpha") > 0.0,
        "alpha must dominate: alpha={}, beta={}",
        of("alpha"),
        of("beta")
    );
    assert_eq!(of("gamma"), 0.0, "gamma has no gallery exemplars");
    let again = conv.score_belief_collections(sp, &probe, None, Observe::No, Some(&arena));
    for s in &coll.sections {
        assert_eq!(
            scores.section(s.id).to_bits(),
            again.section(s.id).to_bits(),
            "cached collection scan must be bit-identical"
        );
    }
}

/// A tool-catalog-shaped collection: one scope tag (`tool`), and members named
/// by the second tag on each corpus turn — the shape the warm-up plans over.
const WARM_YAML: &str = r#"
system_prompt:
  items:
    - kind: section
      id: frame
      content: "frame"
    - kind: collection
      name: tools
      selection: { kind: top_k, k: 2 }
      policy:
        tags: ["tool"]
      sections:
        - id: alpha
          content: "alpha tool"
        - id: beta
          content: "beta tool"
        - id: gamma
          content: "gamma tool"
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

/// Record [`WARM_YAML`]'s corpus: five exemplars each for `alpha` and `beta`,
/// none for `gamma`, windows of different lengths. Returns each exemplar's
/// member, stream id and window in recording order.
fn record_warm_corpus(
    conv: &Conversation,
    builder: &Builder,
) -> Vec<(&'static str, StreamId, Vec<SigRecord>)> {
    let layer = builder.id_for_layer("mem").unwrap();
    let group = builder.id_for_group("clusters").unwrap();
    let timeline = TimelineId::from_raw(31).expect("timeline id");
    conv.register_timeline(timeline, layer, group);
    // Five exemplars a member: each is scored without its own member, so it
    // can teach only the other one, and ten probes teach the scope's pooled
    // background past the eight scoring samples it needs.
    let exemplars: [(&str, usize); 10] = [
        ("alpha", 40),
        ("alpha", 17),
        ("alpha", 25),
        ("alpha", 12),
        ("alpha", 30),
        ("beta", 33),
        ("beta", 8),
        ("beta", 21),
        ("beta", 14),
        ("beta", 27),
    ];
    exemplars
        .iter()
        .enumerate()
        .map(|(i, &(member, len))| {
            let window = run(0x10_0000 * (i as u64 + 1), len);
            let sid = write_turn(conv, timeline, &["tool", member], &window);
            (member, sid, window)
        })
        .collect()
}

/// **The warm-up scores each exemplar against the gallery without its own
/// member** — bit for bit what the arena gives over the other members'
/// windows, folded with the exemplar's member as its answer.
///
/// Scored against the whole gallery an exemplar self-matches: its own window
/// takes nearly every vote, every other member's background sample is ~0, and
/// a live score then lands past the top of every background. The reference
/// here is built from the arena's own scan and a fresh cache, so a warm-up
/// that left its own member in — or folded under another answer — reads a
/// different level.
#[test]
fn the_collection_warm_up_scores_each_exemplar_without_its_own_member() {
    let Some(arena) = arena() else { return };
    let builder = Builder::from_yaml(WARM_YAML).unwrap();
    let sp = &builder.schema().system_prompt;
    let coll = sp.collection_named("tools").expect("tools collection");
    let names: Vec<&str> = coll.sections.iter().map(|s| s.name.as_str()).collect();
    let probe: Vec<ProbeRows> = (0..6).map(|t| seeded_rows(0x10_0000 + 5 * t)).collect();

    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    let corpus = record_warm_corpus(&conv, &builder);
    let case = |m: &str| names.iter().position(|n| *n == m).unwrap();
    let weights = &coll.policy.layer_weights;
    let scored = |query: &[ProbeRows], left_out: Option<usize>| -> Vec<(ChildKey, f32)> {
        let segment = PagedSegment {
            windows: corpus
                .iter()
                .filter(|(m, _, _)| Some(case(m)) != left_out)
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
            .scan_weighted(&[segment], &[query], weights)
            .expect("the reference scan")
            .remove(0);
        names
            .iter()
            .zip(raw)
            .map(|(n, v)| (ChildKey::named(*n), v))
            .collect()
    };
    let reference = NormalizationCache::default();
    let scope = ScopeKey::collection(coll.id.raw() as u64, coll.name.as_str());
    for (member, sid, window) in &corpus {
        let query = stored_probe(window);
        let raw = scored(&query, Some(case(member)));
        reference.observe(
            &scope,
            sid.0,
            &raw,
            Some(&ChildKey::named(*member)),
            query.len(),
        );
    }
    let want = reference.normalize(&scope, &scored(&probe, None), probe.len());

    let cold = conv.score_belief_collections(sp, &probe, None, Observe::No, Some(&arena));
    let warm = conv.warm_collection_normalization(builder.schema(), Some(&arena));
    assert_eq!(
        warm,
        CollectionWarm {
            members: 2,
            probes: 10,
            gpu_probes: 10,
        },
        "two members have exemplars; all ten were folded, on the arena"
    );

    let got = conv.score_belief_collections(sp, &probe, None, Observe::No, Some(&arena));
    for (s, (_, want)) in coll.sections.iter().zip(&want) {
        assert_eq!(
            got.section(s.id).to_bits(),
            want.to_bits(),
            "section {}: the warm-up learned a different level",
            s.name
        );
    }
    assert!(
        coll.sections
            .iter()
            .any(|s| cold.section(s.id) != got.section(s.id)),
        "the warm-up changed no level — the probe scores exactly as it did cold"
    );
}

/// **Without an arena the collection warm-up folds nothing**: the scan is the
/// GPU's alone, so every member's background stays cold.
#[test]
fn the_collection_warm_up_without_an_arena_folds_nothing() {
    let builder = Builder::from_yaml(WARM_YAML).unwrap();
    let dir = tempfile::tempdir().unwrap();
    let conv = open_conversation(dir.path());
    activate();
    record_warm_corpus(&conv, &builder);
    assert_eq!(
        conv.warm_collection_normalization(builder.schema(), None),
        CollectionWarm {
            members: 2,
            probes: 10,
            gpu_probes: 0,
        }
    );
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
        Observe::No,
        None,
    );
    assert!(candidates.is_empty(), "empty probe → no scan");
}
