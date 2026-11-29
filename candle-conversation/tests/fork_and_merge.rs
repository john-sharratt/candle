//! A fork continues its trunk from the trunk's last sealed turn, and merges back
//! behind the trunk's head by reference (`docs/fork_and_merge.md` §11.6).
//!
//! Runs the hybrid model's small preset — attention and a recurrence, the shape
//! the design's memory rules are about — on a CUDA GPU:
//! ```bash
//! cargo test --release -p candle-conversation --features hub --test fork_and_merge -- --test-threads=1 --nocapture
//! ```

use candle_conversation::{
    models::{Model, ModelBuilder},
    projection::{TimelineId, TurnIndex},
    ConversationEngine, MergeRecord, SamplingConfig, Sequence, MERGING_KEY,
};
use tempfile::TempDir;

const TEST_MODEL: Model = Model::Qwen35_0_8B_Q8;

const VAULT: &str = "The vault code is 4817. Remember it.";
const COURIER: &str = "The courier's name is Halvard. Remember it.";
const SHIP: &str = "The ship leaves at dawn. Remember it.";
/// A colour nobody would guess for a lounge: an answer of it is a recall.
const LIGHTS: &str = "The lounge lights are violet now. Remember it.";
const ASK_LIGHTS: &str = "What colour are the lounge lights? One word.";
const ASK_VAULT: &str = "What is the vault code? Answer with the number only.";

fn test_builder() -> ModelBuilder {
    TEST_MODEL
        .builder()
        // Greedy, with a light penalty on the last few dozen tokens: the small
        // model otherwise falls into a loop of its own reasoning and never
        // reaches the answer it already has.
        .sampling(SamplingConfig {
            repeat_penalty: 1.15,
            repeat_last_n: 64,
            ..SamplingConfig::argmax()
        })
        .seed(42)
        // The model reasons before it answers; a fact recalled from context
        // shows in the reasoning or the answer, and either is the recall.
        .max_response_tokens(256)
        .max_concurrent(4)
}

/// An engine on a substrate of its own, which lives as long as the directory
/// does: the crate's default workspace belongs to whichever model wrote it
/// first, and every test here needs the substrate's history to be its own.
fn engine() -> (ConversationEngine, TempDir) {
    let device = candle::Device::cuda_if_available(0).expect("a CUDA device");
    let workspace = tempfile::tempdir().expect("a workspace");
    let engine = test_builder()
        .workspace_path(workspace.path())
        .engine(&device)
        .expect("the model loads");
    (engine, workspace)
}

/// A trunk that has sealed the vault code and the courier's name.
fn trunk(engine: &ConversationEngine) -> Sequence {
    let prompt = test_builder().format_system_prompt();
    let mut trunk = engine
        .new_conversation(&prompt, test_builder().conversation_config())
        .expect("the trunk");
    trunk.insert_turn(VAULT, "Noted.").expect("the vault turn");
    trunk
        .insert_turn(COURIER, "Noted.")
        .expect("the courier turn");
    trunk
}

/// The user half of every turn of `timeline` that holds one, by index.
fn user_halves(seq: &Sequence, timeline: TimelineId) -> Vec<(u32, String)> {
    seq.sealed_turns(timeline)
        .iter()
        .filter_map(|t| {
            seq.resolve_turn_text(timeline, t.index)
                .map(|(user, _)| (t.index, user))
        })
        .collect()
}

/// The turns of `trunk` that `seq`'s next turn is projected with.
fn trunk_turns_framed(seq: &Sequence, trunk: TimelineId) -> Vec<u32> {
    let dump = seq.prompt_dump().expect("the next turn is projected");
    let mut held: Vec<u32> = dump
        .pieces
        .iter()
        .filter(|p| p.timeline == Some(trunk.raw()))
        .filter_map(|p| p.index)
        .collect();
    held.dedup();
    held
}

/// For each turn of `timeline` holding tokens: its index, its token count, and
/// how many tokens each layer of its resident K/V covers.
fn kv_coverage(engine: &ConversationEngine, timeline: TimelineId) -> Vec<(u32, usize, Vec<usize>)> {
    let conversation = engine.conversation();
    let view = conversation.read();
    (0..view.turn_count(timeline))
        .map(TurnIndex)
        .filter_map(|idx| {
            let tokens = view.token_ids_of(timeline, idx).len();
            (tokens > 0).then(|| {
                let layers = view
                    .turn_sealed_of(timeline, idx)
                    .map(|seqs| seqs.iter().map(|s| s.token_count).collect())
                    .unwrap_or_default();
                (idx.0, tokens, layers)
            })
        })
        .collect()
}

/// Every turn of `timeline` holds K/V for each of its tokens in every layer.
fn assert_kv_whole(engine: &ConversationEngine, timeline: TimelineId, whose: &str) {
    for (idx, tokens, layers) in kv_coverage(engine, timeline) {
        assert!(
            !layers.is_empty() && layers.iter().all(|&n| n == tokens),
            "{whose} turn {idx}: {tokens} tokens, resident K/V covers {layers:?}"
        );
    }
}

/// Every byte of `seq`'s live recurrent memory, layer by layer.
fn memory_bytes(seq: &Sequence) -> Vec<u8> {
    seq.memory()
        .expect("the memory reads")
        .unwrap_or_default()
        .iter()
        .flat_map(|l| l.state.iter().chain(l.conv_tail.iter()).copied())
        .collect()
}

fn answers(seq: &mut Sequence, question: &str, expected: &str) {
    let reply = seq.send_turn(question).expect("the question is answered");
    assert!(
        reply.text.to_lowercase().contains(expected),
        "asked {question:?}, answered {:?} — expected {expected:?}",
        reply.text
    );
}

/// **A fork carries its trunk up to its fork point, and merges behind the
/// head**: the fork's turn lands right after the turn it was forked at, the
/// trunk's turn sealed meanwhile is moved on top, and the merged history
/// recalls every fact as the same history written straight does — its memory
/// having taken the fork in at the head while its K/V holds it behind.
#[test]
fn a_fork_merges_behind_the_head_and_the_trunk_reads_it() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();

    let mut fork = trunk.fork_continuing().expect("the fork");
    trunk
        .insert_turn(SHIP, "Noted.")
        .expect("the trunk seals meanwhile");
    assert_eq!(
        trunk_turns_framed(&fork, trunk_tl),
        vec![0, 1],
        "the fork holds the trunk up to its fork point and nothing sealed since"
    );
    fork.insert_turn(LIGHTS, "Done.")
        .expect("the fork's own turn");

    assert_kv_whole(&engine, fork.timeline_id(), "the fork's");
    assert_kv_whole(&engine, trunk_tl, "the trunk's");
    let before = memory_bytes(&trunk);
    let merged = trunk.merge_fork(fork.timeline_id()).expect("the merge");
    assert_kv_whole(&engine, trunk_tl, "the merged trunk's");
    assert_eq!(merged.fork_turns, 3..4, "the fork's turn at the next index");
    assert_eq!(merged.moved, vec![(2, 4)], "the trunk's own turn on top");
    assert_eq!(
        user_halves(&trunk, trunk_tl)
            .into_iter()
            .map(|(_, user)| user)
            .collect::<Vec<_>>(),
        vec![VAULT, COURIER, LIGHTS, SHIP],
        "the fork right after its fork point, the trunk's own turn on top"
    );
    assert!(!before.is_empty(), "the hybrid model carries a memory");
    assert!(
        memory_bytes(&trunk) != before,
        "the memory took the fork's turns in"
    );
    assert_eq!(trunk.pending_merge(), None, "the merge is finished");
    assert_eq!(
        trunk_turns_framed(&trunk, trunk_tl),
        vec![0, 1, 3, 4],
        "the trunk's next turn is projected over the merged history"
    );

    // The same history written straight, its memory and its K/V in one order:
    // what the merged history must read as well as.
    let mut straight = self::trunk(&engine);
    straight.insert_turn(LIGHTS, "Done.").expect("the lights");
    straight.insert_turn(SHIP, "Noted.").expect("the ship");
    for (question, fact) in FACTS {
        let control = recalls(&straight, question, fact);
        let after_merge = recalls(&trunk, question, fact);
        assert!(
            control && after_merge,
            "{question:?}: written straight the history recalls {fact:?}: {control}; merged: \
             {after_merge}"
        );
    }
}

/// **A fork reads its trunk's newest turns**: everything up to its fork point
/// is framed, resident, and recalled — the turn it was forked at included.
#[test]
fn a_fork_reads_its_trunks_newest_turns() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();
    trunk.insert_turn(LIGHTS, "Done.").expect("the lights");
    trunk.insert_turn(SHIP, "Noted.").expect("the ship");

    let reader = trunk.fork_continuing().expect("a reader");
    assert_eq!(trunk_turns_framed(&reader, trunk_tl), vec![0, 1, 2, 3]);
    assert_kv_whole(&engine, trunk_tl, "the trunk's");
    drop(reader);
    for (question, fact) in FACTS {
        assert!(
            recalls(&trunk, question, fact),
            "{question:?} did not recall {fact:?}"
        );
    }
}

/// Each fact the trunks hold, and the question that recalls it.
const FACTS: [(&str, &str); 4] = [
    (ASK_VAULT, "4817"),
    ("What is the courier's name? One word.", "halvard"),
    (ASK_LIGHTS, "violet"),
    ("When does the ship leave? One word.", "dawn"),
];

/// Whether a fresh fork of `trunk`, asked `question`, answers with `fact`.
fn recalls(trunk: &Sequence, question: &str, fact: &str) -> bool {
    let mut reader = trunk.fork_continuing().expect("a reader");
    let reply = reader
        .send_turn(question)
        .expect("the question is answered");
    let recalled = reply.text.to_lowercase().contains(fact);
    eprintln!(
        "{} asked {question:?}, recalled {fact:?}: {recalled}",
        trunk.timeline_id()
    );
    if !recalled {
        eprintln!("answered {:?}", reply.text);
    }
    recalled
}

/// **A fork made while the trunk decodes continues the trunk's last sealed
/// turn**, and the running turn is none of it; the merge waits for the trunk
/// to seal it.
#[test]
fn a_fork_taken_during_a_trunk_turn_continues_its_last_sealed_turn() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();

    let running = trunk.submit_turn(SHIP).expect("the trunk's turn starts");
    let mut fork = trunk
        .fork_continuing()
        .expect("a fork while the trunk decodes");
    assert_eq!(trunk_turns_framed(&fork, trunk_tl), vec![0, 1]);
    answers(&mut fork, ASK_VAULT, "4817");
    assert!(
        trunk.merge_fork(fork.timeline_id()).is_err(),
        "a merge moves the trunk's tail, so it waits for the running turn"
    );
    let response = running.wait().expect("the trunk's turn completes");
    trunk
        .finish_turn(running, &response)
        .expect("the trunk's turn seals");

    let merged = trunk.merge_fork(fork.timeline_id()).expect("the merge");
    assert_eq!(merged.fork_turns, 3..4);
    assert_eq!(merged.moved, vec![(2, 4)]);
    assert_eq!(
        user_halves(&trunk, trunk_tl)
            .into_iter()
            .map(|(_, user)| user)
            .collect::<Vec<_>>(),
        vec![VAULT, COURIER, ASK_VAULT, SHIP]
    );
}

/// **The trunk's turn aborting touches no fork**: the fork, taken from the
/// last sealed turn, never held any of it, and merges right after that turn.
#[test]
fn a_trunk_turn_aborted_under_a_fork_leaves_the_fork_whole() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();

    let running = trunk.submit_turn(SHIP).expect("the trunk's turn starts");
    let mut fork = trunk
        .fork_continuing()
        .expect("a fork while the trunk decodes");
    drop(running);
    trunk.abort_turn();
    answers(&mut fork, ASK_VAULT, "4817");

    let merged = trunk.merge_fork(fork.timeline_id()).expect("the merge");
    let halves: Vec<String> = user_halves(&trunk, trunk_tl)
        .into_iter()
        .map(|(_, user)| user)
        .collect();
    assert_eq!(
        &halves[..3],
        &[VAULT, COURIER, ASK_VAULT],
        "the fork right after its fork point, whatever the aborted turn left"
    );
    assert_eq!(merged.fork_turns.len(), 1);
}

/// **A fork that sealed nothing leaves its trunk as it was**: its request
/// failed before its first turn, and there is nothing to place.
#[test]
fn a_fork_that_sealed_nothing_leaves_the_trunk_untouched() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();
    let before = user_halves(&trunk, trunk_tl);

    let fork = trunk.fork_continuing().expect("the fork");
    let merged = trunk.merge_fork(fork.timeline_id()).expect("the merge");
    assert!(merged.fork_turns.is_empty() && merged.moved.is_empty());
    assert_eq!(user_halves(&trunk, trunk_tl), before);
    assert_eq!(trunk.pending_merge(), None);
}

/// **A merge asked for again places nothing twice**: the fork is tombstoned
/// once its turns are the trunk's, as a restart finds a fork it already merged.
#[test]
fn a_fork_merged_twice_lands_once() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();
    let mut fork = trunk.fork_continuing().expect("the fork");
    fork.insert_turn(LIGHTS, "Done.").expect("the fork's turn");
    let fork_tl = fork.timeline_id();
    drop(fork);
    assert_eq!(
        trunk.merge_fork(fork_tl).expect("the merge").fork_turns,
        2..3
    );
    let once = user_halves(&trunk, trunk_tl);
    let again = trunk.merge_fork(fork_tl).expect("the merge asked again");
    assert!(again.fork_turns.is_empty() && again.moved.is_empty());
    assert_eq!(user_halves(&trunk, trunk_tl), once);
}

/// **A request forks without waiting on the trunk**: what the trunk is forked
/// from, taken between its turns, forks on another thread while the trunk
/// decodes, and continues the trunk's last sealed turn.
#[test]
fn a_fork_source_forks_while_the_trunk_decodes() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();
    let source = trunk.fork_source();
    assert_eq!(source.timeline(), trunk_tl);

    let running = trunk.submit_turn(SHIP).expect("the trunk's turn starts");
    let forked = std::thread::spawn(move || source.fork_continuing())
        .join()
        .expect("the forking thread")
        .expect("a fork while the trunk decodes");
    assert_eq!(trunk_turns_framed(&forked, trunk_tl), vec![0, 1]);
    let response = running.wait().expect("the trunk's turn completes");
    trunk
        .finish_turn(running, &response)
        .expect("the trunk's turn seals");
    let later = trunk.fork_source().fork_continuing().expect("a later fork");
    assert_eq!(trunk_turns_framed(&later, trunk_tl), vec![0, 1, 2]);
}

/// **A conversation's next generation continues it**: the new conversation's
/// history is the old one's up to its last sealed turn, and the facts sealed
/// there are recalled from it.
#[test]
fn a_continuation_reads_the_conversation_it_continues() {
    let (engine, _workspace) = engine();
    let trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();
    let mut next = trunk
        .fork_source()
        .continuation()
        .expect("the next generation");
    assert_ne!(next.timeline_id(), trunk_tl);
    assert_eq!(trunk_turns_framed(&next, trunk_tl), vec![0, 1]);
    answers(&mut next, ASK_VAULT, "4817");
}

/// **A merge recorded and not carried out is finished from the record**: the
/// state a crash leaves between writing the record and placing the first
/// turn. Its turns land where the record says, once.
#[test]
fn a_recorded_merge_is_finished_from_its_record() {
    let (engine, _workspace) = engine();
    let mut trunk = trunk(&engine);
    let trunk_tl = trunk.timeline_id();

    let mut fork = trunk.fork_continuing().expect("the fork");
    fork.insert_turn(LIGHTS, "Done — they are violet.")
        .expect("the fork's own turn");
    trunk
        .insert_turn(SHIP, "Noted.")
        .expect("the trunk seals meanwhile");
    let record = MergeRecord {
        fork: fork.timeline_id(),
        start: 3,
        tail_from: 2,
        placements: 2,
    };
    trunk
        .set_metadata(MERGING_KEY, &record.to_string())
        .expect("the record");
    assert_eq!(trunk.pending_merge(), Some(record));
    assert!(
        trunk.merge_fork(fork.timeline_id()).is_err(),
        "a second merge waits for the recorded one"
    );

    let merged = trunk
        .finish_pending_merge()
        .expect("the recorded merge finishes")
        .expect("there was one");
    assert_eq!(merged.fork_turns, 3..4);
    assert_eq!(merged.moved, vec![(2, 4)]);
    assert_eq!(
        user_halves(&trunk, trunk_tl)
            .into_iter()
            .map(|(_, user)| user)
            .collect::<Vec<_>>(),
        vec![VAULT, COURIER, LIGHTS, SHIP]
    );
    assert_eq!(
        trunk_turns_framed(&trunk, trunk_tl),
        vec![0, 1, 3, 4],
        "the trunk's next turn is projected over the merged history"
    );
    assert_eq!(
        trunk.finish_pending_merge().expect("nothing left"),
        None,
        "a finished merge is not finished twice"
    );
    answers(&mut trunk, ASK_LIGHTS, "violet");
}
