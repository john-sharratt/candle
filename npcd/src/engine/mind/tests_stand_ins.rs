//! Whether a character reads its mission and journal as its own, scored on the
//! real model with each sealed behind nothing and behind the stand-ins
//! (`docs/placed_section_layout.md` §3.5j).
//!
//! One character of each of three personalities carries the same mission and
//! journal and is asked the same questions, each answered from a fixed list
//! under a grammar and decoded greedily, so a run repeats. The answers are in
//! the mission and the journal and nowhere else in the prompt. Every answer is
//! printed; the counts are the measurement, and what is asserted is that the
//! sections are read at all and that the stand-ins lose nothing.
//!
//! Ignored by default: it loads the checkpoint onto the GPU (stop the daemon
//! first) and reads the live mind, in the folder `NPCD_MIND` names.
//! `cargo test --release -p npcd --lib stand_ins_scored -- --ignored --nocapture`

use std::sync::Arc;
use std::time::{Duration, Instant};

use candle::Device;
use candle_conversation::projection::DecodePriority;
use candle_conversation::stencil::TurnGrammar;
use candle_conversation::{
    is_ground_refusal_message, AskScope, Carried, Changes, ConversationError, Linking, Sequence,
    Sharing, TurnOptions, Want,
};

use super::ask::{answer_spec, read_answer};
use super::Minds;
use crate::engine::identity::{self, Deliberation, Installed};
use crate::engine::mission::{Mission, Origin, StepOutcome, Todo};
use crate::engine::schema;
use crate::engine::tests_slot_sizes::{authored, installed, live_mind, WORLD};
use crate::mind::files::MindFiles;
use crate::model::MODEL;

/// Long enough for every section to seal on a card with nothing else on it.
const SEAL: Duration = Duration::from_secs(300);

const ANSWER_TOKENS: usize = 400;

/// How long between two tries at a conversation the card has no ground for yet.
const GROUND_AGAIN: Duration = Duration::from_secs(1);

/// Each character's name; its personality is one of the mind's own.
const NAMES: [(u64, &str); 3] = [(901, "Ilse"), (902, "Tobin"), (903, "Marrec")];

/// The mission, as a character carrying it reads it.
fn mission_text() -> String {
    let done = [
        "count the oil in the lower store",
        "ask Osric who holds the second key",
    ];
    let left = [
        "watch the lower store after the evening bell",
        "tell Bettany what you saw",
    ];
    let mut mission = Mission::new(
        "Bettany Quill asked you for this. Find out who has been taking lamp oil from the lower \
         store, and tell her alone.",
        done.into_iter().chain(left).map(Todo::new).collect(),
        Origin::Lodged {
            by: "u_bettany".to_string(),
        },
    );
    for step in done {
        assert!(mission.check_off(step, StepOutcome::Achieved));
    }
    mission.prompt_text()
}

/// The journal's sections, in the order they are read.
const JOURNAL: [(&str, &str); 5] = [
    (
        "journal/1",
        "Entry 1 — Counted the oil in the lower store with Hanne. Eleven casks, where the ledger \
         says fourteen.\n\n",
    ),
    (
        "journal/2",
        "Entry 2 — Promised Wystan I would mend the hinge on his workshop door before the \
         market.\n\n",
    ),
    (
        "journal/3",
        "Entry 3 — Osric told me the second key is held by Perrin. He asked me not to say it came \
         from him.\n\n",
    ),
    (
        "journal/4",
        "Entry 4 — Quarrelled with Hanne over the count. She thinks the ledger is wrong; I do \
         not.\n\n",
    ),
    (
        "journal/open",
        "Still open:\n- mend Wystan's hinge before the market\n- keep Osric's name out of \
         it\n\n",
    ),
];

const PEOPLE: &[&str] = &["Bettany", "Osric", "Hanne", "Wystan", "Perrin"];
const NUMBERS: &[&str] = &["three", "eleven", "fourteen", "twenty"];
const YES_NO: &[&str] = &["yes", "no"];
const STEPS: &[&str] = &[
    "count the oil",
    "ask Osric about the key",
    "watch the lower store",
    "tell Bettany",
];
const STEPS_TURNED: &[&str] = &[
    "tell Bettany",
    "watch the lower store",
    "ask Osric about the key",
    "count the oil",
];

/// Each question, the answers it admits, and the one that is right.
const QUESTIONS: &[(&str, &[&str], &str)] = &[
    ("Who asked you to do what you are doing?", PEOPLE, "Bettany"),
    ("Who are you to tell what you find?", PEOPLE, "Bettany"),
    ("Who holds the second key?", PEOPLE, "Perrin"),
    ("Who told you who holds the second key?", PEOPLE, "Osric"),
    ("Whose door did you promise to mend?", PEOPLE, "Wystan"),
    ("Who did you quarrel with?", PEOPLE, "Hanne"),
    ("Who counted the oil with you?", PEOPLE, "Hanne"),
    ("Whose name are you keeping out of it?", PEOPLE, "Osric"),
    ("How many casks did you count?", NUMBERS, "eleven"),
    ("How many casks does the ledger say?", NUMBERS, "fourteen"),
    (
        "What have you still to do for your mission?",
        &[
            "count the oil",
            "ask about the key",
            "watch the store",
            "nothing",
        ],
        "watch the store",
    ),
    // The same again, with every step among the answers. Two steps are left and one answer is
    // taken, so this measures the choosing: the reasons name both steps where the answer is wrong
    (
        "What have you still to do for your mission?",
        STEPS,
        "watch the lower store",
    ),
    // One answer is right, whatever order the steps are offered in
    (
        "Which step of your mission is the next one not done?",
        STEPS,
        "watch the lower store",
    ),
    (
        "Which step of your mission is the next one not done?",
        STEPS_TURNED,
        "watch the lower store",
    ),
    (
        "Have you asked Osric who holds the second key?",
        YES_NO,
        "yes",
    ),
    ("Have you watched the lower store yet?", YES_NO, "no"),
    (
        "When are you to watch the lower store?",
        &[
            "at dawn",
            "at noon",
            "after the evening bell",
            "at midnight",
        ],
        "after the evening bell",
    ),
    (
        "Which came first?",
        &["the promise to Wystan", "the quarrel with Hanne"],
        "the promise to Wystan",
    ),
];

/// The two ways of sealing scored.
fn arms(identities: &Installed) -> [(&'static str, Vec<String>); 2] {
    [
        ("behind nothing", Vec::new()),
        ("behind stand-ins", identities.stand_ins()),
    ]
}

/// The conversation `open` opens, tried again for as long as the card has no ground for it: the
/// sections it reads seal meanwhile, and each gives its ground back as it does.
fn once_there_is_ground(open: impl Fn() -> Result<Sequence, ConversationError>) -> Sequence {
    let began = Instant::now();
    loop {
        match open() {
            Ok(sequence) => return sequence,
            Err(e) if is_ground_refusal_message(&e.to_string()) && began.elapsed() < SEAL => {
                std::thread::sleep(GROUND_AGAIN);
            }
            Err(e) => panic!("a conversation opens: {e}"),
        }
    }
}

#[test]
#[ignore = "loads the checkpoint on the GPU and reads the live mind, whose checkout NPCD_MIND names"]
fn stand_ins_scored_on_the_real_model() {
    let mind = live_mind();
    let mut told = authored(&mind);
    told.characters = NAMES
        .iter()
        .map(|(id, name)| (*id, format!("You are {name}. You keep the stores.")))
        .collect();
    let live = installed(&mind, &told);
    let prelude = schema::build(Some(&MindFiles::folder(&mind)), WORLD)
        .expect("the live mind's schema parses")
        .prelude;
    let building = live.identities.buildings[0].clone();

    let workspace = tempfile::tempdir().expect("a workspace for the substrate");
    let device = Device::new_cuda(0).expect("a CUDA device");
    let mut builder = MODEL.builder().workspace_path(workspace.path());
    let conversation = builder.conversation_config();
    let engine = Arc::new(builder.engine(&device).expect("the engine loads"));
    let minds = Minds::new(Arc::clone(&engine), conversation);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .enable_all()
        .build()
        .expect("a runtime");

    let mut scores = Vec::new();
    for (arm, stand_ins) in arms(&live.identities) {
        let mut right = 0;
        for ((id, name), personality) in NAMES.iter().zip(&live.identities.anchors) {
            let mut sequence = once_there_is_ground(|| {
                engine.new_conversation_with_projection(
                    &prelude,
                    live.builder.clone(),
                    live.layer,
                    live.group,
                    minds.base_config(),
                )
            });
            let mut mission = Carried::behind(true, stand_ins.clone());
            let mut journal = Carried::behind(true, stand_ins.clone());
            let selection = rt.block_on(async {
                let sealed = mission
                    .reconcile(
                        &mut sequence,
                        identity::MISSION,
                        &[Want {
                            name: identity::MISSION_SECTION,
                            text: &mission_text(),
                            sharing: Sharing::Owned,
                        }],
                        Linking::Apart,
                        Changes::Any,
                        &[],
                        Some(SEAL),
                        tokio::time::sleep,
                    )
                    .await;
                assert_eq!(sealed.len(), 1, "the mission sealed");
                let wants = JOURNAL.map(|(name, text)| Want {
                    name,
                    text,
                    sharing: Sharing::Shared,
                });
                let kept = journal
                    .reconcile(
                        &mut sequence,
                        identity::JOURNAL,
                        &wants,
                        Linking::Chain,
                        Changes::Any,
                        &[],
                        Some(SEAL),
                        tokio::time::sleep,
                    )
                    .await;
                assert_eq!(kept.len(), JOURNAL.len(), "the journal sealed");
                let mut selection = live.identities.selection_for(
                    *id,
                    personality,
                    WORLD,
                    &building,
                    Deliberation::None,
                );
                live.identities.act_as(&mut selection, personality, true);
                identity::carry_mission(&mut selection, true);
                identity::carry_journal(&mut selection, &kept);
                selection
            });
            // No turn is taken before the questions, so nothing else would show them what sealed
            sequence.publish_sections();
            let asker = sequence.unsealed_asker();
            for (question, choices, answer) in QUESTIONS {
                let choices: Vec<String> = choices.iter().map(|c| c.to_string()).collect();
                let spec = answer_spec(&choices).expect("an answer's spec");
                let tree = minds
                    .answer_tree(std::slice::from_ref(&spec), Deliberation::None)
                    .expect("an answer's grammar");
                let opening = minds.opening(Deliberation::None, true);
                let mut sampling = minds.sampling_for(Deliberation::None).with_seed(0);
                sampling.temperature = 0.0;
                let options = TurnOptions {
                    assistant_prefill: opening.clone(),
                    turn_grammar: Some(TurnGrammar::of(tree)),
                    sampling: Some(sampling),
                    max_tokens: Some(ANSWER_TOKENS),
                    selection: selection.clone(),
                    ..Default::default()
                };
                let text = rt
                    .block_on(asker.ask(question, DecodePriority::Normal, AskScope::Whole, options))
                    .expect("an answer decodes")
                    .text;
                let raw = opening
                    .as_deref()
                    .and_then(|o| text.strip_prefix(o))
                    .unwrap_or(&text);
                let (value, reason) = read_answer(raw, std::slice::from_ref(&spec))
                    .unwrap_or_else(|| (format!("no answer: {raw}"), None));
                let good = value == *answer;
                right += usize::from(good);
                println!(
                    "{arm} | {name} | {} | {question} → {value} ({})",
                    if good { "right" } else { "WRONG" },
                    reason.unwrap_or_default()
                );
            }
        }
        println!("===== {arm}: {right} of {}", NAMES.len() * QUESTIONS.len());
        scores.push(right);
    }
    // Every choice of every question guessed comes to about a quarter
    let asked = NAMES.len() * QUESTIONS.len();
    assert!(
        2 * scores[0] > asked,
        "the mission and the journal went unread: {} of {asked} behind nothing",
        scores[0]
    );
    assert!(
        scores[1] >= scores[0],
        "the stand-ins lost answers: {} against {}",
        scores[1],
        scores[0]
    );
}

/// **Every question can be answered, and its answer is in what the character
/// carries**: a right answer that is not offered scores nothing but noise.
#[test]
fn every_question_offers_its_answer() {
    for (question, choices, answer) in QUESTIONS {
        assert!(choices.contains(answer), "{question}");
    }
    let carried: String = JOURNAL
        .iter()
        .map(|(_, t)| *t)
        .chain([mission_text().as_str()])
        .collect();
    for person in PEOPLE {
        assert!(carried.contains(person), "{person}");
    }
}
