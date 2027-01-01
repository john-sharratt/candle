//! A conversation reading its prompt's view slots, over a scheduler that seals what
//! it is given and runs no model.

use std::sync::{Arc, Mutex};
use std::thread;
use std::time::Duration;

use candle_transformers::models::batched_inference::{ModelCoreProperties, ProvenanceLayerIndices};
use flume::{Receiver, Sender};
use tokenizers::models::wordlevel::WordLevel;
use tokenizers::pre_tokenizers::whitespace::WhitespaceSplit;
use tokenizers::Tokenizer;

use super::*;
use crate::models::Model;
use crate::persistence::content_hash::section_stream_id;
use crate::projection::PlainPromptFrames;

mod kept;

use kept::{KeptSeals, KEPT};

const YAML: &str = r#"
system_prompt:
  items:
    - { kind: section, id: frame, content: you are ann }
    - { kind: view, name: missions, from: 'http://local/perceive', spots: 2, blank: missions.md, range: { tokens: 32 } }
    - { kind: section, id: tail, content: tools end }
    - { kind: view, name: now, from: 'http://local/perceive', blank: now.md, range: { tokens: 8 } }
    - { kind: section, id: close, content: close }
layers:
  - name: dialogue
    window: 4000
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
        selection:
          kind: conversation
          recent: 4
          historical_top_k: 4
"#;

/// Every word the tests say, each a token.
const WORDS: &str = "? you are ann tools end close nothing here hunt: guard: the wolves \
                     gate is open shut long";

fn words() -> Arc<Tokenizer> {
    let vocab = WORDS
        .split_whitespace()
        .enumerate()
        .map(|(i, w)| (w.to_string(), i as u32))
        .collect();
    let model = WordLevel::builder()
        .vocab(vocab)
        .unk_token("?".into())
        .build()
        .unwrap();
    let mut t = Tokenizer::new(model);
    t.with_pre_tokenizer(Some(WhitespaceSplit));
    Arc::new(t)
}

fn core() -> ModelCoreProperties {
    ModelCoreProperties {
        num_layers: 1,
        n_kv_heads: 1,
        head_dim: 32,
        provenance_layer_indices: ProvenanceLayerIndices {
            syn_l0: 0,
            syn_l4: 0,
            sem_l0: 0,
            sem_l4: 0,
            prag_l0: 0,
            prag_l4: 0,
        },
        k_hi_error_threshold_factor: 1.0,
        k_low_error_threshold_factor: 1.0,
        v_hi_error_threshold_factor: 1.0,
        v_low_error_threshold_factor: 1.0,
        provenance_capture_layers: 1,
        capture_first: 0,
        capture_step: 1,
        rotary_pairs: 16,
        rope_theta: None,
        can_gap_fill: true,
        carries_recurrent_state: false,
    }
}

/// What the scheduler was asked to seal, by name.
type Sealed = Arc<Mutex<Vec<String>>>;

/// Seal every section it is given and retire every one it is told to, until no one is
/// left to ask. The kept spots are sealed as `kept` says.
fn serve(
    requests: Receiver<SchedulerRequest>,
    substrate: Conversation,
    sealed: Sealed,
    kept: Arc<KeptSeals>,
) {
    let mut slots = 100;
    for request in requests {
        match request {
            SchedulerRequest::NewSequence { response_tx, .. } => {
                slots += 1;
                let _ = response_tx.send(Ok(SequenceId(slots)));
            }
            SchedulerRequest::IngestSection {
                section_id,
                tokens,
                address,
                debug_name,
                response_tx,
                ..
            } => {
                if debug_name.starts_with(KEPT) {
                    sealed.lock().unwrap().push(debug_name.clone());
                    let (kept, substrate) = (Arc::clone(&kept), substrate.clone());
                    thread::spawn(move || {
                        let done = kept.seal(&substrate, section_id, &tokens, address, &debug_name);
                        let _ = response_tx.send(done);
                    });
                    continue;
                }
                substrate.update(|s| {
                    s.set_section_full(
                        section_id,
                        section_stream_id(address),
                        tokens.len(),
                        Vec::new(),
                        Arc::new(tokens.to_vec()),
                    )
                });
                sealed.lock().unwrap().push(debug_name);
                let _ = response_tx.send(Ok(one_block(tokens.len())));
            }
            SchedulerRequest::RestoreSection {
                item, response_tx, ..
            } => {
                let tokens = Arc::new(item.tokens.to_vec());
                substrate.update(|s| {
                    s.set_section_full(
                        item.section_id,
                        item.stream_id,
                        tokens.len(),
                        Vec::new(),
                        Arc::clone(&tokens),
                    )
                });
                let _ = response_tx.send(Ok(1));
            }
            // The model it stands for carries no recurrent state.
            SchedulerRequest::BranchCheckpointPass { response_tx, .. } => {
                let _ = response_tx.send(Ok(None));
            }
            SchedulerRequest::RetireSections { sections, .. } => {
                for id in sections {
                    substrate.retire_section(id);
                }
            }
            _ => {}
        }
    }
}

/// What a seal answers that took `tokens`.
fn one_block(tokens: usize) -> SealResult {
    SealResult {
        block_count: 1,
        block_from: 0,
        block_to: 1,
        turn_token_count: tokens,
        chunk_size: 32,
        turn_index: None,
        end_state: None,
    }
}

struct Bench {
    substrate: Conversation,
    tx: Sender<SchedulerRequest>,
    store: ViewSpots,
    sealed: Sealed,
    kept: Arc<KeptSeals>,
}

impl Bench {
    fn new() -> Self {
        Self::on(Conversation::new())
    }

    fn on(substrate: Conversation) -> Self {
        let (tx, rx) = flume::unbounded();
        let (sealed, kept) = (Sealed::default(), Arc::<KeptSeals>::default());
        let (of, log, how) = (substrate.clone(), Arc::clone(&sealed), Arc::clone(&kept));
        thread::spawn(move || serve(rx, of, log, how));
        let frames = Arc::new(Mutex::new(PlainPromptFrames::default()));
        Self {
            store: ViewSpots::new(tx.clone(), substrate.clone(), frames),
            substrate,
            tx,
            sealed,
            kept,
        }
    }

    /// A conversation on [`YAML`], its blanks saying `blank`.
    fn opens(&self, blank: &str) -> crate::Result<Sequence> {
        self.opens_on(YAML, blank)
    }

    fn opens_on(&self, yaml: &str, blank: &str) -> crate::Result<Sequence> {
        let mut schema = Builder::from_yaml(yaml).unwrap();
        schema.read_blanks(|_| Some(blank.to_string())).unwrap();
        let layer = schema.id_for_layer("dialogue").unwrap();
        let group = schema.id_for_group("convo").unwrap();
        let target = ProjectionTarget {
            layer,
            group,
            timeline: self.substrate.mint_timeline(layer, group),
        };
        Sequence::new_with_projection(
            self.tx.clone(),
            SequenceId(1),
            words(),
            words(),
            "",
            schema,
            target,
            Model::Qwen3_8B_Q4.conversation_config(),
            32,
            core(),
            None,
            self.substrate.clone(),
            None,
        )
        .map(|(conversation, _)| conversation)
    }

    fn conversation(&self) -> Sequence {
        self.opens("nothing here").unwrap()
    }

    /// The view spots sealed since the last asking.
    fn spots_sealed(&self) -> Vec<String> {
        let all = std::mem::take(&mut *self.sealed.lock().unwrap());
        all.into_iter().filter(|n| is_view_spot_name(n)).collect()
    }

    /// Have `of` read `area`.
    fn show(&self, of: &mut Sequence, area: &[SlotFill]) {
        let held = of.hold_view(&self.store, "w", &[], area).unwrap();
        of.read_view(held.settled()).unwrap();
    }
}

fn says(knot: &str, text: &str) -> Option<SpotText> {
    Some(SpotText {
        knot: (!knot.is_empty()).then(|| knot.to_string()),
        text: text.into(),
    })
}

fn fill(slot: &str, spots: Vec<Option<SpotText>>) -> SlotFill {
    SlotFill {
        slot: slot.into(),
        spots,
    }
}

/// The prompt's sections as they stand: where each begins, and what it says.
fn stands(of: &Sequence) -> Vec<(usize, String)> {
    let mut at = 0;
    let mut out = Vec::new();
    for piece in of.prompt_dump().unwrap().pieces {
        if piece.kind == PieceKind::Section {
            out.push((at, piece.text.clone()));
        }
        at += piece.positions;
    }
    out
}

fn at(rows: &[(usize, &str)]) -> Vec<(usize, String)> {
    rows.iter().map(|&(n, s)| (n, s.to_string())).collect()
}

const BLANKS: [(usize, &str); 6] = [
    (0, "you are ann"),
    (3, "nothing here"),
    (19, "nothing here"),
    (35, "tools end"),
    (37, "nothing here"),
    (45, "close"),
];

/// **What fills a spot stands where its blank stood, and nothing else moves**; what is
/// taken away leaves the blank again, and its section goes with its last reader.
#[test]
fn a_filled_spot_moves_nothing() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    assert_eq!(stands(&ann), at(&BLANKS));
    bench.show(
        &mut ann,
        &[
            fill("missions", vec![None, says("hunt:", "the wolves")]),
            fill("now", vec![says("", "the gate is open")]),
        ],
    );
    let mut filled = BLANKS;
    filled[2].1 = "hunt: the wolves";
    filled[4].1 = "the gate is open";
    assert_eq!(stands(&ann), at(&filled));
    assert_eq!(bench.store.held_count(), 2);

    bench.show(&mut ann, &[]);
    assert_eq!(stands(&ann), at(&BLANKS));
    // The prefill's own hold goes as its thread ends.
    while bench.store.held_count() > 0 {
        thread::sleep(Duration::from_millis(1));
    }
}

/// **What stays is sealed once**: shown again, moved to another spot of its slot, or
/// read by another character.
#[test]
fn what_stays_is_sealed_once() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    let hunt = || says("hunt:", "the wolves");
    bench.show(&mut ann, &[fill("missions", vec![hunt()])]);
    assert_eq!(bench.spots_sealed(), ["view/missions/0"]);
    bench.show(&mut ann, &[fill("missions", vec![hunt()])]);
    bench.show(
        &mut ann,
        &[fill("missions", vec![says("guard:", "the gate"), hunt()])],
    );
    assert_eq!(
        bench.spots_sealed(),
        ["view/missions/0"],
        "the new one alone"
    );
    let mut stand = BLANKS;
    stand[1].1 = "guard: the gate";
    stand[2].1 = "hunt: the wolves";
    assert_eq!(stands(&ann), at(&stand));

    let mut ben = bench.conversation();
    bench.show(&mut ben, &[fill("missions", vec![None, hunt()])]);
    assert!(bench.spots_sealed().is_empty(), "the one Ann reads");
    // It is Ben's as well when Ann looks elsewhere.
    bench.show(&mut ann, &[]);
    assert_eq!(stands(&ben)[2].1, "hunt: the wolves");
}

/// **A prompt names a section once**: two spots of a slot that say the same are one and
/// a blank.
#[test]
fn a_slot_says_a_thing_once() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    let hunt = || says("hunt:", "the wolves");
    bench.show(&mut ann, &[fill("missions", vec![hunt(), hunt()])]);
    let mut stand = BLANKS;
    stand[1].1 = "hunt: the wolves";
    assert_eq!(stands(&ann), at(&stand));
}

/// **What does not fit its spot reads the blank**, and what follows stays where it is.
#[test]
fn what_does_not_fit_reads_the_blank() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    let (most, more) = ("long ".repeat(8), "long ".repeat(9));
    let spot = |text: &str| says("", text).unwrap();
    assert!(ann.view_fits("now", &spot(&most)));
    assert!(!ann.view_fits("now", &spot(&more)));
    assert!(!ann.view_fits("nowhere", &spot("open")));
    bench.show(&mut ann, &[fill("now", vec![says("", &more)])]);
    assert_eq!(stands(&ann), at(&BLANKS));
    // A slot the prompt has not, or more spots than it has, is the caller's mistake.
    for wrong in [fill("nowhere", vec![]), fill("now", vec![None, None])] {
        assert!(ann.hold_view(&bench.store, "w", &[], &[wrong]).is_err());
    }
}

/// **A blank that outgrows its spot is refused when a conversation opens**: what fills
/// the spot would stand elsewhere than the prompt was sealed for.
#[test]
fn a_blank_larger_than_its_spot_opens_nothing() {
    let bench = Bench::new();
    let refused = bench.opens(&"long ".repeat(9)).err().expect("refused");
    assert!(refused.to_string().contains("now.md"), "{refused}");
}

/// **A view is not changed under a turn**, which may be reading it.
#[test]
fn a_view_waits_for_the_turn_to_end() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    ann.turn_in_flight = true;
    let held = ann.hold_view(&bench.store, "w", &[], &[]).unwrap();
    assert!(ann.read_view(held.settled()).is_err());
}

/// **A question beside the conversation reads the view it was asked over**, whatever
/// the conversation is shown meanwhile.
#[test]
fn a_question_holds_the_view_it_reads() {
    let bench = Bench::new();
    let mut ann = bench.conversation();
    bench.show(&mut ann, &[fill("now", vec![says("", "the gate is open")])]);
    let asked = {
        let state = ann.ask_state.lock().unwrap();
        (Arc::clone(&state.projection), state.view.clone())
    };
    bench.show(&mut ann, &[fill("now", vec![says("", "the gate is shut")])]);
    let blank = asked.0.id_for_system_section("blank/now/0").unwrap();
    let read = asked
        .0
        .schema()
        .system_prompt
        .all_section_ids()
        .find(|id| bench.substrate.is_section_transient(*id))
        .unwrap();
    assert_ne!(read, blank);
    assert!(bench.substrate.read().section_exists(read));
    drop(asked);
    while bench.substrate.read().section_exists(read) {
        thread::sleep(Duration::from_millis(1));
    }
}
