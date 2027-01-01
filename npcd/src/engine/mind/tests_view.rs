//! A filled view on the real model: whether it is read, and what it costs a turn
//! (`docs/perception_view.md` §9).
//!
//! One character reads the bundled mind with every kind of slot in it: eight missions
//! of one line, eight files of some hundred lines, four blocks of ground, a tower and
//! `now`. It is asked what stands in each, then takes turns that differ in what of the
//! view has changed. Each row printed is one of those: the wait until the view is
//! sealed, and the turn's own prefill, in which the live knots are read. A turn over the
//! blanks reads no knot, so what the knots cost is the difference.
//!
//! Ignored by default: it loads the checkpoint onto the GPU, which it needs to itself.
//! `cargo test -p npcd --lib a_filled_view -- --ignored --nocapture`

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use candle::Device;
use candle_conversation::{Sequence, TurnOptions};

use super::identity::{deliberation, Deliberation};
use super::Minds;
use crate::engine::runtime::OwnedPersona;
use crate::engine::schema;
use crate::engine::view::{Seen, Spot};
use crate::mind::files::MindFiles;
use crate::model::MODEL;

/// The slots, each a name, its spots and the positions it takes. The first stands where
/// a mission does, before the last section, and the others after it.
const MISSIONS: (&str, usize, usize) = ("missions", 8, 1024);
const AREA: [(&str, usize, usize); 4] = [
    ("programs", 8, 8192),
    ("ground", 4, 20_480),
    ("tower", 1, 1024),
    ("now", 1, 2048),
];

/// Turns measured for each row.
const TURNS: usize = 8;

fn item((name, spots, tokens): (&str, usize, usize)) -> String {
    format!(
        "    - {{ kind: view, name: {name}, from: 'http://local/perceive', spots: {spots}, blank: \
         blank.md, range: {{ tokens: {tokens} }} }}\n\n"
    )
}

/// The bundled mind with the slots in its prompt, in `dir`.
fn write_mind(dir: &Path) {
    // A checkout may end its lines either way.
    let bundled = include_str!("../../../projection.yaml").replace("\r\n", "\n");
    let (grounding, close) = (
        "    - kind: section\n      id: grounding\n",
        "    - kind: template\n      id: system_close\n",
    );
    let with = bundled
        .replacen(grounding, &(item(MISSIONS) + grounding), 1)
        .replacen(close, &(AREA.map(item).concat() + close), 1);
    assert_eq!(with.matches("kind: view").count(), 1 + AREA.len());
    std::fs::write(dir.join("projection.yaml"), with).unwrap();
    std::fs::write(dir.join("blank.md"), "Nothing stands here.").unwrap();
}

/// What the world says at `turn`: every spot filled, `changed` of each slot's as they
/// are at that turn and the rest as they ever are.
fn seen(turn: usize, changed: impl Fn(&str, usize) -> bool) -> Seen {
    let spot = |slot: &str, at: usize| {
        let when = if changed(slot, at) { turn } else { 0 };
        let (knot, text) = match slot {
            "missions" => (
                Some(format!("mission {at}: step {when}")),
                format!("Carry crate {at} to store {}, then step {when}.", at + 20),
            ),
            "programs" => (
                Some(format!("home/job{at}.py")),
                (0..90)
                    .map(|l| format!("x{l} = {} + {when}\n", l * 7 + at))
                    .chain([format!("password = 'plum{at}'\n")])
                    .collect(),
            ),
            "ground" => (
                Some(format!(
                    "map {}..{} east, {when} north",
                    at * 64,
                    at * 64 + 63
                )),
                (0..64)
                    .map(|row| {
                        let sign = [".", "#", "~", "^"][(row + at + when) % 4];
                        format!("{row:>2} {}\n", sign.repeat(64))
                    })
                    .collect(),
            ),
            "tower" => (None, format!("Your tower is at level {}.", 30 + when)),
            _ => (
                None,
                format!("The gate keeper is called Orsolya. It is {when} o'clock."),
            ),
        };
        Some(Spot {
            hash: format!("{slot}/{at}/{when}"),
            knot,
            text,
            names: Vec::new(),
        })
    };
    Seen {
        slots: [MISSIONS]
            .into_iter()
            .chain(AREA)
            .map(|(slot, spots, _)| {
                (
                    slot.to_string(),
                    (0..spots).map(|at| spot(slot, at)).collect(),
                )
            })
            .collect(),
        ..Seen::default()
    }
}

/// **The mind the measurement reads has every slot it fills**, in the order they stand.
#[test]
fn the_mind_it_reads_has_its_slots() {
    let mind = tempfile::tempdir().unwrap();
    write_mind(mind.path());
    let p = schema::build(Some(&MindFiles::folder(mind.path())), "world").expect("it parses");
    let has: Vec<(&str, usize)> = p
        .builder
        .views()
        .iter()
        .map(|v| (v.name.as_str(), v.blanks.len()))
        .collect();
    let want = [MISSIONS].into_iter().chain(AREA);
    assert_eq!(
        has,
        want.map(|(n, spots, _)| (n, spots)).collect::<Vec<_>>()
    );
    for (slot, spots) in &seen(1, |_, _| true).slots {
        assert!(has.contains(&(slot.as_str(), spots.len())), "{slot}");
    }
}

/// A turn of a few tokens, greedy.
fn options(minds: &Minds, tokens: usize) -> TurnOptions {
    let level = Deliberation::None;
    let mut sampling = minds.sampling_for(level).with_seed(0);
    sampling.temperature = 0.0;
    TurnOptions {
        assistant_prefill: minds.opening(level, false),
        sampling: Some(sampling),
        max_tokens: Some(tokens),
        selection: deliberation(level),
        ..TurnOptions::default()
    }
}

#[test]
#[ignore = "loads the checkpoint on the GPU, which it needs to itself"]
fn a_filled_view_is_read_and_timed_on_the_real_model() {
    let mind = tempfile::tempdir().unwrap();
    write_mind(mind.path());
    let p = schema::build(Some(&MindFiles::folder(mind.path())), "world").expect("it parses");
    let workspace = tempfile::tempdir().unwrap();
    let device = Device::new_cuda(0).expect("a CUDA device");
    let mut builder = MODEL.builder().workspace_path(workspace.path());
    let config = builder.conversation_config();
    let engine = Arc::new(builder.engine(&device).expect("the engine loads"));
    let minds = Minds::new(Arc::clone(&engine), config);
    let rt = tokio::runtime::Runtime::new().unwrap();
    let owned = OwnedPersona::default();
    let persona = owned.as_persona();
    let open = || -> Sequence {
        engine
            .new_conversation_with_projection(
                &p.prelude,
                p.builder.clone(),
                p.layer,
                p.group,
                minds.base_config(),
            )
            .expect("a conversation opens")
    };

    // ── read ──
    let mut asked = open();
    rt.block_on(minds.show(&mut asked, &persona, Some(&seen(0, |_, _| false))));
    let mut wrong = Vec::new();
    for (question, answer) in [
        ("What is the gate keeper called? One word.", "Orsolya"),
        ("At which level is your tower? A number.", "30"),
        ("What is the password in home/job5.py? One word.", "plum5"),
        (
            "Mission 3: to which store do you carry the crate? A number.",
            "23",
        ),
    ] {
        let said = rt
            .block_on(asked.send_turn_with_options_async(question, options(&minds, 40)))
            .expect("it answers")
            .text;
        println!("{question} → {said}");
        if !said.contains(answer) {
            wrong.push(question);
        }
    }

    // ── timed ──
    type Changed = fn(&str, usize) -> bool;
    let rows: [(&str, Option<Changed>); 5] = [
        ("the blanks", None),
        ("filled, nothing changed", Some(|_, _| false)),
        ("filled, `now` changed", Some(|slot, _| slot == "now")),
        ("filled, one spot of each changed", Some(|_, at| at == 0)),
        ("filled, all changed", Some(|_, _| true)),
    ];
    println!("what changed | sealed ms | turn prefill ms | turn total ms | context tokens");
    for (row, changed) in rows {
        let mut sequence = open();
        let show = |sequence: &mut Sequence, turn: usize| {
            let seen = changed.map(|changed| seen(turn, changed));
            rt.block_on(minds.show(sequence, &persona, seen.as_ref()));
        };
        let take = |sequence: &mut Sequence, turn: usize| {
            let text = format!("Turn {turn}. Say yes.");
            rt.block_on(sequence.send_turn_with_options_async(&text, options(&minds, 4)))
                .expect("a turn")
                .stats
        };
        // The first turn of a conversation reads its whole prompt.
        show(&mut sequence, 0);
        take(&mut sequence, 0);
        let (mut sealed, mut prefill, mut total, mut context) = (0.0, 0.0, 0.0, 0);
        for turn in 1..=TURNS {
            let began = Instant::now();
            show(&mut sequence, turn);
            sealed += began.elapsed().as_secs_f64() * 1000.0;
            let stats = take(&mut sequence, turn);
            prefill += stats.prefill_ms;
            total += stats.total_ms;
            context = stats.context_tokens;
        }
        let mean = |ms: f64| ms / TURNS as f64;
        println!(
            "{row} | {:.1} | {:.1} | {:.1} | {context}",
            mean(sealed),
            mean(prefill),
            mean(total)
        );
    }
    assert!(wrong.is_empty(), "not read: {wrong:?}");
}
