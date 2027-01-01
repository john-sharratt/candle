//! npcd's Pulse page: `content/npcd/lib/turns.js`, run as written over the
//! text a turn is sealed with, and the page's own module, parsed. The page is
//! where a character's turns are watched, so what it shows of one — what came
//! back, what it was shown, its thinking, its calls with their arguments, its
//! words — is asserted value for value.

use boa_engine::builtins::promise::PromiseState;
use boa_engine::{Context, JsString, JsValue, Module, Source};
use serde_json::{json, Value};

const TURNS: &str = include_str!("../content/npcd/lib/turns.js");
const TICKS: &str = include_str!("../content/npcd/lib/ticks.js");
const PAGE: &str = include_str!("../content/npcd/pages/pulse.js");

/// Call the export `name` of `turns.js` with `arg`, and read its answer back.
fn call(name: &str, arg: Value) -> Value {
    call_in(TURNS, name, arg)
}

/// Call the export `name` of the module `source` with `arg`, and read its answer back.
fn call_in(source: &str, name: &str, arg: Value) -> Value {
    let mut ctx = Context::default();
    let module = Module::parse(Source::from_bytes(source), None, &mut ctx).unwrap();
    let evaluated = module.load_link_evaluate(&mut ctx);
    ctx.run_jobs().unwrap();
    assert!(
        matches!(evaluated.state(), PromiseState::Fulfilled(_)),
        "the module did not evaluate"
    );
    let export = module
        .namespace(&mut ctx)
        .get(JsString::from(name), &mut ctx)
        .unwrap();
    let f = export.as_callable().expect("a function export");
    let arg = JsValue::from_json(&arg, &mut ctx).unwrap();
    let out = f.call(&JsValue::undefined(), &[arg], &mut ctx).unwrap();
    out.to_json(&mut ctx).unwrap().unwrap_or(Value::Null)
}

#[test]
fn the_pulse_pages_module_parses() {
    let mut ctx = Context::default();
    if let Err(e) = Module::parse(Source::from_bytes(PAGE), None, &mut ctx) {
        panic!("the pulse page's module does not parse: {e}");
    }
}

/// A whole turn, each part where it belongs. Arguments that are not text are
/// shown as JSON, and the empty thinking block the template writes for a
/// character that does not deliberate is no thought.
#[test]
fn a_turn_is_taken_apart() {
    let text = "<|im_start|>user\n<tool_response>\nStarted as `gather-3`.\n</tool_response>\n\n\
                A door shuts.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n<think>\n\
                Metal first.\n</think>\n\nRight.\n\n<tool_call>\n{\"name\": \"run\", \"arguments\": \
                {\"command\": \"std/gather.py --most 10m\", \"background\": true}}\n</tool_call>\
                <|im_end|>\n";
    assert_eq!(
        call("readTurn", json!(text)),
        json!({
            "answered": ["Started as `gather-3`."],
            "shown": "A door shuts.",
            "thinking": "Metal first.",
            "calls": [{
                "tool": "run",
                "args": [["command", "std/gather.py --most 10m"], ["background", "true"]],
            }],
            "said": "Right.",
        })
    );
}

/// A turn that ended inside its thinking still shows the thought, and a call
/// that is not JSON is shown as it was written.
#[test]
fn a_turn_cut_short_and_a_malformed_call_are_shown() {
    let cut = call(
        "readTurn",
        json!("<|im_start|>assistant\n<think>\nIf the shield"),
    );
    assert_eq!(cut["thinking"], "If the shield");
    let bad = call(
        "readTurn",
        json!("<|im_start|>assistant\n<tool_call>\n{\"name\": run\n</tool_call><|im_end|>"),
    );
    assert_eq!(
        bad["calls"],
        json!([{ "tool": null, "raw": "{\"name\": run" }])
    );
}

/// Only the turns of the conversation the character is in, in order: a turn
/// gathered from another timeline is a memory, and a section is no turn.
#[test]
fn a_prompts_turns_are_the_characters_own() {
    let turn = |timeline: u64, index: u64, said: &str| {
        json!({ "kind": "turn", "timeline": timeline, "index": index,
                "text": format!("<|im_start|>assistant\n{said}<|im_end|>\n") })
    };
    let out = call(
        "turnsOf",
        json!({ "pieces": [
            { "kind": "section", "name": "system_open", "text": "x" },
            turn(3, 0, "a memory"),
            turn(9, 4, "first"),
            turn(9, 5, "second"),
        ]}),
    );
    let read: Vec<(&str, &str)> = out
        .as_array()
        .unwrap()
        .iter()
        .map(|t| (t["key"].as_str().unwrap(), t["said"].as_str().unwrap()))
        .collect();
    assert_eq!(read, [("9/4", "first"), ("9/5", "second")]);
    assert_eq!(call("turnsOf", json!({ "pieces": [] })), json!([]));
}

/// A tick without a call says what it was: one that failed gives the reason, and one
/// that was taken says that nothing was done on what it heard.
#[test]
fn a_tick_without_a_call_says_what_it_was() {
    let line = |tick| call_in(TICKS, "without", tick);
    assert_eq!(
        line(json!({ "acts": [], "perceived": ["A door shuts."], "failed": "no room" })),
        json!({ "failed": true, "text": "failed: no room" })
    );
    assert_eq!(
        line(json!({ "acts": [], "perceived": ["A door shuts."] })),
        json!({ "failed": false, "text": "only heard this, and did nothing" })
    );
    assert_eq!(
        line(json!({ "acts": [], "perceived": [" "] })),
        json!({ "failed": false, "text": "did nothing" })
    );
}

/// A call's answer stands in its character's next tick, where it is read, and is gone from
/// the call. The newest tick keeps its own, and another character's ticks between change nothing.
#[test]
fn an_answer_is_shown_in_the_tick_that_reads_it() {
    let out = call_in(
        TICKS,
        "withAnswers",
        json!([
            { "npc_id": "a", "tick": 4, "acts": ["run — std/wait.py → done"] },
            { "npc_id": "b", "tick": 3, "acts": [] },
            { "npc_id": "a", "tick": 2, "acts": [
                "stop — hunt-4 → stopped\nafter 2m",
                "run — std/hunt.py ✗ it runs already",
                "run — std/wait.py",
            ] },
        ]),
    );
    assert_eq!(
        out[0]["answers"],
        json!([
            { "tool": "stop", "said": "stopped\nafter 2m", "ok": true },
            { "tool": "run", "said": "it runs already", "ok": false },
        ])
    );
    assert_eq!(out[0]["calls"][0]["said"], "done");
    assert_eq!(out[1]["answers"], json!([]));
    assert_eq!(out[2]["answers"], json!([]));
    let calls = out[2]["calls"].as_array().unwrap();
    let shown: Vec<_> = calls
        .iter()
        .map(|c| (&c["intent"], &c["said"], &c["ok"]))
        .collect();
    assert_eq!(
        shown,
        [
            (&json!("hunt-4"), &json!(""), &json!(true)),
            (&json!("std/hunt.py"), &json!(""), &json!(false)),
            (&json!("std/wait.py"), &json!(""), &json!(true)),
        ]
    );
}
