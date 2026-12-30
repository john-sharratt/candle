//! A plan for a person to read: a line a slice, when it begins, how long it
//! is, and what the room does.

use super::slices::Slice;
use crate::show::transition::Transition;

fn clock(ms: f64) -> String {
    let s = (ms / 1000.0).max(0.0);
    format!("{}:{:04.1}", (s / 60.0).floor(), s % 60.0)
}

fn how(t: Transition) -> String {
    match t {
        Transition::Cut => "cut".into(),
        Transition::Fade(b) => format!("fade {b}"),
        other => format!("{other:?}").to_lowercase(),
    }
}

/// `plan` of a song at `bpm` whose first beat is `first_beat_ms` in.
pub fn table(plan: &[Slice], bpm: f64, first_beat_ms: f64) -> String {
    let mut out = String::from("| At | Bar | Bars | Song | Look | Settings | In | Why |\n|---|---|---|---|---|---|---|---|\n");
    for s in plan {
        out.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
            clock(first_beat_ms + s.beat * 60_000.0 / bpm),
            s.beat / 4.0 + 1.0,
            s.beats / 4.0,
            s.phase.name(),
            s.look,
            s.look.settings(bpm),
            how(s.transition),
            s.why,
        ));
    }
    out
}
