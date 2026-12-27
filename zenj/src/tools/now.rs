//! `zenj_now`: what is playing on each deck and where in it, who has the
//! decks, the next track and why, and anything wrong.

use std::fmt::Write;
use std::time::Instant;

use effector_bridge::show::stage::now_ms;
use serde_json::{json, Value};

use super::{Answer, Dj, Tool};
use crate::live::{DeckView, Live, LoopView};

pub struct Now;

impl Tool for Now {
    const NAME: &'static str = "zenj_now";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "What is playing at the party now: each deck's track, how far in it is, its loop and which is on air; who has the decks (human, assist or zenj); the next track and why it was chosen; requests waiting; any fault; the house's stereo with its volume plan; and the house's lights, whether they follow the music and how many are lit.",
            "inputSchema": {"type": "object", "properties": {}},
            "annotations": {"readOnlyHint": true},
        })
    }
}

/// The view, said.
pub fn say(l: &Live) -> String {
    let mut s = String::new();
    let back = match l.back_in_s {
        Some(n) => format!(", lent: ZenJ is back in {n} s if nobody touches the decks"),
        None if l.lent => ", paused: ZenJ goes on as soon as somebody presses play".into(),
        None => String::new(),
    };
    let _ = writeln!(s, "Hands: {}{back}", l.holder.name());
    if let Some(why) = &l.late {
        let _ = writeln!(s, "Recovering: the next is late: {why}");
    }
    for d in &l.decks {
        if d.title.is_empty() {
            let held = match (d.loaded, d.playing) {
                (false, _) => {
                    let _ = writeln!(s, "Deck {}: empty", d.number);
                    continue;
                }
                (true, false) => "a track no library names, stopped",
                (true, true) => "a track no library names, PLAYING",
            };
            let _ = writeln!(s, "Deck {}: {held}{}", d.number, place(d));
            continue;
        }
        let air = if d.on_air { "ON AIR " } else { "" };
        let _ = writeln!(
            s,
            "Deck {}: {air}{} — {} ({:.1} BPM{}{})",
            d.number,
            d.artist,
            d.title,
            d.bpm,
            if d.playing { "" } else { ", stopped" },
            place(d)
        );
    }
    match &l.next {
        Some(n) => {
            let by = n
                .requested_by
                .as_deref()
                .map(|b| format!(" — {b}'s request"))
                .unwrap_or_default();
            let _ = writeln!(s, "Next: {} — {}{by}. Why: {}", n.artist, n.title, n.why);
            if let Some(style) = &n.style {
                let _ = writeln!(s, "Armed: {style}");
            }
        }
        None => {
            let _ = writeln!(s, "Next: not chosen yet");
        }
    }
    if !l.requests.is_empty() {
        let _ = writeln!(s, "Requests waiting: {}", l.requests.join("; "));
    }
    if let Some(b) = &l.browser {
        let sel = b
            .selected_row()
            .map(|r| format!("{} — {} selected", r.artist, r.title))
            .unwrap_or_else(|| "nothing selected".into());
        let _ = writeln!(
            s,
            "rekordbox's browser: {} ({} rows), {sel}",
            b.playlist,
            b.rows.len()
        );
    }
    let _ = writeln!(
        s,
        "Target energy {:.2}, the room {:.2}; {} to midnight",
        l.target_energy,
        l.landing,
        to_midnight(l.to_midnight_s)
    );
    if let Some(b) = &l.blind {
        let _ = writeln!(s, "The deck reader is blind: {b}");
    }
    if let Some(f) = &l.fault {
        let _ = writeln!(s, "Fault: {f}");
    }
    s.trim_end().to_string()
}

/// Where a loaded deck is: its time in the track, of the track's length when
/// a library knows it, the bars left, and the loop it plays.
fn place(d: &DeckView) -> String {
    let mut s = format!(", at {}", clock(d.position_ms));
    if let Some(len) = d.length_ms {
        let _ = write!(s, " of {}", clock(len as f64));
    }
    if let Some(b) = d.bars_left {
        let _ = write!(s, ", {b:.0} bars left");
    }
    match (&d.looping, d.loop_on) {
        (Some(l), _) => {
            let _ = write!(s, ", looping {} for {}", span(l), clock(l.for_ms));
        }
        (None, true) => s.push_str(", loop on, its length not heard yet"),
        (None, false) => {}
    }
    s
}

/// One time round a loop: whole bars or beats of the track's grid when it
/// is that, else seconds.
fn span(l: &LoopView) -> String {
    let whole = l
        .beats
        .map(|b| (b, b.round()))
        .filter(|(b, n)| *n >= 1.0 && (b - n).abs() < 0.1)
        .map(|(_, n)| n as u64);
    match whole {
        Some(n) if n % 4 == 0 => plural(n / 4, "bar"),
        Some(n) => plural(n, "beat"),
        None => format!("{:.1} s", l.length_ms / 1000.0),
    }
}

fn plural(n: u64, what: &str) -> String {
    format!("{n} {what}{}", if n == 1 { "" } else { "s" })
}

/// `m:ss` of `ms`.
fn clock(ms: f64) -> String {
    let s = (ms.max(0.0) / 1000.0) as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

fn to_midnight(s: i64) -> String {
    if s < 0 {
        return "past".into();
    }
    format!("{}:{:02}:{:02}", s / 3600, s / 60 % 60, s % 60)
}

pub fn call(dj: &Dj) -> Answer {
    let mut s = say(&dj.live.load());
    if let Some(stereo) = dj.stereo.load().as_ref() {
        s.push('\n');
        s.push_str(stereo);
    }
    s.push('\n');
    s.push_str(&dj.house.said(Instant::now(), now_ms()));
    Answer::ok(s)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::browser::{Browser, Row};
    use crate::hands::Holder;
    use crate::live::{DeckView, NextView};

    /// **Lent decks say when they go back.**
    #[test]
    fn lent_decks_say_when_they_go_back() {
        let l = Live {
            back_in_s: Some(42),
            ..Live::default()
        };
        assert_eq!(
            say(&l).lines().next(),
            Some("Hands: human, lent: ZenJ is back in 42 s if nobody touches the decks")
        );
    }

    #[test]
    fn the_view_is_said_plainly() {
        let l = Live {
            holder: Holder::Zenj,
            decks: vec![
                DeckView {
                    number: 1,
                    loaded: true,
                    title: "One More Time".into(),
                    artist: "Daft Punk".into(),
                    artwork: String::new(),
                    bpm: 122.0,
                    beat: Some(100.0),
                    bars_left: Some(40.0),
                    position_ms: 83_400.0,
                    length_ms: Some(320_000),
                    loop_on: true,
                    looping: Some(LoopView {
                        length_ms: 15_737.7,
                        beats: Some(32.0),
                        for_ms: 45_200.0,
                    }),
                    playing: true,
                    on_air: true,
                },
                DeckView {
                    number: 2,
                    ..DeckView::default()
                },
                DeckView {
                    number: 3,
                    loaded: true,
                    loop_on: true,
                    ..DeckView::default()
                },
                DeckView {
                    number: 4,
                    loaded: true,
                    playing: true,
                    position_ms: 61_000.0,
                    loop_on: true,
                    looping: Some(LoopView {
                        length_ms: 3_300.0,
                        beats: None,
                        for_ms: 20_000.0,
                    }),
                    ..DeckView::default()
                },
                DeckView {
                    number: 5,
                    loaded: true,
                    title: "Strobe".into(),
                    artist: "deadmau5".into(),
                    bpm: 128.0,
                    looping: Some(LoopView {
                        length_ms: 1_406.25,
                        beats: Some(3.0),
                        for_ms: 1_000.0,
                    }),
                    ..DeckView::default()
                },
            ],
            next: Some(NextView {
                title: "Dancing Queen".into(),
                artist: "ABBA".into(),
                why: "Yen's mum is here".into(),
                requested_by: Some("yen".into()),
                style: Some("a → b (blend)".into()),
            }),
            target_energy: 0.72,
            landing: 0.6,
            to_midnight_s: 4_830,
            browser: Some(Browser {
                playlist: "NYE 2027".into(),
                rows: vec![Row {
                    title: "Poison".into(),
                    artist: "Adam Sellouk".into(),
                    path: String::new(),
                }],
                selected: Some(0),
            }),
            ..Live::default()
        };
        assert_eq!(
            say(&l),
            "Hands: zenj\n\
             Deck 1: ON AIR Daft Punk — One More Time (122.0 BPM, at 1:23 of 5:20, 40 bars left, looping 8 bars for 0:45)\n\
             Deck 2: empty\n\
             Deck 3: a track no library names, stopped, at 0:00, loop on, its length not heard yet\n\
             Deck 4: a track no library names, PLAYING, at 1:01, looping 3.3 s for 0:20\n\
             Deck 5: deadmau5 — Strobe (128.0 BPM, stopped, at 0:00, looping 3 beats for 0:01)\n\
             Next: ABBA — Dancing Queen — yen's request. Why: Yen's mum is here\n\
             Armed: a → b (blend)\n\
             rekordbox's browser: NYE 2027 (1 rows), Adam Sellouk — Poison selected\n\
             Target energy 0.72, the room 0.60; 1:20:30 to midnight"
        );
    }
}
