//! The decks as `zenj` reads them (`docs/house_lights.md` §5), said for the
//! decks' terminal: each deck's track and where it is in it — its bar and
//! phrase, playing, looping, on air, how much the room hears it — and what
//! plays next. `zenj` sends them with the music's feed, under `decks`.

use serde::Deserialize;
use serde_json::Value;

/// One deck, as `zenj` reads it.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DeckSeen {
    pub number: u8,
    #[serde(default)]
    pub title: Option<String>,
    #[serde(default)]
    pub artist: Option<String>,
    pub bpm: f32,
    #[serde(default)]
    pub key: Option<String>,
    pub position_ms: f64,
    #[serde(default)]
    pub length_ms: Option<u64>,
    #[serde(default)]
    pub bar: Option<u32>,
    #[serde(default)]
    pub section: Option<String>,
    pub playing: bool,
    pub on_air: bool,
    #[serde(default)]
    pub loop_beats: Option<f64>,
    pub air: f32,
}

/// Every deck, and what is next.
#[derive(Debug, Clone, PartialEq, Deserialize)]
pub struct DecksSeen {
    pub decks: Vec<DeckSeen>,
    #[serde(default)]
    pub next: Option<String>,
    #[serde(default)]
    pub blind: Option<String>,
    pub mixer_heard: bool,
}

/// The decks in `answer`, the music's feed `zenj` answered; `None` for an
/// answer that carries none.
pub fn decks_of(answer: &Value) -> Option<DecksSeen> {
    serde_json::from_value(answer.get("decks")?.clone()).ok()
}

/// `ms` as minutes and seconds.
fn clock(ms: f64) -> String {
    let s = (ms.max(0.0) / 1000.0).floor() as u64;
    format!("{}:{:02}", s / 60, s % 60)
}

/// One deck, in a line.
pub fn deck_said(d: &DeckSeen) -> String {
    let Some(title) = &d.title else {
        return format!("Deck {}: empty.", d.number);
    };
    let name = match &d.artist {
        Some(a) => format!("{a} — {title}"),
        None => title.clone(),
    };
    let air = match d.on_air {
        true => ", on air",
        false => "",
    };
    let key = d
        .key
        .as_deref()
        .map(|k| format!(", {k}"))
        .unwrap_or_default();
    let at = match d.length_ms {
        Some(len) => format!("{} of {}", clock(d.position_ms), clock(len as f64)),
        None => clock(d.position_ms),
    };
    let mut where_ = vec![at];
    if let Some(bar) = d.bar {
        where_.push(format!("bar {bar}"));
    }
    if let Some(s) = &d.section {
        where_.push(format!("in the {s}"));
    }
    let state = match (d.playing, d.loop_beats) {
        (true, Some(b)) => format!("looping {b} beats"),
        (true, None) => "playing".to_string(),
        (false, _) => "stopped".to_string(),
    };
    let heard = match d.playing {
        true => format!(", the room hears {:.0}%", d.air * 100.0),
        false => String::new(),
    };
    format!(
        "Deck {}{air}: {name} — {:.1} BPM{key} — {} — {state}{heard}.",
        d.number,
        d.bpm,
        where_.join(", ")
    )
}

/// Every deck, what is next, and whether the FLX4's hands are heard.
pub fn decks_said(d: &DecksSeen) -> String {
    if let Some(why) = &d.blind {
        return format!("The decks cannot be read: {why}.");
    }
    let mut lines: Vec<String> = d.decks.iter().map(deck_said).collect();
    if let Some(next) = &d.next {
        lines.push(format!("Next: {next}."));
    }
    if !d.mixer_heard {
        lines.push("The FLX4's hands have not been heard yet.".into());
    }
    lines.join("\n")
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn answer() -> Value {
        json!({"feed": "silent", "decks": {
            "decks": [
                {"number": 1, "title": "One More Time", "artist": "Daft Punk", "bpm": 122.4,
                 "key": "4A", "position_ms": 151_000.0, "length_ms": 320_000, "beat": 300.0,
                 "bar": 76, "section": "chorus", "playing": true, "on_air": true,
                 "loop_beats": 4.0, "air": 0.8},
                {"number": 2, "title": "Next One", "artist": null, "bpm": 124.0, "key": null,
                 "position_ms": 0.0, "length_ms": null, "beat": null, "bar": null,
                 "section": null, "playing": false, "on_air": false, "loop_beats": null,
                 "air": 1.0},
                {"number": 3, "title": null, "bpm": 0.0, "position_ms": 0.0,
                 "playing": false, "on_air": false, "air": 1.0}
            ],
            "next": "Next One (cued on deck 2)", "blind": null, "mixer_heard": true
        }})
    }

    /// **Each deck is said in a line**: its track, tempo and key, where it
    /// is, whether it loops and how much the room hears it; then what is
    /// next.
    #[test]
    fn the_decks_are_said_plainly() {
        let d = decks_of(&answer()).unwrap();
        assert_eq!(
            decks_said(&d),
            "Deck 1, on air: Daft Punk — One More Time — 122.4 BPM, 4A — 2:31 of 5:20, bar 76, \
             in the chorus — looping 4 beats, the room hears 80%.\n\
             Deck 2: Next One — 124.0 BPM — 0:00 — stopped.\n\
             Deck 3: empty.\n\
             Next: Next One (cued on deck 2)."
        );
    }

    /// **Decks that cannot be read say why; hands not heard are said**; an
    /// answer with no decks carries none.
    #[test]
    fn blind_decks_and_unheard_hands_are_said() {
        let mut v = answer();
        v["decks"]["mixer_heard"] = json!(false);
        assert!(decks_said(&decks_of(&v).unwrap())
            .ends_with("The FLX4's hands have not been heard yet."));
        v["decks"]["blind"] = json!("rekordbox is not running");
        assert_eq!(
            decks_said(&decks_of(&v).unwrap()),
            "The decks cannot be read: rekordbox is not running."
        );
        assert_eq!(decks_of(&json!({"feed": "silent"})), None);
    }
}
