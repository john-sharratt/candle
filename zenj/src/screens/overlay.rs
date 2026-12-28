//! The layer ZenJ owns on every screen (§8): now playing and next, a
//! request coming up, Zen's one-line reason, who mixes — and the midnight
//! countdown, which takes the whole screen from 23:59:00 and says the new
//! year for a minute after.

use chrono::{DateTime, Datelike, Local};

use crate::hands::Holder;
use crate::live::Live;

/// When the countdown takes over, in seconds before midnight.
pub const COUNTDOWN_S: i64 = 60;
/// How long the new year is said after.
pub const AFTER_S: i64 = 60;
/// How long before lent decks go back whoever has them is told, in seconds.
pub const BACK_S: u64 = 15;

/// What a screen shows over its scene.
#[derive(Debug, Clone, PartialEq)]
pub enum Overlay {
    /// Lines at the foot of the screen.
    Corner(Vec<String>),
    /// The whole screen: the countdown's number or the new year, and the
    /// seconds to midnight, less than nothing after it.
    Midnight { words: String, to_s: f32 },
}

/// The overlay for `l` at `now`, given midnight.
pub fn overlay(l: &Live, now: DateTime<Local>, midnight: DateTime<Local>) -> Overlay {
    let to = (midnight - now).num_milliseconds();
    let big = |words: String| Overlay::Midnight {
        words,
        to_s: to as f32 / 1000.0,
    };
    if to > 0 && to <= COUNTDOWN_S * 1000 {
        // Whole seconds, rounded up: "1" until the instant it is midnight.
        let s = (to + 999) / 1000;
        return big(s.to_string());
    }
    if to <= 0 && -to < AFTER_S * 1000 {
        return big(format!("HAPPY\nNEW YEAR\n{}", midnight.year()));
    }
    let mut lines = Vec::new();
    if let Some(d) = l.decks.iter().find(|d| d.on_air && !d.title.is_empty()) {
        lines.push(format!("♪ {} — {}", d.artist, d.title));
    }
    if let Some(n) = &l.next {
        let line = match &n.requested_by {
            Some(by) => format!("{by}'s request is up next: {} — {}", n.artist, n.title),
            None => format!("Next: {} — {}", n.artist, n.title),
        };
        lines.push(line);
    }
    if let Some(b) = l.banner.as_ref().filter(|b| !b.is_empty()) {
        lines.push(format!("Zen: {b}"));
    }
    lines.extend(match l.holder {
        Holder::Human if l.lent && l.back_in_s.is_none() => {
            Some("Paused: press play and ZenJ mixes on".into())
        }
        Holder::Human => l
            .back_in_s
            .filter(|s| *s <= BACK_S)
            .map(|s| format!("ZenJ is back in {s} s: touch the decks to keep them")),
        Holder::Assist => Some("ZenJ is assisting".into()),
        Holder::Zenj => Some("ZenJ is mixing".into()),
    });
    Overlay::Corner(lines)
}

#[cfg(test)]
mod tests {
    use chrono::{Duration, TimeZone};

    use super::*;
    use crate::live::{DeckView, NextView};

    fn midnight() -> DateTime<Local> {
        Local.with_ymd_and_hms(2027, 1, 1, 0, 0, 0).unwrap()
    }

    #[test]
    fn the_corner_says_now_next_why_and_who_mixes() {
        let l = Live {
            holder: Holder::Zenj,
            decks: vec![DeckView {
                loaded: true,
                number: 1,
                title: "Waterloo".into(),
                artist: "ABBA".into(),
                on_air: true,
                ..DeckView::default()
            }],
            next: Some(NextView {
                title: "Dancing Queen".into(),
                artist: "ABBA".into(),
                requested_by: Some("Yen".into()),
                ..NextView::default()
            }),
            banner: Some("one for Yen's mum".into()),
            ..Live::default()
        };
        assert_eq!(
            overlay(&l, midnight() - Duration::hours(1), midnight()),
            Overlay::Corner(vec![
                "♪ ABBA — Waterloo".into(),
                "Yen's request is up next: ABBA — Dancing Queen".into(),
                "Zen: one for Yen's mum".into(),
                "ZenJ is mixing".into(),
            ])
        );
    }

    /// **Whoever has the decks is told before they go back**, and not all the
    /// while.
    #[test]
    fn lent_decks_are_counted_back() {
        let at = |s| {
            let l = Live {
                back_in_s: Some(s),
                ..Live::default()
            };
            overlay(&l, midnight() - Duration::hours(1), midnight())
        };
        assert_eq!(at(16), Overlay::Corner(vec![]));
        let line = "ZenJ is back in 15 s: touch the decks to keep them";
        assert_eq!(at(15), Overlay::Corner(vec![line.into()]));
    }

    /// **A pause says how it ends**; decks a person asked for say nothing.
    #[test]
    fn a_pause_says_how_it_ends() {
        let at = |lent| {
            let l = Live {
                lent,
                ..Live::default()
            };
            overlay(&l, midnight() - Duration::hours(1), midnight())
        };
        let line = "Paused: press play and ZenJ mixes on";
        assert_eq!(at(true), Overlay::Corner(vec![line.into()]));
        assert_eq!(at(false), Overlay::Corner(vec![]));
    }

    /// **From 23:59:00 the count takes the screen, to the second; then the
    /// new year, for a minute.**
    #[test]
    fn the_countdown_takes_over_the_last_minute() {
        let l = Live::default();
        let at = |ms: i64| overlay(&l, midnight() - Duration::milliseconds(ms), midnight());
        assert_eq!(at(61_000), Overlay::Corner(vec![]));
        let up = |words: &str, to_s| Overlay::Midnight {
            words: words.into(),
            to_s,
        };
        assert_eq!(at(60_000), up("60", 60.0));
        assert_eq!(at(9_500), up("10", 9.5));
        assert_eq!(at(1), up("1", 0.001));
        assert_eq!(at(0), up("HAPPY\nNEW YEAR\n2027", 0.0));
        assert_eq!(at(-59_999), up("HAPPY\nNEW YEAR\n2027", -59.999));
        assert_eq!(at(-60_000), Overlay::Corner(vec![]));
    }
}
