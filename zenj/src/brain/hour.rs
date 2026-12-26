//! Whether Zen's line for the room fits the hour (§5.2, `craft.md`): it may
//! count down only in the last minutes before midnight, and wish a happy new
//! year only after it. Zen reads the clock wrong now and then, and the screens
//! are read by a room that knows the time, so this is not left to it.
//! Nor may it name the song kept for midnight before that plays.

use chrono::{DateTime, Duration, Local};

/// How long before midnight the room may be counted down to it.
const COUNTDOWN: Duration = Duration::minutes(10);
/// What counts down to midnight, and what greets the year after it.
const BEFORE: [&str; 8] = [
    "minute",
    "second",
    "midnight",
    "countdown",
    "count down",
    "half hour",
    "half-hour",
    "old year",
];
const AFTER: [&str; 1] = ["happy new year"];

/// Whether `line`, for the song `title`, may be shown at `now`: words the
/// song's own title holds are the song's.
pub fn fits(line: &str, title: &str, now: DateTime<Local>, midnight: DateTime<Local>) -> bool {
    let (line, title) = (line.to_lowercase(), title.to_lowercase());
    let says = |words: &[&str]| words.iter().any(|w| line.contains(w) && !title.contains(w));
    let left = midnight - now;
    let counting = left > Duration::zero() && left <= COUNTDOWN;
    (counting || !says(&BEFORE)) && (left <= Duration::zero() || !says(&AFTER))
}

/// Whether `line`, said for the song `title`, names `kept`, the song kept for
/// midnight, or one of its `artists`: the room learns it when it plays.
pub fn gives_away(line: &str, title: &str, kept: &str, artists: &[String]) -> bool {
    let (line, title) = (line.to_lowercase(), title.to_lowercase());
    let kept = kept.split(" (").next().unwrap_or(kept);
    artists
        .iter()
        .map(String::as_str)
        .chain([kept])
        .map(str::to_lowercase)
        .any(|w| !w.is_empty() && line.contains(&w) && !title.contains(&w))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A countdown is shown only in the ten minutes before midnight**, a
    /// happy new year only after it, and a song's own name at any hour.
    #[test]
    fn a_countdown_waits_for_its_hour() {
        let midnight = "2027-01-01T00:00:00+11:00"
            .parse::<DateTime<Local>>()
            .unwrap();
        let at = |min: i64, line: &str| {
            fits(line, "Waiting", midnight - Duration::minutes(min), midnight)
        };
        let early = "Dash Berlin and Emma Hewitt — Waiting, one minute left.";
        assert!(!at(60, early));
        assert!(!at(11, early));
        assert!(at(10, early));
        assert!(!at(-5, early), "nothing is left after it");
        assert!(at(60, "Dash Berlin and Emma Hewitt — Waiting."));
        assert!(!at(1, "Happy new year, this is Waiting"));
        assert!(at(-1, "Happy new year, this is Waiting"));
        let named = |line| {
            fits(
                line,
                "Midnight City",
                midnight - Duration::hours(2),
                midnight,
            )
        };
        assert!(named("M83 — Midnight City"));
        assert!(!named("M83 — Midnight City, five minutes to go"));
    }

    /// **The midnight song is not named before it plays**, by its title or its
    /// artist; a song of the same artist is still named.
    #[test]
    fn the_midnight_song_is_not_given_away() {
        let kept = "Silence (feat. Sarah McLachlan) (Remix)";
        let by = ["Delerium".to_string(), "Sarah McLachlan".to_string()];
        let told = |line, title| gives_away(line, title, kept, &by);
        let neba = "Gouryella — Neba";
        assert!(told("Gouryella — Neba, then Delerium owns the year.", neba));
        assert!(told("Neba, and Silence is coming", neba));
        assert!(!told("Gouryella — Neba", neba));
        assert!(!told("Delerium — After All", "Delerium — After All"));
    }
}
