//! How a candidate sits against the playing track, said as the question says
//! it: its tempo as a step from the playing one's — in its own time, or at
//! double or half — and whether that rides; its key's place on the wheel
//! from the playing one's, a lift, a settle, a bold step or a clash.

use crate::brain::transition::{TEMPO_BLEND, TEMPO_RIDE};
use crate::music::Camelot;

/// `next`'s tempo against `playing`'s, both in BPM.
pub fn tempo(playing: Option<f32>, next: Option<f32>) -> String {
    let (Some(a), Some(b)) = (playing.map(f64::from), next.map(f64::from)) else {
        return "unknown".into();
    };
    if a <= 0.0 || b <= 0.0 {
        return "unknown".into();
    }
    let (mut best, mut how) = (9.0f64, "");
    for (x, h) in [
        (b, ""),
        (b * 2.0, " at double time"),
        (b / 2.0, " at half time"),
    ] {
        let g = x / a - 1.0;
        if g.abs() < best.abs() {
            (best, how) = (g, h);
        }
    }
    let pct = format!("{:+.1}%", best * 100.0);
    match best.abs() as f32 {
        g if g <= TEMPO_BLEND => format!("{pct}{how}, rides"),
        g if g <= TEMPO_RIDE => format!("{pct}{how}, rides if the two meet half way"),
        _ => format!("{pct}{how}, must be cut in"),
    }
}

/// `next`'s key against `playing`'s.
pub fn key(playing: Option<Camelot>, next: Option<Camelot>) -> String {
    let (Some(a), Some(b)) = (playing, next) else {
        return "unknown".into();
    };
    let d = (i32::from(b.number) - i32::from(a.number)).rem_euclid(12);
    let same_mode = a.minor == b.minor;
    match (d, same_mode) {
        (0, true) => "same key",
        (0, false) => "compatible (relative major/minor)",
        (1, true) => "compatible (+1, a lift)",
        (11, true) => "compatible (-1, a settle)",
        (2, true) => "bold (+2, an energy boost)",
        (10, true) => "bold (-2, a drop in energy)",
        _ if a.nudge(b).is_some() => "compatible (brought in a semitone off)",
        _ => "clash",
    }
    .into()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn k(t: &str) -> Option<Camelot> {
        Camelot::parse(t)
    }

    /// **The tempo step is the nearest of the three times**, said to a
    /// tenth of a percent, rides within 8% and may meet half way within 12%.
    #[test]
    fn the_tempo_step_is_the_nearest_time() {
        assert_eq!(tempo(Some(135.0), Some(136.0)), "+0.7%, rides");
        assert_eq!(tempo(Some(135.0), Some(128.0)), "-5.2%, rides");
        assert_eq!(
            tempo(Some(128.0), Some(64.0)),
            "+0.0% at double time, rides"
        );
        assert_eq!(tempo(Some(90.0), Some(175.0)), "-2.8% at half time, rides");
        assert_eq!(
            tempo(Some(100.0), Some(110.0)),
            "+10.0%, rides if the two meet half way"
        );
        assert_eq!(
            tempo(Some(100.0), Some(110.0)),
            "+10.0%, rides if the two meet half way"
        );
        assert_eq!(tempo(Some(100.0), Some(120.0)), "+20.0%, must be cut in");
        assert_eq!(tempo(None, Some(120.0)), "unknown");
        assert_eq!(tempo(Some(120.0), None), "unknown");
    }

    /// **The key is read off the wheel**, with the direction a step goes.
    #[test]
    fn the_key_is_read_off_the_wheel() {
        assert_eq!(key(k("3B"), k("3B")), "same key");
        assert_eq!(key(k("3B"), k("3A")), "compatible (relative major/minor)");
        assert_eq!(key(k("12A"), k("1A")), "compatible (+1, a lift)");
        assert_eq!(key(k("1A"), k("12A")), "compatible (-1, a settle)");
        assert_eq!(key(k("3B"), k("5B")), "bold (+2, an energy boost)");
        assert_eq!(key(k("3B"), k("1B")), "bold (-2, a drop in energy)");
        assert_eq!(
            key(k("3B"), k("10A")),
            "compatible (brought in a semitone off)"
        );
        assert_eq!(key(k("3B"), k("9A")), "clash");
        assert_eq!(key(k("3B"), None), "unknown");
    }
}
