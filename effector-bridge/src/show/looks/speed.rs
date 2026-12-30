//! How fast each look may go (`zenj/kb/nye/lights.md`, *Speed*). John found
//! each limit by eye, in the room: a look is given the beats the music asks
//! for, or the next longer that keeps to its limit.

/// The least a crossing of the bouncing wave takes, in seconds.
pub const CROSSING: f64 = 0.72;
/// The least a bar of the bar flash, or a set of spotlights, stands.
pub const STEP: f64 = 0.6;
/// The least from one swell of the pulse to the next.
pub const SWELL: f64 = 0.6;
/// The least the strobe takes to go once round the bulbs.
pub const ROUND: f64 = 0.6;
/// The least the drop takes to fall.
pub const FALL: f64 = 1.25;
/// The least the flood takes over a light.
pub const FILL: f64 = 0.85;

/// How long `beats` last at `bpm`, in seconds.
pub fn seconds(beats: f64, bpm: f64) -> f64 {
    beats * 60.0 / bpm
}

/// The first of `ladder`, in order, of at least `wanted` beats that takes
/// `least` seconds at `bpm`; its last when none does.
pub fn beats(ladder: &[f64], wanted: f64, least: f64, bpm: f64) -> f64 {
    let fits = |b: &&f64| **b >= wanted && seconds(**b, bpm) >= least - 1e-6;
    ladder
        .iter()
        .find(fits)
        .or(ladder.last())
        .copied()
        .unwrap_or(wanted)
}

/// How many beats the bouncing wave takes each way, `wanted` asked for.
pub fn crossing(wanted: f64, bpm: f64) -> f64 {
    beats(&[1.5, 2.0, 4.0, 8.0], wanted, CROSSING, bpm)
}

/// How many beats a bar flash or a spotlight stands, `wanted` asked for.
pub fn step(wanted: f64, bpm: f64) -> f64 {
    beats(&[1.0, 2.0, 4.0], wanted, STEP, bpm)
}

/// How many beats a swell of the pulse takes, there and back.
pub fn swell(bpm: f64) -> f64 {
    beats(&[1.0, 2.0, 4.0], 1.0, SWELL, bpm)
}

/// How many times the strobe goes round in a bar: a whole number, so every
/// bar begins on the same bulbs.
pub fn rounds(bpm: f64) -> f64 {
    (seconds(4.0, bpm) / ROUND + 1e-6).floor().max(1.0)
}

/// How many beats the drop falls for, `wanted` asked for.
pub fn fall(wanted: f64, bpm: f64) -> f64 {
    beats(&[2.0, 4.0, 8.0], wanted, FALL, bpm)
}

/// How many beats a light of the flood takes, to fill `lights` of them in at
/// most `within`; `None` when that is too fast.
pub fn fill(lights: usize, within: f64, bpm: f64) -> Option<f64> {
    [8.0, 4.0, 2.0]
        .into_iter()
        .find(|b| b * lights as f64 <= within && seconds(*b, bpm) >= FILL - 1e-6)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every limit is John's**, at the tempos the guide names for it.
    #[test]
    fn nothing_goes_faster_than_john_allowed() {
        assert_eq!([crossing(1.5, 125.0), crossing(1.5, 126.0)], [1.5, 2.0]);
        assert_eq!([crossing(2.0, 166.0), crossing(2.0, 174.0)], [2.0, 4.0]);
        assert_eq!(
            [step(1.0, 100.0), step(1.0, 128.0), step(4.0, 128.0)],
            [1.0, 2.0, 4.0]
        );
        assert_eq!([swell(100.0), swell(101.0), swell(174.0)], [1.0, 2.0, 2.0]);
        assert_eq!(
            [rounds(128.0), rounds(100.0), rounds(140.0)],
            [3.0, 4.0, 2.0]
        );
        assert_eq!(
            [fall(2.0, 96.0), fall(2.0, 128.0), fall(8.0, 128.0)],
            [2.0, 4.0, 8.0]
        );
        assert_eq!(fill(10, 64.0, 128.0), Some(4.0));
        assert_eq!(fill(10, 32.0, 128.0), Some(2.0));
        assert_eq!(fill(10, 32.0, 150.0), None, "two beats are under 0.85 s");
        assert_eq!(fill(10, 16.0, 128.0), None);
    }
}
