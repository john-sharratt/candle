//! How long a song stays (`docs/zenj.md` §5.4): the calmer the hour, the
//! longer. At the night's height a song that beat-mixes is left after its
//! chorus from two minutes in; early and late in the night it stays half as
//! long again, so an extended mix plays most of itself and a radio edit
//! plays to its outro.

/// How long a track plays at the night's height, from where it was let in,
/// before any method may take it off, in milliseconds: long enough to have
/// been heard.
pub const HEARD_MS: f64 = 120_000.0;
/// How long one that beat-mixes plays there at the most, where a phrase
/// nobody sings from comes before that.
pub const LONGEST_MS: f64 = 210_000.0;
/// Past which it is not waited on for a phrase nobody sings from.
pub const LATEST_MS: f64 = 240_000.0;
/// How long it plays at the most for its high point to be over: one let in
/// at its very start, by a hand or with its middle too far, is not waited on
/// for longer.
pub const HEART_MS: f64 = 285_000.0;

/// The night's energy up to which a song stays longest.
const CALM: f32 = 0.5;
/// The night's energy from which it stays as short as at the height.
const HIGH: f32 = 0.7;
/// How much longer than at the height it stays in a calm hour.
const LONGER: f64 = 0.5;

/// How long songs stay at one hour of the night.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Stay(f64);

impl Stay {
    /// The night's height.
    pub const HEIGHT: Stay = Stay(1.0);

    /// At an hour whose target energy is `night`.
    pub fn at(night: f32) -> Stay {
        let calm = f64::from(((HIGH - night) / (HIGH - CALM)).clamp(0.0, 1.0));
        Stay(1.0 + LONGER * calm)
    }

    pub fn heard(self) -> f64 {
        HEARD_MS * self.0
    }

    pub fn longest(self) -> f64 {
        LONGEST_MS * self.0
    }

    pub fn latest(self) -> f64 {
        LATEST_MS * self.0
    }

    pub fn heart(self) -> f64 {
        HEART_MS * self.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The calmer the hour the longer a song stays**: half as long again
    /// up to the middle of the climb, two minutes at the height.
    #[test]
    fn the_calmer_the_hour_the_longer_a_song_stays() {
        assert_eq!([0.2, 0.5].map(Stay::at), [Stay(1.5); 2]);
        assert_eq!([0.7, 1.0].map(Stay::at), [Stay::HEIGHT; 2]);
        let calm = Stay::at(0.35);
        assert_eq!(
            [calm.heard(), calm.longest(), calm.latest(), calm.heart()],
            [180_000.0, 315_000.0, 360_000.0, 427_500.0]
        );
        let between = Stay::at(0.6).heard();
        assert!((between - 150_000.0).abs() < 1.0, "{between}");
    }
}
