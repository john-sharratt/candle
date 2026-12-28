//! The scene shown while nothing is on air: one of the library's by name, so
//! that a room between sets, or in a pause, has the same calm picture each
//! time.

use super::catalogue::Scene;

/// How long the decks are silent before it is shown, in seconds: a gap
/// between two songs is no rest.
pub const RESTS_AFTER_S: f64 = 5.0;
/// How long it takes to come up, and to give way.
pub const COMES_S: f64 = 3.0;

/// The scene whose file is named `name`.
pub fn named(library: &[Scene], name: &str) -> Option<usize> {
    library.iter().position(|s| {
        let stem = s.path.file_stem().map(|n| n.to_string_lossy());
        stem.is_some_and(|n| n.eq_ignore_ascii_case(name))
    })
}

/// Whether the screen rests, and since when nothing has been on air.
#[derive(Debug, Default)]
pub struct Rest {
    silent_since: Option<f64>,
    resting: bool,
}

/// What a look comes to.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Turn {
    None,
    /// The idle scene is to come up.
    Rest,
    /// The music's scene is to come back.
    Wake,
}

impl Rest {
    /// Shown at rest from the start.
    pub fn resting() -> Rest {
        Rest {
            silent_since: Some(0.0),
            resting: true,
        }
    }

    /// Something `on_air` or not at `time`, in seconds.
    pub fn look(&mut self, on_air: bool, time: f64) -> Turn {
        if on_air {
            self.silent_since = None;
            return match std::mem::take(&mut self.resting) {
                true => Turn::Wake,
                false => Turn::None,
            };
        }
        let since = *self.silent_since.get_or_insert(time);
        if self.resting || time - since < RESTS_AFTER_S {
            return Turn::None;
        }
        self.resting = true;
        Turn::Rest
    }

    /// As [`Rest::look`], and whether it rests now.
    pub fn rests(&mut self, on_air: bool, time: f64) -> bool {
        self.look(on_air, time);
        self.resting
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The idle scene comes up once the decks have been silent a while**,
    /// once, and gives way as soon as something plays.
    #[test]
    fn a_silence_rests_and_music_wakes() {
        let mut r = Rest::default();
        assert_eq!(r.look(false, 10.0), Turn::None);
        assert_eq!(r.look(true, 12.0), Turn::None, "a gap between songs");
        assert_eq!(r.look(false, 20.0), Turn::None);
        assert_eq!(r.look(false, 25.0), Turn::Rest);
        assert_eq!(r.look(false, 26.0), Turn::None);
        assert_eq!(r.look(true, 27.0), Turn::Wake);
        assert_eq!(r.look(true, 28.0), Turn::None);
        assert_eq!(Rest::resting().look(true, 1.0), Turn::Wake);
    }
}
