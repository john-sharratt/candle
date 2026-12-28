//! The room out at a stroke and slowly back (`docs/house_lights.md` §6.6): the
//! lights of midnight. Dark from its first instant, whatever plays, then
//! every light's brightness climbs until the room is as the script draws it.
//! The climb begins gently, so the room is near dark for its first minutes.
//!
//! Times are milliseconds on the Unix clock, the timeline's.

use serde::{Deserialize, Serialize};

use super::render::Cell;

/// The room dark at `start` and whole again `over` ms later.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Rise {
    pub start: f64,
    pub over: f64,
}

impl Rise {
    /// How much of its brightness the room has at `t`: all of it before, none
    /// at the start.
    pub fn level(&self, t: f64) -> f64 {
        let x = (t - self.start) / self.over;
        match x {
            x if x < 0.0 || x >= 1.0 => 1.0,
            x => x * x.sqrt(),
        }
    }

    /// Whether the room is whole again by `t`.
    pub fn done(&self, t: f64) -> bool {
        t >= self.start + self.over
    }

    /// `c` as it shows at `t`; a light handed back is left alone.
    pub fn apply(&self, c: Cell, t: f64) -> Cell {
        c.times(self.level(t))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::colour::Glow;

    /// **Out at the stroke, an eighth back a quarter of the way through, and
    /// whole at the end.**
    #[test]
    fn the_room_goes_out_and_comes_back() {
        let r = Rise {
            start: 1_000.0,
            over: 900_000.0,
        };
        assert_eq!(r.level(999.0), 1.0, "before it");
        assert_eq!(r.level(1_000.0), 0.0, "the stroke");
        assert_eq!(r.level(226_000.0), 0.125);
        assert_eq!(r.level(901_000.0), 1.0);
        assert!(!r.done(900_999.0) && r.done(901_000.0));
        let white = Cell::Glow(Glow::WHITE);
        assert_eq!(r.apply(white, 1_000.0), Cell::Glow(Glow::DARK));
        assert_eq!(r.apply(Cell::Back, 1_000.0), Cell::Back);
    }
}
