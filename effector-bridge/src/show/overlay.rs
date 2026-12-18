//! What rides on the playing script (`docs/house_lights.md` §6.6): the
//! overlays and the trim a DJ's hands put on the room while the track's own
//! arrangement plays beneath.
//!
//! - **An overlay** is a script drawn over whatever cue plays, added where it
//!   lights: a hot cue's accent on its deck's side, the incoming deck's colour
//!   rising on its side across a blend, a faint hint of a track loaded and not
//!   yet up. Each has a **slot** — `blend`, `cue1`, `hint2` — and the newest
//!   in a slot is the one shown, so a fader moved again replaces the last
//!   overlay rather than piling on it. An overlay with no piece clears its
//!   slot. An overlay never keeps a show alive or ends one: it shows only
//!   while a cue plays.
//! - **The trim** is the filter's hand on the whole room: its brightness and
//!   how far towards white it is drawn, from an instant until the next.
//!
//! Times are milliseconds on the Unix clock, the timeline's.

use serde::{Deserialize, Serialize};

use super::colour::{Glow, FAINTEST};
use super::render::Cell;
use super::timeline::Piece;

/// A script over the playing one, in a slot.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Overlay {
    pub slot: String,
    /// `None` clears the slot from `start`.
    pub piece: Option<Piece>,
    pub start: f64,
    pub repeat: bool,
}

impl Overlay {
    /// When it stops showing of itself; `None` while it shows on.
    pub fn end(&self) -> Option<f64> {
        match (&self.piece, self.repeat) {
            (Some(p), false) => Some(self.start + p.len_ms),
            _ => None,
        }
    }

    /// Whether it shows anything at `t`: begun, with a piece, not run out.
    pub fn shows(&self, t: f64) -> bool {
        self.start <= t && self.piece.is_some() && self.end().is_none_or(|e| t < e)
    }
}

/// The filter's hand on the room from `start`: every light at `level` of its
/// brightness, drawn `white` of the way to white at that brightness.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct Trim {
    pub start: f64,
    pub level: f64,
    pub white: f64,
}

impl Trim {
    /// No hand on the room: every light as the script draws it.
    pub fn none(start: f64) -> Trim {
        Trim {
            start,
            level: 1.0,
            white: 0.0,
        }
    }

    /// Whether it leaves the room as the script draws it.
    pub fn is_none(&self) -> bool {
        self.level >= 1.0 && self.white <= 0.0
    }

    /// `g` under this trim.
    pub fn apply(&self, g: Glow) -> Glow {
        let dimmed = g.times(self.level.clamp(0.0, 1.0));
        dimmed.toward(Glow::WHITE.times(dimmed.level()), self.white)
    }

    /// `c` under this trim: a colour dimmed and whitened, a white dimmed —
    /// it is white already — and a light handed back left alone.
    pub fn apply_cell(&self, c: Cell) -> Cell {
        match c {
            Cell::Glow(g) => Cell::Glow(self.apply(g)),
            Cell::White { .. } => c.times(self.level.clamp(0.0, 1.0)),
            Cell::Back => Cell::Back,
        }
    }
}

/// The overlays showing at `t`, oldest slot first: in each slot, the newest
/// begun by `t`, when it shows anything.
pub fn showing(overlays: &[Overlay], t: f64) -> Vec<&Overlay> {
    showing_by(overlays, t, |o| o)
}

/// [`showing`] over anything that carries an overlay, `of` reading it.
pub fn showing_by<T>(items: &[T], t: f64, of: impl Fn(&T) -> &Overlay) -> Vec<&T> {
    let mut newest: Vec<&T> = Vec::new();
    for item in items.iter().filter(|x| of(x).start <= t) {
        let o = of(item);
        match newest.iter_mut().find(|n| of(n).slot == o.slot) {
            Some(n) if o.start >= of(n).start => *n = item,
            Some(_) => {}
            None => newest.push(item),
        }
    }
    newest.retain(|x| of(x).shows(t));
    newest
}

/// The trim in force at `t`: the newest begun by `t`, or none.
pub fn trim_at(trims: &[Trim], t: f64) -> Trim {
    trims
        .iter()
        .filter(|x| x.start <= t)
        .max_by(|a, b| a.start.total_cmp(&b.start))
        .copied()
        .unwrap_or(Trim::none(t))
}

/// Put `o` in its slot: every overlay of the slot from its start on is let
/// go, then it is kept in the order overlays begin.
pub fn place(overlays: &mut Vec<Overlay>, o: Overlay) {
    overlays.retain(|x| !(x.slot == o.slot && x.start >= o.start));
    let at = overlays.partition_point(|x| x.start <= o.start);
    overlays.insert(at, o);
}

/// Put `x` in force from its start: every trim from then on is let go.
pub fn set_trim(trims: &mut Vec<Trim>, x: Trim) {
    trims.retain(|t| t.start < x.start);
    trims.push(x);
}

/// Forget the overlays that can no longer show at or after `t`: in each
/// slot, every one before the newest begun by `t`, and that one too when it
/// shows nothing.
pub fn prune_overlays(overlays: &mut Vec<Overlay>, t: f64) {
    let kept: Vec<Overlay> = overlays
        .iter()
        .filter(|o| {
            o.start > t
                || overlays
                    .iter()
                    .filter(|n| n.slot == o.slot && n.start <= t)
                    .all(|n| n.start <= o.start)
                    && (o.repeat || o.end().is_some_and(|e| e > t))
                    && o.piece.is_some()
        })
        .cloned()
        .collect();
    *overlays = kept;
}

/// Forget the trims no longer in force at or after `t`; a trim that leaves
/// the room alone is forgotten once it is the one in force.
pub fn prune_trims(trims: &mut Vec<Trim>, t: f64) {
    let current = trims
        .iter()
        .filter(|x| x.start <= t)
        .map(|x| x.start)
        .fold(f64::NEG_INFINITY, f64::max);
    trims.retain(|x| x.start > t || (x.start == current && !x.is_none()));
}

/// Whether pruning at `t` would forget anything.
pub fn stale(overlays: &[Overlay], trims: &[Trim], t: f64) -> bool {
    let mut o = overlays.to_vec();
    prune_overlays(&mut o, t);
    let mut x = trims.to_vec();
    prune_trims(&mut x, t);
    o.len() != overlays.len() || x.len() != trims.len()
}

/// `base` with an overlay's `over` added where it lights, as two crossing
/// layers add ([`Cell::plus`]): a light handed back beneath shows the overlay
/// where the overlay is bright enough to see, and stays handed back where it
/// is not.
pub fn add(base: Cell, over: Cell) -> Cell {
    match (base, over) {
        (Cell::Back, o) if o.glow().level() >= FAINTEST => o,
        (Cell::Back, _) => Cell::Back,
        (b, Cell::Back) => b,
        (b, o) => b.plus(o),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(len_ms: f64) -> Piece {
        Piece {
            name: "x".into(),
            score: "tempo 120\n1 bar: wash red".into(),
            tempo: 120.0,
            len_ms,
        }
    }

    fn over(slot: &str, start: f64, repeat: bool, len_ms: f64) -> Overlay {
        Overlay {
            slot: slot.into(),
            piece: Some(piece(len_ms)),
            start,
            repeat,
        }
    }

    fn clear(slot: &str, start: f64) -> Overlay {
        Overlay {
            slot: slot.into(),
            piece: None,
            start,
            repeat: false,
        }
    }

    /// **The newest overlay begun in a slot is the one shown**; a once-only
    /// one shows until it ends, and a clearing one shows nothing.
    #[test]
    fn the_newest_in_a_slot_shows() {
        let mut o = Vec::new();
        place(&mut o, over("blend", 0.0, true, 2_000.0));
        place(&mut o, over("cue1", 500.0, false, 250.0));
        place(&mut o, over("blend", 1_000.0, true, 2_000.0));
        let slots = |t: f64| -> Vec<(String, f64)> {
            showing(&o, t)
                .into_iter()
                .map(|x| (x.slot.clone(), x.start))
                .collect()
        };
        assert_eq!(slots(400.0), [("blend".to_string(), 0.0)]);
        assert_eq!(
            slots(600.0),
            [("blend".to_string(), 0.0), ("cue1".to_string(), 500.0)]
        );
        assert_eq!(slots(800.0), [("blend".to_string(), 0.0)], "the accent ran");
        assert_eq!(slots(1_200.0), [("blend".to_string(), 1_000.0)]);
        place(&mut o, clear("blend", 3_000.0));
        assert!(showing(&o, 3_000.0).is_empty());
    }

    /// **Placing an overlay lets go the slot's from its start on**, and
    /// keeps the rest in the order they begin.
    #[test]
    fn placing_replaces_the_slot_from_its_start() {
        let mut o = Vec::new();
        place(&mut o, over("blend", 2_000.0, true, 1.0));
        place(&mut o, over("hint2", 1_000.0, true, 1.0));
        place(&mut o, over("blend", 1_500.0, true, 1.0));
        let starts: Vec<(String, f64)> = o.iter().map(|x| (x.slot.clone(), x.start)).collect();
        assert_eq!(
            starts,
            [
                ("hint2".to_string(), 1_000.0),
                ("blend".to_string(), 1_500.0)
            ]
        );
    }

    /// **Pruning keeps what can still show**: each slot's newest begun if it
    /// shows, everything to come; a cleared slot and a spent accent go.
    #[test]
    fn pruning_keeps_what_can_still_show() {
        let mut o = Vec::new();
        place(&mut o, over("blend", 0.0, true, 1.0));
        place(&mut o, over("blend", 1_000.0, true, 1.0));
        place(&mut o, over("cue1", 1_100.0, false, 100.0));
        place(&mut o, clear("hint2", 1_200.0));
        place(&mut o, over("cue2", 9_000.0, false, 100.0));
        assert!(stale(&o, &[], 1_500.0));
        prune_overlays(&mut o, 1_500.0);
        let kept: Vec<(String, f64)> = o.iter().map(|x| (x.slot.clone(), x.start)).collect();
        assert_eq!(
            kept,
            [
                ("blend".to_string(), 1_000.0),
                ("cue2".to_string(), 9_000.0)
            ]
        );
        assert!(!stale(&o, &[], 1_500.0));
    }

    /// **The trim in force is the newest begun**, none before the first;
    /// one set lets go every trim after it; pruning keeps the one in force
    /// unless it leaves the room alone.
    #[test]
    fn the_trim_in_force() {
        let mut t = Vec::new();
        assert!(trim_at(&t, 0.0).is_none());
        let trim = |start, level, white| Trim {
            start,
            level,
            white,
        };
        set_trim(&mut t, trim(100.0, 0.5, 0.0));
        set_trim(&mut t, trim(300.0, 1.0, 0.4));
        set_trim(&mut t, trim(200.0, 0.8, 0.0));
        assert_eq!(t.len(), 2, "the one at 300 let go");
        assert_eq!(trim_at(&t, 150.0).level, 0.5);
        assert_eq!(trim_at(&t, 250.0).level, 0.8);
        prune_trims(&mut t, 250.0);
        assert_eq!(t, [trim(200.0, 0.8, 0.0)]);
        set_trim(&mut t, Trim::none(400.0));
        prune_trims(&mut t, 500.0);
        assert!(
            t.is_empty(),
            "a trim that leaves the room alone is forgotten"
        );
    }

    /// **A trim dims and whitens**: a low-pass takes brightness away, a
    /// high-pass draws the colour toward white at the light's own brightness.
    #[test]
    fn a_trim_dims_and_whitens() {
        let red = Glow([0.8, 0.0, 0.0]);
        let low = Trim {
            start: 0.0,
            level: 0.5,
            white: 0.0,
        };
        assert_eq!(low.apply(red), Glow([0.4, 0.0, 0.0]));
        let high = Trim {
            start: 0.0,
            level: 1.0,
            white: 0.5,
        };
        assert_eq!(high.apply(red), Glow([0.8, 0.4, 0.4]));
        assert_eq!(Trim::none(0.0).apply(red), red);
        let warm = Cell::White {
            kelvin: 2_700.0,
            level: 0.8,
        };
        assert_eq!(
            low.apply_cell(warm),
            Cell::White {
                kelvin: 2_700.0,
                level: 0.4
            }
        );
        assert_eq!(high.apply_cell(warm), warm, "a white is white already");
        assert_eq!(low.apply_cell(Cell::Back), Cell::Back);
    }

    /// **An overlay adds where it lights**; over a light handed back it
    /// shows only where it is bright enough to see.
    #[test]
    fn an_overlay_adds() {
        let a = Cell::Glow(Glow([0.5, 0.0, 0.0]));
        let b = Cell::Glow(Glow([0.0, 0.0, 0.5]));
        assert_eq!(add(a, b), Cell::Glow(Glow([0.5, 0.0, 0.5])));
        assert_eq!(add(Cell::Back, b), b);
        assert_eq!(add(Cell::Back, Cell::Glow(Glow::DARK)), Cell::Back);
        assert_eq!(add(a, Cell::Back), a);
    }
}
