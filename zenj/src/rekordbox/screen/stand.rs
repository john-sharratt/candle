//! Where rekordbox's window stands (§8): on a monitor it shares with the
//! scenes it has the left half, whatever size it was last closed at. It is
//! stood there once each time it opens, and then left: a person who moves it
//! has it where they put it.

use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use super::dialogs::{shown, MAIN};
use super::input::{drawn_at, stand_at};
use super::pixels::Rect;
use crate::rekordbox::process::id_of;

/// How often rekordbox is looked for.
const LOOK: Duration = Duration::from_secs(1);
/// How many looks running it is seen in its place before it is left there: as
/// it opens it takes the place it was closed at, after its window is first
/// seen.
const SETTLED: u32 = 5;
/// How many times it is stood there before it is taken not to go.
const TRIES: u32 = 10;
/// How many pixels off an edge may be and be in its place: rekordbox rounds
/// the size it is given.
const NEAR: i32 = 2;

/// Whether every edge of `a` is by `b`'s.
fn by(a: Rect, b: Rect) -> bool {
    let near = |a: i32, b: i32| (a - b).abs() <= NEAR;
    near(a.x, b.x) && near(a.y, b.y) && near(a.x + a.w, b.x + b.w) && near(a.y + a.h, b.y + b.h)
}

/// What is known of the rekordbox running.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Standing {
    pid: u32,
    in_place: u32,
    tries: u32,
}

impl Standing {
    /// Process `pid`'s main window drawn at `seen`, to stand at `place`:
    /// whether it is to be moved there now.
    pub fn due(&mut self, pid: u32, seen: Rect, place: Rect) -> bool {
        if self.pid != pid {
            *self = Standing {
                pid,
                ..Standing::default()
            };
        }
        if self.in_place >= SETTLED || self.tries >= TRIES {
            return false;
        }
        if by(seen, place) {
            self.in_place += 1;
            return false;
        }
        self.in_place = 0;
        self.tries += 1;
        if self.tries == TRIES {
            tracing::warn!(?seen, ?place, "screens: rekordbox does not stand there");
        }
        true
    }
}

/// `exe`'s main window stood at `place` each time it opens, until `stop`, on a
/// thread of its own.
pub fn keep(exe: &'static str, place: Rect, stop: Arc<AtomicBool>) {
    let looking = move || {
        let mut standing = Standing::default();
        while !stop.load(Ordering::Relaxed) {
            thread::sleep(LOOK);
            let Some(pid) = id_of(exe) else { continue };
            let windows = shown(exe).unwrap_or_default();
            let Some(main) = windows.iter().find(|w| w.title == MAIN) else {
                continue;
            };
            let stood = drawn_at(exe, MAIN, main.at).and_then(|drawn| {
                if standing.due(pid, drawn, place) {
                    stand_at(exe, MAIN, main.at, drawn, place)?;
                }
                Ok(())
            });
            if let Err(e) = stood {
                tracing::debug!("screens: rekordbox is not moved: {e}");
            }
        }
    };
    let spawned = thread::Builder::new()
        .name("zenj-stand".into())
        .spawn(looking);
    if let Err(e) = spawned {
        tracing::warn!("screens: rekordbox stands where it was: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const HALF: Rect = Rect::new(0, 0, 2560, 1380);
    const OLD: Rect = Rect::new(0, 0, 1828, 1082);

    /// **It is stood in its place as it opens and left once it has stayed**: a
    /// person moving it after keeps it there, and the next rekordbox is stood
    /// there again.
    #[test]
    fn it_is_stood_there_as_it_opens_and_left() {
        let mut s = Standing::default();
        assert!(s.due(7, OLD, HALF));
        assert!(!s.due(7, HALF, HALF));
        assert!(s.due(7, OLD, HALF), "it took its old place, opening");
        for _ in 0..SETTLED {
            assert!(!s.due(7, HALF, HALF));
        }
        assert!(!s.due(7, OLD, HALF), "a person's");
        assert!(s.due(8, OLD, HALF), "opened again");
    }

    /// **A size rekordbox rounded is in its place**; a gap that shows is not.
    #[test]
    fn a_rounded_size_is_in_place() {
        assert!(by(Rect::new(0, 0, 2560, 1379), HALF));
        assert!(!by(Rect::new(8, 0, 2544, 1372), HALF));
    }

    #[test]
    fn one_that_will_not_go_is_let_be() {
        let mut s = Standing::default();
        let moved = (0..50).filter(|_| s.due(7, OLD, HALF)).count();
        assert_eq!(moved, TRIES as usize);
    }
}
