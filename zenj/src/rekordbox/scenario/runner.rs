//! A scenario run (§6.2, §6.4): its goals reached in order, each looked at
//! first — a goal that holds already costs nothing — then tried by each pair
//! of hands in turn, the quickest first, and judged by the eyes after; a
//! dialog in the way is cleared and the goal tried again; a goal that does
//! not hold is tried again after a wait, [`TRIES`] times, before the
//! scenario fails naming the goal and the last reason.

use super::eyes::Eyes;
use super::goal::Goal;
use super::hands::Hands;
use crate::rekordbox::screen::drive::Fault;

/// How many times a goal is tried.
pub const TRIES: u32 = 6;
/// How long between tries, in milliseconds: a service's change takes a
/// moment to show, and rekordbox's memory is read a few times a second.
pub const BETWEEN_MS: u64 = 2000;

/// Each of `goals` reached, in order, by `hands` and judged by `eyes`;
/// `wait` waits the milliseconds given. Why not, naming the goal, when one
/// is not reached.
pub fn run(
    goals: &[Goal],
    eyes: &dyn Eyes,
    hands: &mut [&mut dyn Hands],
    wait: &dyn Fn(u64),
) -> Result<(), String> {
    for goal in goals {
        reach(goal, eyes, hands, wait).map_err(|why| format!("{goal}: {why}"))?;
    }
    Ok(())
}

/// One goal reached, or the last reason it was not.
fn reach(
    goal: &Goal,
    eyes: &dyn Eyes,
    hands: &mut [&mut dyn Hands],
    wait: &dyn Fn(u64),
) -> Result<(), String> {
    let mut last = String::from("no hands to reach it");
    for t in 0..TRIES {
        if eyes.met(goal) == Some(true) {
            return Ok(());
        }
        for h in hands.iter_mut() {
            match h.achieve(goal) {
                // What the eyes deny was not done, whatever the hands say.
                Ok(()) if eyes.met(goal) == Some(false) => {
                    last = format!("{} did it, but rekordbox's memory says not", h.name())
                }
                Ok(()) => return Ok(()),
                Err(Fault::Dialog { title, .. }) if *goal != Goal::NoDialog => {
                    last = format!("the dialog \"{title}\" came up");
                    if let Err(e) = h.achieve(&Goal::NoDialog) {
                        last = format!("{last}, and {} could not close it: {e}", h.name());
                    }
                }
                Err(e) => last = format!("{}: {e}", h.name()),
            }
        }
        if t + 1 < TRIES {
            wait(BETWEEN_MS);
        }
    }
    Err(last)
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;

    use super::*;
    use crate::next::Source;

    /// What the fake rekordbox is.
    #[derive(Default)]
    struct World {
        source: Option<Source>,
        dialog: bool,
        /// Tries before the service shows the song.
        lag: u32,
        holds: bool,
    }

    /// Eyes on the fake world: the source and what the list holds; blind to
    /// dialogs.
    struct Seeing(Rc<RefCell<World>>);

    impl Eyes for Seeing {
        fn met(&self, goal: &Goal) -> Option<bool> {
            let w = self.0.borrow();
            match goal {
                Goal::Source(s) => Some(w.source == Some(*s)),
                Goal::Holds { .. } => Some(w.holds),
                _ => None,
            }
        }
    }

    /// Hands on the fake world, saying what they were asked.
    struct Fake {
        world: Rc<RefCell<World>>,
        asked: Vec<String>,
        /// Hands that claim to act but do nothing.
        idle: bool,
    }

    impl Hands for Fake {
        fn name(&self) -> &'static str {
            if self.idle {
                "idle hands"
            } else {
                "fake hands"
            }
        }

        fn achieve(&mut self, goal: &Goal) -> Result<(), Fault> {
            self.asked.push(goal.to_string());
            let mut w = self.world.borrow_mut();
            if self.idle {
                return Ok(());
            }
            if w.dialog && *goal != Goal::NoDialog {
                return Err(Fault::Dialog {
                    title: "Analysis Setting".into(),
                    text: Vec::new(),
                });
            }
            match goal {
                Goal::NoDialog => w.dialog = false,
                Goal::Source(s) => w.source = Some(*s),
                Goal::Holds { .. } => match w.lag {
                    0 => w.holds = true,
                    _ => w.lag -= 1,
                },
                _ => {}
            }
            Ok(())
        }
    }

    fn holds() -> Goal {
        Goal::Holds {
            source: Source::Spotify,
            playlist: "NYE Next".into(),
            song: crate::rekordbox::scenario::goal::Song {
                title: "The Pact".into(),
                artists: vec!["Anyma".into()],
            },
        }
    }

    fn fake(world: &Rc<RefCell<World>>, idle: bool) -> Fake {
        Fake {
            world: world.clone(),
            asked: Vec::new(),
            idle,
        }
    }

    /// **A goal that holds costs nothing; one that does not is reached,
    /// waited for while the service catches up, and judged by the eyes.**
    #[test]
    fn goals_are_reached_and_judged() {
        let world = Rc::new(RefCell::new(World {
            source: Some(Source::Spotify),
            lag: 2,
            ..World::default()
        }));
        let mut h = fake(&world, false);
        let waits = RefCell::new(0);
        let r = run(
            &[Goal::Source(Source::Spotify), holds()],
            &Seeing(world.clone()),
            &mut [&mut h],
            &|_| *waits.borrow_mut() += 1,
        );
        assert_eq!(r, Ok(()));
        assert_eq!(h.asked.len(), 3, "the source not touched: {:?}", h.asked);
        assert_eq!(*waits.borrow(), 2);
    }

    /// **A dialog in the way is closed and the goal tried again.**
    #[test]
    fn a_dialog_in_the_way_is_closed() {
        let world = Rc::new(RefCell::new(World {
            dialog: true,
            ..World::default()
        }));
        let mut h = fake(&world, false);
        let r = run(
            &[Goal::Source(Source::Spotify)],
            &Seeing(world.clone()),
            &mut [&mut h],
            &|_| {},
        );
        assert_eq!(r, Ok(()));
        assert_eq!(
            h.asked,
            [
                "the browser on Spotify",
                "no dialog in front",
                "the browser on Spotify"
            ]
        );
    }

    /// **Hands whose work the eyes deny are passed for the next**, and a goal
    /// no hands reach fails naming itself and the last reason.
    #[test]
    fn hands_the_eyes_deny_are_passed() {
        let world = Rc::new(RefCell::new(World::default()));
        let (mut idle, mut real) = (fake(&world, true), fake(&world, false));
        let r = run(
            &[Goal::Source(Source::Spotify)],
            &Seeing(world.clone()),
            &mut [&mut idle, &mut real],
            &|_| {},
        );
        assert_eq!(r, Ok(()));
        let world = Rc::new(RefCell::new(World::default()));
        let mut idle = fake(&world, true);
        assert_eq!(
            run(
                &[Goal::Source(Source::Spotify)],
                &Seeing(world.clone()),
                &mut [&mut idle],
                &|_| {}
            ),
            Err(
                "the browser on Spotify: idle hands did it, but rekordbox's memory says not".into()
            )
        );
        assert_eq!(idle.asked.len(), TRIES as usize);
    }
}
