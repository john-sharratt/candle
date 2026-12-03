//! What reaches a goal: a pair of hands on rekordbox — its screen today,
//! MIDI steered by its memory beside it — each saying whether it did, and
//! why not. The runner (`runner`) tries them in order and judges each by
//! the eyes.

use super::goal::Goal;
use crate::rekordbox::screen::drive::Fault;

/// A way of reaching rekordbox's states.
pub trait Hands {
    /// What these hands are, for what is said of them.
    fn name(&self) -> &'static str;
    /// `goal` reached, or why not. A dialog in the way is
    /// [`Fault::Dialog`], which the runner clears and tries again past.
    fn achieve(&mut self, goal: &Goal) -> Result<(), Fault>;
}
