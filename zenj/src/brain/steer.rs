//! How the next track is loaded (§6.2): by MIDI and memory
//! (`conductor::loader`) once the browser's tree has been left on *NYE
//! Next*, and on the screen (`rekordbox::screen::drive::prepare`) to leave it
//! there — the first time, and after a load by MIDI fails. A track not yet
//! stocked on *NYE Next* is not loaded at all.

/// What the brain does for the next track's load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Steer {
    /// Nothing yet: *NYE Next* is not stocked with it.
    Wait,
    /// Send the loader, which finds *NYE Next* by MIDI and memory.
    Load,
    /// Make the browser ready on the screen: its tree has not been placed on
    /// *NYE Next*, or the last load by MIDI failed.
    Prepare,
}

/// What to do for a load, from whether *NYE Next* is `stocked` with the
/// track, whether the tree was `placed` on it, whether the last load of it
/// `failed`, and whether the screen has `prepared` the browser for it since.
pub fn steer(stocked: bool, placed: bool, failed: bool, prepared: bool) -> Steer {
    match (stocked, placed, failed && !prepared) {
        (false, _, _) => Steer::Wait,
        (true, false, _) | (true, true, true) => Steer::Prepare,
        (true, true, false) => Steer::Load,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A load waits for the stocking, goes to the screen once to place the
    /// tree, then runs by MIDI; a failed one goes back to the screen, and is
    /// sent again once the screen has made the browser ready.**
    #[test]
    fn the_screen_places_the_tree_and_mends_a_failed_load() {
        assert_eq!(steer(false, true, false, false), Steer::Wait);
        assert_eq!(steer(false, false, true, true), Steer::Wait);
        assert_eq!(steer(true, false, false, false), Steer::Prepare);
        assert_eq!(steer(true, true, false, false), Steer::Load);
        assert_eq!(steer(true, true, true, false), Steer::Prepare);
        assert_eq!(steer(true, true, true, true), Steer::Load);
        assert_eq!(steer(true, false, true, true), Steer::Prepare);
    }
}
