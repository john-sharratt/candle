//! How the next track is loaded (§6.2): the load scenario makes the browser
//! ready — *NYE Next* open on the source, its row selected
//! (`rekordbox::scenario::load`) — and then the conductor presses
//! "load" over MIDI and confirms it by memory (`conductor::loader`). Each
//! load is sent once per preparation, so a failed one makes the browser
//! ready again. A track not yet stocked on *NYE Next* is not loaded at all.

/// What the brain does for the next track's load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Steer {
    /// Nothing yet: *NYE Next* is not stocked with it.
    Wait,
    /// Send the loader: the screen has selected its row.
    Load,
    /// Make the browser ready on the screen first.
    Prepare,
}

/// What to do for a load, from whether *NYE Next* is `stocked` with the
/// track and whether the screen has `prepared` the browser for it since the
/// last load was sent.
pub fn steer(stocked: bool, prepared: bool) -> Steer {
    match (stocked, prepared) {
        (false, _) => Steer::Wait,
        (true, false) => Steer::Prepare,
        (true, true) => Steer::Load,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A load waits for the stocking, goes to the screen, and is sent once
    /// the screen has selected its row.**
    #[test]
    fn a_load_is_sent_once_the_screen_has_its_row() {
        assert_eq!(steer(false, false), Steer::Wait);
        assert_eq!(steer(false, true), Steer::Wait);
        assert_eq!(steer(true, false), Steer::Prepare);
        assert_eq!(steer(true, true), Steer::Load);
    }
}
