//! How the next track is loaded (§6.2): the load scenario makes the browser
//! ready — the playlist the track is on open on the source, its row selected
//! (`rekordbox::scenario::load`) — and then the conductor presses
//! "load" over MIDI and confirms it by memory (`conductor::loader`). Each
//! load is sent once per preparation, so a failed one makes the browser
//! ready again.
//!
//! A ranked song is loaded from the ranking's own playlist, which rekordbox
//! has open already: seconds, and the service asked nothing. Any other, and
//! one the ranking's playlist turned out not to list, is loaded from *NYE
//! Next*, once it is stocked with it.

/// What the brain does for the next track's load.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Steer {
    /// Nothing yet: no playlist holds it.
    Wait,
    /// Send the loader: the screen has selected its row.
    Load,
    /// Make the browser ready on the screen first.
    Prepare,
}

/// What to do for a load, from whether a playlist `holds` the track and
/// whether the browser has been `prepared` for it since the last load was
/// sent.
pub fn steer(holds: bool, prepared: bool) -> Steer {
    match (holds, prepared) {
        (false, _) => Steer::Wait,
        (true, false) => Steer::Prepare,
        (true, true) => Steer::Load,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A load waits for a playlist to hold its track, goes to the browser,
    /// and is sent once the browser has selected its row.**
    #[test]
    fn a_load_is_sent_once_the_browser_has_its_row() {
        assert_eq!(steer(false, false), Steer::Wait);
        assert_eq!(steer(false, true), Steer::Wait);
        assert_eq!(steer(true, false), Steer::Prepare);
        assert_eq!(steer(true, true), Steer::Load);
    }
}
