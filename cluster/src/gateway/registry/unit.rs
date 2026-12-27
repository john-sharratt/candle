//! What a request in flight is to the card it is on: a draw, a unit a draw waits
//! for, or one it does not (`docs/static_placement.md` §4).

use super::cards::LATENCY_APP;
use crate::gateway::queue::{RouteAt, TURN_ROUTE};

/// What a request handed to a member is to a draw that wants its card.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Unit {
    /// A draw itself.
    Draw,
    /// Work somebody follows as it runs: a conversation's turn, a character's.
    Followed,
    /// Work nobody follows: a request of zend's on any route but a
    /// conversation's turn, a measurement or a job. A draw stalls it.
    Unfollowed,
}

impl Unit {
    /// What a request to `app` on `route` is, a draw when `draw`. One whose route
    /// is not known is followed.
    pub fn of(app: &str, draw: bool, route: Option<&RouteAt>) -> Unit {
        let turn = |at: &RouteAt| (at.method.as_str(), at.path.as_str()) == TURN_ROUTE;
        match draw {
            true => Unit::Draw,
            false if app == LATENCY_APP && route.is_some_and(|at| !turn(at)) => Unit::Unfollowed,
            false => Unit::Followed,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only a zend request off the turn route is one nobody follows.**
    #[test]
    fn a_measurement_is_not_followed_and_a_turn_is() {
        let at = |method: &str, path: &str| RouteAt {
            method: method.into(),
            path: path.into(),
        };
        let turn = at(TURN_ROUTE.0, TURN_ROUTE.1);
        let trial = at("POST", "/v1/substrate/zend/scaffold-trial");
        assert_eq!(Unit::of("zend", false, Some(&turn)), Unit::Followed);
        assert_eq!(Unit::of("zend", false, Some(&trial)), Unit::Unfollowed);
        assert_eq!(Unit::of("zend", false, None), Unit::Followed);
        assert_eq!(Unit::of("npcd", false, Some(&trial)), Unit::Followed);
        assert_eq!(Unit::of("npcd", true, Some(&trial)), Unit::Draw);
    }
}
