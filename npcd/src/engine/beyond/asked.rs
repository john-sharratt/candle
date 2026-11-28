//! A look at the web is for what somebody asked (`docs/zen_moon_mind.md` §16).
//!
//! A mind that takes no orders is woken on idle turns with nothing asked of it,
//! and a web search made then is one nobody wanted: on WhiteWorld, the turns
//! after a restart ran `web_search` for "Black World magazine history" three
//! times over — the house's machine read as a magazine. So the web's acts are
//! refused to a character with no request it still owes and no mission it
//! carries; the weather, the time, a sum and the notebook stay its own.

/// The acts that reach the web: offered to a character only while somebody's
/// request, or its mission, asks for them.
pub const WEB_ACTS: &[&str] = &[
    "web_search",
    "web_fetch",
    "http_request",
    "http_session_open",
];

/// What a character told it cannot look at the web is told.
pub const UNASKED: &str = "Nobody has asked you anything to look up: the web is for what \
                           somebody asks you, or what your mission needs. If nothing calls \
                           for you, `rest`.";

/// Whether `tool`, made by a character that `asked` (has a request it still
/// owes an answer to) and `on_mission` (carries one), is refused as nobody's.
pub fn unasked(tool: &str, asked: bool, on_mission: bool) -> bool {
    WEB_ACTS.contains(&tool) && !asked && !on_mission
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The web is refused only to a character nobody has asked anything
    /// and that carries nothing**; the weather and the time never are.
    #[test]
    fn the_web_is_refused_only_when_nothing_asks_for_it() {
        assert!(unasked("web_search", false, false));
        assert!(unasked("web_fetch", false, false));
        assert!(!unasked("web_search", true, false), "a request asks for it");
        assert!(!unasked("web_search", false, true), "a mission asks for it");
        assert!(!unasked("weather", false, false));
        assert!(!unasked("datetime", false, false));
    }
}
