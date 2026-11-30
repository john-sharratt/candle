//! What a build of the bridge can work, as an agent declares it, and which of
//! those a call needs (`docs/zen_moon_mind.md` §15).
//!
//! Every in-network agent can reach every device on the house network, but not
//! every agent's build can work every device: a WiZ bulb on firmware 1.38 takes
//! only a change signed with its home's key, which an agent built before
//! signing sends unsigned. So a member sends a device call only to an agent
//! that declares the ability the call needs. An ability is a name this list
//! gives, and a profile's ability is renamed whenever what working it takes
//! changes, so an agent built before the change declares the old name and is
//! passed over rather than trusted.

use crate::finding::{ANDROIDTV, CAST, RECEIVER, SONOS, WEBOS, WIZ};

/// Waking a sleeping machine by its hardware address.
pub const WAKE: &str = "wake";

/// Working a WiZ bulb, signing each change with its home's key when the house
/// holds one.
pub const WIZ_SIGNED: &str = "wiz-signed";

/// Playing a light show on the house's WiZ bulbs ([`crate::show`]).
pub const WIZ_SHOW: &str = "wiz-show";

/// The ability working a device of `profile` needs; `None` for a profile the
/// bridge has no way to work.
pub fn needed_for(profile: &str) -> Option<&'static str> {
    match profile {
        SONOS => Some(SONOS),
        RECEIVER => Some(RECEIVER),
        CAST => Some(CAST),
        WEBOS => Some(WEBOS),
        ANDROIDTV => Some(ANDROIDTV),
        WIZ => Some(WIZ_SIGNED),
        _ => None,
    }
}

/// Everything this build can work.
pub fn abilities() -> Vec<String> {
    let mut all: Vec<String> = [SONOS, RECEIVER, CAST, WEBOS, ANDROIDTV, WIZ]
        .iter()
        .filter_map(|p| needed_for(p))
        .map(str::to_string)
        .collect();
    all.push(WAKE.to_string());
    all.push(WIZ_SHOW.to_string());
    all
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A build declares every profile it works, WiZ by its signing name,
    /// waking, and playing a light show.**
    #[test]
    fn a_build_declares_what_it_works() {
        assert_eq!(
            abilities(),
            [
                "sonos",
                "receiver",
                "cast",
                "webos",
                "androidtv",
                "wiz-signed",
                "wake",
                "wiz-show"
            ]
        );
    }

    /// **A WiZ bulb needs an agent that signs**; every other profile its own
    /// name; a profile the bridge cannot work, nothing it could be sent for.
    #[test]
    fn each_profile_names_the_ability_it_needs() {
        assert_eq!(needed_for("wiz"), Some("wiz-signed"));
        assert_eq!(needed_for("sonos"), Some("sonos"));
        assert_eq!(needed_for("androidtv"), Some("androidtv"));
        assert_eq!(needed_for("printer"), None);
    }
}
