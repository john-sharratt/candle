//! A second machine's screens, following this ZenJ's (`docs/zenj.md` §8.1):
//! `zenj follow` on the machine a television is cabled to. No picture is
//! sent: the ZenJ with the decks tells what its own scenes are drawn from
//! ([`frame`]) many times a second ([`feed`]), its beat and its mixer by
//! datagram ([`pulse`]), and the follower draws them
//! itself ([`run`]) as its file says ([`cfg`]). It has no decks, no stereo and
//! no say in the night.

pub mod cfg;
pub mod feed;
pub mod frame;
pub mod pulse;
pub mod run;

use sha2::{Digest, Sha256};

/// Where a follower reads the frames.
pub const FOLLOW_PATH: &str = "/v1/zenj/follow";
/// The header a follower shows it is of the cluster in ([`pass`]).
pub const PASS: &str = "x-zenj-follow";

/// The header a follower says in where pulses reach it.
pub const PULSES_TO: &str = "x-zenj-pulses";

/// What one who holds the cluster's key shows, the key itself never sent.
pub fn pass(group_key: &str) -> String {
    let d = Sha256::digest(format!("zenj follow:{}", group_key.trim()));
    d.iter().map(|b| format!("{b:02x}")).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The pass is the key's and not the key**, the same however the file
    /// ends.
    #[test]
    fn a_pass_is_the_keys() {
        assert_eq!(pass("abc\n"), pass("abc"));
        assert_ne!(pass("abc"), pass("abd"));
        assert_eq!(pass("abc").len(), 64);
        assert!(!pass("abc").contains("abc\n"));
    }
}
