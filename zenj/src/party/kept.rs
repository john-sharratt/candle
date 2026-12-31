//! What a set took and how it stood before, kept on disk so that a `zenj`
//! begun again in the middle of one goes on with it, and still puts the house
//! back at its end.

use std::fs;
use std::io;
use std::path::Path;

use effector_bridge::profile::webos::Standing;
use serde::{Deserialize, Serialize};

use super::shown::Flip;
use crate::stereo::hold::Before;

/// Where a set stands.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Phase {
    /// None is on.
    #[default]
    Off,
    /// The house is being made ready and ZenJ handed the decks.
    Starting,
    On,
    /// The house is being put back.
    Stopping,
}

impl Phase {
    /// Whether the house is the set's.
    pub fn has_the_house(self) -> bool {
        matches!(self, Phase::Starting | Phase::On)
    }
}

#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
#[serde(default)]
pub struct Kept {
    pub phase: Phase,
    /// Whether it is a rehearsal, whose clock is lost with the process.
    pub rehearsal: bool,
    /// Whether the decks were ZenJ's when last looked at, and not paused: a
    /// `zenj` begun again takes them again only then.
    pub ours: bool,
    /// Whether the second machine's screens are closed: a set stopped closes
    /// them, unless the television went back to them.
    pub closed: bool,
    /// What the television shows as last switched by hand.
    pub flip: Option<Flip>,
    /// The television before the set; none until it has said.
    pub tv: Option<Standing>,
    /// Whether the stereo is switched on for it.
    pub aloud: bool,
    /// The stereo before it was switched on; none while it is not.
    pub stereo: Option<Before>,
}

impl Kept {
    /// As `file` has it; none on when there is no such file or it does not
    /// read.
    pub fn load(file: &Path) -> Kept {
        fs::read(file)
            .ok()
            .and_then(|b| serde_json::from_slice(&b).ok())
            .unwrap_or_default()
    }

    /// Written whole beside `file`, then put in its place.
    pub fn save(&self, file: &Path) -> io::Result<()> {
        let new = file.with_extension("new");
        fs::write(&new, serde_json::to_vec_pretty(self)?)?;
        fs::rename(new, file)
    }
}

#[cfg(test)]
mod tests {
    use chrono::Local;
    use effector_bridge::profile::receiver::Level;

    use super::*;

    /// **What stood before is there after a restart**, and no file is no set.
    #[test]
    fn it_is_kept() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("set.json");
        assert_eq!(Kept::load(&file), Kept::default());
        let k = Kept {
            phase: Phase::On,
            rehearsal: false,
            ours: true,
            closed: false,
            aloud: true,
            flip: Some(Flip {
                scenes: true,
                at: Local::now(),
            }),
            tv: Some(Standing {
                on: true,
                showing: Some("netflix".into()),
            }),
            stereo: Some(Before {
                on: false,
                input: Some("12".into()),
                volume: Some(Level::of_db(-44.5)),
            }),
        };
        k.save(&file).unwrap();
        k.save(&file).unwrap();
        assert_eq!(Kept::load(&file), k);
    }
}
