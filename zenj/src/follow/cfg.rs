//! What a follower's file says, `zenj/follow.yaml`: the monitors its machine
//! draws on, where that is not its first, and what it shows behind the scenes.
//! A follower needs no file.

use std::fs;
use std::path::Path;

use serde::Deserialize;

use super::behind::Behind;
use crate::config::ScreenCfg;

#[derive(Debug, Clone, Deserialize)]
pub struct FollowCfg {
    pub outputs: Vec<ScreenCfg>,
    /// What runs behind the scenes, and the hours they are over it.
    #[serde(default)]
    pub behind: Option<Behind>,
}

impl Default for FollowCfg {
    /// The whole of the machine's first monitor.
    fn default() -> FollowCfg {
        FollowCfg {
            outputs: vec![ScreenCfg {
                monitor: 0,
                latency_ms: 0.0,
                beside_decks: false,
                on_top: false,
            }],
            behind: None,
        }
    }
}

impl FollowCfg {
    pub fn load(path: &Path) -> Result<FollowCfg, String> {
        let text = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
        serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The file kept beside this one's `zenj.yaml` reads**, one screen and
    /// the whole of it, as a machine with no file has.
    #[test]
    fn the_kept_file_reads() {
        let at = Path::new(env!("CARGO_MANIFEST_DIR")).join("follow.yaml");
        for c in [FollowCfg::load(&at).unwrap(), FollowCfg::default()] {
            assert_eq!(c.outputs.len(), 1);
            assert!(!c.outputs[0].beside_decks);
            // What is behind the scenes is to be covered by them.
            assert_eq!(c.outputs[0].on_top, c.behind.is_some());
        }
    }
}
