//! A follower's file, `zenj/follow.yaml`.

use std::fs;
use std::path::{Path, PathBuf};

use chrono::NaiveDateTime;
use serde::Deserialize;

use crate::config::ScreensCfg;

/// The ZenJ followed, reached through the gateway.
#[derive(Debug, Clone, Deserialize)]
pub struct Master {
    /// `http://gateway.tokera.local`.
    pub gateway: String,
    /// The site named in `Host`.
    pub host: String,
    /// The cluster's key, which both machines hold.
    pub group_key: PathBuf,
}

#[derive(Debug, Clone, Deserialize)]
pub struct FollowCfg {
    pub master: Master,
    /// Midnight, counted down to whether the master is heard or not.
    pub midnight: NaiveDateTime,
    pub screens: ScreensCfg,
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
    /// the whole of it.
    #[test]
    fn the_kept_file_reads() {
        let at = Path::new(env!("CARGO_MANIFEST_DIR")).join("follow.yaml");
        let c = FollowCfg::load(&at).unwrap();
        assert_eq!(c.screens.outputs.len(), 1);
        assert!(!c.screens.outputs[0].beside_decks);
        assert_eq!(c.midnight.to_string(), "2027-01-01 00:00:00");
    }
}
