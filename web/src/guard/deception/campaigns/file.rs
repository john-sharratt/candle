//! The campaigns' file (`data/campaigns.json` beside the gateway's config):
//! read at start, written whole — beside it first, then renamed over it — so
//! an interrupted write leaves the last one rather than half a new one.

use std::collections::BTreeMap;
use std::io::ErrorKind;
use std::path::Path;
use std::sync::Mutex;

use serde::{Deserialize, Serialize};

use super::book::Campaign;

/// The file's shape.
#[derive(Debug, Default, Serialize, Deserialize)]
pub struct CampaignFile {
    #[serde(default)]
    pub campaigns: BTreeMap<String, Campaign>,
}

/// The campaigns `file` holds: none when it is not yet written, and none —
/// said so — when it cannot be read or does not parse, since a gateway that
/// would not start over what it learned would serve no one.
pub fn read(file: &Path) -> BTreeMap<String, Campaign> {
    match std::fs::read_to_string(file) {
        Ok(text) => match serde_json::from_str::<CampaignFile>(&text) {
            Ok(f) => f.campaigns,
            Err(e) => {
                tracing::warn!(file = %file.display(), "guard: the campaigns do not parse, starting empty: {e}");
                BTreeMap::new()
            }
        },
        Err(e) if e.kind() == ErrorKind::NotFound => BTreeMap::new(),
        Err(e) => {
            tracing::warn!(file = %file.display(), "guard: the campaigns could not be read, starting empty: {e}");
            BTreeMap::new()
        }
    }
}

/// Write `campaigns` to `file` whole.
pub fn write(file: &Path, campaigns: &BTreeMap<String, Campaign>) {
    // One writer at a time: two keeps landing together would otherwise share
    // the temporary file.
    static WRITING: Mutex<()> = Mutex::new(());
    let _one = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let text = serde_json::to_string_pretty(&CampaignFile {
        campaigns: campaigns.clone(),
    })
    .unwrap_or_default();
    let tmp = file.with_extension("json.tmp");
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let written = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, file));
    if let Err(e) = written {
        tracing::warn!(file = %file.display(), "guard: the campaigns could not be kept: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The file holds exactly what was written**, and reads back.
    #[test]
    fn the_file_round_trips() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data").join("campaigns.json");
        assert!(read(&file).is_empty(), "not yet written");
        let mut campaigns = BTreeMap::new();
        campaigns.insert(
            "actor-0000000a".to_string(),
            Campaign {
                issuers: ["198.51.100.7".to_string()].into(),
                first_seen: 100,
                last_seen: 200,
                exits: ["203.0.113.1".to_string()].into(),
                prints: [("ge11nn05enus_aaaa".to_string(), 1)].into(),
            },
        );
        write(&file, &campaigns);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "{\n  \"campaigns\": {\n    \"actor-0000000a\": {\n      \"issuers\": [\n        \"198.51.100.7\"\n      ],\n      \"first_seen\": 100,\n      \"last_seen\": 200,\n      \"exits\": [\n        \"203.0.113.1\"\n      ],\n      \"prints\": {\n        \"ge11nn05enus_aaaa\": 1\n      }\n    }\n  }\n}"
        );
        assert_eq!(read(&file), campaigns);
        std::fs::write(&file, "not json").unwrap();
        assert!(read(&file).is_empty());
    }
}
