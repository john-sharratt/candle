//! rekordbox's preferences, as it keeps them (`rekordbox6/rekordbox3.settings`):
//! an XML file of `<VALUE name="…" val="…"/>` lines under `<PROPERTIES>`,
//! read when rekordbox opens and written when it closes. ZenJ sets the few it
//! needs — stems on, the stem buttons muting, Link — while rekordbox is
//! closed, as it puts its MIDI mapping in, so rekordbox opens set. A value is
//! changed on its own line; one rekordbox has not written yet is added before
//! the file's end; every other byte is left as it was.

use std::fs;
use std::path::{Path, PathBuf};

/// What ZenJ has rekordbox open with: its stems on, which the entry loop's
/// stem mutes need (§5.3); and every track it loads measured whole — its
/// tempo and grid, its phrases, and where it is sung.
pub const WANTED: [(&str, &str); 4] = [
    ("TrackSeparationEnable", "1"),
    ("trackAnalysisSettingsBpm", "1"),
    ("trackAnalysisSettingsSongStruct", "1"),
    ("trackAnalysisSettingsVocalDetect", "1"),
];

/// The settings file beside rekordbox's MIDI mappings folder
/// (`rekordbox6/MidiMappings`).
pub fn beside(mappings: &Path) -> PathBuf {
    mappings
        .parent()
        .unwrap_or(mappings)
        .join("rekordbox3.settings")
}

fn line_of(name: &str) -> String {
    format!("<VALUE name=\"{name}\" val=\"")
}

/// The value `name` has in `text`, if it is a one-line value.
pub fn get<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    let head = line_of(name);
    let at = text.find(&head)? + head.len();
    let end = text[at..].find('"')?;
    Some(&text[at..at + end])
}

/// `text` with `name` set to `val`: its line changed, or a line added before
/// `</PROPERTIES>`.
pub fn set(text: &str, name: &str, val: &str) -> Result<String, String> {
    let head = line_of(name);
    if let Some(at) = text.find(&head) {
        let from = at + head.len();
        let end = text[from..]
            .find('"')
            .ok_or_else(|| format!("{name}'s value is not closed"))?;
        return Ok(format!("{}{val}{}", &text[..from], &text[from + end..]));
    }
    let close = text
        .rfind("</PROPERTIES>")
        .ok_or("the settings have no </PROPERTIES>")?;
    Ok(format!(
        "{}  {head}{val}\"/>\n{}",
        &text[..close],
        &text[close..]
    ))
}

/// The settings at `path` given `values`, each `(name, val)`; what changed,
/// as `name: old → new`. Nothing is written when nothing changes.
pub fn put(path: &Path, values: &[(&str, &str)]) -> Result<Vec<String>, String> {
    let before = fs::read_to_string(path).map_err(|e| format!("{}: {e}", path.display()))?;
    let mut text = before.clone();
    let mut changed = Vec::new();
    for &(name, val) in values {
        let old = get(&text, name).map(str::to_string);
        if old.as_deref() == Some(val) {
            continue;
        }
        text = set(&text, name, val)?;
        changed.push(format!(
            "{name}: {} → {val}",
            old.as_deref().unwrap_or("unset")
        ));
    }
    if text != before {
        fs::write(path, &text).map_err(|e| format!("{}: {e}", path.display()))?;
    }
    Ok(changed)
}

#[cfg(test)]
mod tests {
    use super::*;

    const FILE: &str = "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n\n<PROPERTIES>\n  \
        <VALUE name=\"TrackSeparationEnable\" val=\"0\"/>\n  \
        <VALUE name=\"Enable4Stems\" val=\"1\"/>\n  \
        <VALUE name=\"AudioDevice\">\n    <DEVICESETUP deviceType=\"ASIO\"/>\n  </VALUE>\n\
        </PROPERTIES>\n";

    /// **A value is read and changed on its own line**, the rest of the file
    /// byte for byte as it was.
    #[test]
    fn a_value_is_changed_on_its_line() {
        assert_eq!(get(FILE, "TrackSeparationEnable"), Some("0"));
        assert_eq!(get(FILE, "AudioDevice"), None, "not a one-line value");
        let after = set(FILE, "TrackSeparationEnable", "1").unwrap();
        assert_eq!(
            after,
            FILE.replace(
                "\"TrackSeparationEnable\" val=\"0\"",
                "\"TrackSeparationEnable\" val=\"1\""
            )
        );
    }

    /// **A value not written yet is added before the file's end**.
    #[test]
    fn a_new_value_is_added_before_the_end() {
        let after = set(FILE, "LinkEnable", "1").unwrap();
        assert!(after
            .ends_with("  </VALUE>\n  <VALUE name=\"LinkEnable\" val=\"1\"/>\n</PROPERTIES>\n"));
        assert_eq!(get(&after, "LinkEnable"), Some("1"));
        assert!(set("<x/>", "A", "1").is_err());
    }

    #[test]
    fn the_settings_lie_beside_the_mappings() {
        let m = Path::new("C:/Users/x/AppData/Roaming/Pioneer/rekordbox6/MidiMappings");
        assert_eq!(
            beside(m),
            Path::new("C:/Users/x/AppData/Roaming/Pioneer/rekordbox6/rekordbox3.settings")
        );
    }

    /// **The file is written only when a value changes**, and says what did.
    #[test]
    fn the_file_is_written_only_for_a_change() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("rekordbox3.settings");
        fs::write(&path, FILE).unwrap();
        let want = [("Enable4Stems", "1"), ("TrackSeparationEnable", "1")];
        let changed = put(&path, &want).unwrap();
        assert_eq!(changed, ["TrackSeparationEnable: 0 → 1"]);
        let now = fs::read_to_string(&path).unwrap();
        assert_eq!(get(&now, "TrackSeparationEnable"), Some("1"));
        assert!(put(&path, &[("TrackSeparationEnable", "1")])
            .unwrap()
            .is_empty());
    }
}
