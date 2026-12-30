//! Which rekordbox is installed. Its installer gives each release a folder of
//! its own, `rekordbox 7.2.20`, and leaves or takes away the last one's, so
//! the newest is what an update has just put in.

use std::fs;
use std::path::{Path, PathBuf};

/// The executable of the newest release in `dir`, the folder its installer
/// puts releases in.
pub fn newest(dir: &Path, exe: &str) -> Result<PathBuf, String> {
    let releases = fs::read_dir(dir).map_err(|e| format!("{}: {e}", dir.display()))?;
    releases
        .flatten()
        .filter_map(|r| Some((number(r.file_name().to_str()?)?, r.path().join(exe))))
        .filter(|(_, program)| program.is_file())
        .max()
        .map(|(_, program)| program)
        .ok_or_else(|| format!("no rekordbox is installed in {}", dir.display()))
}

/// The release a folder is named for, part by part: `rekordbox 7.2.20`.
fn number(folder: &str) -> Option<Vec<u32>> {
    let parts = folder.strip_prefix("rekordbox ")?.split('.');
    parts.map(|p| p.parse().ok()).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The newest release is taken by its number, not by its letters**, and
    /// a folder that holds no executable or is no release is passed over.
    #[test]
    fn the_newest_release_is_taken() {
        let dir = tempfile::tempdir().unwrap();
        assert!(newest(dir.path(), "rekordbox.exe").is_err());
        for (folder, whole) in [
            ("rekordbox 7.2.9", true),
            ("rekordbox 7.2.20", true),
            ("rekordbox 7.3.0", false),
            ("rekordbox beta", true),
            ("Uninstall", true),
        ] {
            let at = dir.path().join(folder);
            fs::create_dir(&at).unwrap();
            if whole {
                fs::write(at.join("rekordbox.exe"), "").unwrap();
            }
        }
        let is = |release: &str| Ok(dir.path().join(release).join("rekordbox.exe"));
        assert_eq!(newest(dir.path(), "rekordbox.exe"), is("rekordbox 7.2.20"));
        fs::write(is("rekordbox 7.3.0").unwrap(), "").unwrap();
        assert_eq!(newest(dir.path(), "rekordbox.exe"), is("rekordbox 7.3.0"));
    }
}
