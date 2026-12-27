//! A file of the page's folder, written whole: beside itself first and then
//! over the old one, so a stop part way leaves the old one as it was.

use std::fs;
use std::path::Path;

pub fn write_whole(path: &Path, text: &str) -> Result<(), String> {
    let said = |e: std::io::Error| format!("{}: {e}", path.display());
    if let Some(folder) = path.parent() {
        fs::create_dir_all(folder).map_err(said)?;
    }
    let beside = path.with_extension("new");
    fs::write(&beside, text).map_err(said)?;
    fs::rename(&beside, path).map_err(said)
}
