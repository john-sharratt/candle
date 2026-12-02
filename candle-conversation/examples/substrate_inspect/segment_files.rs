//! the segment files of a directory store.
//!
//! A directory store's segment files: `segment_id_of` reads a segment's id
//! from its file name, `enumerate_segments` lists them in id order with which
//! is active, and `segment_summary` prints one line a segment.

use super::*;

/// Parse the segment id from a `seg-<id>.log` / `.active` file path, for the
/// single-`--log` conversations view. A non-segment name falls back to id 0
/// (the view only uses the id for display).
pub(super) fn segment_id_of(path: &std::path::Path) -> u64 {
    path.file_name()
        .and_then(|n| n.to_str())
        .and_then(|n| n.strip_prefix("seg-"))
        .and_then(|rest| rest.rsplit_once('.'))
        .and_then(|(num, _)| num.parse::<u64>().ok())
        .unwrap_or(0)
}

/// `(id, path, is_active)` for every segment file in `dir`, ascending by id.
/// The active segment is the **highest-id** file — the daemon appends to the
/// last segment in the sequence (single `.log` namespace). A legacy `.active`
/// file (present only until the one-time adopt renames it) is recognized too;
/// being highest-id, it resolves to active by the same rule.
pub(super) fn enumerate_segments(dir: &std::path::Path) -> Result<Vec<(u64, PathBuf, bool)>> {
    let mut segs = Vec::new();
    for entry in std::fs::read_dir(dir)? {
        let entry = entry?;
        let name = entry.file_name();
        let Some(name) = name.to_str() else { continue };
        let Some(rest) = name.strip_prefix("seg-") else {
            continue;
        };
        let Some((num, ext)) = rest.rsplit_once('.') else {
            continue;
        };
        if ext != "log" && ext != "active" {
            continue;
        }
        let Ok(id) = num.parse::<u64>() else { continue };
        segs.push((id, entry.path(), false));
    }
    segs.sort_by_key(|(id, _, _)| *id);
    if let Some(last) = segs.last_mut() {
        last.2 = true;
    }
    Ok(segs)
}

/// Segment-aware `summary`: one line per segment (id, role, size) plus a total.
pub(super) fn segment_summary(segs: &[(u64, PathBuf, bool)]) -> Result<()> {
    println!("segments: {}", segs.len());
    let mut total = 0u64;
    for (id, path, is_active) in segs {
        let len = std::fs::metadata(path).map(|m| m.len()).unwrap_or(0);
        total += len;
        println!(
            "  seg {id:>10}  {:<7}  {:>12} bytes  {}",
            if *is_active { "active" } else { "sealed" },
            len,
            path.file_name().and_then(|n| n.to_str()).unwrap_or("")
        );
    }
    println!("  total: {total} bytes across {} segment(s)", segs.len());
    println!("\nper-segment detail:");
    for (id, path, _) in segs {
        println!("\n── segment {id} ──");
        let mut log = LogFile::open_read_only(path)?;
        summary(path, &mut log)?;
    }
    Ok(())
}
