//! Which files a set may hold, and where each is installed: the service's
//! config says (`companions`), and nothing a sender writes leads out of the
//! set or to a file the config does not name.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use super::{Declared, Refusal, SetFile};
use crate::companions::{CompanionCfg, CompanionsCfg};

/// The longest name of a file in a set's folder.
const NAME_MAX: usize = 128;

/// The most files a set may declare.
const FILES_MAX: usize = 4096;

/// Names Windows gives to devices, whatever extension follows.
const DEVICES: [&str; 4] = ["con", "prn", "aux", "nul"];

/// A declared file, and what the config makes of it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Placed {
    pub file: SetFile,
    pub installed: PathBuf,
    /// A trial looks for it in the set itself.
    pub required: bool,
}

/// Whether `text` is `len` lower-case hex digits.
pub fn is_hex(text: &str, len: usize) -> bool {
    text.len() == len
        && text
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

/// A full commit.
pub fn is_commit(text: &str) -> bool {
    is_hex(text, 40)
}

/// A file's SHA-256.
pub fn is_sha256(text: &str) -> bool {
    is_hex(text, 64)
}

/// Whether `name` names a file directly in a folder, on every system alike.
fn plain(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or_default();
    let stem = stem.trim_end().to_ascii_lowercase();
    let numbered = |device: &str| {
        stem.strip_prefix(device)
            .is_some_and(|n| n.len() == 1 && n.bytes().all(|b| b.is_ascii_digit()))
    };
    let device = DEVICES.contains(&stem.as_str()) || numbered("com") || numbered("lpt");
    name.len() <= NAME_MAX
        && name.starts_with(|c: char| c.is_ascii_alphanumeric())
        && !name.ends_with(['.', ' '])
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'.' | b'_' | b'-' | b' '))
        && !device
}

/// `from`, a path in the set, as a declaration writes it.
fn written(from: &Path) -> String {
    from.to_string_lossy().replace('\\', "/")
}

/// Whether `cfg` is one file, not a folder: what stands installed says, and
/// before anything does, whether its name has an extension.
fn is_file(cfg: &CompanionCfg) -> bool {
    cfg.to.is_file() || (!cfg.to.is_dir() && cfg.from.extension().is_some())
}

/// Where a file declared at `path` is installed by `cfg`, if it is one of it:
/// the file itself, or one directly in the folder.
fn installed_by(cfg: &CompanionCfg, path: &str) -> Option<PathBuf> {
    let from = written(&cfg.from);
    if is_file(cfg) {
        return (path == from).then(|| cfg.to.clone());
    }
    let name = path.strip_prefix(&from)?.strip_prefix('/')?;
    plain(name).then(|| cfg.to.join(name))
}

/// The files of `declared` with what `cfg` makes of each, by path; or why this
/// is no set of the service.
pub fn placed(cfg: &CompanionsCfg, declared: &Declared) -> Result<Vec<Placed>, Refusal> {
    let refuse = |why: String| Err(Refusal::new(422, why));
    if !is_commit(&declared.commit) {
        return refuse(format!(
            "`{}` is not a commit: 40 lower-case hex digits",
            declared.commit
        ));
    }
    if declared.files.len() > FILES_MAX {
        return refuse(format!("a set holds {FILES_MAX} files at most"));
    }
    let mut seen = BTreeSet::new();
    let mut out = Vec::new();
    for file in &declared.files {
        if !is_sha256(&file.sha256) {
            return refuse(format!("{:?} has no SHA-256", file.path));
        }
        let Some((installed, required)) = cfg
            .files
            .iter()
            .find_map(|c| Some((installed_by(c, &file.path)?, c.required)))
        else {
            return refuse(format!(
                "{:?} is no file of {}'s set: it takes {}",
                file.path,
                declared.service,
                taken(cfg)
            ));
        };
        if !seen.insert(file.path.to_ascii_lowercase()) {
            return refuse(format!("{:?} is named twice", file.path));
        }
        out.push(Placed {
            file: file.clone(),
            installed,
            required,
        });
    }
    for c in cfg.files.iter().filter(|c| c.required) {
        if !declared
            .files
            .iter()
            .any(|f| installed_by(c, &f.path).is_some())
        {
            return refuse(format!("the set has no {}", written(&c.from)));
        }
    }
    out.sort_by(|a, b| a.file.cmp(&b.file));
    Ok(out)
}

/// What `cfg` takes, for a refusal to say.
fn taken(cfg: &CompanionsCfg) -> String {
    let each: Vec<String> = cfg
        .files
        .iter()
        .map(|c| match is_file(c) {
            true => written(&c.from),
            false => format!("{}/<name>", written(&c.from)),
        })
        .collect();
    each.join(", ")
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::set::tests::{cfg, COMMIT};

    fn declared(paths: &[&str]) -> Declared {
        Declared {
            service: "game".into(),
            commit: COMMIT.into(),
            files: paths
                .iter()
                .map(|path| SetFile {
                    path: path.to_string(),
                    size: 1,
                    sha256: "0".repeat(64),
                })
                .collect(),
            plan: false,
        }
    }

    #[test]
    fn a_sets_files_are_the_configs() {
        let cfg = cfg(Path::new("D:/game"));
        let placed = placed(&cfg, &declared(&["packed/b 2.folder", "client.exe"])).unwrap();
        let of: Vec<(&str, PathBuf, bool)> = placed
            .iter()
            .map(|p| (p.file.path.as_str(), p.installed.clone(), p.required))
            .collect();
        assert_eq!(
            of,
            [
                (
                    "client.exe",
                    PathBuf::from("D:/game/stable/client.exe"),
                    true
                ),
                (
                    "packed/b 2.folder",
                    PathBuf::from("D:/game/live/packed/b 2.folder"),
                    false
                ),
            ]
        );
    }

    /// **No name leads out of the set**, or to a file the config does not name.
    #[test]
    fn a_path_out_of_the_set_is_refused() {
        let cfg = cfg(Path::new("D:/game"));
        for path in [
            "../client.exe",
            "packed/../../client.exe",
            "packed/..",
            "packed/.",
            "packed/",
            "packed",
            "packed/sub/a.folder",
            "packed\\a.folder",
            "packed/a\\b",
            "packed//a",
            "/packed/a",
            "C:/Windows/a.exe",
            "C:packed",
            "packed/a:b",
            "packed/.hidden",
            "packed/a.",
            "packed/a ",
            "packed/NUL",
            "packed/con.folder",
            "packed/COM1.folder",
            "packed/a\0b",
            "packed/é",
            "client.exe/a",
            "set.json",
            "other.exe",
            "",
        ] {
            let refused = placed(&cfg, &declared(&["client.exe", path]));
            assert_eq!(refused.unwrap_err().status, 422, "{path:?}");
        }
        assert!(plain("common.folder") && plain("com10") && !plain(&"a".repeat(129)));
    }

    #[test]
    fn a_set_names_each_file_once_and_every_required_one() {
        let cfg = cfg(Path::new("D:/game"));
        let why = |d: &Declared| placed(&cfg, d).unwrap_err().why;
        assert!(why(&declared(&["client.exe", "packed/a", "packed/A"])).contains("named twice"));
        assert_eq!(
            why(&declared(&["packed/a"])),
            "the set has no client.exe".to_string()
        );
    }

    #[test]
    fn a_commit_is_whole_and_a_digest_is_hex() {
        let cfg = cfg(Path::new("D:/game"));
        for commit in ["22e9ecf8d", "..", &"G".repeat(40), &"A".repeat(40)] {
            let mut d = declared(&["client.exe"]);
            d.commit = commit.to_string();
            assert!(placed(&cfg, &d).is_err(), "{commit}");
        }
        let mut d = declared(&["client.exe"]);
        d.files[0].sha256 = "../x".into();
        assert!(placed(&cfg, &d).is_err());
    }
}
