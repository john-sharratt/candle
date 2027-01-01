//! What keep copies aside before it switches a service
//! (`docs/battlecities_app.md` §3.3): the data its config names, such as the
//! game's world, as it stood when the new build went in.
//!
//! **Taken while the old build still serves**, before it is stopped, so a long
//! copy makes the switch later and the service is down no longer for it. Each
//! file is whole as it was read; files the service writes meanwhile may be of
//! different moments.
//!
//! **A copy is never written over another.** It is made as
//! `<service>-<date>-<time>.part`, in UTC, and takes its name once it is whole.
//! No switch goes ahead without its copy. Every copy is kept unless the config
//! says how many are ([`CopyCfg::keep`]), and then only whole copies of this
//! naming are removed, the oldest first, once a newer one is whole.

use std::fs;
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
use std::sync::{Mutex, PoisonError};
use std::thread;
use std::time::{Duration, Instant};

use serde::Deserialize;

/// How many files are copied at once.
const HANDS: usize = 8;

/// How long a file another process holds is tried for.
const HELD: Duration = Duration::from_secs(5);

/// What is copied before a service is switched, in keep's config.
#[derive(Debug, Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CopyCfg {
    pub from: PathBuf,
    /// The files and folders of `from` to copy; all of it when none is named.
    /// One that is not there is passed over.
    #[serde(default)]
    pub only: Vec<PathBuf>,
    /// The folder the copies stand in, which is there already.
    pub into: PathBuf,
    /// How many copies are kept; every one when absent.
    #[serde(default)]
    pub keep: Option<usize>,
}

/// A copy that was taken.
#[derive(Debug, PartialEq, Eq)]
pub struct Copied {
    pub to: PathBuf,
    pub files: usize,
}

/// Copy what `cfg` names for `service` at `now_ms`, unless `cancelled` comes to
/// hold.
pub fn take(
    cfg: &CopyCfg,
    service: &str,
    now_ms: u64,
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<Copied, String> {
    let to = cfg.into.join(format!("{service}-{}", stamp(now_ms)));
    let part = to.with_extension("part");
    let said = |path: &Path, e: io::Error| format!("{}: {e}", path.display());
    if to.exists() {
        return Err(format!("{} is there already", to.display()));
    }
    fs::create_dir(&part).map_err(|e| said(&part, e))?;
    let mut files = Vec::new();
    if cfg.only.is_empty() {
        lay_out(&cfg.from, &part, &mut files).map_err(|e| said(&cfg.from, e))?;
    }
    for name in &cfg.only {
        let from = cfg.from.join(name);
        lay_out(&from, &part.join(name), &mut files).map_err(|e| said(&from, e))?;
    }
    copy_all(&files, cancelled)?;
    fs::rename(&part, &to).map_err(|e| said(&to, e))?;
    if let Some(keep) = cfg.keep {
        thin(&cfg.into, service, keep.max(1));
    }
    Ok(Copied {
        to,
        files: files.len(),
    })
}

/// Make the folders of `from` under `to`, and add each of its files to `files`
/// with where it goes. A link is passed over: what it leads to is not this
/// folder's. So is what is gone by the time it is read.
fn lay_out(from: &Path, to: &Path, files: &mut Vec<(PathBuf, PathBuf)>) -> io::Result<()> {
    let kind = match fs::symlink_metadata(from) {
        Ok(meta) => meta.file_type(),
        Err(e) if e.kind() == io::ErrorKind::NotFound => return Ok(()),
        Err(e) => return Err(e),
    };
    if kind.is_file() {
        if let Some(folder) = to.parent() {
            fs::create_dir_all(folder)?;
        }
        files.push((from.to_path_buf(), to.to_path_buf()));
    }
    if kind.is_dir() {
        fs::create_dir_all(to)?;
        for entry in fs::read_dir(from)? {
            let entry = entry?;
            lay_out(&entry.path(), &to.join(entry.file_name()), files)?;
        }
    }
    Ok(())
}

/// Copy `files`, [`HANDS`] at a time; the first that fails ends it.
fn copy_all(
    files: &[(PathBuf, PathBuf)],
    cancelled: &(dyn Fn() -> bool + Sync),
) -> Result<(), String> {
    let next = AtomicUsize::new(0);
    let stopped = AtomicBool::new(false);
    let failed: Mutex<Option<String>> = Mutex::new(None);
    let hand = || {
        while !stopped.load(Ordering::Relaxed) {
            let Some((from, to)) = files.get(next.fetch_add(1, Ordering::Relaxed)) else {
                return;
            };
            let why = match cancelled() {
                true => "it was cancelled".to_string(),
                false => match copy(from, to) {
                    Ok(()) => continue,
                    Err(e) => format!("{}: {e}", from.display()),
                },
            };
            stopped.store(true, Ordering::Relaxed);
            failed
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .get_or_insert(why);
        }
    };
    thread::scope(|s| {
        for _ in 0..HANDS.min(files.len()) {
            s.spawn(hand);
        }
    });
    match failed.into_inner().unwrap_or_else(PoisonError::into_inner) {
        Some(why) => Err(why),
        None => Ok(()),
    }
}

/// Copy one file, trying again while another process holds it. One that is gone
/// is passed over.
fn copy(from: &Path, to: &Path) -> io::Result<()> {
    let started = Instant::now();
    loop {
        match fs::copy(from, to) {
            Ok(_) => return Ok(()),
            Err(e) if e.kind() == io::ErrorKind::NotFound && !from.exists() => return Ok(()),
            Err(e) if started.elapsed() >= HELD => return Err(e),
            Err(_) => thread::sleep(Duration::from_millis(50)),
        }
    }
}

/// Remove the oldest whole copies of `service` in `into` past the newest
/// `keep`. One that cannot be removed is logged and left.
fn thin(into: &Path, service: &str, keep: usize) {
    let Ok(entries) = fs::read_dir(into) else {
        return;
    };
    let mut copies: Vec<PathBuf> = entries
        .filter_map(|entry| entry.ok())
        .filter(|entry| is_copy(&entry.file_name().to_string_lossy(), service))
        .map(|entry| entry.path())
        .collect();
    copies.sort();
    let past = copies.len().saturating_sub(keep);
    for old in &copies[..past] {
        match fs::remove_dir_all(old) {
            Ok(()) => eprintln!("keep: removed {}, past the {keep} kept", old.display()),
            Err(e) => eprintln!("keep: {} was not removed: {e}", old.display()),
        }
    }
}

/// Whether `name` is a whole copy's of `service`: `<service>-<date>-<time>`.
fn is_copy(name: &str, service: &str) -> bool {
    let stamp = name
        .strip_prefix(service)
        .and_then(|rest| rest.strip_prefix('-'));
    let digits = |s: &str, n: usize| s.len() == n && s.bytes().all(|b| b.is_ascii_digit());
    stamp
        .and_then(|stamp| stamp.split_once('-'))
        .is_some_and(|(date, time)| digits(date, 8) && digits(time, 6))
}

/// `ms` since 1970 as `yyyymmdd-hhmmss`, in UTC.
fn stamp(ms: u64) -> String {
    let secs = ms / 1_000;
    let (days, of_day) = (secs / 86_400, secs % 86_400);
    // The civil date of a day count, in years that begin in March.
    let days = days + 719_468;
    let era = days / 146_097;
    let of_era = days % 146_097;
    let year = (of_era - of_era / 1_460 + of_era / 36_524 - of_era / 146_096) / 365;
    let of_year = of_era - (365 * year + year / 4 - year / 100);
    let march = (5 * of_year + 2) / 153;
    let day = of_year - (153 * march + 2) / 5 + 1;
    let month = if march < 10 { march + 3 } else { march - 9 };
    let year = year + era * 400 + u64::from(month <= 2);
    format!(
        "{year:04}{month:02}{day:02}-{:02}{:02}{:02}",
        of_day / 3_600,
        of_day / 60 % 60,
        of_day % 60
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::scratch::scratch;

    /// 2 January 2027, 08:15:30 UTC.
    const NOW: u64 = 1_798_877_730_000;

    fn bed(only: &[&str], keep: Option<usize>) -> (PathBuf, CopyCfg) {
        let dir = scratch("copies");
        let (from, into) = (dir.join("data"), dir.join("backups"));
        for (name, bytes) in [
            ("accounts/a.yaml", "a"),
            ("chats/one/1.yaml", "1"),
            ("chats/one/2.yaml", "2"),
            (".git/HEAD", "main"),
        ] {
            fs::create_dir_all(from.join(name).parent().unwrap()).unwrap();
            fs::write(from.join(name), bytes).unwrap();
        }
        fs::create_dir_all(&into).unwrap();
        let cfg = CopyCfg {
            from,
            only: only.iter().map(PathBuf::from).collect(),
            into,
            keep,
        };
        (dir, cfg)
    }

    fn names(folder: &Path) -> Vec<String> {
        let mut names: Vec<String> = fs::read_dir(folder)
            .unwrap()
            .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        names
    }

    #[test]
    fn a_moment_is_named_by_its_date_and_time() {
        assert_eq!(stamp(0), "19700101-000000");
        assert_eq!(stamp(951_782_400_000), "20000229-000000");
        assert_eq!(stamp(1_798_761_599_000), "20261231-235959");
        assert_eq!(stamp(NOW), "20270102-081530");
    }

    /// **Only what is named is copied**, whole, and what is not there is
    /// passed over.
    #[test]
    fn the_named_folders_are_copied() {
        let (dir, cfg) = bed(&["accounts", "chats", "towers"], None);
        let copied = take(&cfg, "game", NOW, &|| false).unwrap();
        assert_eq!(copied.to, cfg.into.join("game-20270102-081530"));
        assert_eq!(copied.files, 3);
        assert_eq!(names(&copied.to), ["accounts", "chats"]);
        assert_eq!(fs::read(copied.to.join("chats/one/2.yaml")).unwrap(), b"2");
        assert_eq!(names(&cfg.into), ["game-20270102-081530"]);
        let _ = fs::remove_dir_all(&dir);
    }

    /// Nothing named is all of it.
    #[test]
    fn all_of_it_is_copied_when_nothing_is_named() {
        let (dir, cfg) = bed(&[], None);
        let copied = take(&cfg, "game", NOW, &|| false).unwrap();
        assert_eq!(names(&copied.to), [".git", "accounts", "chats"]);
        let _ = fs::remove_dir_all(&dir);
    }

    /// **A copy is never written over another.**
    #[test]
    fn a_copy_never_goes_over_one_that_is_there() {
        let (dir, cfg) = bed(&["accounts"], None);
        take(&cfg, "game", NOW, &|| false).unwrap();
        fs::write(cfg.from.join("accounts/a.yaml"), "changed").unwrap();
        take(&cfg, "game", NOW, &|| false).unwrap_err();
        let kept = cfg.into.join("game-20270102-081530/accounts/a.yaml");
        assert_eq!(fs::read(kept).unwrap(), b"a");
        let _ = fs::remove_dir_all(&dir);
    }

    /// **A copy that was cancelled is not taken for a whole one.**
    #[test]
    fn a_cancelled_copy_has_no_name_of_a_whole_one() {
        let (dir, cfg) = bed(&["accounts"], None);
        let why = take(&cfg, "game", NOW, &|| true).unwrap_err();
        assert_eq!(why, "it was cancelled");
        assert_eq!(names(&cfg.into), ["game-20270102-081530.part"]);
        let _ = fs::remove_dir_all(&dir);
    }

    /// **Past the number kept the oldest copies go, and nothing else does**;
    /// with no number every copy stays.
    #[test]
    fn only_the_copies_past_the_number_kept_are_removed() {
        for (keep, left) in [(None, 4), (Some(2), 2), (Some(0), 1)] {
            let (dir, cfg) = bed(&["accounts"], keep);
            for day in 0..3 {
                let name = format!("game-2026123{day}-000000");
                fs::create_dir(cfg.into.join(name)).unwrap();
            }
            let others = [
                "before-release",
                "game-2026-by-hand",
                "game-20261201-000000.part",
                "gamex-20261201-000000",
            ];
            for other in others {
                fs::create_dir(cfg.into.join(other)).unwrap();
            }
            let copied = take(&cfg, "game", NOW, &|| false).unwrap();
            let now = names(&cfg.into);
            assert!(others.iter().all(|o| now.iter().any(|n| n == o)), "{now:?}");
            assert_eq!(now.len() - others.len(), left, "{now:?}");
            assert!(copied.to.exists(), "the newest stays");
            let _ = fs::remove_dir_all(&dir);
        }
    }
}
