//! A log kept one file a day, for a set number of days — the gateway's access
//! and security logs (`web/logs/access-YYYY-MM-DD.log`, `security-…`).
//!
//! [`crate::log_file`] rotates by size, which suits a diagnostic log: what
//! matters is the last few runs. An access or security log is read by date —
//! "who signed in on the 3rd", "was this address here last week" — and has to
//! reach back a fixed time whatever the traffic was, which a size cap cannot
//! promise: one scan of a few thousand requests rotated a day of history away.
//! So each UTC day is its own file, appended to, and a file older than the
//! keeping period is deleted when a new day opens.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing_subscriber::fmt::MakeWriter;

/// How long the access and security logs are kept.
pub const KEEP_DAYS: i64 = 30;

/// A log of one file a day under `dir`, named `<prefix>-YYYY-MM-DD.log`.
#[derive(Clone)]
pub struct DailyLog {
    inner: Arc<Mutex<State>>,
}

struct State {
    dir: PathBuf,
    prefix: &'static str,
    keep_days: i64,
    /// The day the open file is for, in days since the Unix epoch.
    day: i64,
    file: Option<File>,
}

impl DailyLog {
    /// A daily log under `dir`, kept `keep_days`; `None` when the directory
    /// cannot be made, which the caller reports and runs without.
    pub fn new(dir: &Path, prefix: &'static str, keep_days: i64) -> Option<DailyLog> {
        fs::create_dir_all(dir).ok()?;
        let log = DailyLog {
            inner: Arc::new(Mutex::new(State {
                dir: dir.to_path_buf(),
                prefix,
                keep_days,
                day: i64::MIN,
                file: None,
            })),
        };
        log.lock().roll(today());
        Some(log)
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.inner.lock().unwrap_or_else(|e| e.into_inner())
    }
}

impl State {
    /// Open `day`'s file for appending, and delete the files past keeping.
    fn roll(&mut self, day: i64) {
        self.day = day;
        let path = self.dir.join(file_name(self.prefix, day));
        self.file = OpenOptions::new().create(true).append(true).open(path).ok();
        self.prune(day);
    }

    /// Delete this log's files for days before `today - keep_days`.
    fn prune(&self, today: i64) {
        let Ok(entries) = fs::read_dir(&self.dir) else {
            return;
        };
        for e in entries.flatten() {
            let name = e.file_name();
            let Some(day) = name.to_str().and_then(|n| day_of(self.prefix, n)) else {
                continue;
            };
            if day < today - self.keep_days {
                let _ = fs::remove_file(e.path());
            }
        }
    }
}

/// One write, to today's file — opening the next day's first when the date has
/// moved on.
pub struct DayWriter {
    log: DailyLog,
}

impl Write for DayWriter {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        let mut s = self.log.lock();
        let now = today();
        if now != s.day {
            s.roll(now);
        }
        match s.file.as_mut() {
            Some(f) => f.write(buf),
            // A file that would not open loses the line, not the request.
            None => Ok(buf.len()),
        }
    }

    fn flush(&mut self) -> io::Result<()> {
        match self.log.lock().file.as_mut() {
            Some(f) => f.flush(),
            None => Ok(()),
        }
    }
}

impl<'a> MakeWriter<'a> for DailyLog {
    type Writer = DayWriter;

    fn make_writer(&'a self) -> DayWriter {
        DayWriter { log: self.clone() }
    }
}

/// Today, in days since the Unix epoch (UTC).
fn today() -> i64 {
    let secs = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    secs.div_euclid(86_400)
}

/// `<prefix>-YYYY-MM-DD.log` for `day`.
pub fn file_name(prefix: &str, day: i64) -> String {
    let (y, m, d) = civil(day);
    format!("{prefix}-{y:04}-{m:02}-{d:02}.log")
}

/// The day a file of this log is for, from its name; `None` for any other file.
pub fn day_of(prefix: &str, name: &str) -> Option<i64> {
    let date = name
        .strip_prefix(prefix)?
        .strip_prefix('-')?
        .strip_suffix(".log")?;
    let mut parts = date.split('-');
    let y: i64 = parts.next()?.parse().ok()?;
    let m: u32 = parts.next()?.parse().ok()?;
    let d: u32 = parts.next()?.parse().ok()?;
    if parts.next().is_some() || !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    Some(days_from_civil(y, m, d))
}

/// The calendar date of `day` days since 1970-01-01 (proleptic Gregorian).
fn civil(day: i64) -> (i64, u32, u32) {
    let z = day + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1_460 + doe / 36_524 - doe / 146_096) / 365;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = if mp < 10 { mp + 3 } else { mp - 9 } as u32;
    let y = yoe + era * 400 + i64::from(m <= 2);
    (y, m, d)
}

/// Days since 1970-01-01 of a calendar date.
fn days_from_civil(y: i64, m: u32, d: u32) -> i64 {
    let y = y - i64::from(m <= 2);
    let era = y.div_euclid(400);
    let yoe = y.rem_euclid(400);
    let mp = (i64::from(m) + 9) % 12;
    let doy = (153 * mp + 2) / 5 + i64::from(d) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    era * 146_097 + doe - 719_468
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn days_read_as_dates_and_back() {
        assert_eq!(civil(0), (1970, 1, 1));
        assert_eq!(civil(20_802), (2026, 12, 15));
        assert_eq!(civil(11_016), (2000, 2, 29));
        for day in [0, 59, 60, 11_016, 20_802, 21_000, -1] {
            let (y, m, d) = civil(day);
            assert_eq!(days_from_civil(y, m, d), day);
        }
    }

    #[test]
    fn a_files_name_carries_its_day() {
        assert_eq!(file_name("access", 20_802), "access-2026-12-15.log");
        assert_eq!(day_of("access", "access-2026-12-15.log"), Some(20_802));
        assert_eq!(day_of("access", "security-2026-12-15.log"), None);
        assert_eq!(day_of("access", "access-2026-13-01.log"), None);
        assert_eq!(day_of("access", "access.log"), None);
    }

    /// Lines go to today's file; a file past keeping is deleted when the log
    /// opens, one inside it and another log's are left.
    #[test]
    fn lines_land_in_todays_file_and_old_days_go() {
        let dir = std::env::temp_dir().join(format!("daily-log-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let t = today();
        let old = dir.join(file_name("access", t - KEEP_DAYS - 1));
        let kept = dir.join(file_name("access", t - KEEP_DAYS));
        let other = dir.join(file_name("security", t - KEEP_DAYS - 5));
        for f in [&old, &kept, &other] {
            fs::write(f, "x\n").unwrap();
        }
        let log = DailyLog::new(&dir, "access", KEEP_DAYS).unwrap();
        log.make_writer().write_all(b"one line\n").unwrap();
        assert!(!old.exists(), "past keeping");
        assert!(kept.exists(), "on the last kept day");
        assert!(other.exists(), "another log's file");
        let written = fs::read_to_string(dir.join(file_name("access", t))).unwrap();
        assert_eq!(written, "one line\n");
        let _ = fs::remove_dir_all(&dir);
    }
}
