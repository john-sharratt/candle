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
//!
//! **A day's file stops at [`DAY_BYTES`].** Every request a stranger sends is
//! a line, so a crawler at its rate limit could otherwise write a gigabyte a
//! day on its own, every day it kept at it, onto the disk the substrate lives
//! on. Past the budget the day's further lines are dropped and one line says
//! so; the next day starts afresh. The busiest day so far (2026-12-16, a day
//! of scanning) wrote 34 MB of access log, so the budget is spent only by a
//! flood.

use std::fs::{self, File, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex, MutexGuard};
use std::time::{SystemTime, UNIX_EPOCH};

use tracing_subscriber::fmt::MakeWriter;

/// How long the access and security logs are kept.
pub const KEEP_DAYS: i64 = 30;
/// The most bytes one day's file of a log takes.
pub const DAY_BYTES: u64 = 256 * 1024 * 1024;

/// A log of one file a day under `dir`, named `<prefix>-YYYY-MM-DD.log`.
#[derive(Clone)]
pub struct DailyLog {
    inner: Arc<Mutex<State>>,
}

struct State {
    dir: PathBuf,
    prefix: &'static str,
    keep_days: i64,
    /// The most bytes a day's file takes.
    budget: u64,
    /// The day the open file is for, in days since the Unix epoch.
    day: i64,
    file: Option<File>,
    /// Bytes the day's file holds.
    written: u64,
    /// Whether the day's budget is spent and said so.
    spent: bool,
}

impl DailyLog {
    /// A daily log under `dir`, kept `keep_days`, each day's file at most
    /// `budget` bytes; `None` when the directory cannot be made, which the
    /// caller reports and runs without.
    pub fn new(dir: &Path, prefix: &'static str, keep_days: i64, budget: u64) -> Option<DailyLog> {
        fs::create_dir_all(dir).ok()?;
        let log = DailyLog {
            inner: Arc::new(Mutex::new(State {
                dir: dir.to_path_buf(),
                prefix,
                keep_days,
                budget,
                day: i64::MIN,
                file: None,
                written: 0,
                spent: false,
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
        // A restart mid-day carries on from what the file already holds.
        self.written = self
            .file
            .as_ref()
            .and_then(|f| f.metadata().ok())
            .map_or(0, |m| m.len());
        self.spent = false;
        self.prune(day);
    }

    /// Append `buf` to the day's file within its budget. Past the budget the
    /// line is dropped, and the first one dropped is replaced by a line saying
    /// so.
    fn append(&mut self, buf: &[u8]) -> io::Result<usize> {
        let Some(f) = self.file.as_mut() else {
            // A file that would not open loses the line, not the request.
            return Ok(buf.len());
        };
        if self.written + buf.len() as u64 > self.budget {
            if !self.spent {
                self.spent = true;
                let note = format!(
                    "-- this day's {} bytes of the {} log are written; its further lines are dropped\n",
                    self.budget, self.prefix
                );
                f.write_all(note.as_bytes())?;
                self.written += note.len() as u64;
            }
            return Ok(buf.len());
        }
        let n = f.write(buf)?;
        self.written += n as u64;
        Ok(n)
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
        s.append(buf)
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
        let log = DailyLog::new(&dir, "access", KEEP_DAYS, DAY_BYTES).unwrap();
        log.make_writer().write_all(b"one line\n").unwrap();
        assert!(!old.exists(), "past keeping");
        assert!(kept.exists(), "on the last kept day");
        assert!(other.exists(), "another log's file");
        let written = fs::read_to_string(dir.join(file_name("access", t))).unwrap();
        assert_eq!(written, "one line\n");
        let _ = fs::remove_dir_all(&dir);
    }

    /// **A day's file stops at its budget**, counting what an earlier run
    /// wrote that day: the line that would cross it is replaced by one note,
    /// and every line after is dropped.
    #[test]
    fn a_days_file_stops_at_its_budget() {
        let dir = std::env::temp_dir().join(format!("daily-log-budget-{}", std::process::id()));
        let _ = fs::remove_dir_all(&dir);
        fs::create_dir_all(&dir).unwrap();
        let file = dir.join(file_name("access", today()));
        fs::write(&file, "earlier\n").unwrap();
        let log = DailyLog::new(&dir, "access", KEEP_DAYS, 24).unwrap();
        let mut w = log.make_writer();
        w.write_all(b"one line\n").unwrap();
        w.write_all(b"two lines\n").unwrap();
        w.write_all(b"three\n").unwrap();
        assert_eq!(
            fs::read_to_string(&file).unwrap(),
            "earlier\none line\n\
             -- this day's 24 bytes of the access log are written; its further lines are dropped\n"
        );
        let _ = fs::remove_dir_all(&dir);
    }
}
