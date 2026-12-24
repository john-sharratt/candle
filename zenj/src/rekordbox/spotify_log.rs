//! What rekordbox writes of its Spotify streams (`rekordbox6/Spotify.log`):
//! read for the one thing its screen and its memory never say — that Spotify
//! refused a track. A refused load looks like a press lost on its way: the
//! deck stays empty. The log says it (BlackWorld, 2026-12-23):
//!
//! ```text
//! 23 Dec 2026 10:05:27pm: Connection: DOWNLOAD_ERROR_RATE_LIMITED: spotify:track:… remainingSec=0
//! ```
//!
//! or, with the song fetched whole and its key not given (2026-12-24),
//! `DOWNLOAD_ERROR: … error=4`, as the screen says "Track Loading Error".
//!
//! Every press asks Spotify again while it is refusing, so a load refused is
//! not pressed again. rekordbox keeps the file to about a
//! megabyte by cutting its start, so a place in it is no mark of what is new:
//! the last refusal is compared whole, with its time.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

/// What a line that says a track was not given holds.
const REFUSED: &str = "DOWNLOAD_ERROR";
/// What one refused for the streaming limit holds.
const LIMITED: &str = "DOWNLOAD_ERROR_RATE_LIMITED";
/// How much of the log's end is read: the lines of some minutes.
const TAIL: u64 = 64 * 1024;

/// What a load refused for the limit is said to be.
pub const WHY: &str =
    "Spotify says the account is past its track streaming limit, so it was not asked again";
/// What a load Spotify failed for any other reason is said to be.
pub const FAILED: &str =
    "Spotify did not give the track (rekordbox: \"Track Loading Error\"), so it was not asked again";

/// The refusals, asked for the last.
#[derive(Debug, Clone)]
pub enum Refusals {
    /// Read from rekordbox's log.
    Log(PathBuf),
    /// Said by a simulated rekordbox, as a line of the log would.
    Said(Arc<Mutex<Option<String>>>),
}

impl Refusals {
    /// Of the rekordbox whose library is in `library`
    /// (`%APPDATA%/Pioneer/rekordbox`): its log is in `rekordbox6` beside it.
    pub fn of(library: &Path) -> Refusals {
        Refusals::Log(library.with_file_name("rekordbox6").join("Spotify.log"))
    }

    /// The last refusal logged, its whole line; none when the log holds none
    /// lately or cannot be read.
    pub fn last(&self) -> Option<String> {
        let log = match self {
            Refusals::Log(log) => log,
            Refusals::Said(line) => return line.lock().unwrap_or_else(|e| e.into_inner()).clone(),
        };
        let mut f = File::open(log).ok()?;
        let from = f.metadata().ok()?.len().saturating_sub(TAIL);
        f.seek(SeekFrom::Start(from)).ok()?;
        let mut end = Vec::new();
        f.read_to_end(&mut end).ok()?;
        last_in(&String::from_utf8_lossy(&end)).map(str::to_string)
    }
}

/// The last line of `log` that says a track was refused.
fn last_in(log: &str) -> Option<&str> {
    log.lines().rev().find(|l| l.contains(REFUSED))
}

/// Why the track was not given, when `now` is a refusal that `before` was
/// not: [`WHY`] or [`FAILED`].
pub fn newly(before: &Option<String>, now: &Option<String>) -> Option<&'static str> {
    let line = now.as_ref().filter(|_| now != before)?;
    Some(match line.contains(LIMITED) {
        true => WHY,
        false => FAILED,
    })
}

#[cfg(test)]
mod tests {
    use std::fs;

    use super::*;

    const FIRST: &str =
        "23 Dec 2026 10:05:23pm: Connection: DOWNLOAD_ERROR_RATE_LIMITED: spotify:track:a remainingSec=0";
    const SECOND: &str =
        "23 Dec 2026 10:05:27pm: Connection: DOWNLOAD_ERROR_RATE_LIMITED: spotify:track:a remainingSec=0";

    /// **The last refusal is found by its whole line**, past what follows it,
    /// in the log beside the library's folder; no log says none.
    #[test]
    fn the_last_refusal_is_read() {
        let dir = tempfile::tempdir().unwrap();
        let library = dir.path().join("rekordbox");
        let r = Refusals::of(&library);
        assert_eq!(r.last(), None);
        fs::create_dir(dir.path().join("rekordbox6")).unwrap();
        let log = dir.path().join("rekordbox6").join("Spotify.log");
        fs::write(&log, "23 Dec 2026 10:02:31pm: getClientToken: timed out\n").unwrap();
        assert_eq!(r.last(), None);
        let filler = "x".repeat(TAIL as usize);
        fs::write(
            &log,
            format!("{filler}\n{FIRST}\n{SECOND}\nYou have exceeded the track streaming limit\n"),
        )
        .unwrap();
        assert_eq!(r.last().as_deref(), Some(SECOND));
    }

    /// **A refusal is new when it is not the one before**, seconds apart or
    /// the first of all; one already there is not.
    #[test]
    fn a_refusal_is_new_once() {
        let (a, b) = (Some(FIRST.to_string()), Some(SECOND.to_string()));
        assert_eq!(newly(&None, &a), Some(WHY));
        assert_eq!(newly(&a, &b), Some(WHY));
        assert_eq!(newly(&b, &b), None);
        assert_eq!(newly(&a, &None), None);
    }

    /// **A track whose key Spotify does not give is refused too**, and said to
    /// be that, not the limit (BlackWorld, 2026-12-24).
    #[test]
    fn a_key_not_given_is_a_refusal() {
        let log = "24 Dec 2026 10:33:30pm: Error - Could not fetch note: [KeyFetchError]\n\
                   24 Dec 2026 10:33:30pm: Connection: DOWNLOAD_ERROR: spotify:track:a error=4\n\
                   24 Dec 2026 10:33:30pm: Track Loading Error:spotify:track:a\n";
        let line = last_in(log).map(str::to_string);
        assert_eq!(
            line.as_deref(),
            Some("24 Dec 2026 10:33:30pm: Connection: DOWNLOAD_ERROR: spotify:track:a error=4")
        );
        assert_eq!(newly(&None, &line), Some(FAILED));
    }
}
