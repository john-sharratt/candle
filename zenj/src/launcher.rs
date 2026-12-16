//! `zenj-watch`, the launcher (`docs/zenj.md` §3.2): runs keep's stable
//! `zenj` in the console session, which keep in session 0 cannot start
//! anything in, and starts it again whenever it stops.
//!
//! **keep owns the file and the trials; this only starts it.** A deploy has
//! keep swap the stable file and stop the running `zenj`; what this starts next
//! is the trial. Each start writes `zenj`'s stderr to a fresh `log` — the file
//! keep reads for the trial's proof line — so a run never shows keep an older
//! run's proof.

use std::fs::File;
use std::io;
use std::path::PathBuf;
use std::process::{Command, ExitStatus, Stdio};
use std::thread;
use std::time::{Duration, Instant};

/// A run shorter than this is a crash at start, and is not retried in a tight
/// loop.
const SHORT_RUN: Duration = Duration::from_secs(30);

/// What the launcher runs, and where its stderr goes.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Launch {
    /// keep's stable file, `keep/stable/zenj.exe`.
    pub exe: PathBuf,
    /// The file keep reads for a trial's proof line, `keep/state/zenj.trial.log`.
    pub log: PathBuf,
    /// `zenj`'s own arguments.
    pub args: Vec<String>,
}

impl Launch {
    /// `--exe <path> --log <path> [zenj's arguments…]`.
    pub fn parse(argv: impl IntoIterator<Item = String>) -> Result<Launch, String> {
        let mut argv = argv.into_iter();
        let (mut exe, mut log, mut args) = (None, None, Vec::new());
        while let Some(a) = argv.next() {
            match a.as_str() {
                "--exe" => exe = argv.next().map(PathBuf::from),
                "--log" => log = argv.next().map(PathBuf::from),
                _ => args.push(a),
            }
        }
        Ok(Launch {
            exe: exe.ok_or(USAGE)?,
            log: log.ok_or(USAGE)?,
            args,
        })
    }

    /// Run the stable file once, its stderr to a fresh log, until it exits.
    pub fn run_once(&self) -> io::Result<ExitStatus> {
        if let Some(dir) = self.log.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let stderr = File::create(&self.log)?;
        Command::new(&self.exe)
            .args(&self.args)
            .stdin(Stdio::null())
            .stdout(Stdio::null())
            .stderr(stderr)
            .status()
    }

    /// Run it, and again after each stop, for ever.
    pub fn run(&self) -> ! {
        loop {
            let started = Instant::now();
            let status = self.run_once();
            let ran = started.elapsed();
            eprintln!(
                "zenj-watch: {} stopped ({status:?}) after {ran:?}",
                self.exe.display()
            );
            thread::sleep(pause(ran));
        }
    }
}

/// How `zenj-watch` is called.
pub const USAGE: &str = "zenj-watch --exe <keep's stable zenj.exe> --log <keep's zenj.trial.log> \
     [zenj's arguments…]";

/// How long to wait before starting again after a run of `ran`: ten seconds
/// after a crash at start, two after one that ran.
pub fn pause(ran: Duration) -> Duration {
    if ran < SHORT_RUN {
        Duration::from_secs(10)
    } else {
        Duration::from_secs(2)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn words(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_string).collect()
    }

    /// **The launcher's two paths are named, and the rest is zenj's.**
    #[test]
    fn the_launch_is_the_stable_file_its_log_and_zenjs_arguments() {
        assert_eq!(
            Launch::parse(words(
                "--exe keep/stable/zenj.exe --config zenj/zenj.yaml --log keep/state/zenj.trial.log"
            )),
            Ok(Launch {
                exe: PathBuf::from("keep/stable/zenj.exe"),
                log: PathBuf::from("keep/state/zenj.trial.log"),
                args: words("--config zenj/zenj.yaml"),
            })
        );
        assert_eq!(Launch::parse(words("--exe a.exe")), Err(USAGE.to_string()));
        assert_eq!(Launch::parse(words("--log a.log")), Err(USAGE.to_string()));
    }

    /// A crash at start waits ten seconds; a stop after a run, two.
    #[test]
    fn a_crash_at_start_waits_longer_than_a_stop_after_a_run() {
        assert_eq!(pause(Duration::from_secs(1)), Duration::from_secs(10));
        assert_eq!(pause(Duration::from_secs(29)), Duration::from_secs(10));
        assert_eq!(pause(Duration::from_secs(30)), Duration::from_secs(2));
        assert_eq!(pause(Duration::from_secs(3600)), Duration::from_secs(2));
    }

    /// **Each run's stderr is a fresh log**: what keep reads for the proof is
    /// this run's alone, never the last run's.
    #[cfg(windows)]
    #[test]
    fn each_run_writes_its_stderr_to_a_fresh_log() {
        let dir = std::env::temp_dir().join(format!("zenj-launcher-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        let log = dir.join("state").join("zenj.trial.log");
        let launch = |line: &str| Launch {
            exe: PathBuf::from("cmd"),
            log: log.clone(),
            args: vec!["/c".into(), format!("echo {line} 1>&2")],
        };
        assert!(launch("first").run_once().unwrap().success());
        assert!(launch("second").run_once().unwrap().success());
        let written = std::fs::read_to_string(&log).unwrap();
        let _ = std::fs::remove_dir_all(&dir);
        assert_eq!(written.trim(), "second");
    }
}
