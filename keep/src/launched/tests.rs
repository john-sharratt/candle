//! A launched service's trial against a launcher of the test's own, which does
//! what `zenj-watch` does: start the stable file with its stderr to the log,
//! and start it again whenever it stops.

use super::*;

use std::fs::{self, File};
use std::path::PathBuf;
use std::process::{Command, Stdio};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;

use crate::place::{failed_of, last_of, previous_of};
use crate::procs::{alive, kill_pid};

fn scratch() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "keep-launched-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn compile(dir: &Path, name: &str, body: &str) -> PathBuf {
    let src = dir.join(format!("{name}.rs"));
    fs::write(&src, body).unwrap();
    let exe = dir.join(format!("{name}.exe"));
    let rustc = std::env::var("RUSTC").unwrap_or_else(|_| "rustc".into());
    let status = Command::new(rustc)
        .arg(&src)
        .arg("-o")
        .arg(&exe)
        .status()
        .unwrap();
    assert!(status.success(), "rustc did not build {name}");
    exe
}

/// The proof line on stderr, then running on.
fn proves(dir: &Path) -> PathBuf {
    compile(
        dir,
        "proves",
        "fn main() {\n    eprintln!(\"INFO serving\");\n    loop { std::thread::sleep(std::time::Duration::from_secs(60)); }\n}\n",
    )
}

/// Running on, never saying it serves.
fn silent(dir: &Path) -> PathBuf {
    compile(
        dir,
        "silent",
        "fn main() {\n    loop { std::thread::sleep(std::time::Duration::from_secs(60)); }\n}\n",
    )
}

/// The test's launcher and what it is running.
struct Launcher {
    current: Arc<Mutex<Option<u32>>>,
    stopping: Arc<AtomicBool>,
    thread: Option<JoinHandle<()>>,
}

impl Launcher {
    /// Start `stable`, its stderr to `log`, and again 100 ms after each stop.
    fn start(stable: PathBuf, log: PathBuf) -> Launcher {
        let current = Arc::new(Mutex::new(None));
        let stopping = Arc::new(AtomicBool::new(false));
        let (cur, stop) = (current.clone(), stopping.clone());
        let thread = thread::spawn(move || {
            while !stop.load(Ordering::Relaxed) {
                let child = File::create(&log).ok().and_then(|err| {
                    Command::new(&stable)
                        .stdin(Stdio::null())
                        .stdout(Stdio::null())
                        .stderr(err)
                        .spawn()
                        .ok()
                });
                if let Some(mut child) = child {
                    *cur.lock().unwrap() = Some(child.id());
                    let _ = child.wait();
                    *cur.lock().unwrap() = None;
                }
                thread::sleep(Duration::from_millis(100));
            }
        });
        Launcher {
            current,
            stopping,
            thread: Some(thread),
        }
    }

    fn procs(&self) -> LauncherProcs {
        LauncherProcs(self.current.clone())
    }

    /// What it runs once it runs something, waiting up to five seconds.
    fn running(&self) -> Option<u32> {
        let deadline = Instant::now() + Duration::from_secs(5);
        while Instant::now() < deadline {
            if let Some(pid) = *self.current.lock().unwrap() {
                return Some(pid);
            }
            thread::sleep(Duration::from_millis(50));
        }
        None
    }
}

impl Drop for Launcher {
    fn drop(&mut self) {
        self.stopping.store(true, Ordering::Relaxed);
        if let Some(pid) = *self.current.lock().unwrap() {
            kill_pid(pid);
        }
        if let Some(t) = self.thread.take() {
            let _ = t.join();
        }
    }
}

/// The launcher's process, as keep's [`Procs`] find it.
struct LauncherProcs(Arc<Mutex<Option<u32>>>);

impl Procs for LauncherProcs {
    fn find(&self) -> Option<u32> {
        (*self.0.lock().unwrap()).filter(|&p| alive(p))
    }

    fn alive(&self, pid: u32) -> bool {
        alive(pid)
    }

    fn kill(&self, pid: u32) {
        kill_pid(pid)
    }
}

/// No launcher: nothing ever runs.
struct NoLauncher;

impl Procs for NoLauncher {
    fn find(&self) -> Option<u32> {
        None
    }

    fn alive(&self, _: u32) -> bool {
        false
    }

    fn kill(&self, _: u32) {}
}

/// A stable file of `old` and a staged trial of `new`, in their folders.
fn files(dir: &Path, old: &Path, new: &Path) -> (PathBuf, PathBuf) {
    let staged = dir.join("stage").join("svc.exe");
    let stable = dir.join("stable").join("svc.exe");
    fs::create_dir_all(staged.parent().unwrap()).unwrap();
    fs::create_dir_all(stable.parent().unwrap()).unwrap();
    fs::copy(new, &staged).unwrap();
    fs::copy(old, &stable).unwrap();
    (staged, stable)
}

/// **A proven trial is what the launcher runs from then on.** The old
/// process is stopped, the launcher starts the stable path again — the
/// trial's bytes — and keep reads the proof from the log the launcher writes.
/// Nothing is left set aside.
#[cfg(windows)]
#[test]
fn a_proven_trial_is_what_the_launcher_runs() {
    let dir = scratch();
    let (old, new) = (silent(&dir), proves(&dir));
    let (staged, stable) = files(&dir, &old, &new);
    let log = dir.join("svc.trial.log");
    let launcher = Launcher::start(stable.clone(), log.clone());
    let before = launcher.running().expect("the launcher runs the old file");

    let ended = switch_launched(
        &staged,
        &stable,
        &log,
        "the test's launcher",
        &launcher.procs(),
        Duration::from_secs(15),
        Duration::from_secs(10),
        &|| false,
    );
    let after = launcher.running();
    let stable_bytes = fs::read(&stable).unwrap();
    let set_aside_left = previous_of(&stable).exists();
    drop(launcher);
    let new_bytes = fs::read(&new).unwrap();
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(ended, Ended::Proven);
    assert!(
        after.is_some_and(|p| p != before),
        "the launcher runs a new process"
    );
    assert!(!alive(before), "the old process was stopped");
    assert_eq!(
        stable_bytes, new_bytes,
        "the stable file is the trial's bytes"
    );
    assert!(!set_aside_left, "nothing is left set aside");
}

/// **A trial that never proves itself is stopped and the previous file put
/// back**, which the launcher then runs; nothing is left beside it.
#[cfg(windows)]
#[test]
fn an_unproven_trial_is_rolled_back_to_what_the_launcher_ran() {
    let dir = scratch();
    let (old, new) = (proves(&dir), silent(&dir));
    let (staged, stable) = files(&dir, &old, &new);
    let log = dir.join("svc.trial.log");
    let launcher = Launcher::start(stable.clone(), log.clone());
    launcher.running().expect("the launcher runs the old file");

    let ended = switch_launched(
        &staged,
        &stable,
        &log,
        "the test's launcher",
        &launcher.procs(),
        Duration::from_millis(800),
        Duration::from_secs(10),
        &|| false,
    );
    let after = launcher.running();
    let stable_bytes = fs::read(&stable).unwrap();
    let left = (previous_of(&stable).exists(), failed_of(&stable).exists());
    drop(launcher);
    let old_bytes = fs::read(&old).unwrap();
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(
        ended,
        Ended::RolledBack("no proof line within the limit".into())
    );
    assert!(after.is_some(), "the launcher runs the previous file again");
    assert_eq!(stable_bytes, old_bytes, "the previous stable file is back");
    assert_eq!(left, (false, false), "nothing is left beside it");
}

/// **With no launcher the trial is rolled back**, saying so, and the stable
/// file is the one it was.
#[cfg(windows)]
#[test]
fn a_trial_nothing_starts_is_rolled_back() {
    let dir = scratch();
    let (old, new) = (silent(&dir), proves(&dir));
    let (staged, stable) = files(&dir, &old, &new);
    let log = dir.join("svc.trial.log");

    let ended = switch_launched(
        &staged,
        &stable,
        &log,
        "zenj-watch",
        &NoLauncher,
        Duration::from_secs(5),
        Duration::from_millis(400),
        &|| false,
    );
    let stable_bytes = fs::read(&stable).unwrap();
    let old_bytes = fs::read(&old).unwrap();
    let left = (previous_of(&stable).exists(), failed_of(&stable).exists());
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(
        ended,
        Ended::RolledBack("nothing started the trial within 0 s: zenj-watch is not running".into())
    );
    assert_eq!(stable_bytes, old_bytes);
    assert_eq!(left, (false, false));
}

/// **An accepted build is what the launcher runs next**, the file it replaced
/// kept as the last.
#[cfg(windows)]
#[test]
fn an_accepted_build_is_what_the_launcher_runs_next() {
    let dir = scratch();
    let (old, new) = (silent(&dir), proves(&dir));
    let (staged, stable) = files(&dir, &old, &new);
    let log = dir.join("svc.trial.log");
    let launcher = Launcher::start(stable.clone(), log.clone());
    let before = launcher.running().expect("the launcher runs the old file");

    let accepted = accept_launched(&staged, &stable, &launcher.procs());
    thread::sleep(Duration::from_millis(300));
    let after = launcher.running();
    let stable_bytes = fs::read(&stable).unwrap();
    let last_bytes = fs::read(last_of(&stable)).unwrap();
    let set_aside_left = previous_of(&stable).exists();
    drop(launcher);
    let (old_bytes, new_bytes) = (fs::read(&old).unwrap(), fs::read(&new).unwrap());
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(accepted, Ok(()));
    assert!(after.is_some_and(|p| p != before));
    assert_eq!(stable_bytes, new_bytes);
    assert_eq!(last_bytes, old_bytes);
    assert!(!set_aside_left);
}
