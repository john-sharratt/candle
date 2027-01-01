use super::*;

use std::fs;
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

use crate::companions::Companion;
use crate::place::previous_of;

/// Where these tests put a trial's stderr.
const LOG: &str = "stderr.log";

fn scratch() -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join(format!(
        "keep-trial-{}-{}",
        std::process::id(),
        N.fetch_add(1, Ordering::Relaxed)
    ));
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn ping() -> Option<PathBuf> {
    let ping = PathBuf::from(r"C:\Windows\System32\ping.exe");
    ping.is_file().then_some(ping)
}

/// A daemon in miniature: the proof line on stderr, then running on.
fn compile_proof(dir: &Path) -> PathBuf {
    compile(
        dir,
        "proof",
        "fn main() {\n    eprintln!(\"INFO serving\");\n    loop { std::thread::sleep(std::time::Duration::from_secs(60)); }\n}\n",
    )
}

/// The proof line on stderr, and then an exit.
fn compile_proof_then_exit(dir: &Path) -> PathBuf {
    compile(
        dir,
        "proof_exit",
        "fn main() {\n    eprintln!(\"INFO serving\");\n}\n",
    )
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

/// A companion staged and installed in `dir`, its two files told apart.
fn companion(dir: &Path) -> Companion {
    let c = Companion {
        staged: dir.join("new.client"),
        installed: dir.join("client"),
    };
    fs::write(&c.staged, b"new").unwrap();
    fs::write(&c.installed, b"old").unwrap();
    c
}

/// The path process `pid` was started from.
fn image_of(pid: u32) -> PathBuf {
    use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};
    let mut sys = System::new();
    let pid = Pid::from_u32(pid);
    for _ in 0..40 {
        sys.refresh_processes_specifics(
            ProcessesToUpdate::Some(&[pid]),
            ProcessRefreshKind::new().with_exe(UpdateKind::Always),
        );
        if let Some(exe) = sys.process(pid).and_then(|p| p.exe()) {
            return exe.to_path_buf();
        }
        thread::sleep(Duration::from_millis(50));
    }
    panic!("process {pid} has no image path");
}

#[cfg(windows)]
#[test]
fn the_proof_line_in_the_log_counts_when_the_process_then_exits() {
    let dir = scratch();
    let exe = compile_proof_then_exit(&dir);
    let log = dir.join(LOG);
    let mut child = spawn_trial(&exe, &[], &dir, &log).unwrap();
    let started = Instant::now();
    let verdict = watch_proof(&mut child, &log, Duration::from_secs(10), &|| false);
    let elapsed = started.elapsed();
    reap(&mut child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(verdict, Verdict::Proven);
    assert!(elapsed < Duration::from_secs(8));
}

/// **A cancelled trial stops being watched at once**, however long its limit.
#[cfg(windows)]
#[test]
fn a_cancelled_trial_is_not_waited_out() {
    let Some(ping) = ping() else {
        return;
    };
    let dir = scratch();
    let log = dir.join(LOG);
    let mut child = spawn_trial(
        &ping,
        &[
            OsString::from("-n"),
            OsString::from("30"),
            OsString::from("127.0.0.1"),
        ],
        &dir,
        &log,
    )
    .unwrap();
    let started = Instant::now();
    let asked = Instant::now() + Duration::from_millis(300);
    let verdict = watch_proof(&mut child, &log, Duration::from_secs(10 * 60), &|| {
        Instant::now() >= asked
    });
    let elapsed = started.elapsed();
    reap(&mut child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(verdict, Verdict::Cancelled);
    assert!(elapsed < Duration::from_secs(5), "{elapsed:?}");
}

#[cfg(windows)]
#[test]
fn a_process_that_exits_without_the_line_is_not_waited_out() {
    let dir = scratch();
    let log = dir.join(LOG);
    let mut child = spawn_trial(
        Path::new("cmd"),
        &[OsString::from("/c"), OsString::from("exit 1")],
        &dir,
        &log,
    )
    .unwrap();
    let started = Instant::now();
    let verdict = watch_proof(&mut child, &log, Duration::from_secs(10 * 60), &|| false);
    let elapsed = started.elapsed();
    let _ = child.wait();
    let _ = fs::remove_dir_all(&dir);
    let Verdict::Died { code, ran } = verdict else {
        panic!("{verdict:?}");
    };
    assert_eq!(code, Some(1));
    assert!(ran < Duration::from_secs(5));
    assert!(elapsed < Duration::from_secs(5));
    assert_eq!(
        died(Some(1), Duration::from_millis(2_500)),
        "the trial exited without the proof line (exit code 1, after 2.5 s)"
    );
    assert!(died(None, Duration::ZERO).contains("no exit code"));
}

#[cfg(windows)]
#[test]
fn no_proof_line_within_the_limit_is_a_timeout() {
    let Some(ping) = ping() else {
        return;
    };
    let dir = scratch();
    let log = dir.join(LOG);
    let mut child = spawn_trial(
        &ping,
        &[
            OsString::from("-n"),
            OsString::from("30"),
            OsString::from("127.0.0.1"),
        ],
        &dir,
        &log,
    )
    .unwrap();
    let started = Instant::now();
    let verdict = watch_proof(&mut child, &log, Duration::from_millis(300), &|| false);
    let elapsed = started.elapsed();
    reap(&mut child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(verdict, Verdict::TimedOut);
    assert!(elapsed >= Duration::from_millis(300) && elapsed < Duration::from_secs(5));
}

/// Syncing lines every 200 ms for `syncs` lines, then — when `proves` — the
/// proof line; then running on.
fn compile_syncing(dir: &Path, name: &str, syncs: u32, proves: bool) -> PathBuf {
    let proof = if proves {
        "    eprintln!(\"INFO serving\");\n"
    } else {
        ""
    };
    compile(
        dir,
        name,
        &format!(
            "fn main() {{\n    for i in 0..{syncs} {{\n        std::thread::sleep(std::time::Duration::from_millis(200));\n        eprintln!(\"INFO syncing test {{i}}/{syncs} records\");\n    }}\n{proof}    loop {{ std::thread::sleep(std::time::Duration::from_secs(60)); }}\n}}\n"
        ),
    )
}

/// **Receiving sync data restarts the limit.** Ten syncing lines 200 ms
/// apart outlast a 600 ms limit three times over, and the proof after them
/// still counts.
#[cfg(windows)]
#[test]
fn a_trial_that_keeps_syncing_is_waited_out() {
    let dir = scratch();
    let exe = compile_syncing(&dir, "syncs_then_proves", 10, true);
    let log = dir.join(LOG);
    let mut child = spawn_trial(&exe, &[], &dir, &log).unwrap();
    let started = Instant::now();
    let verdict = watch_proof(&mut child, &log, Duration::from_millis(600), &|| false);
    let elapsed = started.elapsed();
    reap(&mut child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(verdict, Verdict::Proven);
    assert!(elapsed >= Duration::from_millis(1_800), "{elapsed:?}");
}

/// **A sync that stalls runs the limit down** from its last line, not from
/// the start: past every syncing line, then one limit more.
#[cfg(windows)]
#[test]
fn a_stalled_sync_times_out_a_limit_after_its_last_line() {
    let dir = scratch();
    let exe = compile_syncing(&dir, "syncs_then_stalls", 5, false);
    let log = dir.join(LOG);
    let mut child = spawn_trial(&exe, &[], &dir, &log).unwrap();
    let started = Instant::now();
    let verdict = watch_proof(&mut child, &log, Duration::from_millis(600), &|| false);
    let elapsed = started.elapsed();
    reap(&mut child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(verdict, Verdict::TimedOut);
    // The last line lands ~1 s in; the limit then runs out ~0.6 s later.
    assert!(
        elapsed >= Duration::from_millis(1_500) && elapsed < Duration::from_secs(6),
        "{elapsed:?}"
    );
}

/// **A proven trial is the service: it goes on running, never restarted.**
/// It was started from the stable path — the path the firewall allows and a
/// self-relaunch starts — the stable file is its bytes, nothing is left set
/// aside, and the staged file is free for the next deploy.
#[cfg(windows)]
#[test]
fn a_proven_trial_keeps_running_from_the_stable_path() {
    let dir = scratch();
    let built = compile_proof(&dir);
    let staged = dir.join("stage").join("svc.exe");
    let stable = dir.join("stable").join("svc.exe");
    fs::create_dir_all(staged.parent().unwrap()).unwrap();
    fs::create_dir_all(stable.parent().unwrap()).unwrap();
    fs::copy(&built, &staged).unwrap();
    fs::write(&stable, b"previous").unwrap();
    let built_bytes = fs::read(&built).unwrap();
    let log = dir.join(LOG);

    let record = dir.join("swap.json");
    let companions = [companion(&dir)];
    let mut running = switch_to(
        &Swap::new(&staged, &stable, &companions, &record),
        &log,
        &[],
        &dir,
        Duration::from_secs(15),
        &|| false,
    )
    .unwrap();
    let ended = running.ended.clone();
    let alive = running.child.try_wait().unwrap().is_none();
    let detached = running.child.stdout.is_none() && running.child.stderr.is_none();
    let image = fs::canonicalize(image_of(running.child.id())).unwrap();
    let stable_path = fs::canonicalize(&stable).unwrap();
    let stable_bytes = fs::read(&stable).unwrap();
    let set_aside_left = previous_of(&stable).exists();
    let client = fs::read(&companions[0].installed).unwrap();
    let staged_free = fs::write(&staged, b"the next deploy").is_ok();
    reap(&mut running.child);
    let _ = fs::remove_dir_all(&dir);

    assert_eq!(ended, Ended::Proven);
    assert_eq!(client, b"new", "its companion went in with it");
    assert!(alive, "the proven trial is still running");
    assert!(detached, "keep holds no stream of the running service");
    assert_eq!(image, stable_path, "started from the stable path");
    assert_eq!(
        stable_bytes, built_bytes,
        "the stable file is the trial's bytes"
    );
    assert!(!set_aside_left, "nothing is left set aside");
    assert!(staged_free, "the staged file is free for the next deploy");
}

/// **A trial that never proves itself is stopped, the previous stable file
/// put back and started**, detached, with nothing left set aside.
#[cfg(windows)]
#[test]
fn a_timed_out_trial_is_stopped_and_the_previous_stable_file_is_started() {
    let Some(ping) = ping() else {
        return;
    };
    let dir = scratch();
    let built = compile_proof(&dir);
    let staged = dir.join("stage").join("svc.exe");
    let stable = dir.join("stable").join("svc.exe");
    fs::create_dir_all(staged.parent().unwrap()).unwrap();
    fs::create_dir_all(stable.parent().unwrap()).unwrap();
    // The trial is a program that never prints the line; the stable file is
    // one that does, so its bytes are told apart.
    fs::copy(&ping, &staged).unwrap();
    fs::copy(&built, &stable).unwrap();
    let previous_bytes = fs::read(&built).unwrap();
    let args = [
        OsString::from("-n"),
        OsString::from("20"),
        OsString::from("127.0.0.1"),
    ];
    let log = dir.join(LOG);
    let record = dir.join("swap.json");
    let companions = [companion(&dir)];
    let mut running = switch_to(
        &Swap::new(&staged, &stable, &companions, &record),
        &log,
        &args,
        &dir,
        Duration::from_millis(300),
        &|| false,
    )
    .unwrap();
    let ended = running.ended.clone();
    let alive = running.child.try_wait().unwrap().is_none();
    let detached = running.child.stdout.is_none() && running.child.stderr.is_none();
    let stable_bytes = fs::read(&stable).unwrap();
    let set_aside_left = previous_of(&stable).exists();
    let client = fs::read(&companions[0].installed).unwrap();
    reap(&mut running.child);
    let _ = fs::remove_dir_all(&dir);
    assert_eq!(
        ended,
        Ended::RolledBack("no proof line within the limit".into())
    );
    assert_eq!(client, b"old", "its companion came back with it");
    assert!(alive, "the previous stable file is running");
    assert!(detached);
    assert_eq!(
        stable_bytes, previous_bytes,
        "the previous stable file is back"
    );
    assert!(!set_aside_left);
}
