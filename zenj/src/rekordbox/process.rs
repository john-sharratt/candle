//! rekordbox as a process (`docs/house_modes.md` §3): whether it runs, opening
//! it, and closing it the way a person does — asked through its window, so it
//! saves its library first — never killed. It is opened from the console
//! session `zenj` itself runs in, the only one with the desktop, the FLX4 and
//! the screens.
//!
//! Both waits block: callers run them off the runtime. Each is inside the
//! longest the gateway's bus holds an ask open (30 s), so the house's mode
//! switch hears how it went rather than a timeout.

#[cfg(windows)]
use std::os::windows::process::CommandExt;
use std::path::Path;
use std::process::Command;
use std::thread;
use std::time::{Duration, Instant};

#[cfg(windows)]
use windows_sys::Win32::System::Threading::HIGH_PRIORITY_CLASS;

/// How long an opened rekordbox has to appear as a process.
pub const OPEN_WITHIN: Duration = Duration::from_secs(8);

/// How long a rekordbox still closing has to go before another is opened:
/// with [`OPEN_WITHIN`], inside the bus's longest.
pub const FINISH_WITHIN: Duration = Duration::from_secs(20);

/// How long a rekordbox asked to close has to go: it saves its library
/// first, its windows gone long before it is (BlackWorld, 2026-12-23: 35 to
/// 60 s in all).
pub const CLOSE_WITHIN: Duration = Duration::from_secs(25);

/// How often a wait looks.
const LOOK: Duration = Duration::from_millis(250);

/// Whether a process whose executable is `exe` runs.
pub fn running(exe: &str) -> bool {
    id_of(exe).is_some()
}

/// Why closing rekordbox is refused, if it is: a deck is playing, and the
/// person asking did not say to close it anyway.
pub fn refuse_close(playing: bool, force: bool) -> Option<String> {
    (playing && !force).then(|| {
        "a deck is playing: rekordbox is closed only once the music has stopped, or when a \
         person says to close it anyway"
            .to_string()
    })
}

/// A rekordbox that runs with no window — still closing, or only starting —
/// waited for until it has gone or shows one; why another cannot be opened
/// yet when it does neither.
pub fn finish(exe: &str) -> Result<(), String> {
    let settled = || id_of(exe).is_none_or(|pid| windows_of(pid) > 0);
    match until(settled, FINISH_WITHIN) {
        true => Ok(()),
        false => Err(format!(
            "rekordbox runs and has shown no window for {} seconds: it is still closing. Ask \
             again once it has gone",
            FINISH_WITHIN.as_secs()
        )),
    }
}

/// Open `program`, rekordbox's executable, unless `exe` already runs; the
/// line saying what came of it. One still closing runs too: it is waited out
/// first ([`finish`]).
pub fn open(program: &Path, exe: &str) -> Result<String, String> {
    if running(exe) {
        return Ok("rekordbox is already open".into());
    }
    let mut cmd = Command::new(program);
    if let Some(dir) = program.parent() {
        cmd.current_dir(dir);
    }
    goes_first(&mut cmd);
    cmd.spawn().map_err(|e| {
        format!(
            "rekordbox could not be started from {}: {e}",
            program.display()
        )
    })?;
    match until(|| running(exe), OPEN_WITHIN) {
        true => Ok(format!("{} is open", release(program))),
        false => Err(format!(
            "rekordbox was started and has not appeared within {} seconds",
            OPEN_WITHIN.as_secs()
        )),
    }
}

/// Has `cmd` start its program at high priority: the music plays in it, and
/// builds and a model run beside it on the same machine.
#[cfg(windows)]
fn goes_first(cmd: &mut Command) {
    cmd.creation_flags(HIGH_PRIORITY_CLASS);
}

#[cfg(not(windows))]
fn goes_first(_cmd: &mut Command) {}

/// The release `program` is, by the folder it is installed in — each release
/// has its own, `rekordbox 7.2.20` — so what was opened is on the record.
fn release(program: &Path) -> &str {
    program
        .parent()
        .and_then(Path::file_name)
        .and_then(|name| name.to_str())
        .unwrap_or("rekordbox")
}

/// Ask the running `exe` to close through its windows, and wait for it to go;
/// the line saying what came of it.
pub fn close(exe: &str) -> Result<String, String> {
    let Some(pid) = id_of(exe) else {
        return Ok("rekordbox is already closed".into());
    };
    if ask_to_close(pid) == 0 {
        return Err("rekordbox shows no window to close".into());
    }
    until(|| !running(exe), CLOSE_WITHIN);
    closed(id_of(exe).map(windows_of))
}

/// What came of asking rekordbox to close, by the windows it still shows
/// once waited for; none when it has gone.
fn closed(windows: Option<usize>) -> Result<String, String> {
    match windows {
        None => Ok("rekordbox is closed".into()),
        Some(0) => Ok(
            "rekordbox is closing: its windows have gone and it is still saving its library".into(),
        ),
        Some(_) => Err(format!(
            "rekordbox was asked to close and is still open after {} seconds — it may be \
             asking something on its screen",
            CLOSE_WITHIN.as_secs()
        )),
    }
}

/// Whether `done` holds within `within`, looked at every [`LOOK`].
fn until(done: impl Fn() -> bool, within: Duration) -> bool {
    let start = Instant::now();
    loop {
        if done() {
            return true;
        }
        if start.elapsed() >= within {
            return false;
        }
        thread::sleep(LOOK);
    }
}

#[cfg(windows)]
mod windows {
    use std::mem::size_of;

    use windows_sys::Win32::Foundation::{CloseHandle, BOOL, HWND, INVALID_HANDLE_VALUE, LPARAM};
    use windows_sys::Win32::System::Diagnostics::ToolHelp::{
        CreateToolhelp32Snapshot, Process32FirstW, Process32NextW, PROCESSENTRY32W,
        TH32CS_SNAPPROCESS,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindow, GetWindowThreadProcessId, IsWindowVisible, PostMessageW, GW_OWNER,
        WM_CLOSE,
    };

    fn wide_name(raw: &[u16]) -> String {
        let end = raw.iter().position(|&c| c == 0).unwrap_or(raw.len());
        String::from_utf16_lossy(&raw[..end])
    }

    /// The id of the first process whose executable is `exe`.
    pub fn id_of(exe: &str) -> Option<u32> {
        find(|_, name| name.eq_ignore_ascii_case(exe)).map(|(id, _)| id)
    }

    /// The executable of process `pid`.
    pub fn name_of(pid: u32) -> Option<String> {
        find(|id, _| id == pid).map(|(_, name)| name)
    }

    /// The first process `wanted` says is it, by its id and its executable.
    fn find(wanted: impl Fn(u32, &str) -> bool) -> Option<(u32, String)> {
        // SAFETY: a snapshot handle is checked before use and closed after;
        // the entry is sized as the API requires.
        unsafe {
            let snap = CreateToolhelp32Snapshot(TH32CS_SNAPPROCESS, 0);
            if snap == INVALID_HANDLE_VALUE {
                return None;
            }
            let mut entry: PROCESSENTRY32W = std::mem::zeroed();
            entry.dwSize = size_of::<PROCESSENTRY32W>() as u32;
            let mut found = None;
            if Process32FirstW(snap, &mut entry) != 0 {
                loop {
                    let name = wide_name(&entry.szExeFile);
                    if wanted(entry.th32ProcessID, &name) {
                        found = Some((entry.th32ProcessID, name));
                        break;
                    }
                    if Process32NextW(snap, &mut entry) == 0 {
                        break;
                    }
                }
            }
            CloseHandle(snap);
            found
        }
    }

    struct Asking {
        pid: u32,
        /// Whether each window is asked to close, or only counted.
        close: bool,
        found: usize,
    }

    unsafe extern "system" fn each(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` is the `Asking` `windows` lent for the duration of
        // the enumeration.
        let asking = unsafe { &mut *(lparam as *mut Asking) };
        let mut pid = 0u32;
        // SAFETY: `hwnd` is a window the enumeration handed over.
        unsafe {
            GetWindowThreadProcessId(hwnd, &mut pid);
            // Its own top-level windows, as a person sees them: closing the
            // main one is closing the application.
            if pid == asking.pid
                && IsWindowVisible(hwnd) != 0
                && GetWindow(hwnd, GW_OWNER).is_null()
                && (!asking.close || PostMessageW(hwnd, WM_CLOSE, 0, 0) != 0)
            {
                asking.found += 1;
            }
        }
        1
    }

    /// Post a close to each visible top-level window of process `pid`; how
    /// many were asked.
    pub fn ask_to_close(pid: u32) -> usize {
        windows(pid, true)
    }

    /// How many visible top-level windows process `pid` has.
    pub fn windows_of(pid: u32) -> usize {
        windows(pid, false)
    }

    fn windows(pid: u32, close: bool) -> usize {
        let mut asking = Asking {
            pid,
            close,
            found: 0,
        };
        // SAFETY: `each` reads `asking` only while `EnumWindows` runs.
        unsafe {
            EnumWindows(Some(each), &mut asking as *mut Asking as LPARAM);
        }
        asking.found
    }
}

#[cfg(windows)]
use windows::{ask_to_close, windows_of};
#[cfg(windows)]
pub use windows::{id_of, name_of};

/// rekordbox runs on Windows here: elsewhere there is no process to find.
#[cfg(not(windows))]
pub fn id_of(_exe: &str) -> Option<u32> {
    None
}

#[cfg(not(windows))]
fn ask_to_close(_pid: u32) -> usize {
    0
}

#[cfg(not(windows))]
fn windows_of(_pid: u32) -> usize {
    0
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A playing rekordbox is closed only when a person says so**; a quiet
    /// one is closed when asked.
    #[test]
    fn a_playing_rekordbox_is_closed_only_when_forced() {
        assert_eq!(refuse_close(false, false), None);
        assert_eq!(refuse_close(false, true), None);
        assert_eq!(refuse_close(true, true), None);
        assert!(refuse_close(true, false)
            .unwrap()
            .starts_with("a deck is playing"));
    }

    /// **A process that is not running is found as not running, and closing
    /// it is already done** — nothing is started or asked.
    #[test]
    fn what_is_not_running_is_closed_already() {
        let exe = "zenj-no-such-process.exe";
        assert!(!running(exe));
        assert_eq!(close(exe), Ok("rekordbox is already closed".into()));
        assert_eq!(finish(exe), Ok(()));
    }

    /// **One whose windows have gone is closing; one that still shows a
    /// window may be asking something.**
    #[test]
    fn one_with_no_window_left_is_closing() {
        assert_eq!(closed(None), Ok("rekordbox is closed".into()));
        assert_eq!(
            closed(Some(0)),
            Ok(
                "rekordbox is closing: its windows have gone and it is still saving its library"
                    .into()
            )
        );
        assert_eq!(
            closed(Some(1)),
            Err(
                "rekordbox was asked to close and is still open after 25 seconds — it may be \
                 asking something on its screen"
                    .into()
            )
        );
    }

    #[test]
    fn a_wait_ends_when_its_condition_holds_or_its_time_is_up() {
        assert!(until(|| true, Duration::ZERO));
        let start = Instant::now();
        assert!(!until(|| false, Duration::from_millis(300)));
        assert!(start.elapsed() >= Duration::from_millis(300));
    }

    /// **What is opened runs at high priority from its start**: `cmd` stands in
    /// for rekordbox, waiting for a word on its input that never comes.
    #[cfg(windows)]
    #[test]
    fn what_is_opened_goes_before_the_builds_beside_it() {
        use std::os::windows::io::AsRawHandle;
        use std::process::Stdio;
        use windows_sys::Win32::System::Threading::GetPriorityClass;

        let mut cmd = Command::new("cmd.exe");
        cmd.arg("/k").stdin(Stdio::piped()).stdout(Stdio::null());
        goes_first(&mut cmd);
        let mut child = cmd.spawn().unwrap();
        // SAFETY: the child's handle is open for as long as `child` lives.
        let class = unsafe { GetPriorityClass(child.as_raw_handle()) };
        child.kill().unwrap();
        child.wait().unwrap();
        assert_eq!(class, HIGH_PRIORITY_CLASS);
    }

    /// **What was opened is named by its release**: two are installed side by
    /// side, and the config says which.
    #[test]
    fn what_is_opened_is_named_by_its_release() {
        let program = "C:/Program Files/rekordbox/rekordbox 7.2.20/rekordbox.exe";
        assert_eq!(release(Path::new(program)), "rekordbox 7.2.20");
        assert_eq!(release(Path::new("rekordbox.exe")), "rekordbox");
    }

    /// **A program that cannot be started says so**, naming where it was
    /// looked for.
    #[test]
    fn a_program_that_is_not_there_is_refused() {
        let err = open(
            Path::new("Z:/no/such/rekordbox.exe"),
            "zenj-no-such-process.exe",
        )
        .unwrap_err();
        assert!(err.starts_with("rekordbox could not be started from Z:/no/such/rekordbox.exe"));
    }
}
