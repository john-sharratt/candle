//! A service's processes, found by the file name they run from: how keep
//! finds a service it did not start — one a keep before it started, or one
//! another process launches (`launched`) — and stops it.

use std::path::PathBuf;

use sysinfo::{Pid, ProcessRefreshKind, ProcessesToUpdate, System, UpdateKind};

/// A running instance of a service, found by its file name.
pub struct Found {
    pub pid: u32,
}

/// The first process whose image is named `exe_name`, case ignored.
pub fn find(exe_name: &str) -> Option<Found> {
    let mut sys = System::new();
    sys.refresh_processes_specifics(
        ProcessesToUpdate::All,
        ProcessRefreshKind::new().with_exe(UpdateKind::Always),
    );
    for proc in sys.processes().values() {
        let Some(exe) = proc.exe().map(PathBuf::from) else {
            continue;
        };
        let Some(name) = exe.file_name().and_then(|n| n.to_str()) else {
            continue;
        };
        if name.eq_ignore_ascii_case(exe_name) {
            return Some(Found {
                pid: proc.pid().as_u32(),
            });
        }
    }
    None
}

pub fn alive(pid: u32) -> bool {
    let mut sys = System::new();
    let pid = Pid::from_u32(pid);
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), ProcessRefreshKind::new());
    sys.process(pid).is_some()
}

pub fn kill_pid(pid: u32) {
    let mut sys = System::new();
    let pid = Pid::from_u32(pid);
    sys.refresh_processes_specifics(ProcessesToUpdate::Some(&[pid]), ProcessRefreshKind::new());
    if let Some(proc) = sys.process(pid) {
        proc.kill();
    }
}

/// What a launched service's trial asks of the machine's processes
/// (`launched`): a seam, so its tests can run one against a launcher of their
/// own.
pub trait Procs {
    /// The service's running process, if one is.
    fn find(&self) -> Option<u32>;
    fn alive(&self, pid: u32) -> bool;
    fn kill(&self, pid: u32);
}

/// The processes running the file `0` names.
pub struct ByName<'a>(pub &'a str);

impl Procs for ByName<'_> {
    fn find(&self) -> Option<u32> {
        find(self.0).map(|f| f.pid)
    }

    fn alive(&self, pid: u32) -> bool {
        alive(pid)
    }

    fn kill(&self, pid: u32) {
        kill_pid(pid)
    }
}
