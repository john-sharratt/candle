//! Keeping the resident PLE table's pages in RAM.
//!
//! Memory a process does not touch is the first the OS takes back, and the
//! table is written once at start and then read a few hashed rows at a time:
//! loading the experts behind it trimmed it to the paging file on BlackWorld
//! (2026-12-26, 49 GB of motherd's 115 resident with 72 GB of RAM free), and
//! each row a step gathered was a read off the drive again, 27 ms of a step
//! that carried 400 rows of a prompt. So the table is locked once it is
//! written: a share of RAM set aside for it (`ple_cache_size`) is that share.

use candle::Result;

/// Keep `len` bytes at `at` in RAM until the process ends or they are freed.
///
/// # Safety
/// The range is the caller's own allocation.
#[cfg(windows)]
pub(super) unsafe fn hold_in_ram(at: *const u8, len: usize) -> Result<()> {
    use windows_sys::Win32::System::Memory::{
        GetProcessWorkingSetSizeEx, SetProcessWorkingSetSizeEx, VirtualLock,
        QUOTA_LIMITS_HARDWS_MAX_DISABLE, QUOTA_LIMITS_HARDWS_MIN_DISABLE,
    };
    use windows_sys::Win32::System::Threading::GetCurrentProcess;

    /// What the process keeps of its working set's floor beside the table.
    const BESIDE: usize = 64 << 20;

    let last =
        |what: &str| candle::Error::Msg(format!("{what}: {}", std::io::Error::last_os_error()));
    let (mut min, mut max, mut flags) = (0usize, 0usize, 0u32);
    let process = GetCurrentProcess();
    if GetProcessWorkingSetSizeEx(process, &mut min, &mut max, &mut flags) == 0 {
        return Err(last("reading the working set's bounds"));
    }
    // A lock is refused past the working set's floor, so the floor is raised by
    // what is locked; neither bound is made hard.
    let min = min + len + BESIDE;
    let soft = QUOTA_LIMITS_HARDWS_MIN_DISABLE | QUOTA_LIMITS_HARDWS_MAX_DISABLE;
    if SetProcessWorkingSetSizeEx(process, min, max.max(min + BESIDE), soft) == 0 {
        return Err(last("raising the working set's floor"));
    }
    if VirtualLock(at.cast(), len) == 0 {
        return Err(last("locking the pages"));
    }
    Ok(())
}

/// Keep `len` bytes at `at` in RAM until the process ends or they are freed.
///
/// # Safety
/// The range is the caller's own allocation.
#[cfg(target_os = "linux")]
pub(super) unsafe fn hold_in_ram(at: *const u8, len: usize) -> Result<()> {
    match libc::mlock(at.cast(), len) {
        0 => Ok(()),
        _ => Err(candle::Error::Msg(format!(
            "locking the pages: {}",
            std::io::Error::last_os_error()
        ))),
    }
}

/// No lock on this OS.
///
/// # Safety
/// The range is the caller's own allocation.
#[cfg(not(any(windows, target_os = "linux")))]
pub(super) unsafe fn hold_in_ram(_at: *const u8, _len: usize) -> Result<()> {
    candle::bail!("no page lock on this OS")
}

#[cfg(all(test, windows))]
mod tests {
    use super::*;

    /// **A range far past the working set's default floor locks**, and reads
    /// back what was written.
    #[test]
    fn a_range_past_the_default_floor_locks() {
        let bytes: Vec<u8> = (0..32 << 20).map(|i| (i % 251) as u8).collect();
        unsafe { hold_in_ram(bytes.as_ptr(), bytes.len()) }.unwrap();
        assert!(bytes.iter().enumerate().all(|(i, &b)| b == (i % 251) as u8));
    }
}
