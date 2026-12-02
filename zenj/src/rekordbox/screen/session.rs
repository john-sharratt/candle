//! Whether rekordbox's screen is there to be read and worked (§6.4): the
//! Windows session zenj runs in connected, not locked, and its input desktop
//! the user's, not the sign-in screen's. A disconnected session's windows are
//! not drawn — a picture taken then is its last frame, minutes old, and reads
//! as though it were now (BlackWorld, 2026-12-03: a clock reading 00:01 at
//! 00:17) — and a locked one takes no input. Windows' lock screen sits on the
//! session's own desktop until someone starts to sign in (BlackWorld,
//! 2026-12-03: `LockApp` in front of rekordbox, the input desktop `Default`),
//! so the lock is asked of the session itself. Each is said, never worked
//! through.

/// A session's connect state, by Windows' `WTS_CONNECTSTATE_CLASS` number.
const STATES: [&str; 10] = [
    "active",
    "connected",
    "connecting",
    "shadowed",
    "disconnected",
    "idle",
    "listening",
    "resetting",
    "down",
    "starting",
];
/// `WTSActive`: the session has a live console or remote connection.
const ACTIVE: i32 = 0;
/// The input desktop of a session at work; the sign-in screen's is `Winlogon`.
const AT_WORK: &str = "Default";
/// A session's flags while it is locked (`WTS_SESSIONSTATE_LOCK`).
const LOCKED: i32 = 0;

/// Whether a session in connect state `state`, with lock flags `flags`, whose
/// input desktop is named `desktop` (none: it could not be opened, as a
/// locked one's cannot), shows rekordbox; why not, if it does not.
pub fn judge(state: i32, flags: i32, desktop: Option<&str>) -> Result<(), String> {
    if state != ACTIVE {
        let name = usize::try_from(state)
            .ok()
            .and_then(|i| STATES.get(i))
            .copied()
            .unwrap_or("unknown");
        return Err(format!(
            "rekordbox's Windows session is {name}: its screen is not drawn and takes no \
             input until someone signs in at the machine or reconnects"
        ));
    }
    if flags == LOCKED {
        return Err(
            "rekordbox's Windows session is locked: the lock screen is in front of it until \
             someone signs in at the machine"
                .into(),
        );
    }
    match desktop {
        Some(AT_WORK) => Ok(()),
        Some(other) => Err(format!(
            "rekordbox's Windows session shows the {other} desktop, not its own: it is locked"
        )),
        None => Err("rekordbox's Windows session's desktop cannot be opened: it is locked".into()),
    }
}

#[cfg(windows)]
mod windows_session {
    use std::ffi::c_void;
    use std::ptr::null_mut;

    use windows_sys::Win32::System::RemoteDesktop::{
        WTSConnectState, WTSFreeMemory, WTSQuerySessionInformationW, WTSSessionInfoEx, WTSINFOEXW,
        WTS_CURRENT_SERVER_HANDLE, WTS_CURRENT_SESSION, WTS_INFO_CLASS,
    };
    use windows_sys::Win32::System::StationsAndDesktops::{
        CloseDesktop, GetUserObjectInformationW, OpenInputDesktop, DESKTOP_READOBJECTS, UOI_NAME,
    };

    /// What Windows says of this session under `class`, read as a `T` from
    /// the buffer it gives; none when it gives fewer bytes than a `T`.
    fn query<T: Copy>(class: WTS_INFO_CLASS, what: &str) -> Result<Option<T>, String> {
        let mut buf: *mut u16 = null_mut();
        let mut len = 0u32;
        // SAFETY: Windows allocates `buf` and writes its size to `len`; it is
        // read as a `T` only when that many bytes came back, unaligned, and
        // freed with Windows' own call.
        unsafe {
            if WTSQuerySessionInformationW(
                WTS_CURRENT_SERVER_HANDLE,
                WTS_CURRENT_SESSION,
                class,
                &mut buf,
                &mut len,
            ) == 0
            {
                return Err(format!("Windows would not say {what} of zenj's session"));
            }
            let value = (len as usize >= size_of::<T>() && !buf.is_null())
                .then(|| (buf as *const T).read_unaligned());
            WTSFreeMemory(buf as *mut c_void);
            Ok(value)
        }
    }

    /// This session's connect state, as Windows numbers it.
    pub fn state() -> Result<i32, String> {
        Ok(query::<i32>(WTSConnectState, "whether it is connected")?.unwrap_or(-1))
    }

    /// This session's lock flags: `WTS_SESSIONSTATE_LOCK` while locked.
    pub fn flags() -> Result<i32, String> {
        let info = query::<WTSINFOEXW>(WTSSessionInfoEx, "whether it is locked")?;
        // SAFETY: level 1 is the only level of the union Windows fills.
        Ok(info.map_or(-1, |i| unsafe { i.Data.WTSInfoExLevel1.SessionFlags }))
    }

    /// The name of the desktop taking input now, if it can be opened.
    pub fn desktop() -> Option<String> {
        // SAFETY: the desktop handle is checked, read into a buffer sized for
        // it and closed; a locked session's cannot be opened and is none.
        unsafe {
            let d = OpenInputDesktop(0, 0, DESKTOP_READOBJECTS);
            if d.is_null() {
                return None;
            }
            let mut name = [0u16; 64];
            let mut needed = 0u32;
            let ok = GetUserObjectInformationW(
                d,
                UOI_NAME,
                name.as_mut_ptr() as *mut c_void,
                size_of_val(&name) as u32,
                &mut needed,
            );
            CloseDesktop(d);
            if ok == 0 {
                return None;
            }
            let n = name.iter().position(|&c| c == 0).unwrap_or(name.len());
            Some(String::from_utf16_lossy(&name[..n]))
        }
    }
}

/// That rekordbox's screen is drawn and takes input now; why not, if not.
#[cfg(windows)]
pub fn present() -> Result<(), String> {
    judge(
        windows_session::state()?,
        windows_session::flags()?,
        windows_session::desktop().as_deref(),
    )
}

/// Elsewhere there is no rekordbox screen to be present.
#[cfg(not(windows))]
pub fn present() -> Result<(), String> {
    Err("rekordbox's screen is Windows'".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only an active, unlocked session on its own desktop shows
    /// rekordbox**: a disconnected one (BlackWorld after a remote connection
    /// dropped), a locked one whose lock screen is on its own desktop
    /// (BlackWorld moved to the console), one showing the sign-in desktop, and
    /// one whose desktop cannot be opened each say why. Flags Windows cannot
    /// give (-1) are no lock.
    #[test]
    fn only_an_active_unlocked_session_shows_rekordbox() {
        assert_eq!(judge(0, 1, Some("Default")), Ok(()));
        assert_eq!(judge(0, -1, Some("Default")), Ok(()));
        assert_eq!(
            judge(0, 0, Some("Default")),
            Err(
                "rekordbox's Windows session is locked: the lock screen is in front of it until \
                 someone signs in at the machine"
                    .into()
            )
        );
        assert_eq!(
            judge(4, 1, Some("Default")),
            Err(
                "rekordbox's Windows session is disconnected: its screen is not drawn and \
                 takes no input until someone signs in at the machine or reconnects"
                    .into()
            )
        );
        assert_eq!(
            judge(0, 1, Some("Winlogon")),
            Err(
                "rekordbox's Windows session shows the Winlogon desktop, not its own: it is \
                 locked"
                    .into()
            )
        );
        assert_eq!(
            judge(0, 1, None),
            Err("rekordbox's Windows session's desktop cannot be opened: it is locked".into())
        );
        assert!(judge(42, 1, None).unwrap_err().contains("is unknown"));
    }
}
