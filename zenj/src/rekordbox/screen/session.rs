//! Whether rekordbox's screen is there to be read and worked (§6.4): the
//! Windows session zenj runs in connected, and its input desktop the user's,
//! not the lock screen's. A disconnected session's windows are not drawn — a
//! picture taken then is its last frame, minutes old, and reads as though it
//! were now (BlackWorld, 2026-12-03: a clock reading 00:01 at 00:17) — and a
//! locked one takes no input. Both are said, never worked through.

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
/// The input desktop of a session at work; the lock screen's is `Winlogon`.
const AT_WORK: &str = "Default";

/// Whether a session in connect state `state`, whose input desktop is named
/// `desktop` (none: it could not be opened, as a locked one cannot), shows
/// rekordbox; why not, if it does not.
pub fn judge(state: i32, desktop: Option<&str>) -> Result<(), String> {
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
        WTSConnectState, WTSFreeMemory, WTSQuerySessionInformationW, WTS_CURRENT_SERVER_HANDLE,
        WTS_CURRENT_SESSION,
    };
    use windows_sys::Win32::System::StationsAndDesktops::{
        CloseDesktop, GetUserObjectInformationW, OpenInputDesktop, DESKTOP_READOBJECTS, UOI_NAME,
    };

    /// This session's connect state, as Windows numbers it.
    pub fn state() -> Result<i32, String> {
        let mut buf: *mut u16 = null_mut();
        let mut len = 0u32;
        // SAFETY: Windows allocates `buf` and writes its size to `len`; it is
        // read as the `i32` it holds only when that many bytes came back, and
        // freed with Windows' own call.
        unsafe {
            if WTSQuerySessionInformationW(
                WTS_CURRENT_SERVER_HANDLE,
                WTS_CURRENT_SESSION,
                WTSConnectState,
                &mut buf,
                &mut len,
            ) == 0
            {
                return Err("Windows would not say whether zenj's session is connected".into());
            }
            let state = match len as usize >= size_of::<i32>() && !buf.is_null() {
                true => *(buf as *const i32),
                false => -1,
            };
            WTSFreeMemory(buf as *mut c_void);
            Ok(state)
        }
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

    /// **Only an active session on its own desktop shows rekordbox**: a
    /// disconnected one (BlackWorld after a remote connection dropped), a
    /// locked one, and one whose desktop cannot be opened each say why.
    #[test]
    fn only_an_active_unlocked_session_shows_rekordbox() {
        assert_eq!(judge(0, Some("Default")), Ok(()));
        assert_eq!(
            judge(4, Some("Default")),
            Err(
                "rekordbox's Windows session is disconnected: its screen is not drawn and \
                 takes no input until someone signs in at the machine or reconnects"
                    .into()
            )
        );
        assert_eq!(
            judge(0, Some("Winlogon")),
            Err(
                "rekordbox's Windows session shows the Winlogon desktop, not its own: it is \
                 locked"
                    .into()
            )
        );
        assert_eq!(
            judge(0, None),
            Err("rekordbox's Windows session's desktop cannot be opened: it is locked".into())
        );
        assert!(judge(42, None).unwrap_err().contains("is unknown"));
    }
}
