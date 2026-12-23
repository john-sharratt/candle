//! What stands in front of rekordbox and is not rekordbox's (§6.4): another
//! program's window, one of Windows' own flyouts or dialogs, the dim layer
//! Windows lays under a dialog of its own. Real input lands on whatever shows
//! at the point, so it is cleared the way a person clears it — a program's
//! window minimised, a flyout or a dialog of Windows' left by Escape, which
//! declines it, a dim layer with no dialog left behind hidden — and what was
//! cleared is logged. A window that asks who is at the machine, or for an
//! administrator's leave, is a person's to answer: it is never cleared, nor
//! are ZenJ's own screens.

use serde::Serialize;

use super::pixels::Rect;

/// One window in front of rekordbox.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Cover {
    pub title: String,
    pub class: String,
    /// Its program's file name.
    pub program: String,
    pub pid: u32,
    pub at: Rect,
}

impl Cover {
    /// Named for a person: its title, class, program and place.
    pub fn said(&self) -> String {
        format!(
            "\"{}\" ({}, {}) at {},{} {}×{}",
            self.title, self.class, self.program, self.at.x, self.at.y, self.at.w, self.at.h
        )
    }
}

/// How a window in front is cleared.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Way {
    /// Escape, which declines what Windows asks and closes what it opened.
    Escape,
    /// Minimised, as its own button would.
    Minimise,
    /// Hidden: a layer that says nothing and takes the clicks.
    Hide,
    /// Left as it is, and why.
    Leave(&'static str),
}

/// Programs whose windows ask who is there, or for an administrator's leave.
const GUARDS: [&str; 5] = [
    "consent.exe",
    "CredentialUIBroker.exe",
    "LogonUI.exe",
    "LockApp.exe",
    "SecurityHealthHost.exe",
];
/// The programs Windows' own flyouts, dialogs and notices belong to.
const SHELL: [&str; 6] = [
    "explorer.exe",
    "ShellExperienceHost.exe",
    "StartMenuExperienceHost.exe",
    "SearchHost.exe",
    "ShellHost.exe",
    "TextInputHost.exe",
];
/// The layers Windows dims the screen with under a dialog of its own.
const DIMS: [&str; 2] = ["Shell_SystemDim", "Shell_Dim"];
/// The taskbars and the desktop itself, which stand always.
const FIXTURES: [&str; 4] = [
    "Shell_TrayWnd",
    "Shell_SecondaryTrayWnd",
    "Progman",
    "WorkerW",
];
/// A folder's window, which is explorer's and yet a program's.
const FOLDER: &str = "CabinetWClass";

fn one_of(names: &[&str], name: &str) -> bool {
    names.iter().any(|n| n.eq_ignore_ascii_case(name))
}

/// Whether `c` is a layer that only dims.
pub fn dims(c: &Cover) -> bool {
    one_of(&DIMS, &c.class)
}

/// Whether `c` is part of the desktop, standing whatever is opened.
pub fn fixture(c: &Cover) -> bool {
    one_of(&FIXTURES, &c.class)
}

/// How `c` is cleared, `ours` being ZenJ's own process.
pub fn way(c: &Cover, ours: u32) -> Way {
    if fixture(c) {
        return Way::Leave("it is the desktop's own: rekordbox's window lies under it there");
    }
    if c.pid == ours {
        return Way::Leave("it is one of ZenJ's own screens");
    }
    if one_of(&GUARDS, &c.program) {
        return Way::Leave("it asks who is at the machine: a person answers it there");
    }
    if dims(c) {
        return Way::Hide;
    }
    if one_of(&SHELL, &c.program) && c.class != FOLDER {
        return Way::Escape;
    }
    Way::Minimise
}

/// The one of `front`, topmost first, to clear before the others: the first
/// that is no dim layer, since a dim layer goes with the dialog it lies
/// under; the dim layer when it is alone.
pub fn first(front: &[Cover]) -> Option<&Cover> {
    front.iter().find(|c| !dims(c)).or_else(|| front.first())
}

#[cfg(windows)]
mod windows_cover {
    use std::mem::size_of;
    use std::process::id;
    use std::thread;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, POINT, RECT};
    use windows_sys::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_CLOAKED};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetAncestor, GetClassNameW, GetWindowLongW, GetWindowRect, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsWindowVisible, ShowWindowAsync, WindowFromPoint,
        GA_ROOT, GWL_EXSTYLE, SW_HIDE, SW_MINIMIZE, WS_EX_TRANSPARENT,
    };

    use super::super::super::process::{id_of, name_of};
    use super::super::desktop::{real_pixels, windows_of};
    use super::super::input::{escape, front};
    use super::super::pixels::Rect;
    use super::{dims, first, fixture, way, Cover, Way};

    /// How long a window is given to go once it is cleared.
    const GONE_WITHIN: Duration = Duration::from_millis(1200);
    /// The most windows cleared for one point.
    const MOST: usize = 6;

    /// `hwnd` as a cover.
    fn cover(hwnd: HWND) -> Cover {
        // SAFETY: lookups by handle into buffers sized for them; a window gone
        // meanwhile leaves them empty.
        unsafe {
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let mut t = [0u16; 256];
            let tn = GetWindowTextW(hwnd, t.as_mut_ptr(), t.len() as i32).max(0) as usize;
            let mut c = [0u16; 128];
            let cn = GetClassNameW(hwnd, c.as_mut_ptr(), c.len() as i32).max(0) as usize;
            let mut r: RECT = std::mem::zeroed();
            GetWindowRect(hwnd, &mut r);
            Cover {
                title: String::from_utf16_lossy(&t[..tn]),
                class: String::from_utf16_lossy(&c[..cn]),
                program: name_of(pid).unwrap_or_default(),
                pid,
                at: Rect::new(r.left, r.top, r.right - r.left, r.bottom - r.top),
            }
        }
    }

    /// Whether `hwnd` shows and takes clicks: visible, not minimised, not
    /// cloaked (kept by Windows but not drawn), not clicked through.
    fn stands(hwnd: HWND) -> bool {
        // SAFETY: queries by handle; the cloak is read into a `u32`, its
        // documented size.
        unsafe {
            let mut cloaked = 0u32;
            DwmGetWindowAttribute(
                hwnd,
                DWMWA_CLOAKED as u32,
                (&mut cloaked as *mut u32).cast(),
                size_of::<u32>() as u32,
            );
            IsWindowVisible(hwnd) != 0
                && IsIconic(hwnd) == 0
                && cloaked == 0
                && GetWindowLongW(hwnd, GWL_EXSTYLE) as u32 & WS_EX_TRANSPARENT == 0
        }
    }

    unsafe extern "system" fn each(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` is the list `standing` lent for the enumeration.
        let all = unsafe { &mut *(lparam as *mut Vec<HWND>) };
        if stands(hwnd) {
            all.push(hwnd);
        }
        1
    }

    /// Every window that stands on the desktop, the topmost first.
    fn standing() -> Vec<HWND> {
        real_pixels();
        let mut all: Vec<HWND> = Vec::new();
        // SAFETY: `each` writes `all` only while `EnumWindows` runs.
        unsafe {
            EnumWindows(Some(each), &mut all as *mut Vec<HWND> as LPARAM);
        }
        all
    }

    fn meets(a: Rect, b: Rect) -> bool {
        a.x < b.x + b.w && b.x < a.x + a.w && a.y < b.y + b.h && b.y < a.y + a.h
    }

    /// The windows over any of `exe`'s, the topmost first.
    fn over(exe: &str) -> Result<Vec<(HWND, Cover)>, String> {
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        let its = windows_of(pid);
        let lowest = its.last().map(|(h, _)| *h);
        Ok(standing()
            .into_iter()
            .take_while(|h| Some(*h) != lowest)
            .filter(|h| !its.iter().any(|(i, _)| i == h))
            .map(|h| (h, cover(h)))
            .filter(|(_, c)| c.at.w > 0 && c.at.h > 0 && !fixture(c))
            .filter(|(_, c)| its.iter().any(|(_, r)| meets(*r, c.at)))
            .collect())
    }

    /// What stands over any of `exe`'s windows, the topmost first.
    pub fn covering(exe: &str) -> Result<Vec<Cover>, String> {
        Ok(over(exe)?.into_iter().map(|(_, c)| c).collect())
    }

    /// The window at screen point (`x`, `y`).
    fn root_at(x: i32, y: i32) -> HWND {
        real_pixels();
        // SAFETY: a lookup by point and handle.
        unsafe { GetAncestor(WindowFromPoint(POINT { x, y }), GA_ROOT) }
    }

    /// What shows at screen point (`x`, `y`).
    pub fn at(x: i32, y: i32) -> Cover {
        cover(root_at(x, y))
    }

    /// Whether `exe`'s own window shows at (`x`, `y`).
    fn clear(exe: &str, x: i32, y: i32) -> bool {
        id_of(exe).is_some_and(|pid| at(x, y).pid == pid)
    }

    fn act(hwnd: HWND, w: Way) -> Result<(), String> {
        // SAFETY: a window's show state asked for; harmless on one gone.
        match w {
            Way::Escape => {
                front(hwnd);
                escape()
            }
            Way::Minimise => {
                unsafe { ShowWindowAsync(hwnd, SW_MINIMIZE) };
                Ok(())
            }
            Way::Hide => {
                unsafe { ShowWindowAsync(hwnd, SW_HIDE) };
                Ok(())
            }
            Way::Leave(why) => Err(why.into()),
        }
    }

    /// What covers `exe` at screen point (`x`, `y`) cleared, a window at a
    /// time; what was cleared, or the window that stays and why.
    pub fn uncover(exe: &str, x: i32, y: i32) -> Result<Vec<Cover>, String> {
        let mut cleared: Vec<Cover> = Vec::new();
        for _ in 0..MOST {
            if clear(exe, x, y) {
                return Ok(cleared);
            }
            let top = root_at(x, y);
            let mut front = over(exe)?;
            // Only what shows at the point is in the way, or the dialog of
            // Windows' own it is the dim layer of: a program's window over
            // another part of rekordbox is left where it is.
            let here = cover(top);
            match dims(&here) {
                true => {
                    front.retain(|(_, c)| c.pid != id() && way(c, id()) != Way::Minimise);
                }
                false => front.retain(|(h, _)| *h == top),
            }
            if front.is_empty() {
                front.push((top, here));
            }
            let covers: Vec<Cover> = front.iter().map(|(_, c)| c.clone()).collect();
            let c = first(&covers).expect("one at least").clone();
            let hwnd = front
                .iter()
                .find(|(_, f)| *f == c)
                .map(|(h, _)| *h)
                .expect("found among them");
            let w = way(&c, id());
            act(hwnd, w).map_err(|why| format!("{} covers rekordbox: {why}", c.said()))?;
            let start = Instant::now();
            while stands(hwnd) && !clear(exe, x, y) {
                if start.elapsed() >= GONE_WITHIN {
                    return Err(format!(
                        "{} covers rekordbox and did not go ({w:?})",
                        c.said()
                    ));
                }
                thread::sleep(Duration::from_millis(40));
            }
            tracing::info!(window = c.said(), way = ?w, "cleared from in front of rekordbox");
            cleared.push(c);
        }
        Err(format!(
            "{MOST} windows were cleared from in front of rekordbox and more came"
        ))
    }
}

#[cfg(windows)]
pub use windows_cover::{at, covering, uncover};

/// rekordbox runs on Windows here: elsewhere nothing covers it.
#[cfg(not(windows))]
pub fn covering(_exe: &str) -> Result<Vec<Cover>, String> {
    Err("rekordbox is not running".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn c(class: &str, program: &str) -> Cover {
        Cover {
            title: String::new(),
            class: class.into(),
            program: program.into(),
            pid: 7,
            at: Rect::new(0, 0, 100, 100),
        }
    }

    /// **Each window is cleared as a person would clear it**: a program's or
    /// a folder's minimised, what Windows opened left by Escape, a dim layer
    /// hidden.
    #[test]
    fn each_window_is_cleared_its_own_way() {
        let of = |class, program| way(&c(class, program), 1);
        assert_eq!(of("Chrome_WidgetWin_1", "chrome.exe"), Way::Minimise);
        assert_eq!(of("CabinetWClass", "explorer.exe"), Way::Minimise);
        assert_eq!(of("Shell_SystemDialog", "explorer.exe"), Way::Escape);
        assert_eq!(
            of("Windows.UI.Core.CoreWindow", "shellexperiencehost.exe"),
            Way::Escape
        );
        assert_eq!(of("Shell_SystemDim", "explorer.exe"), Way::Hide);
    }

    /// **A sign-in, an administrator's prompt, ZenJ's own screens and the
    /// taskbar are left**.
    #[test]
    fn a_guard_and_our_own_are_left() {
        assert!(matches!(
            way(&c("Shell_TrayWnd", "explorer.exe"), 1),
            Way::Leave(_)
        ));
        assert!(matches!(
            way(&c("Shell_SystemDialog", "Consent.exe"), 1),
            Way::Leave(_)
        ));
        assert!(matches!(
            way(&c("ApplicationFrameWindow", "CredentialUIBroker.exe"), 1),
            Way::Leave(_)
        ));
        assert!(matches!(
            way(&c("Window Class", "zenj.exe"), 7),
            Way::Leave(_)
        ));
    }

    /// **A dim layer waits for the dialog it lies under**, wherever that
    /// stands in the order; alone, it is what is cleared.
    #[test]
    fn a_dim_layer_goes_after_its_dialog() {
        let dim = c("Shell_SystemDim", "explorer.exe");
        let dialog = c("Shell_SystemDialog", "explorer.exe");
        assert_eq!(first(&[dim.clone(), dialog.clone()]), Some(&dialog));
        assert_eq!(first(std::slice::from_ref(&dim)), Some(&dim));
        assert_eq!(first(&[]), None);
    }
}
