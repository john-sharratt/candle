//! rekordbox as it shows on the screen (§6.4): every one of its visible
//! windows — the main one, an open menu, a dialog — each drawn by itself
//! and laid where it stands, the lowest first, into one picture whose
//! pixels are the screen's from its top left. What is read and found in it
//! is clicked at the same place.

use super::super::shot::Shot;
use super::pixels::Rect;

/// rekordbox's windows, pictured together from (`left`, `top`) on screen.
#[derive(Debug, Clone, PartialEq)]
pub struct Screen {
    pub left: i32,
    pub top: i32,
    pub shot: Shot,
}

impl Screen {
    /// Where on the screen pixel (`x`, `y`) of the picture is.
    pub fn on_screen(&self, x: i32, y: i32) -> (i32, i32) {
        (self.left + x, self.top + y)
    }
}

/// `windows`, each where it stands on screen, laid in the order given — the
/// lowest first — into one picture of them all.
pub fn composite(windows: &[(Rect, Shot)]) -> Screen {
    let left = windows.iter().map(|(r, _)| r.x).min().unwrap_or(0);
    let top = windows.iter().map(|(r, _)| r.y).min().unwrap_or(0);
    let right = windows.iter().map(|(r, _)| r.x + r.w).max().unwrap_or(0);
    let bottom = windows.iter().map(|(r, _)| r.y + r.h).max().unwrap_or(0);
    let w = (right - left).max(0) as usize;
    let h = (bottom - top).max(0) as usize;
    let mut rgba = vec![0u8; w * h * 4];
    for (r, s) in windows {
        let (ox, oy) = ((r.x - left) as usize, (r.y - top) as usize);
        let cols = s.width.min(w - ox);
        for y in 0..s.height.min(h - oy) {
            let src = y * s.width * 4;
            let dst = ((oy + y) * w + ox) * 4;
            rgba[dst..dst + cols * 4].copy_from_slice(&s.rgba[src..src + cols * 4]);
        }
    }
    Screen {
        left,
        top,
        shot: Shot {
            width: w,
            height: h,
            rgba,
        },
    }
}

#[cfg(windows)]
mod windows_desktop {
    use std::sync::Once;

    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, RECT};
    use windows_sys::Win32::UI::HiDpi::{
        SetProcessDpiAwarenessContext, DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindowRect, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
    };

    use super::super::pixels::Rect;

    struct Listing {
        pid: u32,
        found: Vec<(HWND, Rect)>,
    }

    unsafe extern "system" fn each(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` is the `Listing` `windows_of` lent for the
        // enumeration; `hwnd` is a window it handed over.
        unsafe {
            let listing = &mut *(lparam as *mut Listing);
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let mut r: RECT = std::mem::zeroed();
            if pid == listing.pid
                && IsWindowVisible(hwnd) != 0
                && IsIconic(hwnd) == 0
                && GetWindowRect(hwnd, &mut r) != 0
                && r.right > r.left
                && r.bottom > r.top
            {
                listing.found.push((
                    hwnd,
                    Rect {
                        x: r.left,
                        y: r.top,
                        w: r.right - r.left,
                        h: r.bottom - r.top,
                    },
                ));
            }
        }
        1
    }

    static AWARE: Once = Once::new();

    /// This process told Windows it sees the screen in real pixels, once:
    /// unaware, it is given windows scaled down by the display's scaling,
    /// and a window drawn at that size is its top left alone. A process that
    /// said so already (the screens' windowing does) keeps what it said.
    pub fn real_pixels() {
        AWARE.call_once(|| {
            // SAFETY: a process-wide setting with no pointers; it fails,
            // harmlessly, when the process set it before.
            unsafe {
                SetProcessDpiAwarenessContext(DPI_AWARENESS_CONTEXT_PER_MONITOR_AWARE_V2);
            }
        });
    }

    /// Process `pid`'s visible windows, the topmost first, each with where
    /// it stands on screen.
    pub fn windows_of(pid: u32) -> Vec<(HWND, Rect)> {
        real_pixels();
        let mut listing = Listing {
            pid,
            found: Vec::new(),
        };
        // SAFETY: `each` reads `listing` only while `EnumWindows` runs.
        unsafe {
            EnumWindows(Some(each), &mut listing as *mut Listing as LPARAM);
        }
        listing.found
    }
}

#[cfg(windows)]
pub use windows_desktop::{real_pixels, windows_of};

/// rekordbox's windows as they show, if `exe` runs.
#[cfg(windows)]
pub fn capture(exe: &str) -> Result<Screen, String> {
    use super::super::process::id_of;
    use super::super::shot::picture;
    use super::session::present;
    let pid = id_of(exe).ok_or("rekordbox is not running")?;
    // A picture of a session not drawn is an old frame passed off as now.
    present()?;
    let mut drawn = Vec::new();
    for (hwnd, r) in windows_of(pid).into_iter().rev() {
        drawn.push((r, picture(hwnd)?));
    }
    if drawn.is_empty() {
        return Err("rekordbox shows no window: it may be minimised".into());
    }
    Ok(composite(&drawn))
}

/// The whole desktop as it shows, every monitor and every program's window:
/// for what stands in front of rekordbox.
#[cfg(windows)]
pub fn whole() -> Result<Screen, String> {
    use super::super::shot::desktop;
    use super::input::desk;
    use super::session::present;
    present()?;
    real_pixels();
    let d = desk();
    Ok(Screen {
        left: d.left,
        top: d.top,
        shot: desktop(Rect::new(d.left, d.top, d.width, d.height))?,
    })
}

/// rekordbox runs on Windows here: elsewhere there is no desktop of its.
#[cfg(not(windows))]
pub fn whole() -> Result<Screen, String> {
    Err("rekordbox is not running".into())
}

/// rekordbox runs on Windows here: elsewhere there is nothing to picture.
#[cfg(not(windows))]
pub fn capture(_exe: &str) -> Result<Screen, String> {
    Err("rekordbox is not running".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn flat(w: usize, h: usize, v: u8) -> Shot {
        Shot {
            width: w,
            height: h,
            rgba: [v, v, v, 255].repeat(w * h),
        }
    }

    /// **Windows lie where they stand, the later over the earlier**: a 4×3
    /// main window at (100, 50), a 2×2 menu over its right edge reaching past
    /// it; the picture spans both from the main window's corner.
    #[test]
    fn windows_lie_where_they_stand() {
        let s = composite(&[
            (Rect::new(100, 50, 4, 3), flat(4, 3, 1)),
            (Rect::new(103, 51, 2, 2), flat(2, 2, 9)),
        ]);
        let size = (s.left, s.top, s.shot.width, s.shot.height);
        assert_eq!(size, (100, 50, 5, 3));
        let v: Vec<u8> = s.shot.rgba.iter().step_by(4).copied().collect();
        assert_eq!(v, [1, 1, 1, 1, 0, 1, 1, 1, 9, 9, 1, 1, 1, 9, 9]);
        assert_eq!(s.on_screen(3, 1), (103, 51));
    }
}
