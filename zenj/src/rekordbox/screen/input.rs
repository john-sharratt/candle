//! rekordbox clicked, scrolled and typed into as a person would (§6.4), by
//! messages posted to its window under the point — the mouse pointer on the
//! screen is not moved and the window need not be in front, so the machine's
//! own user is not disturbed. Points are the screen's (`desktop::Screen`).

use serde::{Deserialize, Serialize};

/// A key that is not text.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Key {
    Enter,
    Escape,
    Backspace,
    Tab,
    Up,
    Down,
    Left,
    Right,
    Home,
    End,
    Delete,
}

impl Key {
    /// Its Windows virtual-key code.
    pub fn code(self) -> u16 {
        match self {
            Key::Enter => 0x0D,
            Key::Escape => 0x1B,
            Key::Backspace => 0x08,
            Key::Tab => 0x09,
            Key::Up => 0x26,
            Key::Down => 0x28,
            Key::Left => 0x25,
            Key::Right => 0x27,
            Key::Home => 0x24,
            Key::End => 0x23,
            Key::Delete => 0x2E,
        }
    }
}

/// A point packed as a mouse message carries it: x low, y high, each 16 bits.
pub fn point_lparam(x: i32, y: i32) -> isize {
    ((x as u16 as u32) | ((y as u16 as u32) << 16)) as i32 as isize
}

/// A key message's flags: repeat 1, the key's scan code, and for a release
/// the previous-state and transition bits.
pub fn key_lparam(scan: u32, up: bool) -> isize {
    let mut l = 1 | (scan << 16);
    if up {
        l |= 0xC000_0000;
    }
    l as i32 as isize
}

#[cfg(windows)]
mod windows_input {
    use windows_sys::Win32::Foundation::{HWND, POINT};
    use windows_sys::Win32::Graphics::Gdi::ScreenToClient;
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{MapVirtualKeyW, MAPVK_VK_TO_VSC};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        ChildWindowFromPointEx, PostMessageW, CWP_SKIPINVISIBLE, WM_CHAR, WM_KEYDOWN, WM_KEYUP,
        WM_LBUTTONDBLCLK, WM_LBUTTONDOWN, WM_LBUTTONUP, WM_MOUSEMOVE, WM_MOUSEWHEEL,
    };

    use super::super::super::process::id_of;
    use super::super::desktop::windows_of;
    use super::{key_lparam, point_lparam, Key};

    /// One wheel notch.
    const NOTCH: i32 = 120;
    /// A mouse message's flag: the left button is down.
    const MK_LBUTTON: u32 = 0x0001;

    /// The window of `exe` under screen point (`x`, `y`) — the topmost of its
    /// windows there, then its deepest visible child — and the point in it.
    fn under(exe: &str, x: i32, y: i32) -> Result<(HWND, i32, i32), String> {
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        let (top, _) = windows_of(pid)
            .into_iter()
            .find(|(_, r)| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
            .ok_or_else(|| format!("no rekordbox window at {x},{y}"))?;
        let mut hwnd = top;
        // SAFETY: the windows are rekordbox's, found a moment ago; a window
        // gone since makes the calls fail, not misbehave.
        unsafe {
            loop {
                let mut p = POINT { x, y };
                ScreenToClient(hwnd, &mut p);
                let child = ChildWindowFromPointEx(hwnd, p, CWP_SKIPINVISIBLE);
                if child.is_null() || child == hwnd {
                    return Ok((hwnd, p.x, p.y));
                }
                hwnd = child;
            }
        }
    }

    fn post(hwnd: HWND, msg: u32, w: usize, l: isize) -> Result<(), String> {
        // SAFETY: posting copies the message; the window may be gone, which
        // fails the call.
        match unsafe { PostMessageW(hwnd, msg, w, l) } {
            0 => Err("rekordbox's window would not take the message".into()),
            _ => Ok(()),
        }
    }

    /// A left click at screen point (`x`, `y`) — twice over for `double`.
    pub fn click(exe: &str, x: i32, y: i32, double: bool) -> Result<(), String> {
        let (hwnd, cx, cy) = under(exe, x, y)?;
        let at = point_lparam(cx, cy);
        post(hwnd, WM_MOUSEMOVE, 0, at)?;
        post(hwnd, WM_LBUTTONDOWN, MK_LBUTTON as usize, at)?;
        post(hwnd, WM_LBUTTONUP, 0, at)?;
        if double {
            post(hwnd, WM_LBUTTONDBLCLK, MK_LBUTTON as usize, at)?;
            post(hwnd, WM_LBUTTONUP, 0, at)?;
        }
        Ok(())
    }

    /// The wheel turned `notches` at screen point (`x`, `y`): up when
    /// positive.
    pub fn wheel(exe: &str, x: i32, y: i32, notches: i32) -> Result<(), String> {
        let (hwnd, cx, cy) = under(exe, x, y)?;
        post(hwnd, WM_MOUSEMOVE, 0, point_lparam(cx, cy))?;
        let delta = (notches * NOTCH) as i16 as u16 as usize;
        // The wheel's point is the screen's.
        post(hwnd, WM_MOUSEWHEEL, delta << 16, point_lparam(x, y))
    }

    /// `text` typed into the window at screen point (`x`, `y`), where the
    /// field clicked holds the keyboard.
    pub fn type_text(exe: &str, x: i32, y: i32, text: &str) -> Result<(), String> {
        let (hwnd, _, _) = under(exe, x, y)?;
        for unit in text.encode_utf16() {
            post(hwnd, WM_CHAR, unit as usize, 1)?;
        }
        Ok(())
    }

    /// `key` pressed and let go in the window at screen point (`x`, `y`).
    pub fn press(exe: &str, x: i32, y: i32, key: Key) -> Result<(), String> {
        let (hwnd, _, _) = under(exe, x, y)?;
        let code = key.code();
        // SAFETY: a table lookup with no pointers.
        let scan = unsafe { MapVirtualKeyW(u32::from(code), MAPVK_VK_TO_VSC) };
        post(hwnd, WM_KEYDOWN, code as usize, key_lparam(scan, false))?;
        if key == Key::Enter {
            post(hwnd, WM_CHAR, 0x0D, key_lparam(scan, false))?;
        }
        post(hwnd, WM_KEYUP, code as usize, key_lparam(scan, true))
    }
}

#[cfg(windows)]
pub use windows_input::{click, press, type_text, wheel};

#[cfg(not(windows))]
pub fn click(_exe: &str, _x: i32, _y: i32, _double: bool) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn wheel(_exe: &str, _x: i32, _y: i32, _notches: i32) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn type_text(_exe: &str, _x: i32, _y: i32, _text: &str) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn press(_exe: &str, _x: i32, _y: i32, _key: Key) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A point packs x low and y high, negatives in their 16 bits**.
    #[test]
    fn a_point_packs_x_low_y_high() {
        assert_eq!(point_lparam(10, 20), 0x0014_000A);
        assert_eq!(point_lparam(-1, 2) as u32, 0x0002_FFFF);
    }

    /// **A key's message carries its scan code, a release its two high bits**.
    #[test]
    fn a_key_message_carries_its_scan_code() {
        assert_eq!(key_lparam(0x1C, false), 0x001C_0001);
        assert_eq!(key_lparam(0x1C, true) as u32, 0xC01C_0001);
    }

    #[test]
    fn keys_are_their_virtual_codes() {
        assert_eq!(Key::Enter.code(), 0x0D);
        assert_eq!(Key::Down.code(), 0x28);
    }
}
