//! rekordbox clicked, scrolled and typed into as a person would (§6.4), by
//! real input (`SendInput`): rekordbox's windows act only on input that
//! comes through Windows' input queue — a mouse message posted to one is
//! taken and does nothing. So the pointer is moved to the point and rests
//! there, the button is pressed and let go, and the pointer stays until
//! rekordbox has handled the click — it asks where the pointer is as it does,
//! so a pointer already gone home clicks there — then goes back; a key
//! goes to rekordbox once a click has given it the keyboard. Real input lands
//! on whatever window shows at the point, so rekordbox is brought to the front
//! first, what still covers it there is cleared ([`super::cover`]), and a
//! point covered after that is refused.
//! Points are the screen's (`desktop::Screen`).

use serde::{Deserialize, Serialize};

#[cfg(not(windows))]
use super::cover::Cover;
use super::pixels::Rect;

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

/// The desktop all monitors make together: its left, top, width and height.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Desk {
    pub left: i32,
    pub top: i32,
    pub width: i32,
    pub height: i32,
}

/// Screen point (`x`, `y`) as absolute input names it: `0..=65535` across
/// the whole desktop each way.
pub fn absolute(x: i32, y: i32, d: Desk) -> (i32, i32) {
    let scale = |v: i32, from: i32, size: i32| {
        let span = i64::from((size - 1).max(1));
        ((i64::from(v - from) * 65535 + span / 2) / span) as i32
    };
    (scale(x, d.left, d.width), scale(y, d.top, d.height))
}

/// Where a window is to stand for what is drawn of it to be at `to`: standing
/// at `at` it is drawn at `drawn`, and its border is the difference.
#[cfg(any(windows, test))]
fn with_border(at: Rect, drawn: Rect, to: Rect) -> Rect {
    Rect {
        x: to.x + at.x - drawn.x,
        y: to.y + at.y - drawn.y,
        w: to.w + at.w - drawn.w,
        h: to.h + at.h - drawn.h,
    }
}

#[cfg(windows)]
mod windows_input {
    use std::mem::size_of;
    use std::process::id;
    use std::ptr::null_mut;
    use std::thread;
    use std::time::{Duration, Instant};

    use windows_sys::Win32::Foundation::{HWND, POINT, RECT};
    use windows_sys::Win32::Graphics::Dwm::{DwmGetWindowAttribute, DWMWA_EXTENDED_FRAME_BOUNDS};
    use windows_sys::Win32::System::Threading::{AttachThreadInput, GetCurrentThreadId};
    use windows_sys::Win32::UI::Input::KeyboardAndMouse::{
        SendInput, INPUT, INPUT_0, INPUT_KEYBOARD, INPUT_MOUSE, KEYBDINPUT, KEYEVENTF_KEYUP,
        KEYEVENTF_UNICODE, MOUSEEVENTF_ABSOLUTE, MOUSEEVENTF_LEFTDOWN, MOUSEEVENTF_LEFTUP,
        MOUSEEVENTF_MOVE, MOUSEEVENTF_VIRTUALDESK, MOUSEEVENTF_WHEEL, MOUSEINPUT,
    };
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        BringWindowToTop, GetCursorPos, GetForegroundWindow, GetSystemMetrics, GetWindowTextW,
        GetWindowThreadProcessId, IsIconic, IsZoomed, PostMessageW, SetForegroundWindow,
        SetWindowPos, ShowWindow, HWND_NOTOPMOST, HWND_TOPMOST, SM_CXVIRTUALSCREEN,
        SM_CYVIRTUALSCREEN, SM_XVIRTUALSCREEN, SM_YVIRTUALSCREEN, SWP_NOACTIVATE, SWP_NOMOVE,
        SWP_NOSIZE, SWP_NOZORDER, SW_RESTORE, WM_CLOSE,
    };

    use super::super::super::process::id_of;
    use super::super::cover::{at as at_point, uncover, way, Cover, Way};
    use super::super::desktop::windows_of;
    use super::super::pixels::Rect;
    use super::super::session::present;
    use super::{absolute, with_border, Desk, Key};

    /// One wheel notch.
    const NOTCH: i32 = 120;

    /// The desktop of this session's monitors.
    pub fn desk() -> Desk {
        // SAFETY: metrics queries with no pointers.
        unsafe {
            Desk {
                left: GetSystemMetrics(SM_XVIRTUALSCREEN),
                top: GetSystemMetrics(SM_YVIRTUALSCREEN),
                width: GetSystemMetrics(SM_CXVIRTUALSCREEN),
                height: GetSystemMetrics(SM_CYVIRTUALSCREEN),
            }
        }
    }

    /// How long rekordbox is given to come to the front.
    const RAISED_WITHIN: Duration = Duration::from_millis(600);
    /// The most windows cleared from over one point.
    const COVERS: usize = 6;

    /// `exe`'s window at screen point (`x`, `y`) brought to the front, as a
    /// click on its taskbar button would, and what shows there checked: a
    /// window in the background is not let take the front by itself, so the
    /// foreground window's input is joined for the moment it takes.
    fn raise(exe: &str, x: i32, y: i32) -> Result<(), String> {
        if shows(exe, x, y).is_ok() {
            return Ok(());
        }
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        let (hwnd, _) = windows_of(pid)
            .into_iter()
            .find(|(_, r)| x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h)
            .ok_or_else(|| format!("no rekordbox window at {x},{y}"))?;
        for _ in 0..COVERS {
            front(hwnd);
            let start = Instant::now();
            while start.elapsed() < RAISED_WITHIN {
                if shows(exe, x, y).is_ok() {
                    return Ok(());
                }
                thread::sleep(Duration::from_millis(30));
            }
            uncover(exe, x, y)?;
        }
        front(hwnd);
        shows(exe, x, y)
    }

    /// `hwnd` brought to the front, restored if minimised, and given the
    /// keyboard. Windows may refuse a background process the foreground, and
    /// then leaves the window where it lay — under ZenJ's own full-screen
    /// window, on BlackWorld — so it is first put above every other by its
    /// place in the stack, which needs no leave: among the windows kept on
    /// top, and at once back among the rest, at their head.
    pub(crate) fn front(hwnd: HWND) {
        // SAFETY: a window found a moment ago, and the foreground window's
        // thread; each call fails, harmlessly, on a window gone since. The
        // input joined is let go before return.
        unsafe {
            if IsIconic(hwnd) != 0 {
                ShowWindow(hwnd, SW_RESTORE);
            }
            for place in [HWND_TOPMOST, HWND_NOTOPMOST] {
                let as_it_is = SWP_NOMOVE | SWP_NOSIZE | SWP_NOACTIVATE;
                SetWindowPos(hwnd, place, 0, 0, 0, 0, as_it_is);
            }
            let front = GetWindowThreadProcessId(GetForegroundWindow(), null_mut());
            let me = GetCurrentThreadId();
            let joined = front != 0 && front != me && AttachThreadInput(me, front, 1) != 0;
            BringWindowToTop(hwnd);
            SetForegroundWindow(hwnd);
            if joined {
                AttachThreadInput(me, front, 0);
            }
        }
    }

    /// That `exe`'s window is what shows at screen point (`x`, `y`).
    fn shows(exe: &str, x: i32, y: i32) -> Result<(), String> {
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        let c = at_point(x, y);
        match c.pid == pid {
            true => Ok(()),
            false => Err(format!(
                "{x},{y} shows another window than rekordbox's — {}: rekordbox is covered there",
                c.said()
            )),
        }
    }

    /// Escape pressed, to whatever window holds the keyboard.
    pub(crate) fn escape() -> Result<(), String> {
        let k = Key::Escape.code();
        send(&[key(k, 0, 0), key(k, 0, KEYEVENTF_KEYUP)])
    }

    /// Escape pressed in the window `title` of `exe`'s, brought to the front
    /// and not clicked: a click in its middle would press what lies there.
    /// Not pressed when Windows gives that window no keyboard: another would
    /// take it.
    pub fn escape_in(exe: &str, title: &str, at: Rect) -> Result<(), String> {
        let hwnd = window(exe, title, at)?;
        front(hwnd);
        // SAFETY: a query with no pointers.
        match unsafe { GetForegroundWindow() } == hwnd {
            true => escape(),
            false => Ok(()),
        }
    }

    /// The window `title` of `exe`'s asked to close, as the cross in its
    /// title bar asks it.
    pub fn close(exe: &str, title: &str, at: Rect) -> Result<(), String> {
        let hwnd = window(exe, title, at)?;
        // SAFETY: a message posted to a window found a moment ago.
        match unsafe { PostMessageW(hwnd, WM_CLOSE, 0, 0) } {
            0 => Err(format!("\"{title}\" could not be asked to close")),
            _ => Ok(()),
        }
    }

    /// What is seen of the window `title` of `exe`'s, standing at `at`: a
    /// window with Windows' own title bar has a border round it to be dragged
    /// by, which is not drawn.
    pub fn drawn_at(exe: &str, title: &str, at: Rect) -> Result<Rect, String> {
        let hwnd = window(exe, title, at)?;
        // SAFETY: the bounds are read into a live `RECT` of the size given.
        let (failed, r) = unsafe {
            let mut r: RECT = std::mem::zeroed();
            let failed = DwmGetWindowAttribute(
                hwnd,
                DWMWA_EXTENDED_FRAME_BOUNDS as u32,
                (&mut r as *mut RECT).cast(),
                size_of::<RECT>() as u32,
            );
            (failed, r)
        };
        match failed {
            0 => Ok(Rect::new(r.left, r.top, r.right - r.left, r.bottom - r.top)),
            e => Err(format!(
                "\"{title}\" does not say where it is drawn: {e:#x}"
            )),
        }
    }

    /// The window `title` of `exe`'s, standing at `at`, stood so that what is
    /// drawn of it, now at `drawn`, is at `to`: out of full size first, since a
    /// window at full size keeps its place.
    pub fn stand_at(exe: &str, title: &str, at: Rect, drawn: Rect, to: Rect) -> Result<(), String> {
        let hwnd = window(exe, title, at)?;
        let r = with_border(at, drawn, to);
        // SAFETY: a window found a moment ago; each call fails, harmlessly, on
        // one gone since.
        let moved = unsafe {
            if IsZoomed(hwnd) != 0 {
                ShowWindow(hwnd, SW_RESTORE);
            }
            let quietly = SWP_NOZORDER | SWP_NOACTIVATE;
            SetWindowPos(hwnd, null_mut(), r.x, r.y, r.w, r.h, quietly)
        };
        match moved {
            0 => Err(format!("\"{title}\" could not be moved")),
            _ => Ok(()),
        }
    }

    /// `exe`'s visible window titled `title` standing at `at`.
    fn window(exe: &str, title: &str, at: Rect) -> Result<HWND, String> {
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        windows_of(pid)
            .into_iter()
            .find(|(h, r)| {
                let mut t = [0u16; 256];
                // SAFETY: the title read into a buffer sized for the call.
                let n = unsafe { GetWindowTextW(*h, t.as_mut_ptr(), t.len() as i32) }.max(0);
                *r == at && String::from_utf16_lossy(&t[..n as usize]) == title
            })
            .map(|(h, _)| h)
            .ok_or_else(|| format!("rekordbox's window \"{title}\" has gone"))
    }

    /// A left click at screen point (`x`, `y`) on whatever window shows
    /// there, for one in front of rekordbox that a look at the desktop
    /// showed — never one a person must answer ([`super::super::cover`]).
    pub fn click_desktop(x: i32, y: i32) -> Result<Cover, String> {
        let c = at_point(x, y);
        if let Way::Leave(why) = way(&c, id()) {
            return Err(format!("{} is not clicked: {why}", c.said()));
        }
        let press = [
            mouse(0, 0, 0, MOUSEEVENTF_LEFTDOWN),
            mouse(0, 0, 0, MOUSEEVENTF_LEFTUP),
        ];
        at(x, y, &press, HELD)?;
        Ok(c)
    }

    fn mouse(dx: i32, dy: i32, data: i32, flags: u32) -> INPUT {
        INPUT {
            r#type: INPUT_MOUSE,
            Anonymous: INPUT_0 {
                mi: MOUSEINPUT {
                    dx,
                    dy,
                    // A wheel turned down is a negative delta, in its bits.
                    mouseData: data as u32,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn key(vk: u16, unit: u16, flags: u32) -> INPUT {
        INPUT {
            r#type: INPUT_KEYBOARD,
            Anonymous: INPUT_0 {
                ki: KEYBDINPUT {
                    wVk: vk,
                    wScan: unit,
                    dwFlags: flags,
                    time: 0,
                    dwExtraInfo: 0,
                },
            },
        }
    }

    fn send(inputs: &[INPUT]) -> Result<(), String> {
        present()?;
        // SAFETY: `inputs` is a live slice of fully made `INPUT`s.
        let (n, size) = (inputs.len() as u32, size_of::<INPUT>() as i32);
        let sent = unsafe { SendInput(n, inputs.as_ptr(), size) };
        match sent as usize == inputs.len() {
            true => Ok(()),
            false => Err("Windows took the input only in part: is the desktop locked?".into()),
        }
    }

    /// How long the pointer rests at the point before the button, so
    /// rekordbox sees it arrive.
    const SETTLE: Duration = Duration::from_millis(60);
    /// How long the button is held.
    const HELD: Duration = Duration::from_millis(40);
    /// How long the pointer stays after the button: rekordbox asks where the
    /// pointer is as it handles a click, so it stays until it has.
    const HANDLED: Duration = Duration::from_millis(120);

    /// The pointer moved to screen point (`x`, `y`), each of `steps` done
    /// there in turn with `gap` between, and the pointer back where it was.
    fn at(x: i32, y: i32, steps: &[INPUT], gap: Duration) -> Result<(), String> {
        let mut was = POINT { x: 0, y: 0 };
        // SAFETY: writes the pointer's position into `was`.
        unsafe { GetCursorPos(&mut was) };
        let d = desk();
        let place = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK;
        let (ax, ay) = absolute(x, y, d);
        let (bx, by) = absolute(was.x, was.y, d);
        send(&[mouse(ax, ay, 0, place)])?;
        thread::sleep(SETTLE);
        let mut done = Ok(());
        for (i, s) in steps.iter().enumerate() {
            if i > 0 {
                thread::sleep(gap);
            }
            done = send(std::slice::from_ref(s));
            if done.is_err() {
                break;
            }
        }
        thread::sleep(HANDLED);
        send(&[mouse(bx, by, 0, place)])?;
        done
    }

    /// A left click at screen point (`x`, `y`) — twice over for `double`.
    pub fn click(exe: &str, x: i32, y: i32, double: bool) -> Result<(), String> {
        raise(exe, x, y)?;
        let press = [
            mouse(0, 0, 0, MOUSEEVENTF_LEFTDOWN),
            mouse(0, 0, 0, MOUSEEVENTF_LEFTUP),
        ];
        let presses = match double {
            true => [press, press].concat(),
            false => press.to_vec(),
        };
        at(x, y, &presses, HELD)
    }

    /// The wheel turned `notches` at screen point (`x`, `y`): up when
    /// positive.
    pub fn wheel(exe: &str, x: i32, y: i32, notches: i32) -> Result<(), String> {
        raise(exe, x, y)?;
        let turn = [mouse(0, 0, notches * NOTCH, MOUSEEVENTF_WHEEL)];
        at(x, y, &turn, HELD)
    }

    /// The keys that type `text`.
    fn typed(text: &str) -> Vec<INPUT> {
        text.encode_utf16()
            .flat_map(|u| {
                [
                    key(0, u, KEYEVENTF_UNICODE),
                    key(0, u, KEYEVENTF_UNICODE | KEYEVENTF_KEYUP),
                ]
            })
            .collect()
    }

    /// `text` typed into the field at screen point (`x`, `y`), clicked first
    /// so it holds the keyboard.
    pub fn type_text(exe: &str, x: i32, y: i32, text: &str) -> Result<(), String> {
        click(exe, x, y, false)?;
        send(&typed(text))
    }

    /// The most letters a field holds that are taken out before it is typed
    /// into.
    const HELD_MOST: usize = 250;

    /// `k` pressed and let go.
    fn tapped(k: Key) -> [INPUT; 2] {
        [key(k.code(), 0, 0), key(k.code(), 0, KEYEVENTF_KEYUP)]
    }

    /// What the field at screen point (`x`, `y`) holds replaced by `text`,
    /// and Enter pressed. It is emptied from its end: Ctrl+A is
    /// rekordbox's own and takes the keyboard from the field (BlackWorld,
    /// 2026-12-24).
    pub fn enter_text(exe: &str, x: i32, y: i32, text: &str) -> Result<(), String> {
        click(exe, x, y, false)?;
        send(&tapped(Key::End))?;
        send(&tapped(Key::Backspace).repeat(HELD_MOST))?;
        thread::sleep(HANDLED);
        send(&typed(text))?;
        thread::sleep(HANDLED);
        send(&tapped(Key::Enter))
    }

    /// `k` pressed and let go in rekordbox, at screen point (`x`, `y`)
    /// clicked first so it holds the keyboard.
    pub fn press(exe: &str, x: i32, y: i32, k: Key) -> Result<(), String> {
        click(exe, x, y, false)?;
        send(&tapped(k))
    }
}

#[cfg(windows)]
pub use windows_input::{
    click, click_desktop, close, desk, drawn_at, enter_text, escape_in, press, stand_at, type_text,
    wheel,
};
#[cfg(windows)]
pub(crate) use windows_input::{escape, front};

#[cfg(not(windows))]
pub fn click_desktop(_x: i32, _y: i32) -> Result<Cover, String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn close(_exe: &str, _title: &str, _at: Rect) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn drawn_at(_exe: &str, _title: &str, _at: Rect) -> Result<Rect, String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn stand_at(
    _exe: &str,
    _title: &str,
    _at: Rect,
    _drawn: Rect,
    _to: Rect,
) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn escape_in(_exe: &str, _title: &str, _at: Rect) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn click(_exe: &str, _x: i32, _y: i32, _double: bool) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn wheel(_exe: &str, _x: i32, _y: i32, _notches: i32) -> Result<(), String> {
    Err("rekordbox is not running".into())
}

#[cfg(not(windows))]
pub fn enter_text(_exe: &str, _x: i32, _y: i32, _text: &str) -> Result<(), String> {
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

    /// **A point is placed across the whole desktop in 0..=65535**: the
    /// corners of a 2560×1440 screen, its middle, and a second monitor to
    /// the left of it.
    #[test]
    fn a_point_is_placed_across_the_desktop() {
        let one = Desk {
            left: 0,
            top: 0,
            width: 2560,
            height: 1440,
        };
        assert_eq!(absolute(0, 0, one), (0, 0));
        assert_eq!(absolute(2559, 1439, one), (65535, 65535));
        assert_eq!(absolute(1280, 720, one), (32780, 32790));
        let two = Desk {
            left: -1920,
            top: 0,
            width: 4480,
            height: 1440,
        };
        assert_eq!(absolute(-1920, 0, two), (0, 0));
        assert_eq!(absolute(0, 0, two).0, 28093);
    }

    /// **A window's undrawn border hangs over the edges of its place**, so what
    /// is seen of it fills the place; one with no border stands on it.
    #[test]
    fn a_border_hangs_over_the_place() {
        let half = Rect::new(0, 0, 2560, 1380);
        let at = Rect::new(100, 50, 1000, 800);
        let drawn = Rect::new(108, 50, 984, 792);
        assert_eq!(with_border(at, drawn, half), Rect::new(-8, 0, 2576, 1388));
        assert_eq!(with_border(at, at, half), half);
    }

    #[test]
    fn keys_are_their_virtual_codes() {
        assert_eq!(Key::Enter.code(), 0x0D);
        assert_eq!(Key::Down.code(), 0x28);
    }
}
