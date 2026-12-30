//! rekordbox's dialogs, seen from Windows' list of its windows (§6.4) with no
//! picture read: every visible window of rekordbox's beside its main one is a
//! dialog — an error, a sign-in, the preferences — except a tooltip, small
//! and untitled. The main window is the one titled "rekordbox", else the
//! largest. A dialog in front of the decks is what stops a click or a MIDI
//! move from taking, so the routines look here before and after acting.

use serde::Serialize;

use super::pixels::Rect;

/// One window of rekordbox's as Windows lists it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Shown {
    pub title: String,
    pub class: String,
    pub at: Rect,
    /// Whether it has a title bar with a cross. One without must not be asked
    /// to close: rekordbox took that of a notice of its own as its own, and
    /// quit (BlackWorld, 2026-12-23).
    pub cross: bool,
}

/// The main window's title.
pub const MAIN: &str = "rekordbox";
/// The title of the help bubble by a control the pointer rests on.
const BUBBLE: &str = "tooltip";
/// A window this small, untitled, is a tooltip or a drop shadow.
const TOOLTIP: i32 = 200;

/// The main window among `windows`: titled "rekordbox", else the largest.
pub fn main_of(windows: &[Shown]) -> Option<&Shown> {
    windows.iter().find(|w| w.title == MAIN).or_else(|| {
        windows
            .iter()
            .max_by_key(|w| i64::from(w.at.w) * i64::from(w.at.h))
    })
}

/// Whether it is one of the strips that draw a shadow round a bubble or a menu: untitled, no
/// cross, and thin one way however long it is the other.
fn is_shadow(w: &Shown) -> bool {
    w.title.is_empty() && !w.cross && w.at.w.min(w.at.h) < TOOLTIP
}

/// The dialogs among `windows`: each but the main one, the tooltips and their shadows.
pub fn dialogs(windows: &[Shown]) -> Vec<&Shown> {
    let main = main_of(windows);
    windows
        .iter()
        .filter(|w| Some(*w) != main)
        .filter(|w| w.title != BUBBLE)
        .filter(|w| !(w.title.is_empty() && w.at.w < TOOLTIP * 2 && w.at.h < TOOLTIP))
        .filter(|w| !is_shadow(w))
        .collect()
}

#[cfg(windows)]
mod windows_list {
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        GetClassNameW, GetWindowLongW, GetWindowTextW, GWL_STYLE, WS_CAPTION, WS_SYSMENU,
    };

    use super::super::super::process::id_of;
    use super::super::desktop::windows_of;
    use super::Shown;

    /// The style of a window with a title bar and its cross.
    const CROSSED: u32 = WS_CAPTION | WS_SYSMENU;

    /// rekordbox's visible windows, the topmost first, with their titles.
    pub fn shown(exe: &str) -> Result<Vec<Shown>, String> {
        let pid = id_of(exe).ok_or("rekordbox is not running")?;
        Ok(windows_of(pid)
            .into_iter()
            .map(|(hwnd, at)| {
                // SAFETY: a window found a moment ago, read into buffers sized
                // for the calls; one gone since reads as empty.
                let (title, class, style) = unsafe {
                    let mut t = [0u16; 256];
                    let tn = GetWindowTextW(hwnd, t.as_mut_ptr(), t.len() as i32).max(0) as usize;
                    let mut c = [0u16; 128];
                    let cn = GetClassNameW(hwnd, c.as_mut_ptr(), c.len() as i32).max(0) as usize;
                    (
                        String::from_utf16_lossy(&t[..tn]),
                        String::from_utf16_lossy(&c[..cn]),
                        GetWindowLongW(hwnd, GWL_STYLE) as u32,
                    )
                };
                Shown {
                    title,
                    class,
                    at,
                    cross: style & CROSSED == CROSSED,
                }
            })
            .collect())
    }
}

/// rekordbox's visible windows, the topmost first.
#[cfg(windows)]
pub use windows_list::shown;

/// rekordbox runs on Windows here: elsewhere it shows nothing.
#[cfg(not(windows))]
pub fn shown(_exe: &str) -> Result<Vec<Shown>, String> {
    Err("rekordbox is not running".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn w(title: &str, at: Rect) -> Shown {
        Shown {
            title: title.into(),
            class: "JUCE_1a233720b02".into(),
            at,
            cross: true,
        }
    }

    /// **The main window, its error dialog, and a tooltip left out**: as on
    /// WhiteWorld when rekordboxAgent failed.
    #[test]
    fn a_dialog_is_told_from_the_main_window_and_a_tooltip() {
        let all = [
            w("Error", Rect::new(800, 500, 866, 336)),
            w("", Rect::new(30, 850, 150, 30)),
            w("rekordbox", Rect::new(0, 0, 2575, 1388)),
        ];
        assert_eq!(main_of(&all).map(|m| m.title.as_str()), Some("rekordbox"));
        let d = dialogs(&all);
        assert_eq!(d.len(), 1);
        assert_eq!(d[0].title, "Error");
    }

    /// **A wide help bubble and its shadows are no dialog**: as on BlackWorld
    /// with the pointer left on CUE, 2026-12-30.
    #[test]
    fn a_wide_help_bubble_and_its_shadows_are_no_dialog() {
        let strip = |at| Shown {
            cross: false,
            ..w("", at)
        };
        let all = [
            w("rekordbox", Rect::new(0, 0, 2575, 1388)),
            w("tooltip", Rect::new(1386, 471, 882, 165)),
            strip(Rect::new(1386, 459, 882, 12)),
            strip(Rect::new(1374, 459, 12, 189)),
        ];
        assert!(dialogs(&all).is_empty());
    }

    /// **With no window titled rekordbox, the largest is the main one**: the
    /// splash, "welcom", alone is no dialog.
    #[test]
    fn the_largest_is_main_when_none_is_titled() {
        let all = [w("welcom", Rect::new(700, 400, 1054, 560))];
        assert_eq!(main_of(&all).map(|m| m.title.as_str()), Some("welcom"));
        assert!(dialogs(&all).is_empty());
        assert!(main_of(&[]).is_none());
    }

    /// **An untitled window too big for a tooltip is a dialog**.
    #[test]
    fn an_untitled_large_window_is_a_dialog() {
        let all = [
            w("rekordbox", Rect::new(0, 0, 2575, 1388)),
            w("", Rect::new(900, 400, 700, 500)),
        ];
        assert_eq!(dialogs(&all).len(), 1);
    }
}
