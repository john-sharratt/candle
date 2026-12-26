//! Where a screen's window stands: the whole of its monitor, or the right half
//! of it, rekordbox having the left (`beside_decks`,
//! [`crate::rekordbox::screen::stand`]), above the taskbar — a window that
//! shares its monitor is not in front of the taskbar, which would cover ZenJ's
//! lines at the foot of it.

/// A window's place on the desktop, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

/// The left half of `work`, the part of a monitor no taskbar covers, and the
/// right.
pub fn halves(work: Place) -> (Place, Place) {
    let left = Place {
        w: work.w / 2,
        ..work
    };
    let right = Place {
        x: work.x + left.w as i32,
        w: work.w - left.w,
        ..work
    };
    (left, right)
}

/// The part of the monitor at `monitor` no taskbar covers; the whole of it when
/// Windows does not say.
#[cfg(windows)]
pub fn work(monitor: Place) -> Place {
    use std::mem::size_of;

    use windows_sys::Win32::Foundation::POINT;
    use windows_sys::Win32::Graphics::Gdi::{
        GetMonitorInfoW, MonitorFromPoint, MONITORINFO, MONITOR_DEFAULTTONEAREST,
    };

    let at = POINT {
        x: monitor.x + monitor.w as i32 / 2,
        y: monitor.y + monitor.h as i32 / 2,
    };
    // SAFETY: the struct is zeroed plain data with its size set, as the call
    // asks, and lives through it.
    let (ok, r) = unsafe {
        let mut info: MONITORINFO = std::mem::zeroed();
        info.cbSize = size_of::<MONITORINFO>() as u32;
        let ok = GetMonitorInfoW(MonitorFromPoint(at, MONITOR_DEFAULTTONEAREST), &mut info);
        (ok, info.rcWork)
    };
    match ok != 0 && r.right > r.left && r.bottom > r.top {
        true => Place {
            x: r.left,
            y: r.top,
            w: (r.right - r.left) as u32,
            h: (r.bottom - r.top) as u32,
        },
        false => monitor,
    }
}

#[cfg(not(windows))]
pub fn work(monitor: Place) -> Place {
    monitor
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(x: i32, y: i32, w: u32, h: u32) -> Place {
        Place { x, y, w, h }
    }

    /// **The decks and the visuals have half each, above the taskbar**: on
    /// BlackWorld's one monitor, 5120 × 1440 with 60 of taskbar; and on one
    /// left of the first, its taskbar at its left, an odd pixel the visuals'.
    #[test]
    fn the_decks_and_the_visuals_have_half_each() {
        assert_eq!(
            halves(at(0, 0, 5120, 1380)),
            (at(0, 0, 2560, 1380), at(2560, 0, 2560, 1380))
        );
        assert_eq!(
            halves(at(-1861, 0, 1861, 1080)),
            (at(-1861, 0, 930, 1080), at(-931, 0, 931, 1080))
        );
    }
}
