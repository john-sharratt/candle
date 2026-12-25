//! Where a screen's window stands: the whole of its monitor, or what is right
//! of the pixels kept clear for rekordbox (`clear_left`), above the taskbar —
//! a window that shares its monitor is not in front of the taskbar, which
//! would cover ZenJ's lines at the foot of it.

/// A window's place on the desktop, in pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Place {
    pub x: i32,
    pub y: i32,
    pub w: u32,
    pub h: u32,
}

/// The least a window beside the decks is wide.
const NARROWEST: u32 = 320;

/// Right of `clear_left` pixels of the monitor at `monitor`, within `work`, the
/// part of it no taskbar covers; none for the whole monitor, which is also what
/// a window gets when too little would be left.
pub fn beside(monitor: Place, work: Place, clear_left: u32) -> Option<Place> {
    if clear_left == 0 {
        return None;
    }
    let left = (monitor.x + clear_left as i32).max(work.x);
    let w = u32::try_from(work.x + work.w as i32 - left).ok()?;
    (w >= NARROWEST).then_some(Place {
        x: left,
        y: work.y,
        w,
        h: work.h,
    })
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

    /// **The visuals stand right of the decks and above the taskbar**: on
    /// BlackWorld's one monitor, 5120 × 1440 with 60 of taskbar, rekordbox's
    /// 1828 kept clear.
    #[test]
    fn the_visuals_stand_beside_the_decks() {
        let (m, work) = (at(0, 0, 5120, 1440), at(0, 0, 5120, 1380));
        assert_eq!(beside(m, work, 1828), Some(at(1828, 0, 3292, 1380)));
        assert_eq!(beside(m, work, 0), None, "the whole monitor");
        assert_eq!(beside(m, work, 5000), None, "too little left");
        assert_eq!(beside(m, work, 9000), None);
    }

    /// A monitor left of the first, its taskbar at its left.
    #[test]
    fn a_monitor_left_of_the_first_counts_from_its_own_left() {
        let (m, work) = (at(-1920, 0, 1920, 1080), at(-1860, 0, 1860, 1080));
        assert_eq!(beside(m, work, 1000), Some(at(-920, 0, 920, 1080)));
        assert_eq!(beside(m, work, 10), Some(at(-1860, 0, 1860, 1080)));
    }
}
