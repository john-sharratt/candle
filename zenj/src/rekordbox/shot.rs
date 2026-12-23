//! A picture of rekordbox as it is on BlackWorld's screen (`zenj_look`): its
//! main window drawn into a bitmap by the window itself (`PrintWindow` with
//! its full content, so a window behind another, or drawn by the GPU, is
//! still pictured whole), made no wider than asked, and written as a PNG.
//! It is taken in the console session `zenj` runs in, the one with the
//! desktop.

/// A picture, four bytes a pixel, red first, rows top to bottom.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Shot {
    pub width: usize,
    pub height: usize,
    pub rgba: Vec<u8>,
}

impl Shot {
    /// The picture no wider than `max_width`, each pixel of the smaller one
    /// the mean of the block of the larger it stands for.
    pub fn shrink(&self, max_width: usize) -> Shot {
        if self.width <= max_width || max_width == 0 {
            return self.clone();
        }
        let scale = self.width.div_ceil(max_width);
        let (w, h) = (self.width / scale, self.height / scale);
        let mut rgba = Vec::with_capacity(w * h * 4);
        for y in 0..h {
            for x in 0..w {
                let mut sum = [0u32; 4];
                for dy in 0..scale {
                    let row = (y * scale + dy) * self.width;
                    for dx in 0..scale {
                        let p = (row + x * scale + dx) * 4;
                        for (c, s) in sum.iter_mut().enumerate() {
                            *s += u32::from(self.rgba[p + c]);
                        }
                    }
                }
                let n = (scale * scale) as u32;
                rgba.extend(sum.iter().map(|s| ((s + n / 2) / n) as u8));
            }
        }
        Shot {
            width: w,
            height: h,
            rgba,
        }
    }

    /// The picture as a PNG file.
    pub fn png(&self) -> Result<Vec<u8>, String> {
        let mut out = Vec::new();
        {
            let mut e = png::Encoder::new(&mut out, self.width as u32, self.height as u32);
            e.set_color(png::ColorType::Rgba);
            e.set_depth(png::BitDepth::Eight);
            let mut w = e.write_header().map_err(|e| e.to_string())?;
            w.write_image_data(&self.rgba).map_err(|e| e.to_string())?;
        }
        Ok(out)
    }
}

/// From a bitmap's rows as Windows gives them, blue first: red first, the
/// alpha made opaque (a window's bitmap leaves it unset).
pub fn from_bgra(width: usize, height: usize, mut bgra: Vec<u8>) -> Shot {
    for p in bgra.as_chunks_mut::<4>().0 {
        p.swap(0, 2);
        p[3] = 255;
    }
    Shot {
        width,
        height,
        rgba: bgra,
    }
}

#[cfg(windows)]
mod windows {
    use std::mem::size_of;
    use std::ptr::null_mut;

    use windows_sys::Win32::Foundation::{BOOL, HWND, LPARAM, RECT};
    use windows_sys::Win32::Graphics::Gdi::{
        BitBlt, CreateCompatibleBitmap, CreateCompatibleDC, DeleteDC, DeleteObject, GetDC,
        GetDIBits, ReleaseDC, SelectObject, BITMAPINFO, BITMAPINFOHEADER, BI_RGB, CAPTUREBLT,
        DIB_RGB_COLORS, HDC, SRCCOPY,
    };
    use windows_sys::Win32::Storage::Xps::{PrintWindow, PRINT_WINDOW_FLAGS};
    use windows_sys::Win32::UI::WindowsAndMessaging::{
        EnumWindows, GetWindow, GetWindowRect, GetWindowThreadProcessId, IsIconic, IsWindowVisible,
        GW_OWNER,
    };

    use super::super::screen::pixels::Rect;
    use super::{from_bgra, Shot};

    /// `PW_RENDERFULLCONTENT`: what the GPU draws, too.
    const FULL_CONTENT: PRINT_WINDOW_FLAGS = 2;

    struct Finding {
        pid: u32,
        best: Option<(HWND, i64)>,
    }

    unsafe extern "system" fn each(hwnd: HWND, lparam: LPARAM) -> BOOL {
        // SAFETY: `lparam` is the `Finding` `main_window` lent for the
        // enumeration; `hwnd` is a window it handed over.
        unsafe {
            let finding = &mut *(lparam as *mut Finding);
            let mut pid = 0u32;
            GetWindowThreadProcessId(hwnd, &mut pid);
            let mut r: RECT = std::mem::zeroed();
            if pid == finding.pid
                && IsWindowVisible(hwnd) != 0
                && IsIconic(hwnd) == 0
                && GetWindow(hwnd, GW_OWNER).is_null()
                && GetWindowRect(hwnd, &mut r) != 0
            {
                let area = i64::from(r.right - r.left) * i64::from(r.bottom - r.top);
                if finding.best.is_none_or(|(_, a)| area > a) {
                    finding.best = Some((hwnd, area));
                }
            }
        }
        1
    }

    /// The largest visible top-level window of process `pid`: its main one.
    fn main_window(pid: u32) -> Option<HWND> {
        let mut finding = Finding { pid, best: None };
        // SAFETY: `each` reads `finding` only while `EnumWindows` runs.
        unsafe {
            EnumWindows(Some(each), &mut finding as *mut Finding as LPARAM);
        }
        finding.best.map(|(h, _)| h)
    }

    /// The main window of process `pid`, pictured.
    pub fn capture(pid: u32) -> Result<Shot, String> {
        super::super::screen::desktop::real_pixels();
        let hwnd = main_window(pid).ok_or("rekordbox shows no window: it may be minimised")?;
        picture(hwnd)
    }

    /// Window `hwnd`, drawn by itself into a bitmap and read.
    pub(crate) fn picture(hwnd: HWND) -> Result<Shot, String> {
        // SAFETY: the window's place is read into a live `RECT`.
        let r = unsafe {
            let mut r: RECT = std::mem::zeroed();
            match GetWindowRect(hwnd, &mut r) {
                0 => return Err("rekordbox's window has no size".into()),
                _ => r,
            }
        };
        drawn(r.right - r.left, r.bottom - r.top, |dc, _| {
            // SAFETY: `dc` holds the bitmap `drawn` made for the call.
            unsafe { PrintWindow(hwnd, dc, FULL_CONTENT) != 0 }
        })
    }

    /// The part of the desktop at `at` as it shows, whatever windows it
    /// shows.
    pub(crate) fn desktop(at: Rect) -> Result<Shot, String> {
        drawn(at.w, at.h, |dc, screen| {
            // SAFETY: `dc` holds the bitmap `drawn` made for the call, and
            // `screen` is the desktop's.
            unsafe {
                BitBlt(
                    dc,
                    0,
                    0,
                    at.w,
                    at.h,
                    screen,
                    at.x,
                    at.y,
                    SRCCOPY | CAPTUREBLT,
                ) != 0
            }
        })
    }

    /// A bitmap `w` by `h` that `draw` fills — given its context and the
    /// screen's — and read.
    fn drawn(w: i32, h: i32, draw: impl FnOnce(HDC, HDC) -> bool) -> Result<Shot, String> {
        if w <= 0 || h <= 0 {
            return Err("there is nothing of that size to picture".into());
        }
        // SAFETY: every GDI object made here is checked, selected out and
        // deleted before return; the buffer is sized for the bitmap read.
        unsafe {
            let screen = GetDC(null_mut());
            let dc = CreateCompatibleDC(screen);
            let bitmap = CreateCompatibleBitmap(screen, w, h);
            let old = SelectObject(dc, bitmap);
            let drawn = draw(dc, screen);
            let mut info: BITMAPINFO = std::mem::zeroed();
            info.bmiHeader = BITMAPINFOHEADER {
                biSize: size_of::<BITMAPINFOHEADER>() as u32,
                biWidth: w,
                // Negative: rows top to bottom.
                biHeight: -h,
                biPlanes: 1,
                biBitCount: 32,
                biCompression: BI_RGB,
                ..std::mem::zeroed()
            };
            let mut bgra = vec![0u8; w as usize * h as usize * 4];
            SelectObject(dc, old);
            let rows = GetDIBits(
                dc,
                bitmap,
                0,
                h as u32,
                bgra.as_mut_ptr().cast(),
                &mut info,
                DIB_RGB_COLORS,
            );
            DeleteObject(bitmap);
            DeleteDC(dc);
            ReleaseDC(null_mut(), screen);
            if !drawn {
                return Err("Windows would not draw it".into());
            }
            if rows != h {
                return Err(format!("{rows} of the picture's {h} rows were read"));
            }
            Ok(from_bgra(w as usize, h as usize, bgra))
        }
    }
}

#[cfg(windows)]
pub(crate) use windows::{desktop, picture};

/// rekordbox's main window, pictured, if `exe` runs.
#[cfg(windows)]
pub fn capture(exe: &str) -> Result<Shot, String> {
    let pid = super::process::id_of(exe).ok_or("rekordbox is not running")?;
    windows::capture(pid)
}

/// rekordbox runs on Windows here: elsewhere there is nothing to picture.
#[cfg(not(windows))]
pub fn capture(_exe: &str) -> Result<Shot, String> {
    Err("rekordbox is not running".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A picture shrinks by whole blocks, each pixel their mean**: 4×2 to
    /// 2×1, rounding to nearest.
    #[test]
    fn a_picture_shrinks_by_its_blocks() {
        let px = |v: u8| [v, v, v, 255];
        let rgba: Vec<u8> = [
            px(0),
            px(10),
            px(100),
            px(200),
            px(1),
            px(2),
            px(100),
            px(201),
        ]
        .concat();
        let s = Shot {
            width: 4,
            height: 2,
            rgba,
        };
        let small = s.shrink(2);
        assert_eq!((small.width, small.height), (2, 1));
        assert_eq!(small.rgba, [3, 3, 3, 255, 150, 150, 150, 255]);
        assert_eq!(s.shrink(4), s);
    }

    /// **A Windows bitmap reads red first and opaque**.
    #[test]
    fn a_windows_bitmap_reads_red_first() {
        let s = from_bgra(1, 1, vec![1, 2, 3, 0]);
        assert_eq!(s.rgba, [3, 2, 1, 255]);
    }

    /// **The PNG is a PNG of that size**: its signature, then its header's
    /// width and height.
    #[test]
    fn the_picture_is_written_as_png() {
        let s = from_bgra(3, 2, vec![0; 24]);
        let png = s.png().unwrap();
        assert_eq!(&png[..8], b"\x89PNG\r\n\x1a\n");
        assert_eq!(&png[12..16], b"IHDR");
        assert_eq!(&png[16..20], &3u32.to_be_bytes());
        assert_eq!(&png[20..24], &2u32.to_be_bytes());
    }
}
