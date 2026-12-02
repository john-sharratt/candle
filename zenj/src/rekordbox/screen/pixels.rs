//! The picture operations the screen needs (§6.4): a part of a picture cut
//! out, a picture made larger for reading, its brightness alone, and a
//! reference picture read from its PNG.

use super::super::shot::Shot;

/// A rectangle of a picture, in its pixels.
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Rect {
    pub x: i32,
    pub y: i32,
    pub w: i32,
    pub h: i32,
}

impl Rect {
    pub const fn new(x: i32, y: i32, w: i32, h: i32) -> Rect {
        Rect { x, y, w, h }
    }

    /// The rectangle's middle.
    pub fn centre(&self) -> (i32, i32) {
        (self.x + self.w / 2, self.y + self.h / 2)
    }

    /// The part of `self` inside a picture `width` by `height`.
    pub fn within(&self, width: usize, height: usize) -> Rect {
        let x0 = self.x.clamp(0, width as i32);
        let y0 = self.y.clamp(0, height as i32);
        let x1 = (self.x + self.w).clamp(x0, width as i32);
        let y1 = (self.y + self.h).clamp(y0, height as i32);
        Rect {
            x: x0,
            y: y0,
            w: x1 - x0,
            h: y1 - y0,
        }
    }
}

/// The part of `shot` at `r`, kept inside it.
pub fn crop(shot: &Shot, r: Rect) -> Shot {
    let r = r.within(shot.width, shot.height);
    let mut rgba = Vec::with_capacity((r.w * r.h * 4) as usize);
    for y in r.y..r.y + r.h {
        let row = (y as usize * shot.width + r.x as usize) * 4;
        rgba.extend_from_slice(&shot.rgba[row..row + r.w as usize * 4]);
    }
    Shot {
        width: r.w as usize,
        height: r.h as usize,
        rgba,
    }
}

/// `shot` made `factor` times larger, each pixel repeated: small interface
/// text reads better to OCR so.
pub fn enlarge(shot: &Shot, factor: usize) -> Shot {
    if factor <= 1 {
        return shot.clone();
    }
    let (w, h) = (shot.width * factor, shot.height * factor);
    let mut rgba = Vec::with_capacity(w * h * 4);
    for y in 0..h {
        let src = (y / factor) * shot.width;
        for x in 0..w {
            let p = (src + x / factor) * 4;
            rgba.extend_from_slice(&shot.rgba[p..p + 4]);
        }
    }
    Shot {
        width: w,
        height: h,
        rgba,
    }
}

/// Each pixel's brightness, `0..=255`: what a reference picture is matched
/// by.
pub fn grey(shot: &Shot) -> Vec<u8> {
    shot.rgba
        .as_chunks::<4>()
        .0
        .iter()
        .map(|&[r, g, b, _]| {
            ((u32::from(r) * 299 + u32::from(g) * 587 + u32::from(b) * 114) / 1000) as u8
        })
        .collect()
}

/// A picture from a PNG file's bytes.
pub fn from_png(bytes: &[u8]) -> Result<Shot, String> {
    let mut d = png::Decoder::new(bytes);
    d.set_transformations(png::Transformations::EXPAND | png::Transformations::STRIP_16);
    let mut r = d.read_info().map_err(|e| e.to_string())?;
    let mut buf = vec![0; r.output_buffer_size()];
    let info = r.next_frame(&mut buf).map_err(|e| e.to_string())?;
    let px = info.width as usize * info.height as usize;
    let rgba = match info.color_type {
        png::ColorType::Rgba => buf[..px * 4].to_vec(),
        png::ColorType::Rgb => buf[..px * 3]
            .as_chunks::<3>()
            .0
            .iter()
            .flat_map(|&[r, g, b]| [r, g, b, 255])
            .collect(),
        png::ColorType::GrayscaleAlpha => buf[..px * 2]
            .as_chunks::<2>()
            .0
            .iter()
            .flat_map(|&[v, a]| [v, v, v, a])
            .collect(),
        png::ColorType::Grayscale => buf[..px].iter().flat_map(|&v| [v, v, v, 255]).collect(),
        png::ColorType::Indexed => return Err("an indexed PNG was not expanded".into()),
    };
    Ok(Shot {
        width: info.width as usize,
        height: info.height as usize,
        rgba,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    fn numbered(w: usize, h: usize) -> Shot {
        let rgba = (0..w * h).flat_map(|i| [i as u8, 0, 0, 255]).collect();
        Shot {
            width: w,
            height: h,
            rgba,
        }
    }

    /// **A crop is the rectangle's pixels, kept inside the picture**.
    #[test]
    fn a_crop_is_the_rectangles_pixels() {
        let s = numbered(4, 3);
        let c = crop(&s, Rect::new(1, 1, 2, 2));
        assert_eq!((c.width, c.height), (2, 2));
        let reds: Vec<u8> = c.rgba.iter().step_by(4).copied().collect();
        assert_eq!(reds, [5, 6, 9, 10]);
        let edge = crop(&s, Rect::new(3, 2, 5, 5));
        assert_eq!((edge.width, edge.height), (1, 1));
        assert_eq!(edge.rgba[0], 11);
    }

    /// **Enlarging repeats each pixel**: 2×1 twice is 4×2.
    #[test]
    fn enlarging_repeats_each_pixel() {
        let e = enlarge(&numbered(2, 1), 2);
        assert_eq!((e.width, e.height), (4, 2));
        let reds: Vec<u8> = e.rgba.iter().step_by(4).copied().collect();
        assert_eq!(reds, [0, 0, 1, 1, 0, 0, 1, 1]);
    }

    /// **Brightness weighs green most**: pure red, green and blue.
    #[test]
    fn brightness_weighs_green_most() {
        let s = Shot {
            width: 3,
            height: 1,
            rgba: vec![255, 0, 0, 255, 0, 255, 0, 255, 0, 0, 255, 255],
        };
        assert_eq!(grey(&s), [76, 149, 29]);
    }

    /// **A PNG reads back to its pixels**, as `Shot::png` writes it.
    #[test]
    fn a_png_reads_back() {
        let s = numbered(3, 2);
        assert_eq!(from_png(&s.png().unwrap()).unwrap(), s);
    }

    #[test]
    fn a_rectangle_has_its_centre() {
        assert_eq!(Rect::new(10, 20, 30, 41).centre(), (25, 40));
    }
}
