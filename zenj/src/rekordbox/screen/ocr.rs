//! Words read off rekordbox's window (§6.4): Windows' own OCR
//! (`Windows.Media.Ocr`, built into Windows, no model to fetch), each word
//! with the box it sits in, so what is read can be clicked. Small interface
//! text is enlarged before it is read and the boxes brought back to the
//! window's pixels.
//!
//! A phrase is found among the words read by its words in a row, ignoring
//! case and the punctuation OCR tends to add or drop; else in a line's text.

use serde::Serialize;

use super::pixels::Rect;

/// One word read, and where.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Word {
    pub text: String,
    pub at: Rect,
}

/// One line read: its words in order.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Line {
    pub text: String,
    pub at: Rect,
    pub words: Vec<Word>,
}

/// Everything read off a picture.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct Read {
    pub lines: Vec<Line>,
}

/// `s` as a phrase is compared: lower case, letters and digits alone.
fn plain(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// `r` read off a picture OCR straightened by `angle` degrees about the
/// middle of its `width` × `height`, placed back where it is in the picture
/// as it was: its middle turned back by the angle.
pub fn unturned(r: Rect, angle: f64, width: f64, height: f64) -> Rect {
    if angle == 0.0 {
        return r;
    }
    let (cx, cy) = (width / 2.0, height / 2.0);
    let (mx, my) = (
        f64::from(r.x) + f64::from(r.w) / 2.0 - cx,
        f64::from(r.y) + f64::from(r.h) / 2.0 - cy,
    );
    let (s, c) = (-angle).to_radians().sin_cos();
    let (x, y) = (mx * c - my * s + cx, mx * s + my * c + cy);
    Rect {
        x: (x - f64::from(r.w) / 2.0).round() as i32,
        y: (y - f64::from(r.h) / 2.0).round() as i32,
        w: r.w,
        h: r.h,
    }
}

/// The box holding every one of `rects`.
pub fn union(rects: &[Rect]) -> Rect {
    let x0 = rects.iter().map(|r| r.x).min().unwrap_or(0);
    let y0 = rects.iter().map(|r| r.y).min().unwrap_or(0);
    let x1 = rects.iter().map(|r| r.x + r.w).max().unwrap_or(0);
    let y1 = rects.iter().map(|r| r.y + r.h).max().unwrap_or(0);
    Rect {
        x: x0,
        y: y0,
        w: x1 - x0,
        h: y1 - y0,
    }
}

impl Read {
    /// Every place `phrase` was read, top to bottom: words in a row that
    /// are its words, else a line whose text holds it.
    pub fn find(&self, phrase: &str) -> Vec<Rect> {
        let want: Vec<String> = phrase
            .split_whitespace()
            .map(plain)
            .filter(|w| !w.is_empty())
            .collect();
        if want.is_empty() {
            return Vec::new();
        }
        let whole = plain(phrase);
        let mut out = Vec::new();
        for line in &self.lines {
            let words: Vec<String> = line.words.iter().map(|w| plain(&w.text)).collect();
            let mut hit = false;
            for start in 0..words.len() {
                if start + want.len() <= words.len()
                    && want.iter().zip(&words[start..]).all(|(a, b)| a == b)
                {
                    let rects: Vec<Rect> = line.words[start..start + want.len()]
                        .iter()
                        .map(|w| w.at)
                        .collect();
                    out.push(union(&rects));
                    hit = true;
                }
            }
            if !hit && plain(&line.text).contains(&whole) {
                out.push(line.at);
            }
        }
        out.sort_by_key(|r| (r.y, r.x));
        out
    }

    /// Every line, moved by (`dx`, `dy`): what is read off a part of the
    /// window placed back where that part is.
    pub fn shifted(mut self, dx: i32, dy: i32) -> Read {
        for l in &mut self.lines {
            l.at.x += dx;
            l.at.y += dy;
            for w in &mut l.words {
                w.at.x += dx;
                w.at.y += dy;
            }
        }
        self
    }
}

#[cfg(windows)]
mod windows_ocr {
    use windows::Graphics::Imaging::{BitmapPixelFormat, SoftwareBitmap};
    use windows::Media::Ocr::OcrEngine;
    use windows::Security::Cryptography::CryptographicBuffer;

    use super::super::super::shot::Shot;
    use super::super::pixels::{enlarge, Rect};
    use super::{union, unturned, Line, Read, Word};

    /// How many times larger a picture is made before it is read, when OCR
    /// takes it so large: rekordbox's smallest labels are about ten pixels
    /// high, under what OCR reads well.
    const ENLARGE: usize = 2;

    /// A word's box in the picture's pixels: turned back by the angle OCR
    /// straightened the enlarged picture by, then brought down by `f`.
    fn rect(r: windows::Foundation::Rect, angle: f64, big: &Shot, f: f32) -> Rect {
        let turned = Rect {
            x: r.X.round() as i32,
            y: r.Y.round() as i32,
            w: r.Width.round() as i32,
            h: r.Height.round() as i32,
        };
        let u = unturned(turned, angle, big.width as f64, big.height as f64);
        Rect {
            x: (u.x as f32 / f).round() as i32,
            y: (u.y as f32 / f).round() as i32,
            w: (u.w as f32 / f).round() as i32,
            h: (u.h as f32 / f).round() as i32,
        }
    }

    /// The words of `shot`, in its pixels.
    pub fn recognize(shot: &Shot) -> Result<Read, String> {
        let e = |e: windows::core::Error| e.message().to_string();
        let engine = OcrEngine::TryCreateFromUserProfileLanguages()
            .map_err(|_| "Windows has no OCR language installed".to_string())?;
        let max = OcrEngine::MaxImageDimension().map_err(e)? as usize;
        let factor = (1..=ENLARGE)
            .rev()
            .find(|f| shot.width * f <= max && shot.height * f <= max)
            .ok_or_else(|| {
                format!(
                    "{}×{} is larger than OCR reads ({max})",
                    shot.width, shot.height
                )
            })?;
        let big = enlarge(shot, factor);
        let mut bgra = big.rgba.clone();
        for p in bgra.as_chunks_mut::<4>().0 {
            p.swap(0, 2);
        }
        let buffer = CryptographicBuffer::CreateFromByteArray(&bgra).map_err(e)?;
        let bitmap = SoftwareBitmap::CreateCopyFromBuffer(
            &buffer,
            BitmapPixelFormat::Bgra8,
            big.width as i32,
            big.height as i32,
        )
        .map_err(e)?;
        let result = engine
            .RecognizeAsync(&bitmap)
            .map_err(e)?
            .join()
            .map_err(e)?;
        let f = factor as f32;
        // OCR straightens a picture it finds skewed and gives the boxes in
        // the straightened one.
        let angle = result
            .TextAngle()
            .ok()
            .and_then(|a| a.Value().ok())
            .unwrap_or(0.0);
        let mut lines = Vec::new();
        for line in result.Lines().map_err(e)? {
            let mut words = Vec::new();
            for w in line.Words().map_err(e)? {
                words.push(Word {
                    text: w.Text().map_err(e)?.to_string_lossy(),
                    at: rect(w.BoundingRect().map_err(e)?, angle, &big, f),
                });
            }
            let at = union(&words.iter().map(|w| w.at).collect::<Vec<_>>());
            lines.push(Line {
                text: line.Text().map_err(e)?.to_string_lossy(),
                at,
                words,
            });
        }
        Ok(Read { lines })
    }
}

/// The words of `shot`, in its pixels.
#[cfg(windows)]
pub fn recognize(shot: &super::super::shot::Shot) -> Result<Read, String> {
    windows_ocr::recognize(shot)
}

/// OCR is Windows': elsewhere nothing is read.
#[cfg(not(windows))]
pub fn recognize(_shot: &super::super::shot::Shot) -> Result<Read, String> {
    Err("OCR runs on Windows".into())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn word(text: &str, x: i32) -> Word {
        Word {
            text: text.into(),
            at: Rect::new(x, 100, 40, 12),
        }
    }

    fn line(words: &[(&str, i32)]) -> Line {
        let words: Vec<Word> = words.iter().map(|&(t, x)| word(t, x)).collect();
        Line {
            text: words
                .iter()
                .map(|w| w.text.as_str())
                .collect::<Vec<_>>()
                .join(" "),
            at: union(&words.iter().map(|w| w.at).collect::<Vec<_>>()),
            words,
        }
    }

    /// **A phrase is found by its words in a row**, whatever their case or
    /// the punctuation read around them, its box theirs together.
    #[test]
    fn a_phrase_is_found_by_its_words() {
        let r = Read {
            lines: vec![line(&[("My", 10), ("ZenJ", 60), ("Playlist:", 110)])],
        };
        assert_eq!(r.find("zenj playlist"), vec![Rect::new(60, 100, 90, 12)]);
        assert_eq!(r.find("LINK"), Vec::<Rect>::new());
        assert_eq!(r.find("  "), Vec::<Rect>::new());
    }

    /// **A phrase read run together is found in its line**: OCR reading
    /// "Track Title" as one word still finds it.
    #[test]
    fn a_phrase_run_together_is_found_in_its_line() {
        let r = Read {
            lines: vec![line(&[("TrackTitle", 10), ("Artist", 60)])],
        };
        assert_eq!(r.find("Track Title"), vec![r.lines[0].at]);
    }

    /// **A box read off a straightened picture is turned back**: a word
    /// read 2.3° turned about the middle of a 700×800 picture lands where it
    /// is, as measured on rekordbox's browser (read at (77, 23), seen at
    /// (63, 34)); no angle leaves it.
    #[test]
    fn a_straightened_box_is_turned_back() {
        let read = Rect::new(77, 23, 58, 10);
        let back = unturned(read, 2.3, 700.0, 800.0);
        let near = (back.x - 63).abs() <= 1 && (back.y - 34).abs() <= 1;
        assert!(near, "{back:?}");
        assert_eq!((back.w, back.h), (58, 10));
        assert_eq!(unturned(read, 0.0, 700.0, 800.0), read);
    }

    /// **What is read off a part is placed back where the part is**.
    #[test]
    fn a_parts_words_are_placed_back() {
        let r = Read {
            lines: vec![line(&[("x", 10)])],
        }
        .shifted(100, 5);
        assert_eq!(r.lines[0].at, Rect::new(110, 105, 40, 12));
        assert_eq!(r.lines[0].words[0].at.x, 110);
    }
}
