//! What the commands drive (§6.4): rekordbox's screen as one look sees it —
//! its picture, the words on it, its windows — and the hands that work it.
//! [`Screen`] is rekordbox's own on this machine; the tests drive a fake one
//! that can drop a click, raise a dialog or load slowly.

use std::thread;
use std::time::Duration;

use super::super::super::shot::Shot;
use super::super::desktop::{capture, Screen as Pictured};
use super::super::dialogs::{shown, Shown};
use super::super::input::{click, close, enter_text, escape_in, press, wheel, Key};
use super::super::ocr::{recognize, Read};
use super::super::pixels::{crop, Rect};

/// rekordbox's screen at one moment: its picture, the words read off it, and
/// its windows. Points are the picture's pixels.
#[derive(Debug, Clone, Default)]
pub struct View {
    pub shot: Shot,
    pub read: Read,
    pub windows: Vec<Shown>,
    /// Where the picture's top left is on the screen.
    pub origin: (i32, i32),
}

/// rekordbox's screen, read and worked.
pub trait Ui {
    /// The screen as it is now.
    fn look(&mut self) -> Result<View, String>;
    /// The screen and its windows as they are now, its words not read: a
    /// part of it is read after (`read_closely`), far sooner than the whole.
    fn glance(&mut self) -> Result<View, String> {
        self.look()
    }
    /// A click at the picture's (`x`, `y`) of the last look.
    fn click(&mut self, x: i32, y: i32) -> Result<(), String>;
    /// A key, to what holds the keyboard, after a click at (`x`, `y`).
    fn key(&mut self, x: i32, y: i32, key: Key) -> Result<(), String>;
    /// What the field at (`x`, `y`) holds replaced by `text`, and Enter.
    fn enter(&mut self, x: i32, y: i32, text: &str) -> Result<(), String>;
    /// The dialog `d` of the last look asked to close, as the cross in its
    /// title bar asks it.
    fn close(&mut self, d: &Shown) -> Result<(), String>;
    /// Escape, to the dialog `d` of the last look, brought to the front and
    /// not clicked: a click in its middle would press what lies there.
    fn escape(&mut self, d: &Shown) -> Result<(), String>;
    /// The wheel turned `notches` at (`x`, `y`): up when positive.
    fn wheel(&mut self, x: i32, y: i32, notches: i32) -> Result<(), String>;
    /// Time for rekordbox to act on what it was given.
    fn wait(&mut self, ms: u64);
    /// The words inside `r` of `view`'s picture, read on their own and so
    /// enlarged further: small text a whole look misses, as the boxed
    /// `Log in` beside a signed-out source's root was on BlackWorld.
    fn read_closely(&mut self, view: &View, r: Rect) -> Result<Read, String>;
}

/// The rekordbox running as `exe` on this machine.
pub struct Screen {
    pub exe: String,
    origin: (i32, i32),
}

impl Screen {
    pub fn new(exe: impl Into<String>) -> Screen {
        Screen {
            exe: exe.into(),
            origin: (0, 0),
        }
    }

    fn on_screen(&self, x: i32, y: i32) -> (i32, i32) {
        (self.origin.0 + x, self.origin.1 + y)
    }

    /// Where window `d` of the last look stands on the screen.
    fn placed(&self, d: &Shown) -> Rect {
        let (x, y) = self.on_screen(d.at.x, d.at.y);
        Rect::new(x, y, d.at.w, d.at.h)
    }
}

impl Ui for Screen {
    fn look(&mut self) -> Result<View, String> {
        let mut v = self.glance()?;
        v.read = recognize(&v.shot)?;
        Ok(v)
    }

    fn glance(&mut self) -> Result<View, String> {
        let Pictured { left, top, shot } = capture(&self.exe)?;
        self.origin = (left, top);
        let mut windows = shown(&self.exe)?;
        // The windows' places, as the picture's.
        for w in &mut windows {
            w.at.x -= left;
            w.at.y -= top;
        }
        Ok(View {
            shot,
            read: Read::default(),
            windows,
            origin: (left, top),
        })
    }

    fn click(&mut self, x: i32, y: i32) -> Result<(), String> {
        let (sx, sy) = self.on_screen(x, y);
        click(&self.exe, sx, sy, false)
    }

    fn key(&mut self, x: i32, y: i32, key: Key) -> Result<(), String> {
        let (sx, sy) = self.on_screen(x, y);
        press(&self.exe, sx, sy, key)
    }

    fn enter(&mut self, x: i32, y: i32, text: &str) -> Result<(), String> {
        let (sx, sy) = self.on_screen(x, y);
        enter_text(&self.exe, sx, sy, text)
    }

    fn close(&mut self, d: &Shown) -> Result<(), String> {
        close(&self.exe, &d.title, self.placed(d))
    }

    fn escape(&mut self, d: &Shown) -> Result<(), String> {
        escape_in(&self.exe, &d.title, self.placed(d))
    }

    fn wheel(&mut self, x: i32, y: i32, notches: i32) -> Result<(), String> {
        let (sx, sy) = self.on_screen(x, y);
        wheel(&self.exe, sx, sy, notches)
    }

    fn wait(&mut self, ms: u64) {
        thread::sleep(Duration::from_millis(ms));
    }

    fn read_closely(&mut self, view: &View, r: Rect) -> Result<Read, String> {
        let r = r.within(view.shot.width, view.shot.height);
        if r.w == 0 || r.h == 0 {
            return Ok(Read::default());
        }
        recognize(&crop(&view.shot, r)).map(|read| read.shifted(r.x, r.y))
    }
}
