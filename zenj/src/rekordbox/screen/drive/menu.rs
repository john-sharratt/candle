//! rekordbox's menu bar worked by the screen: a menu opened by its word, and
//! each menu under it by its item's. Every menu is a window of its own titled
//! `menu`, laid beside the one it came from, so an item is looked for in the
//! window that came last alone: `Tidal` is also a line of the browser's tree
//! (BlackWorld, 7.2.20, 2026-12-25).

use super::browser::plain;
use super::ui::{Ui, View};
use super::{root, Drive, Fault, SETTLE_MS};
use crate::next::Source;
use crate::rekordbox::screen::dialogs::{main_of, Shown};
use crate::rekordbox::screen::pixels::Rect;

/// What a menu's window is titled.
const MENU: &str = "menu";
/// What is not found when no menu comes of a click.
const NO_MENU: &str = "the menu clicked open";
/// How far below the window's top the menu bar's words may lie.
const BAR: i32 = 60;
/// How many looks a menu is given to come: some eight seconds, since
/// rekordbox just sent a song to a deck answers nothing for a few.
const LOOKS: usize = 16;
/// Where a click leaves every menu and does nothing else: the middle of the
/// strip under the browser, this far up from the window's bottom.
const FOOT: i32 = 20;

/// The menus open in `v`, the topmost first.
fn menus(v: &View) -> Vec<Shown> {
    let open = v.windows.iter().filter(|w| w.title == MENU);
    open.cloned().collect()
}

impl<U: Ui> Drive<U> {
    /// The menu that came since `before` were open.
    fn came(&mut self, before: &[Shown]) -> Result<(View, Shown), Fault> {
        for _ in 0..LOOKS {
            self.ui.wait(SETTLE_MS);
            let v = self.glance()?;
            if let Some(m) = menus(&v).into_iter().find(|m| !before.contains(m)) {
                return Ok((v, m));
            }
        }
        Err(Fault::NotFound(NO_MENU.into()))
    }

    /// `path` chosen: its first a word of the menu bar, each after an item of
    /// the menu the one before opened. A menu left open by a fault is left, and
    /// one that never came is asked for once more: the click was lost.
    pub fn menu(&mut self, path: &[&str]) -> Result<(), Fault> {
        let mut chosen = self.choose_in_menus(path);
        if matches!(&chosen, Err(Fault::NotFound(w)) if w == NO_MENU) {
            self.leave_menus()?;
            chosen = self.choose_in_menus(path);
        }
        if chosen.is_err() {
            self.leave_menus()?;
        }
        chosen
    }

    fn choose_in_menus(&mut self, path: &[&str]) -> Result<(), Fault> {
        let Some((first, items)) = path.split_first() else {
            return Ok(());
        };
        let v = self.ready()?;
        let main = main_of(&v.windows).ok_or_else(|| Fault::NotRunning("no window".into()))?;
        let top = main.at.y;
        let word = (v.read.find(first).into_iter())
            .find(|r| (top..top + BAR).contains(&r.y))
            .ok_or_else(|| Fault::NotFound(format!("the menu {first}")))?;
        self.click(word.centre())?;
        let mut open = Vec::new();
        for (n, item) in items.iter().enumerate() {
            let (v, m) = self.came(&open)?;
            let at = self.item_of(&v, m.at, item)?;
            open = menus(&v);
            self.click(at)?;
            // The last does what it says, and no menu comes of it.
            if n + 1 == items.len() {
                self.ui.wait(SETTLE_MS);
            }
        }
        Ok(())
    }

    /// Where the item `name` of the menu at `r` is, read on its own.
    fn item_of(&mut self, v: &View, r: Rect, name: &str) -> Result<(i32, i32), Fault> {
        let read = self.ui.read_closely(v, r).map_err(Fault::Ui)?;
        // The arrow of an item with a menu under it reads as a scrap.
        let scrap = |w: &str| w.chars().filter(|c| c.is_alphanumeric()).count() == 0;
        (read.lines.iter())
            .find(|l| {
                let words = l.words.iter().map(|w| w.text.as_str());
                let said: Vec<&str> = words.filter(|w| !scrap(w)).collect();
                plain(&said.concat()) == plain(name)
            })
            .map(|l| l.at.centre())
            .ok_or_else(|| Fault::NotFound(format!("\"{name}\" in the menu")))
    }

    /// Every menu left, by a click where nothing is.
    fn leave_menus(&mut self) -> Result<(), Fault> {
        let v = self.view()?;
        if menus(&v).is_empty() {
            return Ok(());
        }
        let main = main_of(&v.windows).ok_or_else(|| Fault::NotRunning("no window".into()))?;
        let (x, y) = (main.at.x + main.at.w / 2, main.at.y + main.at.h - FOOT);
        self.click((x, y))?;
        self.ui.wait(SETTLE_MS);
        Ok(())
    }

    /// The row selected added to `source`'s `playlist`.
    pub fn add_to_playlist(&mut self, source: Source, playlist: &str) -> Result<(), Fault> {
        self.menu(&["Track", "Add To Playlist", root(source), playlist])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::screen::drive::browser::fixture::line;
    use crate::rekordbox::screen::input::Key;
    use crate::rekordbox::screen::ocr::{Line, Read};

    /// rekordbox's menus as BlackWorld showed them: each a window, its items
    /// 31 apart.
    #[derive(Default)]
    struct Fake {
        /// The menus open, the first opened first.
        open: Vec<(Rect, Vec<&'static str>)>,
        /// What was chosen that opens no menu.
        did: Vec<&'static str>,
        clicks: usize,
        /// Clicks yet to be lost on the menu bar.
        lost: usize,
        /// Whether TIDAL has the playlist.
        there: bool,
    }

    impl Fake {
        fn lines(m: &(Rect, Vec<&'static str>)) -> Vec<Line> {
            let (r, items) = m;
            let at = |i: usize| r.y + 10 + i as i32 * 31;
            (items.iter().enumerate())
                .map(|(i, t)| match *t {
                    "rekordbox" | "Tidal" => {
                        line(&[(t, r.x + 30, at(i), 70), ("▸", r.x + 115, at(i), 8)])
                    }
                    t => line(&[(t, r.x + 30, at(i), 100)]),
                })
                .collect()
        }
    }

    impl Ui for Fake {
        fn look(&mut self) -> Result<View, String> {
            let mut lines = vec![
                line(&[("File", 21, 43, 28), ("Track", 145, 43, 44)]),
                line(&[("Tidal", 88, 673, 28)]),
                line(&[("Track", 842, 717, 32), ("Title", 878, 717, 24)]),
            ];
            let shown = |title: &str, at: Rect| Shown {
                title: title.into(),
                class: "JUCE".into(),
                at,
                cross: false,
            };
            let mut windows = vec![shown("rekordbox", Rect::new(0, 0, 1828, 1082))];
            for m in &self.open {
                lines.extend(Fake::lines(m));
                windows.insert(0, shown(MENU, m.0));
            }
            Ok(View {
                read: Read { lines },
                windows,
                ..View::default()
            })
        }

        fn click(&mut self, x: i32, y: i32) -> Result<(), String> {
            self.clicks += 1;
            if self.lost > 0 {
                self.lost -= 1;
                return Ok(());
            }
            let hit = self.open.iter().rev().find_map(|(r, items)| {
                let i = usize::try_from((y - r.y - 5) / 31).ok()?;
                let in_it = x >= r.x && x < r.x + r.w && y >= r.y && y < r.y + r.h;
                in_it.then(|| items.get(i).copied()).flatten()
            });
            match hit {
                None if y < BAR => {
                    self.open = vec![(
                        Rect::new(130, 63, 240, 120),
                        vec!["Import To Collection", "Analyze Track", "Add To Playlist"],
                    )]
                }
                None => self.open.clear(),
                Some("Add To Playlist") => {
                    self.open
                        .push((Rect::new(370, 171, 142, 68), vec!["rekordbox", "Tidal"]));
                }
                Some("Tidal") => {
                    let mut lists = vec!["Chill", "NYE 2022", "NYE Part 2"];
                    lists.extend(self.there.then_some("NYE Ascent"));
                    self.open.push((Rect::new(512, 201, 212, 140), lists));
                }
                Some(t) => {
                    self.did.push(t);
                    self.open.clear();
                }
            }
            Ok(())
        }

        fn key(&mut self, _: i32, _: i32, _: Key) -> Result<(), String> {
            Err("no key is pressed".into())
        }

        fn enter(&mut self, _: i32, _: i32, _: &str) -> Result<(), String> {
            Err("nothing is typed".into())
        }

        fn close(&mut self, _: &Shown) -> Result<(), String> {
            Err("no dialog".into())
        }

        fn escape(&mut self, _: &Shown) -> Result<(), String> {
            Err("no dialog".into())
        }

        fn wheel(&mut self, _: i32, _: i32, _: i32) -> Result<(), String> {
            Err("no wheel is turned".into())
        }

        fn wait(&mut self, _: u64) {}

        fn read_closely(&mut self, _: &View, r: Rect) -> Result<Read, String> {
            let m = self.open.iter().find(|m| m.0 == r).ok_or("no such menu")?;
            Ok(Read {
                lines: Fake::lines(m),
            })
        }
    }

    /// **The row selected is added to the playlist named and no other**, by
    /// four clicks, the browser's own `Tidal` passed by.
    #[test]
    fn a_row_is_added_to_the_playlist() {
        let mut d = Drive::new(Fake {
            there: true,
            ..Fake::default()
        });
        d.add_to_playlist(Source::Tidal, "NYE Ascent").unwrap();
        assert_eq!((d.ui.did, d.ui.clicks), (vec!["NYE Ascent"], 4));
    }

    /// **A menu whose click was lost is asked for once more**, and no more.
    #[test]
    fn a_lost_click_is_made_again() {
        let lost = |lost| {
            let mut d = Drive::new(Fake {
                there: true,
                lost,
                ..Fake::default()
            });
            let added = d.add_to_playlist(Source::Tidal, "NYE Ascent");
            (added, d.ui.did)
        };
        assert_eq!(lost(1), (Ok(()), vec!["NYE Ascent"]));
        assert_eq!(lost(2), (Err(Fault::NotFound(NO_MENU.into())), vec![]));
    }

    /// **With no such playlist nothing is chosen and the menus are left.**
    #[test]
    fn a_playlist_not_there_leaves_the_menus() {
        let mut d = Drive::new(Fake::default());
        assert_eq!(
            d.add_to_playlist(Source::Tidal, "NYE Ascent"),
            Err(Fault::NotFound("\"NYE Ascent\" in the menu".into()))
        );
        assert!(d.ui.did.is_empty() && d.ui.open.is_empty());
    }
}
