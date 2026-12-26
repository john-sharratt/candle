//! A song loaded from rekordbox's own search of Spotify, whatever playlists
//! hold it: the words searched for on the screen (`screen::drive::search`),
//! the result with the song's very id picked from the rows memory shows, its
//! row clicked until memory says it is the one selected, and "load" pressed.
//! A result that is the same song by name is another recording of it, so
//! none but the id's own is taken.
//!
//! What a search brings is also read whole ([`look_for`]), and one of its rows
//! selected ([`show_found`]), to load or to add to a playlist of the service's
//! ([`add_found`]).

use super::keys::Keys;
use super::midi_hands::{MidiHands, ABSENT};
use crate::deck::browser::{Browser, Row};
use crate::deck::listed::Listed;
use crate::next::Source;
use crate::rekordbox::screen::drive::search::Grid;
use crate::rekordbox::screen::drive::ui::Ui;
use crate::rekordbox::screen::drive::{Drive, Fault};

/// The clicks and turns of the list a row is reached in.
const ROUNDS: u32 = 40;
/// Notches turned at a time.
const NOTCHES: i32 = 3;

/// The song streamed as `id`, among the results for `words`, loaded to
/// `deck`: its row. [`super::midi_hands::ABSENT`] when no result is it.
pub fn load_found<K: Keys, U: Ui>(
    hands: &mut MidiHands<K>,
    screen: &mut Drive<U>,
    words: &str,
    id: &str,
    deck: u8,
) -> Result<Row, Fault> {
    let before = hands.listed();
    screen.search(Source::Spotify, words)?;
    let row = hands.result(id, before.as_ref())?;
    choose(hands, screen, &row.path)?;
    hands.load_selected(deck, &row)?;
    Ok(row)
}

/// What `source`'s own search brings for `words`; nothing when it brings
/// nothing.
pub fn look_for<K: Keys, U: Ui>(
    hands: &mut MidiHands<K>,
    screen: &mut Drive<U>,
    source: Source,
    words: &str,
) -> Result<Vec<Listed>, Fault> {
    let before = hands.listed();
    screen.search(source, words)?;
    let found = hands.results(before.as_ref());
    if found.is_empty() {
        // Nothing found, or a dialog that says nothing was answered.
        screen.ready()?;
    }
    Ok(found)
}

/// rekordbox's own collection, as its list is titled: what it opens on. It has
/// no order of its own to be put back in, and is drawn sorted by a column while
/// memory gives its rows unsorted, so no row of it is reached by counting.
const COLLECTION: &str = "Collection";

/// The track `path` selected: its row chosen in the list showing, or in what a
/// search of `source` for `words` brings when it is not there, or the list is
/// the [`COLLECTION`].
pub fn show_found<K: Keys, U: Ui>(
    hands: &mut MidiHands<K>,
    screen: &mut Drive<U>,
    source: Source,
    words: &str,
    path: &str,
) -> Result<(), Fault> {
    let shows = |rows: &[Row]| rows.iter().any(|r| r.path == path);
    let counted = |b: &Browser| b.playlist != COLLECTION && shows(&b.rows);
    if !hands.listed().is_some_and(|b| counted(&b)) {
        let rows = look_for(hands, screen, source, words)?;
        if !rows.iter().any(|l| l.row.path == path) {
            return Err(Fault::Refused(ABSENT.into()));
        }
    }
    choose(hands, screen, path)
}

/// The track `path`, found as [`show_found`] finds it, added to `source`'s
/// `playlist`.
pub fn add_found<K: Keys, U: Ui>(
    hands: &mut MidiHands<K>,
    screen: &mut Drive<U>,
    (source, playlist): (Source, &str),
    words: &str,
    path: &str,
) -> Result<(), Fault> {
    show_found(hands, screen, source, words, path)?;
    screen.add_to_playlist(source, playlist)
}

/// The row of `path` selected: a row clicked, and from the one memory says that
/// was, the way to it — by the rows' pitch while it shows, else by the wheel.
/// Results come with their first row selected, and the click after the words
/// typed may be lost: a selection is a click's only once one was seen to move
/// it, so of a row selected already another is clicked first.
/// The list is put in its own order before any is.
fn choose<K: Keys, U: Ui>(
    hands: &mut MidiHands<K>,
    screen: &mut Drive<U>,
    path: &str,
) -> Result<(), Fault> {
    screen.in_own_order()?;
    let g: Grid = screen.grid()?;
    let mut y = g.first;
    let mut moved = g.last <= g.first;
    for _ in 0..ROUNDS {
        screen.click_row(&g, y)?;
        let Some(list) = hands.listed() else {
            continue;
        };
        let want = (list.rows.iter()).position(|r| r.path == path);
        let (Some(at), Some(want)) = (list.selected, want) else {
            continue;
        };
        if at == want {
            if moved {
                return Ok(());
            }
            y = match y + g.pitch <= g.last {
                true => y + g.pitch,
                false => y - g.pitch,
            };
            continue;
        }
        moved = true;
        let to = i64::from(y) + (want as i64 - at as i64) * i64::from(g.pitch);
        match i32::try_from(to) {
            Ok(to) if (g.first..=g.last).contains(&to) => y = to,
            _ if want > at => screen.turn(&g, -NOTCHES)?,
            _ => screen.turn(&g, NOTCHES)?,
        }
    }
    Err(Fault::NoEffect(format!(
        "choosing the result {path}, in {ROUNDS} rounds"
    )))
}

#[cfg(test)]
mod tests {
    use std::cell::RefCell;
    use std::rc::Rc;
    use std::sync::Arc;

    use super::*;
    use crate::control::Button;
    use crate::rekordbox::scenario::keys::Look;
    use crate::rekordbox::scenario::midi_hands::NOTHING;
    use crate::rekordbox::screen::dialogs::Shown;
    use crate::rekordbox::screen::drive::browser::fixture::line;
    use crate::rekordbox::screen::drive::ui::View;
    use crate::rekordbox::screen::input::Key;
    use crate::rekordbox::screen::ocr::Read;
    use crate::rekordbox::screen::pixels::Rect;

    /// Rows showing at once, where the first is and how far apart they are.
    const SHOWN: usize = 9;
    const TOP_Y: i32 = 700;
    const PITCH: i32 = 19;
    /// Rows a notch turns.
    const TURN: i32 = 2;

    /// rekordbox with a playlist open: its search, its list, its deck 2.
    #[derive(Default)]
    struct State {
        title: String,
        rows: Vec<Row>,
        /// What a search brings.
        results: Vec<Row>,
        searched: Vec<String>,
        top: usize,
        selected: Option<usize>,
        deck: Option<(String, String)>,
        plays: bool,
        loads: usize,
        /// Whether the row selected is by a click, and so in hand.
        clicked: bool,
        /// The order the rows are drawn in, when the list is sorted.
        sorted: Option<Vec<usize>>,
        /// Clicks on the list yet to be lost.
        lost: usize,
        /// How often the screen was read.
        looks: usize,
        /// The looks for which the lengths are not in yet.
        unfilled: usize,
    }

    impl State {
        /// The row drawn `i`th.
        fn drawn(&self, i: usize) -> usize {
            self.sorted.as_ref().map_or(i, |o| o[i])
        }
    }

    #[derive(Clone)]
    struct Fake(Rc<RefCell<State>>);

    impl Ui for Fake {
        fn look(&mut self) -> Result<View, String> {
            self.0.borrow_mut().looks += 1;
            let s = self.0.borrow();
            let mut lines = vec![
                line(&[("Your", 99, 632, 30), ("Library", 135, 632, 46)]),
                line(&[
                    ("Made", 206, 632, 35),
                    ("to", 245, 632, 12),
                    ("DJ", 262, 632, 22),
                ]),
                line(&[("Spotify", 90, 657, 41)]),
                line(&[(s.title.as_str(), 348, 645, 60)]),
                // What an earlier search left, scrolled up to the arrow.
                line(&[("*alamanca", 1530, 645, 80), ("Mix", 1690, 645, 30)]),
                line(&[
                    ("#", 419, 670, 7),
                    ("Preview", 494, 670, 48),
                    ("Artwork", 744, 670, 46),
                    ("Track", 844, 670, 32),
                    ("Title", 880, 670, 24),
                    ("Artist", 1004, 670, 32),
                ]),
            ];
            for i in 0..SHOWN.min(s.rows.len() - s.top) {
                let n = s.drawn(s.top + i);
                // The row selected is white on blue, and is not read.
                if s.selected == Some(n) {
                    continue;
                }
                let r = &s.rows[n];
                let y = TOP_Y + i as i32 * PITCH;
                let number = (n + 1).to_string();
                lines.push(line(&[(&number, 417, y, 20), (&r.title, 842, y, 60)]));
            }
            Ok(View {
                read: Read { lines },
                windows: vec![Shown {
                    title: "rekordbox".into(),
                    class: "JUCE".into(),
                    at: Rect::new(0, 0, 1828, 1082),
                    cross: true,
                }],
                ..View::default()
            })
        }

        fn click(&mut self, x: i32, y: i32) -> Result<(), String> {
            let mut s = self.0.borrow_mut();
            if x < 300 {
                s.title = "Spotify".into();
                return Ok(());
            }
            if s.lost > 0 {
                s.lost -= 1;
                return Ok(());
            }
            if y < TOP_Y - PITCH / 2 {
                // A header sorts by its column: `#` back to the list's own.
                assert!((410..440).contains(&x), "only `#` is clicked");
                s.sorted = None;
                return Ok(());
            }
            s.clicked = true;
            let n = (y - TOP_Y) / PITCH;
            s.selected = Some(s.drawn(s.top + n as usize));
            Ok(())
        }

        fn key(&mut self, _: i32, _: i32, _: Key) -> Result<(), String> {
            Err("no key is pressed".into())
        }

        fn enter(&mut self, x: i32, _: i32, text: &str) -> Result<(), String> {
            let mut s = self.0.borrow_mut();
            // Between the arrow at its left and the cross at its right.
            assert!((1545..1735).contains(&x) && s.title == "Spotify");
            s.searched.push(text.into());
            s.rows = s.results.clone();
            // The first of them comes selected.
            (s.top, s.selected) = (0, (!s.rows.is_empty()).then_some(0));
            s.clicked = false;
            Ok(())
        }

        fn close(&mut self, _: &Shown) -> Result<(), String> {
            Err("no dialog".into())
        }

        fn escape(&mut self, _: &Shown) -> Result<(), String> {
            Err("no dialog".into())
        }

        fn wheel(&mut self, _: i32, _: i32, notches: i32) -> Result<(), String> {
            let mut s = self.0.borrow_mut();
            let most = s.rows.len().saturating_sub(SHOWN) as i32;
            s.top = (s.top as i32 - notches * TURN).clamp(0, most) as usize;
            Ok(())
        }

        fn wait(&mut self, _: u64) {}

        fn read_closely(&mut self, _: &View, _: Rect) -> Result<Read, String> {
            Ok(Read::default())
        }
    }

    impl Keys for Fake {
        fn press(&mut self, b: Button) -> Result<(), String> {
            let mut s = self.0.borrow_mut();
            assert_eq!(b, Button::Load(2));
            let r = s.rows[s.selected.unwrap()].clone();
            s.deck = Some((r.title, r.artist));
            s.loads += 1;
            Ok(())
        }

        fn look(&mut self, _: bool) -> Result<Look, String> {
            let s = self.0.borrow();
            Ok(Look {
                place: "Spotify".into(),
                decks: vec![None, s.deck.clone()],
                playing: vec![Some(false), Some(s.plays)],
                analysed: vec![false, s.deck.is_some()],
                ..Look::default()
            })
        }

        fn detailed(&mut self) -> Option<Vec<Listed>> {
            let mut s = self.0.borrow_mut();
            let filled = s.unfilled == 0;
            s.unfilled = s.unfilled.saturating_sub(1);
            let of = |(i, row): (usize, &Row)| Listed {
                row: row.clone(),
                length_ms: match filled {
                    true => 200_000 + i as u64 * 1000,
                    false => 0,
                },
                bpm: None,
            };
            Some(s.rows.iter().enumerate().map(of).collect())
        }

        fn listed(&mut self) -> Option<Browser> {
            let s = self.0.borrow();
            Some(Browser {
                playlist: s.title.clone(),
                rows: s.rows.clone(),
                selected: s.selected,
            })
        }

        fn refused(&mut self) -> Option<String> {
            None
        }

        fn wait(&mut self, _: u64) {}
    }

    fn rows(from: usize, n: usize) -> Vec<Row> {
        (from..from + n)
            .map(|i| Row {
                title: format!("Mix{i}"),
                artist: "Supermode".into(),
                path: format!("spotify:track:id{i}"),
            })
            .collect()
    }

    fn rekordbox() -> Fake {
        Fake(Rc::new(RefCell::new(State {
            title: "NYE".into(),
            rows: rows(900, 3),
            results: rows(0, 40),
            ..State::default()
        })))
    }

    fn load(f: &Fake, id: &str) -> Result<Row, Fault> {
        let mut hands = MidiHands::new(f.clone(), Arc::default());
        load_found(&mut hands, &mut Drive::new(f.clone()), "Supermode", id, 2)
    }

    /// **The result with the song's id is loaded**, whether it shows or is
    /// further down the list.
    #[test]
    fn the_result_with_the_id_is_loaded() {
        for n in [0, 3, 31, 39] {
            let f = rekordbox();
            assert_eq!(load(&f, &format!("id{n}")), Ok(rows(n, 1)[0].clone()));
            let s = f.0.borrow();
            assert_eq!(s.deck, Some((format!("Mix{n}"), "Supermode".into())));
            assert_eq!((s.loads, s.searched.join("|")), (1, "Supermode".into()));
        }
    }

    /// **A list sorted by its titles is put back in its own order before a row
    /// of it is chosen**, or another song's would be.
    #[test]
    fn a_sorted_list_is_put_in_order_first() {
        let f = rekordbox();
        f.0.borrow_mut().rows = rows(0, 40);
        f.0.borrow_mut().sorted = Some((0..40).map(|i| i * 7 % 40).collect());
        let mut hands = MidiHands::new(f.clone(), Arc::default());
        let mut screen = Drive::new(f.clone());
        let (source, path) = (Source::Spotify, "spotify:track:id12");
        show_found(&mut hands, &mut screen, source, "Mix12", path).unwrap();
        let s = f.0.borrow();
        assert_eq!((s.sorted.is_none(), s.selected), (true, Some(12)));
    }

    /// **A song rekordbox's own collection shows is searched for all the same**:
    /// the rows drawn there are not in the order memory gives them.
    #[test]
    fn no_row_is_chosen_in_the_collection() {
        let f = rekordbox();
        f.0.borrow_mut().title = "Collection".into();
        f.0.borrow_mut().rows = rows(5, 60);
        let mut hands = MidiHands::new(f.clone(), Arc::default());
        let mut screen = Drive::new(f.clone());
        let (source, path) = (Source::Spotify, "spotify:track:id12");
        show_found(&mut hands, &mut screen, source, "Mix12", path).unwrap();
        let s = f.0.borrow();
        assert_eq!(
            (s.searched.join("|"), s.selected),
            ("Mix12".into(), Some(12))
        );
    }

    /// **A search that brings nothing is said to**: it is not a fault of
    /// rekordbox's, and other words may.
    #[test]
    fn a_search_that_brings_nothing_is_said() {
        let f = rekordbox();
        f.0.borrow_mut().results.clear();
        assert_eq!(load(&f, "id2"), Err(Fault::NoEffect(NOTHING.into())));
        assert_eq!(f.0.borrow().loads, 0);
    }

    /// **No other recording is loaded for one the search does not bring**,
    /// and none onto a deck that plays.
    #[test]
    fn another_recording_is_never_loaded() {
        let f = rekordbox();
        assert_eq!(load(&f, "elsewhere"), Err(Fault::Refused(ABSENT.into())));
        assert_eq!(f.0.borrow().loads, 0);
        let f = rekordbox();
        f.0.borrow_mut().deck = Some(("On Air".into(), "Someone".into()));
        f.0.borrow_mut().plays = true;
        assert!(matches!(load(&f, "id1"), Err(Fault::Refused(_))));
        assert_eq!(f.0.borrow().loads, 0);
    }

    /// **What a search brings is read whole, each row with its length**, waited
    /// for as the rows come before their lengths; and
    /// a track it does not bring is added to nothing.
    #[test]
    fn what_a_search_brings_is_read() {
        let f = rekordbox();
        f.0.borrow_mut().unfilled = 3;
        let mut hands = MidiHands::new(f.clone(), Arc::default());
        let mut screen = Drive::new(f.clone());
        let got = look_for(&mut hands, &mut screen, Source::Spotify, "Mix").unwrap();
        assert_eq!((got.len(), got[2].length_ms), (40, 202_000));
        assert_eq!(got[2].row, rows(2, 1)[0]);
        let to = (Source::Spotify, "NYE");
        assert_eq!(
            add_found(&mut hands, &mut screen, to, "Else", "spotify:track:no"),
            Err(Fault::Refused(ABSENT.into()))
        );
        f.0.borrow_mut().results.clear();
        let got = look_for(&mut hands, &mut screen, Source::Spotify, "None").unwrap();
        assert_eq!(got, []);
    }

    /// **The row chosen is sent to a deck and not waited for**; another than
    /// it is not, nor anything onto a deck that plays.
    #[test]
    fn a_chosen_row_is_sent_to_a_deck() {
        let f = rekordbox();
        let mut hands = MidiHands::new(f.clone(), Arc::default());
        let mut screen = Drive::new(f.clone());
        look_for(&mut hands, &mut screen, Source::Spotify, "Mix").unwrap();
        choose(&mut hands, &mut screen, "spotify:track:id3").unwrap();
        assert!(matches!(
            hands.begin_load(2, "spotify:track:id4"),
            Err(Fault::NotFound(_))
        ));
        assert_eq!(hands.begin_load(2, "spotify:track:id3"), Ok(()));
        f.0.borrow_mut().plays = true;
        assert!(matches!(
            hands.begin_load(2, "spotify:track:id3"),
            Err(Fault::Refused(_))
        ));
        assert_eq!(f.0.borrow().loads, 1);
    }

    /// **A row is chosen by a click, though it came selected and the first
    /// click was lost.**
    #[test]
    fn a_row_selected_already_is_clicked() {
        for (lost, n) in [(0, 0), (1, 0), (2, 0), (1, 5)] {
            let f = rekordbox();
            let mut hands = MidiHands::new(f.clone(), Arc::default());
            let mut screen = Drive::new(f.clone());
            look_for(&mut hands, &mut screen, Source::Spotify, "Mix").unwrap();
            f.0.borrow_mut().lost = lost;
            choose(&mut hands, &mut screen, &format!("spotify:track:id{n}")).unwrap();
            let s = f.0.borrow();
            assert_eq!((s.clicked, s.selected), (true, Some(n)), "{lost} lost");
        }
    }

    /// **A search after another looks at the screen once.**
    #[test]
    fn a_second_search_looks_once() {
        let f = rekordbox();
        let mut screen = Drive::new(f.clone());
        screen.search(Source::Spotify, "One").unwrap();
        f.0.borrow_mut().looks = 0;
        screen.search(Source::Spotify, "Two").unwrap();
        assert_eq!(f.0.borrow().looks, 1);
        assert_eq!(f.0.borrow().searched, ["One", "Two"]);
    }
}
