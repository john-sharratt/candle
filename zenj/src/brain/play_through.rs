//! A playlist played through (§5.6): its rows strictly in the order listed,
//! each loaded to the deck that is not on air while the row before it plays,
//! mixed in by the planner's transition at the playing track's outro, and the
//! set ended with the last row — after which the decks stay quiet until the
//! set is let go. What it holds is what it has put where — a
//! deck's row is known by the load that put it there, never by its title,
//! which rekordbox may show sealed — and [`PlayThrough::step`] says, from the
//! decks as read, the one thing to do next; the brain does it.

use crate::deck::browser::Row;
use crate::next::Source;
use crate::rekordbox::scenario::target::Target;

/// Loads of one row that fail before it is passed over.
pub const TRIES: u32 = 2;

/// A deck as the set reads it.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Deck {
    pub loaded: bool,
    pub playing: bool,
}

/// Decks 1 and 2 as read, and who has them.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct View {
    pub decks: [Deck; 2],
    /// The deck on air.
    pub on_air: Option<u8>,
    /// Whether ZenJ has the decks: a person who takes them stops the set
    /// working them until they are handed back.
    pub ours: bool,
    /// Whether a transition is armed.
    pub armed: bool,
}

/// The one thing to do next.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Step {
    Wait,
    /// Row `row` loaded to `deck`, which does not play.
    Load {
        deck: u8,
        row: usize,
    },
    /// Nothing is on air: `deck`, holding `row`, started.
    Play {
        deck: u8,
        row: usize,
    },
    /// Row `row`, waiting on the deck not on air, mixed in.
    Mix {
        row: usize,
    },
    /// The last row is on air, on `deck`: the set ends with it.
    Last {
        deck: u8,
    },
    /// Every row has played and nothing is on air: said once, and the set
    /// holds the decks quiet until it is let go.
    Done,
}

/// A playlist being played through.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PlayThrough {
    pub source: Source,
    pub playlist: String,
    /// Its rows, as read when the set began.
    pub rows: Vec<Row>,
    /// The row each deck holds, as the set loaded it: deck 1's first.
    held: [Option<usize>; 2],
    /// The row to play next.
    next: usize,
    /// The row on air, once one of the set's is.
    playing: Option<usize>,
    /// A load under way: to which deck, which row.
    loading: Option<(u8, usize)>,
    /// The row a mix was armed for.
    armed: Option<usize>,
    /// The row a deck was started for.
    started: Option<usize>,
    /// Loads of the next row that failed.
    failed: u32,
    /// Whether the set's end was said.
    ended: bool,
    /// Whether it was said that every row has played.
    done: bool,
}

impl PlayThrough {
    /// `rows` of `source`'s `playlist`, played from row `from`.
    pub fn new(source: Source, playlist: String, rows: Vec<Row>, from: usize) -> PlayThrough {
        PlayThrough {
            source,
            playlist,
            rows,
            held: [None; 2],
            next: from,
            playing: None,
            loading: None,
            armed: None,
            started: None,
            failed: 0,
            ended: false,
            done: false,
        }
    }

    /// Where row `row` is: this playlist, the row by number.
    pub fn target(&self, row: usize) -> Target {
        Target {
            source: self.source,
            playlist: self.playlist.clone(),
            song: format!("#{row}"),
        }
    }

    /// The row to play next, while there is one.
    pub fn next(&self) -> Option<(usize, &Row)> {
        self.rows.get(self.next).map(|r| (self.next, r))
    }

    /// The row on air, once one of the set's is.
    pub fn playing(&self) -> Option<(usize, &Row)> {
        let n = self.playing?;
        self.rows.get(n).map(|r| (n, r))
    }

    /// Row `row` in one line: its place, artist and title.
    pub fn named(&self, row: usize) -> String {
        match self.rows.get(row) {
            Some(r) => format!("#{row} of {} — {} — {}", self.rows.len(), r.artist, r.title),
            None => format!("#{row}"),
        }
    }

    /// A load of `row` to `deck` begun.
    pub fn loading(&mut self, deck: u8, row: usize) {
        self.loading = Some((deck, row));
    }

    /// A load of `row` to `deck` done, `ok` or not; the row passed over, when
    /// it has failed [`TRIES`] times.
    pub fn loaded(&mut self, deck: u8, row: usize, ok: bool) -> Option<usize> {
        self.loading = None;
        if ok {
            self.held[usize::from(deck - 1)] = Some(row);
            self.failed = 0;
            return None;
        }
        self.failed += 1;
        if self.failed < TRIES || row != self.next {
            return None;
        }
        self.failed = 0;
        self.next += 1;
        Some(row)
    }

    /// The deck that holds `row`, as the set loaded it.
    fn holding(&self, row: usize) -> Option<u8> {
        (1..=2).find(|&n| self.held[usize::from(n - 1)] == Some(row))
    }

    /// The one thing to do next, the decks as `v` reads them.
    pub fn step(&mut self, v: &View) -> Step {
        for (held, d) in self.held.iter_mut().zip(v.decks) {
            if !d.loaded {
                *held = None;
            }
        }
        if let Some(r) = v
            .on_air
            .filter(|n| (1..=2).contains(n))
            .and_then(|n| self.held[usize::from(n - 1)])
        {
            self.playing = Some(r);
            self.next = self.next.max(r + 1);
        }
        if self.loading.is_some() || !v.ours {
            return Step::Wait;
        }
        let Some(a) = v.on_air.filter(|n| (1..=2).contains(n)) else {
            if self.next >= self.rows.len() {
                if self.done {
                    return Step::Wait;
                }
                self.done = true;
                return Step::Done;
            }
            return match self.holding(self.next) {
                Some(deck) if self.started != Some(self.next) => {
                    self.started = Some(self.next);
                    Step::Play {
                        deck,
                        row: self.next,
                    }
                }
                Some(_) => Step::Wait,
                None => Step::Load {
                    deck: 1,
                    row: self.next,
                },
            };
        };
        if self.next >= self.rows.len() {
            if self.ended {
                return Step::Wait;
            }
            self.ended = true;
            return Step::Last { deck: a };
        }
        let b = 3 - a;
        if v.decks[usize::from(b - 1)].playing {
            return Step::Wait;
        }
        if self.held[usize::from(b - 1)] != Some(self.next) {
            return Step::Load {
                deck: b,
                row: self.next,
            };
        }
        if v.armed || self.armed == Some(self.next) {
            return Step::Wait;
        }
        self.armed = Some(self.next);
        Step::Mix { row: self.next }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::rekordbox::scenario::fake_keys::row;

    fn set(n: usize, from: usize) -> PlayThrough {
        let rows = (0..n).map(|i| row(&format!("T{i}"), "A")).collect();
        PlayThrough::new(Source::Spotify, "NYE 2027".into(), rows, from)
    }

    /// Decks 1 and 2: loaded, and playing, as each pair says; ZenJ's.
    fn view(one: (bool, bool), two: (bool, bool), on_air: Option<u8>) -> View {
        let seen = |(loaded, playing)| Deck { loaded, playing };
        View {
            decks: [seen(one), seen(two)],
            on_air,
            ours: true,
            armed: false,
        }
    }

    /// `row` loaded to `deck`, as the brain does on a [`Step::Load`].
    fn load(p: &mut PlayThrough, deck: u8, row: usize) {
        p.loading(deck, row);
        assert_eq!(p.loaded(deck, row, true), None);
    }

    /// **From what is on air, every row in order**: the first row is loaded
    /// to the deck not on air and mixed in once; on air, the next is loaded
    /// to the deck it left, mixed in, and so on; the last on air ends the
    /// set, once, and when it is over the set is done.
    #[test]
    fn every_row_is_played_in_order() {
        let mut p = set(3, 0);
        let opener = view((true, true), (false, false), Some(1));
        assert_eq!(p.step(&opener), Step::Load { deck: 2, row: 0 });
        p.loading(2, 0);
        assert_eq!(p.step(&opener), Step::Wait, "one load at a time");
        assert_eq!(p.loaded(2, 0, true), None);
        let waiting = view((true, true), (true, false), Some(1));
        assert_eq!(p.step(&waiting), Step::Mix { row: 0 });
        assert_eq!(p.step(&waiting), Step::Wait, "mixed once");
        let mixing = view((true, true), (true, true), Some(1));
        assert_eq!(p.step(&mixing), Step::Wait);
        assert_eq!(p.playing(), None, "the opener is not the set's");
        let on = view((true, false), (true, true), Some(2));
        assert_eq!(p.step(&on), Step::Load { deck: 1, row: 1 });
        assert_eq!(p.playing().map(|(n, _)| n), Some(0));
        load(&mut p, 1, 1);
        assert_eq!(
            p.step(&view((true, false), (true, true), Some(2))),
            Step::Mix { row: 1 }
        );
        assert_eq!(
            p.step(&view((true, true), (true, false), Some(1))),
            Step::Load { deck: 2, row: 2 }
        );
        load(&mut p, 2, 2);
        assert_eq!(
            p.step(&view((true, true), (true, false), Some(1))),
            Step::Mix { row: 2 }
        );
        let last = view((true, false), (true, true), Some(2));
        assert_eq!(p.step(&last), Step::Last { deck: 2 });
        assert_eq!(p.step(&last), Step::Wait, "said once");
        assert_eq!(p.next(), None);
        let over = view((true, false), (true, false), None);
        assert_eq!(p.step(&over), Step::Done);
        assert_eq!(p.step(&over), Step::Wait, "said once, then quiet");
    }

    /// **Nothing on air: the first row is loaded to deck 1 and started**,
    /// once — Play toggles, so it is never pressed twice for a row.
    #[test]
    fn from_silence_the_first_row_is_started() {
        let mut p = set(2, 1);
        let silent = view((false, false), (false, false), None);
        assert_eq!(p.step(&silent), Step::Load { deck: 1, row: 1 });
        load(&mut p, 1, 1);
        let held = view((true, false), (false, false), None);
        assert_eq!(p.step(&held), Step::Play { deck: 1, row: 1 });
        assert_eq!(p.step(&held), Step::Wait, "pressed once");
        assert_eq!(
            p.step(&view((true, true), (false, false), Some(1))),
            Step::Last { deck: 1 },
            "row 1 of 2 is the last"
        );
    }

    /// **A mix that never came leaves the next row to start cold**: the
    /// track on air ends with the next row waiting, and the waiting deck is
    /// started.
    #[test]
    fn a_row_left_waiting_starts_when_the_track_ends() {
        let mut p = set(3, 0);
        load(&mut p, 2, 0);
        assert_eq!(
            p.step(&view((true, true), (true, false), Some(1))),
            Step::Mix { row: 0 }
        );
        assert_eq!(
            p.step(&view((true, false), (true, false), None)),
            Step::Play { deck: 2, row: 0 }
        );
    }

    /// **A row that will not load is tried again, then passed over**, and
    /// the one after it loaded.
    #[test]
    fn a_row_that_will_not_load_is_passed_over() {
        let mut p = set(3, 0);
        let opener = view((true, true), (false, false), Some(1));
        assert_eq!(p.step(&opener), Step::Load { deck: 2, row: 0 });
        p.loading(2, 0);
        assert_eq!(p.loaded(2, 0, false), None, "tried again");
        assert_eq!(p.step(&opener), Step::Load { deck: 2, row: 0 });
        p.loading(2, 0);
        assert_eq!(p.loaded(2, 0, false), Some(0), "passed over");
        assert_eq!(p.step(&opener), Step::Load { deck: 2, row: 1 });
    }

    /// **The decks a person holds are left alone**, and a row on a deck
    /// since emptied is forgotten: it is loaded again.
    #[test]
    fn a_persons_decks_are_left_alone() {
        let mut p = set(2, 0);
        load(&mut p, 2, 0);
        let mut theirs = view((true, true), (true, false), Some(1));
        theirs.ours = false;
        assert_eq!(p.step(&theirs), Step::Wait);
        let emptied = view((true, true), (false, false), Some(1));
        assert_eq!(p.step(&emptied), Step::Load { deck: 2, row: 0 });
        let mut armed = view((true, true), (true, false), Some(1));
        load(&mut p, 2, 0);
        armed.armed = true;
        assert_eq!(p.step(&armed), Step::Wait, "a transition armed already");
    }

    /// **A row is found by its number, and said by its place.**
    #[test]
    fn a_row_is_its_number_in_the_playlist() {
        let p = set(3, 0);
        assert_eq!(p.target(2).to_string(), "Spotify/NYE 2027/#2");
        assert_eq!(p.named(1), "#1 of 3 — A — T1");
        assert_eq!(
            p.next().map(|(n, r)| (n, r.title.as_str())),
            Some((0, "T0"))
        );
    }
}
