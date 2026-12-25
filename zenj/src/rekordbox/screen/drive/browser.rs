//! rekordbox's browser as one reading of the screen shows it (§6.4): the
//! tree of sources and playlists on the left, the open list's title, and its
//! rows under the column headers. The list is told from the tree by its
//! column headers — `#`, `Preview`, `Track Title`, … — whose leftmost lies
//! right of every tree item; a row's words fall under the header whose column
//! they start in.

use super::super::ocr::{union, Line, Read, Word};
use super::super::pixels::Rect;

/// The list's column headers rekordbox draws, as they read.
pub const HEADERS: [&str; 13] = [
    "#",
    "Preview",
    "Artwork",
    "Track Title",
    "Artist",
    "Album",
    "Genre",
    "BPM",
    "Rating",
    "Time",
    "Key",
    "Grouping",
    "Date Added",
];

/// How far left of the leftmost column header the list begins, with no title
/// read.
const LIST_MARGIN: i32 = 100;
/// How far left of the leftmost header the list's title may be.
const TITLE_REACH: i32 = 200;
/// How far in from the list's left its title begins.
const TITLE_INSET: i32 = 12;
/// How far above the headers the list's title lies (25 on BlackWorld); the
/// tree's first rows, and a source's `Log in` beside its root, lie 40 and
/// more above.
const TITLE_ABOVE: (i32, i32) = (15, 32);
/// Words this close in height are on one row.
const ROW_SLACK: i32 = 5;
/// The most scraps a tree item's picture is read as before its name.
const SCRAPS: usize = 2;

/// `s` as names are compared: lower case, letters and digits alone.
pub fn plain(s: &str) -> String {
    s.chars()
        .filter(|c| c.is_alphanumeric())
        .flat_map(char::to_lowercase)
        .collect()
}

/// One column header and where its column begins.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Column {
    pub name: &'static str,
    pub x: i32,
}

/// One row of the open list: its words by column.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Row {
    pub y: i32,
    pub title: String,
    pub artist: String,
    pub bpm: String,
    pub time: String,
    /// Where its title is, to click.
    pub at: Rect,
}

/// The browser as one reading shows it.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Browser {
    /// The tree's lines, top to bottom.
    pub tree: Vec<Line>,
    /// The open list's title line: `NYE 2027 (38 Tracks)`, or a source's name.
    pub title: Option<Line>,
    pub columns: Vec<Column>,
    pub rows: Vec<Row>,
    /// Where the list begins: right of every tree item.
    pub list_left: i32,
}

/// The headers no tree item is named: where the list begins is told by them,
/// since the collection's tree holds items named `Genre`, `Artist`, `Album`
/// and `Date Added`, at the headers' height.
const LIST_ONLY: [&str; 4] = ["#", "Preview", "Artwork", "Track Title"];

/// The middle of the column headers' line, when a list is showing.
pub(super) fn headers_y(read: &Read) -> Option<i32> {
    header_line(read).map(|(l, _)| l.at.centre().1)
}

/// The column headers' line: the one holding the most of them, those left of
/// the first that only the list has dropped as the tree's.
fn header_line(read: &Read) -> Option<(&Line, Vec<Column>)> {
    read.lines
        .iter()
        .map(|l| {
            let mut c = columns_in(read, l.at.y);
            let anchor = c
                .iter()
                .filter(|c| LIST_ONLY.contains(&c.name))
                .map(|c| c.x)
                .min();
            match anchor {
                Some(a) => c.retain(|c| c.x >= a - 10),
                None => c.clear(),
            }
            // Each header once, its leftmost left of the tree's dropped.
            let mut seen = Vec::new();
            c.retain(|c| match seen.contains(&c.name) {
                true => false,
                false => {
                    seen.push(c.name);
                    true
                }
            });
            (l, c)
        })
        .filter(|(_, c)| c.len() >= 3)
        .max_by_key(|(_, c)| c.len())
}

/// The headers read at height `y`, by where each begins.
fn columns_in(read: &Read, y: i32) -> Vec<Column> {
    let mut out = Vec::new();
    for l in read
        .lines
        .iter()
        .filter(|l| (l.at.y - y).abs() <= ROW_SLACK)
    {
        // `#` has no letter or digit to compare: it is its word.
        if let Some(w) = l.words.iter().find(|w| w.text.trim() == "#") {
            out.push(Column {
                name: "#",
                x: w.at.x,
            });
        }
        for name in HEADERS.into_iter().filter(|n| *n != "#") {
            for r in (Read {
                lines: vec![l.clone()],
            })
            .find(name)
            {
                out.push(Column { name, x: r.x });
            }
        }
    }
    out.sort_by_key(|c| c.x);
    out
}

/// The columns that are pictures, whose words are no track's.
const PICTURES: [&str; 2] = ["Preview", "Artwork"];

/// How the explicit badge drawn at a title's end reads: a word of its own,
/// or a glyph run into a closing bracket (`Simple Things (Remix)ß` on
/// BlackWorld).
const BADGES: [&str; 5] = ["E", "El", "[E]", "ß", "IE"];

/// `title` without the explicit badge rekordbox draws after it.
fn unbadged(title: &str) -> String {
    let t = title.trim();
    if let Some((rest, last)) = t.rsplit_once(' ') {
        if BADGES.contains(&last) {
            return rest.trim_end().to_string();
        }
    }
    for b in ["ß", "E", "El"] {
        if let Some(rest) = t.strip_suffix(b) {
            if rest.ends_with([')', ']']) {
                return rest.to_string();
            }
        }
    }
    t.to_string()
}

/// The column a word at `x` falls in: the last header beginning at or left of
/// it, with a little slack for a centred number.
fn column_at(columns: &[Column], x: i32) -> Option<&'static str> {
    columns.iter().rev().find(|c| x + 12 >= c.x).map(|c| c.name)
}

impl Browser {
    /// The browser in `read`.
    pub fn of(read: &Read) -> Browser {
        let Some((header, columns)) = header_line(read) else {
            return Browser {
                tree: read.lines.clone(),
                ..Browser::default()
            };
        };
        let head_y = header.at.y;
        // The list's title — its playlist's or its source's name — begins at
        // the list's left, a little in; the headers' leftmost may be missed
        // (`#` is one glyph), so the title says where the list begins when it
        // is read.
        let near = columns.first().map_or(0, |c| c.x) - TITLE_REACH;
        let title = read
            .lines
            .iter()
            .filter(|l| {
                let above = head_y - l.at.y;
                l.at.x >= near && (TITLE_ABOVE.0..=TITLE_ABOVE.1).contains(&above)
            })
            .min_by_key(|l| l.at.x)
            .cloned();
        let list_left = match &title {
            Some(t) => t.at.x - TITLE_INSET,
            None => columns.first().map_or(0, |c| c.x) - LIST_MARGIN,
        };
        let tree: Vec<Line> = read
            .lines
            .iter()
            .filter(|l| l.at.x + l.at.w <= list_left)
            .cloned()
            .collect();
        // Every word right of the tree and below the headers, by row — but
        // none drawn in a picture: an album's art carries words of its own
        // (`A STATE OF TRANCE`) at a height between two rows.
        let mut words: Vec<&Word> = read
            .lines
            .iter()
            .flat_map(|l| l.words.iter())
            .filter(|w| w.at.x >= list_left && w.at.y > head_y + ROW_SLACK)
            .filter(|w| !PICTURES.contains(&column_at(&columns, w.at.x).unwrap_or("")))
            .collect();
        words.sort_by_key(|w| (w.at.y, w.at.x));
        let mut rows: Vec<Vec<&Word>> = Vec::new();
        // A word joins the row whose top is near its own, or whose height
        // holds its middle: a lone `-` is boxed lower than the words around
        // it.
        let joins = |first: &Word, w: &Word| {
            let middle = w.at.y + w.at.h / 2;
            (first.at.y - w.at.y).abs() <= ROW_SLACK
                || (first.at.y..=first.at.y + first.at.h).contains(&middle)
        };
        for w in words {
            match rows.last_mut() {
                Some(r) if joins(r[0], w) => r.push(w),
                _ => rows.push(vec![w]),
            }
        }
        let rows = rows
            .into_iter()
            .filter_map(|ws| {
                let cell = |name: &str| -> (String, Vec<Rect>) {
                    let mut ws: Vec<&&Word> = ws
                        .iter()
                        .filter(|w| column_at(&columns, w.at.x) == Some(name))
                        .collect();
                    ws.sort_by_key(|w| w.at.x);
                    (
                        ws.iter()
                            .map(|w| w.text.as_str())
                            .collect::<Vec<_>>()
                            .join(" "),
                        ws.iter().map(|w| w.at).collect(),
                    )
                };
                let (title, boxes) = cell("Track Title");
                let title = unbadged(&title);
                (!title.is_empty()).then(|| Row {
                    y: ws[0].at.y,
                    title,
                    artist: cell("Artist").0,
                    bpm: cell("BPM").0,
                    time: cell("Time").0,
                    at: union(&boxes),
                })
            })
            .collect();
        Browser {
            tree,
            title,
            columns,
            rows,
            list_left,
        }
    }

    /// The tree line that is `name` alone — a source's root, `▼ Spotify`
    /// read as `V Spotify`, counted as its name — or else holds it as a
    /// whole line, top to bottom. Failing that, a line that is `name` after
    /// a scrap or two its picture was read as (`V-' Yen 2019`, `E Makes It
    /// Wetter` on BlackWorld, 2026-12-03): a scrap is a word of one
    /// character, or one holding what is no letter or digit — never a word,
    /// so `My Collection` is not `Collection`.
    pub fn item(&self, name: &str) -> Option<&Line> {
        let want = plain(name);
        let bare = |l: &Line| {
            let t = l.text.trim();
            let t = t
                .strip_prefix("V ")
                .or_else(|| t.strip_prefix("> "))
                .or_else(|| t.strip_prefix("▼ "))
                .or_else(|| t.strip_prefix("▶ "))
                .unwrap_or(t);
            plain(t)
        };
        let scrap = |w: &Word| {
            let t = w.text.trim();
            t.chars().count() == 1 || t.chars().any(|c| !c.is_alphanumeric())
        };
        let after_scraps = |l: &Line| {
            (1..=SCRAPS.min(l.words.len().saturating_sub(1))).any(|k| {
                l.words[..k].iter().all(scrap) && {
                    let rest: Vec<&str> = l.words[k..].iter().map(|w| w.text.as_str()).collect();
                    plain(&rest.join(" ")) == want
                }
            })
        };
        // Without headers the tree is every line read, and the open folder'"'"'s
        // name is also the title of its empty list: the tree'"'"'s own lies left.
        if self.columns.is_empty() {
            let left = |is: &dyn Fn(&Line) -> bool| {
                let named = self.tree.iter().filter(|l| is(l));
                named.min_by_key(|l| l.at.x)
            };
            return left(&|l| bare(l) == want).or_else(|| left(&after_scraps));
        }
        let tree = || self.tree.iter();
        tree()
            .find(|l| bare(l) == want)
            .or_else(|| tree().find(|l| after_scraps(l)))
    }

    /// The open list's name and how many tracks it says it holds, from its
    /// title `NAME (N Tracks)`.
    pub fn open(&self) -> Option<(String, Option<u32>)> {
        let t = self.title.as_ref()?.text.trim();
        match t.rsplit_once('(') {
            Some((name, rest)) if rest.to_lowercase().contains("track") => {
                let n = rest
                    .chars()
                    .filter(char::is_ascii_digit)
                    .collect::<String>();
                Some((name.trim().to_string(), n.parse().ok()))
            }
            _ => Some((t.to_string(), None)),
        }
    }

    /// The row whose title is `title`, its artist `artist` when given.
    pub fn row(&self, title: &str, artist: Option<&str>) -> Option<&Row> {
        let (t, a) = (plain(title), artist.map(plain));
        self.rows.iter().find(|r| {
            plain(&r.title) == t && a.as_ref().is_none_or(|a| plain(&r.artist).starts_with(a))
        })
    }
}

#[cfg(test)]
pub mod fixture {
    //! Readings as Windows' OCR gave them on BlackWorld's rekordbox.

    use super::super::super::ocr::{union, Line, Read, Word};
    use super::super::super::pixels::Rect;

    /// A line of words, each `(text, x, y, w)`, ten pixels high.
    pub fn line(words: &[(&str, i32, i32, i32)]) -> Line {
        let words: Vec<Word> = words
            .iter()
            .map(|&(t, x, y, w)| Word {
                text: t.into(),
                at: Rect::new(x, y, w, 10),
            })
            .collect();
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

    /// The collection open, as read 2026-12-02: the tree — its `Date Added`
    /// at the headers' height — the title, the headers and three rows.
    pub fn collection() -> Read {
        Read {
            lines: vec![
                line(&[("Collection", 62, 594, 58)]),
                line(&[("All", 64, 613, 14)]),
                line(&[("Date", 65, 635, 30), ("Added", 98, 635, 38)]),
                line(&[("Genre", 64, 658, 37)]),
                line(&[("Date", 2015, 639, 30), ("Added", 2048, 639, 38)]),
                line(&[
                    ("Collection", 481, 614, 70),
                    ("(32", 555, 614, 20),
                    ("Tracks)", 578, 614, 40),
                ]),
                line(&[("Preview", 552, 639, 47)]),
                line(&[("Artwork", 801, 639, 46)]),
                line(&[("Track", 902, 639, 30), ("Title", 935, 639, 27)]),
                line(&[("Artist", 1061, 639, 31)]),
                line(&[("BPM", 1542, 639, 28)]),
                line(&[("Time", 1754, 639, 29)]),
                line(&[("Techno", 899, 658, 40), ("1", 943, 658, 8)]),
                line(&[("rekordbox", 1060, 658, 59)]),
                line(&[("136.00", 1587, 658, 39)]),
                line(&[("00:01", 1806, 658, 31)]),
                line(&[("HORN", 900, 1033, 38)]),
                line(&[("HORN", 900, 1052, 38)]),
                line(&[
                    ("Demo", 900, 1070, 35),
                    ("Track", 938, 1070, 30),
                    ("2", 972, 1070, 8),
                ]),
                line(&[("Loopmasters", 1060, 1070, 76)]),
                line(&[("120.00", 1587, 1070, 39)]),
                line(&[("0208", 1806, 1070, 33)]),
            ],
        }
    }
}

#[cfg(test)]
mod tests {
    use super::fixture::{collection, line};
    use super::*;

    /// **The collection reads to its tree, its title and its rows**: the
    /// tree's three items left of the list, `Collection (32 Tracks)`, and
    /// each row's title, artist, tempo and time under their headers.
    #[test]
    fn the_collection_reads_to_its_tree_title_and_rows() {
        let b = Browser::of(&collection());
        assert_eq!(
            b.tree.iter().map(|l| l.text.as_str()).collect::<Vec<_>>(),
            ["Collection", "All", "Date Added", "Genre"]
        );
        assert_eq!(
            b.columns.last().map(|c| (c.name, c.x)),
            Some(("Date Added", 2015)),
            "the list's Date Added, not the tree's"
        );
        assert_eq!(b.open(), Some(("Collection".into(), Some(32))));
        assert_eq!(b.list_left, 469, "the title's left, a little out");
        let t: Vec<(&str, &str, &str)> = b
            .rows
            .iter()
            .map(|r| (r.title.as_str(), r.artist.as_str(), r.bpm.as_str()))
            .collect();
        assert_eq!(
            t,
            [
                ("Techno 1", "rekordbox", "136.00"),
                ("HORN", "", ""),
                ("HORN", "", ""),
                ("Demo Track 2", "Loopmasters", "120.00")
            ]
        );
        let demo = b.row("demo track 2", Some("Loopmasters")).unwrap();
        assert_eq!((demo.at.x, demo.at.y), (900, 1070));
        assert_eq!(b.row("Demo Track 9", None), None);
    }

    /// **A tree item is its whole line**: `V Spotify` is the Spotify root,
    /// and `Collection` is not found in `My Collection`.
    #[test]
    fn a_tree_item_is_its_whole_line() {
        let b = Browser {
            tree: vec![
                line(&[("V", 69, 625, 8), ("Spotify", 80, 625, 51)]),
                line(&[("My", 134, 675, 20), ("Collection", 158, 675, 60)]),
            ],
            ..Browser::default()
        };
        assert_eq!(b.item("Spotify").map(|l| l.at.y), Some(625));
        assert!(b.item("Collection").is_none());
        assert_eq!(b.item("my collection").map(|l| l.at.y), Some(675));
    }

    /// **A playlist's picture read before its name is passed over** (D29):
    /// Spotify's Your Library on BlackWorld, 2026-12-03 — `V-' Yen 2019`
    /// and `E Makes It Wetter` are Yen 2019 and Makes It Wetter; a word is
    /// never a scrap, and a whole line is found first.
    #[test]
    fn a_pictures_scraps_before_a_name_are_passed_over() {
        let b = Browser {
            tree: vec![
                line(&[
                    ("V-'", 135, 1044, 14),
                    ("Yen", 160, 1044, 24),
                    ("2019", 189, 1044, 30),
                ]),
                line(&[
                    ("E", 138, 877, 8),
                    ("Makes", 160, 877, 40),
                    ("It", 205, 877, 10),
                    ("Wetter", 220, 877, 40),
                ]),
                line(&[("A", 140, 900, 8), ("Song", 160, 900, 30)]),
                line(&[("Song", 160, 920, 30)]),
            ],
            ..Browser::default()
        };
        assert_eq!(b.item("Yen 2019").map(|l| l.at.y), Some(1044));
        assert_eq!(b.item("Makes It Wetter").map(|l| l.at.y), Some(877));
        assert_eq!(
            b.item("Song").map(|l| l.at.y),
            Some(920),
            "the whole line first"
        );
        assert!(b.item("2019").is_none(), "Yen is a word, not a scrap");
    }

    /// **The list begins at its title when `#` is not read**: TIDAL on
    /// BlackWorld, its `#` header missed, the list at 468 as drawn.
    #[test]
    fn the_list_begins_at_its_title() {
        let read = Read {
            lines: vec![
                line(&[("V", 69, 595, 8), ("Tidal", 80, 595, 38)]),
                line(&[("Tidal", 480, 614, 28)]),
                line(&[("Preview", 627, 639, 47)]),
                line(&[("Track", 977, 639, 30), ("Title", 1010, 639, 27)]),
                line(&[("Artist", 1137, 639, 31)]),
            ],
        };
        let b = Browser::of(&read);
        assert_eq!(b.list_left, 468);
        assert_eq!(b.open(), Some(("Tidal".into(), None)));
        assert_eq!(b.item("Tidal").map(|l| l.at.y), Some(595));
    }

    /// **A picture's words are no row, and the explicit badge is no part of a
    /// title**: NYE 2027 on BlackWorld, 2026-12-03 — the art of row 16 reads
    /// `ARMIN VAN BUUREN'S` and `A STATE OF TRANCE` across two heights, and
    /// row 14's badge ran into its title as `ß`.
    #[test]
    fn pictures_and_badges_are_no_part_of_rows() {
        let read = Read {
            lines: vec![
                line(&[
                    ("NYE", 478, 843, 30),
                    ("2027", 512, 843, 34),
                    ("(38", 550, 843, 24),
                    ("Tracks)", 578, 843, 50),
                ]),
                line(&[("Preview", 690, 878, 47)]),
                line(&[("Artwork", 1041, 878, 64)]),
                line(&[("Track", 1181, 878, 40), ("Title", 1225, 878, 41)]),
                line(&[("Artist", 1405, 878, 43)]),
                line(&[("BPM", 2078, 878, 39)]),
                line(&[("Simple", 1179, 1268, 50), ("Things", 1233, 1268, 50)]),
                line(&[("(Remix)ß", 1287, 1268, 70)]),
                line(&[("Miguel,", 1403, 1268, 60)]),
                line(&[("81.00", 2149, 1268, 46)]),
                line(&[("Feels", 1179, 1294, 45), ("E", 1370, 1294, 10)]),
                line(&[("Kiiara", 1403, 1294, 50)]),
                line(&[
                    ("ARMIN", 1030, 1316, 30),
                    ("VAN", 1063, 1316, 20),
                    ("BUUREN'S", 1086, 1316, 50),
                ]),
                line(&[("Promises", 1179, 1320, 70), ("My", 1330, 1320, 20)]),
                Line {
                    text: "-".into(),
                    at: Rect::new(1312, 1327, 6, 2),
                    words: vec![Word {
                        text: "-".into(),
                        at: Rect::new(1312, 1327, 6, 2),
                    }],
                },
                line(&[("A", 1030, 1327, 8), ("STATE", 1040, 1327, 30)]),
                line(&[("Andain,", 1403, 1320, 60)]),
                line(&[("133.00", 2140, 1320, 55)]),
            ],
        };
        let b = Browser::of(&read);
        let t: Vec<(&str, &str)> = b
            .rows
            .iter()
            .map(|r| (r.title.as_str(), r.artist.as_str()))
            .collect();
        assert_eq!(
            t,
            [
                ("Simple Things (Remix)", "Miguel,"),
                ("Feels", "Kiiara"),
                ("Promises - My", "Andain,")
            ]
        );
    }

    /// **A badge is only a badge at the title's end**: a title that merely
    /// holds an `E` keeps it.
    #[test]
    fn a_badge_is_only_at_the_end() {
        assert_eq!(unbadged("The Worst E"), "The Worst");
        assert_eq!(unbadged("Simple Things (Remix)ß"), "Simple Things (Remix)");
        assert_eq!(unbadged("E Street Shuffle"), "E Street Shuffle");
        assert_eq!(unbadged("Plan E"), "Plan");
        assert_eq!(unbadged("Groß"), "Groß");
    }

    /// **No headers, no list**: every line is the tree's.
    #[test]
    fn no_headers_no_list() {
        let read = Read {
            lines: vec![line(&[("Tidal", 90, 600, 30)])],
        };
        let b = Browser::of(&read);
        assert_eq!(b.tree.len(), 1);
        assert!(b.rows.is_empty() && b.open().is_none());
    }
}
