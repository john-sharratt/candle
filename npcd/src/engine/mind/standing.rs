//! Whether a character still has before it what it read of a file
//! (`docs/world_workspace.md` §7).
//!
//! It is looked up in the turns the conversation reads and not kept beside them, so a
//! restart, a turn that was folded and one that has left the window need no care: a text
//! that is not there any more is given again.

use candle_conversation::projection::TurnIndex;

use super::*;
use crate::engine::workspace::file_told::Piece;

/// What stands between the head of a piece and its end in a turn.
const CLOSES: &str = "\n</tool_response>";

/// Whether `read`, what a turn read, holds all of `piece` as it is now.
fn holds(read: &str, piece: &Piece) -> bool {
    let named = format!("<tool_response>\n{}, lines ", piece.path);
    read.match_indices(&named).any(|(at, _)| {
        let shown = &read[at + named.len()..];
        let shown = shown.split_once(CLOSES).map_or(shown, |(shown, _)| shown);
        let Some((head, text)) = shown.split_once(":\n") else {
            return false;
        };
        let lines = head.split_once(" to ").and_then(|(from, rest)| {
            let (last, of) = rest.split_once(" of ")?;
            let number = |n: &str| n.parse::<u64>().ok();
            Some((number(from)?, number(last)?, number(of)?))
        });
        lines.is_some_and(|(from, last, of)| {
            let within = from <= piece.from && last >= piece.last && of == piece.of;
            within && shows(text, from, piece)
        })
    })
}

/// Whether `text`, a file's lines from `from` on, has each line of `piece` where it
/// stands in the file. White space at the end of an answer is trimmed on its way into a
/// turn, so what ends a piece is not missed: the end of its last line that says
/// something, and the empty lines after that.
fn shows(text: &str, from: u64, piece: &Piece) -> bool {
    let Ok(skipped) = usize::try_from(piece.from - from) else {
        return false;
    };
    let mut shown = text.lines().skip(skipped);
    let mut wanted = piece.text.trim_end().lines().peekable();
    (piece.from..=piece.last).all(|_| {
        let shown = shown.next().unwrap_or_default();
        match wanted.next() {
            Some(line) if wanted.peek().is_some() => shown == line,
            line => shown.trim_end() == line.unwrap_or_default(),
        }
    })
}

impl Minds {
    /// Whether `npc_id`'s conversation has all of `piece` before it, and will at its next
    /// turn: in its newest exchanges, as far as they take three quarters of the window.
    pub fn stands(&self, npc_id: u64, piece: &Piece) -> bool {
        let Some(resident) = self.resident_of(npc_id) else {
            return false;
        };
        let timeline = resident.forker.load().timeline();
        let window = self
            .projected()
            .and_then(|p| p.playing)
            .filter(|playing| self.kept_on(timeline) == Some((playing.layer, playing.group)))
            .map(|playing| playing.window);
        let Some(window) = window else {
            return false;
        };
        let read = self.substrate.read();
        let mut held = 0;
        for mut exchange in read.exchanges_of(timeline).into_iter().rev() {
            exchange.retain(|turn| !read.is_folded(timeline, *turn));
            held += exchange
                .iter()
                .map(|turn| read.turn_token_count_of(timeline, *turn))
                .sum::<usize>();
            if held > window / 4 * 3 {
                return false;
            }
            let shows = |turn: &TurnIndex| {
                read.with_user_text(timeline, *turn, |text| holds(text, piece)) == Some(true)
            };
            if exchange.iter().any(shows) {
                return true;
            }
        }
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn piece(path: &str, from: u64, text: &str) -> Piece {
        let last = from + text.lines().count() as u64 - 1;
        Piece {
            path: path.into(),
            from,
            last,
            of: 9,
            text: text.into(),
        }
    }

    /// **A piece stands where all of its lines were read as they are now**: in a longer
    /// piece of the same file, and not when a line has changed or the file is another.
    #[test]
    fn a_piece_stands_where_its_lines_were_read() {
        let had = piece("std/count", 2, "two\n  three: 3\nfour\n");
        let read = compose_narrated(&["Noted.".into(), had.told()], "Ann speaks.");
        assert!(holds(&read, &had));
        assert!(holds(&read, &piece("std/count", 3, "  three: 3\n")));
        assert!(!holds(&read, &piece("std/count", 1, "one\ntwo\n")));
        assert!(!holds(&read, &piece("std/count", 4, "four\nfive\n")));
        assert!(!holds(&read, &piece("std/count", 3, "  three: 4\n")));
        assert!(!holds(&read, &piece("count", 2, "two\n")));
        let mut longer = piece("std/count", 2, "two\n");
        longer.of = 10;
        assert!(!holds(&read, &longer), "lines were added to the file");
        let other = compose_narrated(&["std/count, lines I chose:\ntwo".into()], "");
        assert!(!holds(&other, &piece("std/count", 2, "two\n")));
    }

    /// **A line counts only where it stands**: one that is the same as another line, or
    /// as a part of one, was not read there. What is trimmed from a turn's end is not
    /// missed.
    #[test]
    fn a_line_read_elsewhere_in_the_file_does_not_stand() {
        let had = piece("std/count", 2, "fn a() {\n}\nfn b() {\n    b\n}  \n\n");
        let read = compose_narrated(&[had.told()], "");
        assert!(holds(&read, &had));
        assert!(holds(&read, &piece("std/count", 3, "}\n")));
        assert!(holds(&read, &piece("std/count", 6, "}  \n")));
        assert!(!holds(&read, &piece("std/count", 4, "}\n")));
        assert!(!holds(&read, &piece("std/count", 5, "b\n")));
        assert!(!holds(&read, &piece("std/count", 2, "fn a() {\n}\n}\n")));
    }
}
