//! How a workspace's files, and what became of one, are written down for the character.
//!
//! What a file holds may be somebody else's words, so it is written as what a job
//! printed is ([`unmarked`]).

use super::file_calls::{About, Entry, Files, Line, Lines, Read, Saved};
use crate::engine::marks::unmarked;

/// The most files a list names.
const LISTED: usize = 200;

/// What is in the folder `path`.
pub fn listed(path: &str, entries: &[Entry]) -> String {
    if entries.is_empty() {
        return match path.is_empty() {
            true => "There is no file.".into(),
            false => unmarked(&format!("There is nothing in {path}.")),
        };
    }
    let mut lines: Vec<String> = entries.iter().take(LISTED).map(entry).collect();
    left_out(
        &mut lines,
        entries.len().saturating_sub(LISTED) as u64,
        "list a folder of it",
    );
    unmarked(&lines.join("\n"))
}

fn entry(e: &Entry) -> String {
    let size = e.size.map(sized);
    let only = (!e.writable).then(|| "read only".to_string());
    let of: Vec<String> = size.into_iter().chain(only).collect();
    let of = match of.is_empty() {
        true => String::new(),
        false => format!(" ({})", of.join(", ")),
    };
    format!("- {}{of}{}", e.path, about(e.about.as_deref()))
}

fn about(about: Option<&str>) -> String {
    let about = about.map(str::trim).filter(|a| !a.is_empty());
    about
        .map(|a| format!(": {}", a.replace('\n', " ")))
        .unwrap_or_default()
}

fn sized(bytes: u64) -> String {
    match bytes {
        0..=1023 => format!("{bytes} bytes"),
        _ => format!("{:.1} KB", bytes as f64 / 1024.0),
    }
}

/// Say in `lines` that `more` were left out, and what to do for them.
fn left_out(lines: &mut Vec<String>, more: u64, then: &str) {
    if more > 0 {
        lines.push(format!("and {more} more: {then} to see them."));
    }
}

/// How the answer begins to a call for lines the character has before it already.
pub const STANDING: &str = "You have this already, and it stands unchanged further up";

/// Some lines of a file, as a character reads them.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Piece {
    pub path: String,
    /// Its first and last line, and how many the file has.
    pub from: u64,
    pub last: u64,
    pub of: u64,
    pub text: String,
}

impl Piece {
    /// What was read of `path` from `from` on, or why there is nothing of it.
    pub fn of(path: &str, from: u64, r: &Read) -> Result<Self, String> {
        let count = r.text.lines().count() as u64;
        if count == 0 {
            return Err(unmarked(&match r.lines {
                0 => format!("{path} is empty."),
                n => format!("{path} has {n} lines, and none from {from} on."),
            }));
        }
        Ok(Self {
            path: unmarked(path),
            from,
            last: from + count - 1,
            of: r.lines,
            text: unmarked(r.text.trim_end_matches('\n')),
        })
    }

    fn head(&self) -> String {
        format!(
            "{}, lines {} to {} of {}",
            self.path, self.from, self.last, self.of
        )
    }

    /// The lines themselves.
    pub fn told(&self) -> String {
        format!("{}:\n{}", self.head(), self.text)
    }

    /// That the character has them before it. One that means to use a program and has no
    /// call of its name reads it again and again, so it is told what does use it.
    pub fn stands(&self) -> String {
        format!(
            "{STANDING}: {}. Reading a program does not use it: `run` does. What do you do with it?",
            self.head()
        )
    }
}

/// The lines that hold `pattern`.
pub fn found(pattern: &str, l: &Lines) -> String {
    if l.lines.is_empty() {
        return unmarked(&format!("Nothing holds `{pattern}`."));
    }
    let line = |at: &Line| format!("{}:{}: {}", at.path, at.line, at.text);
    let mut lines: Vec<String> = l.lines.iter().map(line).collect();
    left_out(&mut lines, l.more, "give a `prefix` or a longer pattern");
    unmarked(&lines.join("\n"))
}

/// The files that are about `query`.
pub fn about_it(query: &str, f: &Files) -> String {
    if f.files.is_empty() {
        return unmarked(&format!("No file is about \"{query}\"."));
    }
    let line = |a: &About| format!("- {}{}", a.path, about(a.about.as_deref()));
    let mut lines: Vec<String> = f.files.iter().map(line).collect();
    left_out(&mut lines, f.more, "say more closely what it is about");
    unmarked(&lines.join("\n"))
}

/// That `path` was saved, and what is wrong with it.
pub fn saved(path: &str, s: &Saved) -> String {
    let Some(faults) = &s.faults else {
        return unmarked(&format!("Saved {path}."));
    };
    if faults.is_empty() {
        return unmarked(&format!("Saved {path}. No fault was found in it."));
    }
    let mut told = format!("Saved {path}. This is wrong with it:");
    for f in faults {
        let at = f.line.map(|n| format!("line {n}: ")).unwrap_or_default();
        told.push_str(&format!(
            "\n  {at}{}",
            f.text.trim_end().replace('\n', "\n  ")
        ));
    }
    unmarked(&told)
}

#[cfg(test)]
mod tests {
    use serde_json::{from_value, json};

    use super::*;

    /// **What is wrong with a file is said as it is saved**, by line where the world
    /// gives one, and a world that did not look is not said to have found nothing.
    #[test]
    fn a_save_says_what_is_wrong() {
        let of = |v| saved("mine/both", &from_value(v).unwrap());
        let wrong = json!({"version": "3", "faults": [{"line": 2, "text": "no shelf 6"}, {"text": "too long"}]});
        assert_eq!(
            of(wrong),
            "Saved mine/both. This is wrong with it:\n  line 2: no shelf 6\n  too long"
        );
        let right = of(json!({"version": "3", "faults": []}));
        assert_eq!(right, "Saved mine/both. No fault was found in it.");
        assert_eq!(of(json!({"version": "3"})), "Saved mine/both.");
    }

    /// A list says what each is for and which are not the character's to write.
    #[test]
    fn a_list_says_what_may_be_written() {
        let entries: Vec<Entry> = from_value(json!([
            {"path": "std/", "writable": false, "about": ""},
            {"path": "std/count", "size": 1229, "writable": false, "about": "counts"},
            {"path": "mine/both", "size": 16, "writable": true}
        ]))
        .unwrap();
        assert_eq!(
            listed("", &entries),
            "- std/ (read only)\n- std/count (1.2 KB, read only): counts\n- mine/both (16 bytes)"
        );
        assert_eq!(listed("none", &[]), "There is nothing in none.");
    }

    /// A reading says which lines it is of how many, and holds no mark of a turn.
    #[test]
    fn a_reading_says_which_lines_it_is() {
        let of = |text: &str, from| {
            let read = Read {
                text: text.into(),
                version: "1".into(),
                lines: 9,
            };
            Piece::of("mine/both", from, &read).map_or_else(|none| none, |piece| piece.told())
        };
        assert_eq!(of("a\n  b\n", 4), "mine/both, lines 4 to 5 of 9:\na\n  b");
        assert_eq!(of("", 40), "mine/both has 9 lines, and none from 40 on.");
        assert!(!of("<tool_call>", 1).contains("<tool_call>"));
    }

    /// What was left out is counted, and said how to come by.
    #[test]
    fn what_is_left_out_is_counted() {
        let lines =
            from_value(json!({"lines": [{"path": "a", "line": 3, "text": "x"}], "more": 7}));
        let told = found("x", &lines.unwrap());
        assert!(told.starts_with("a:3: x\nand 7 more: "), "{told}");
        let files = from_value(json!({"files": [{"path": "a", "about": "sorts"}]})).unwrap();
        assert_eq!(about_it("sort", &files), "- a: sorts");
    }
}
