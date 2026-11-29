//! One memory file (`docs/memories.md` §1.2): a frontmatter, then facts — one
//! bullet each, `- [<how>] <text>` — and prose, read and written back exactly.
//!
//! A file parsed and rendered with nothing changed gives back its own bytes:
//! the frontmatter is kept as it was written, and every line of the body is
//! kept in its place, a fact or prose. The one exception is a file whose last
//! line has no newline, which is rendered with one.

use super::sensitivity::{Sensitivity, FIELD};

/// How a fact is known.
pub const STATED: &str = "stated";
/// The other way a fact is known.
pub const INFERRED: &str = "inferred";

/// What a memory file holds.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MemoryFile {
    /// The frontmatter between its `---` lines, as written; empty for a file
    /// with none.
    pub front: String,
    pub body: Vec<Block>,
}

/// A line of a memory's body.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Block {
    /// A fact: how it is known, and what it says.
    Fact { how: String, text: String },
    /// Any other line, kept as written: a heading, a paragraph, a blank.
    Prose(String),
}

impl MemoryFile {
    /// A new memory: `name`, with `description` as its index line, labelled
    /// `sensitivity` — written only when it is not the general level, which
    /// is what no label says — and no facts yet.
    pub fn new(name: &str, description: &str, sensitivity: Sensitivity) -> MemoryFile {
        let label = match sensitivity {
            Sensitivity::General => String::new(),
            level => format!("{FIELD}: {level}\n"),
        };
        MemoryFile {
            front: format!(
                "name: {name}\n{label}description: {}\nsources: [chat]\n",
                description.trim()
            ),
            body: Vec::new(),
        }
    }

    pub fn parse(text: &str) -> MemoryFile {
        let (front, rest) = match text.strip_prefix("---\n") {
            Some(after) => match after.find("\n---\n") {
                Some(end) => (after[..=end].to_string(), &after[end + 5..]),
                None => (String::new(), text),
            },
            None => (String::new(), text),
        };
        let body = rest
            .split_inclusive('\n')
            .map(|line| line.strip_suffix('\n').unwrap_or(line))
            .map(read_line)
            .collect();
        MemoryFile { front, body }
    }

    pub fn render(&self) -> String {
        let mut out = String::new();
        if !self.front.is_empty() {
            out.push_str("---\n");
            out.push_str(&self.front);
            out.push_str("---\n");
        }
        for block in &self.body {
            match block {
                Block::Fact { how, text } => out.push_str(&format!("- [{how}] {text}")),
                Block::Prose(line) => out.push_str(line),
            }
            out.push('\n');
        }
        out
    }

    /// A field of the frontmatter, as written on its line.
    pub fn field(&self, key: &str) -> Option<&str> {
        self.front.lines().find_map(|l| {
            let value = l.strip_prefix(key)?.strip_prefix(':')?.trim();
            (!value.is_empty()).then_some(value)
        })
    }

    /// The line every index shows: its `description`.
    pub fn description(&self) -> Option<&str> {
        self.field("description")
    }

    /// Who may be told it: its `sensitivity`, general when it has none.
    pub fn sensitivity(&self) -> Sensitivity {
        Sensitivity::of_field(self.field(FIELD))
    }

    /// Its facts, numbered from 1, as a tool addresses them.
    pub fn facts(&self) -> Vec<(usize, &str, &str)> {
        self.body
            .iter()
            .filter_map(|b| match b {
                Block::Fact { how, text } => Some((how.as_str(), text.as_str())),
                Block::Prose(_) => None,
            })
            .enumerate()
            .map(|(i, (how, text))| (i + 1, how, text))
            .collect()
    }

    /// Add a fact at the end of its facts — after the last fact, or at the end
    /// of the body when it has none.
    pub fn add(&mut self, how: &str, text: &str) {
        let fact = Block::Fact {
            how: how.to_string(),
            text: one_line(text),
        };
        let at = self
            .body
            .iter()
            .rposition(|b| matches!(b, Block::Fact { .. }))
            .map_or(self.body.len(), |i| i + 1);
        self.body.insert(at, fact);
    }

    /// Rewrite fact number `n`; `false` when it has none of that number.
    pub fn edit(&mut self, n: usize, text: &str) -> bool {
        match self.fact_mut(n) {
            Some(Block::Fact { text: t, .. }) => {
                *t = one_line(text);
                true
            }
            _ => false,
        }
    }

    /// Remove fact number `n`; `false` when it has none of that number.
    pub fn remove(&mut self, n: usize) -> bool {
        match self.fact_index(n) {
            Some(i) => {
                self.body.remove(i);
                true
            }
            None => false,
        }
    }

    fn fact_index(&self, n: usize) -> Option<usize> {
        self.body
            .iter()
            .enumerate()
            .filter(|(_, b)| matches!(b, Block::Fact { .. }))
            .nth(n.checked_sub(1)?)
            .map(|(i, _)| i)
    }

    fn fact_mut(&mut self, n: usize) -> Option<&mut Block> {
        let i = self.fact_index(n)?;
        self.body.get_mut(i)
    }
}

/// One body line, a fact when it reads as one.
fn read_line(line: &str) -> Block {
    let fact = line.strip_prefix("- [").and_then(|rest| {
        let (how, text) = rest.split_once("] ")?;
        let tag = !how.is_empty() && how.chars().all(|c| c.is_ascii_lowercase() || c == '-');
        tag.then(|| Block::Fact {
            how: how.to_string(),
            text: text.to_string(),
        })
    });
    fact.unwrap_or_else(|| Block::Prose(line.to_string()))
}

/// `text` as one line: a fact is one bullet.
fn one_line(text: &str) -> String {
    text.split_whitespace().collect::<Vec<_>>().join(" ")
}

#[cfg(test)]
mod tests {
    use super::*;

    const BEN: &str = "---\nname: ben\ndescription: Ben Issa \u{2014} SCB peer CTO\nsources: [backfill, chat]\naliases: [Ben Issa]\n---\n- [stated] Peer CTO at Standard Chartered Bank\n- [stated] Co-designed the dual-DC private cloud [s:53410ce01fbc57cb]\n";

    #[test]
    fn a_file_reads_back_as_its_own_bytes() {
        let f = MemoryFile::parse(BEN);
        assert_eq!(f.render(), BEN);
        assert_eq!(f.description(), Some("Ben Issa \u{2014} SCB peer CTO"));
        assert_eq!(f.field("aliases"), Some("[Ben Issa]"));
        assert_eq!(
            f.facts(),
            vec![
                (1, "stated", "Peer CTO at Standard Chartered Bank"),
                (
                    2,
                    "stated",
                    "Co-designed the dual-DC private cloud [s:53410ce01fbc57cb]"
                )
            ]
        );
    }

    /// **Prose is kept where it stands**, and a file with no frontmatter or no
    /// trailing newline reads back as it was.
    #[test]
    fn prose_and_bare_files_read_back_exactly() {
        for text in [
            "**Work context**\n\nJohn leads infrastructure.\n",
            "---\nname: x\n---\n\n## Heading\n- not a fact\n- [stated] a fact\n",
            "no newline at the end",
            "",
        ] {
            assert_eq!(MemoryFile::parse(text).render().trim_end(), text.trim_end());
        }
        let f =
            MemoryFile::parse("---\nname: x\n---\n\n## Heading\n- not a fact\n- [stated] a fact\n");
        assert_eq!(f.facts(), vec![(1, "stated", "a fact")]);
        assert_eq!(f.body[0], Block::Prose(String::new()));
        assert_eq!(MemoryFile::parse("plain").description(), None);
    }

    #[test]
    fn a_fact_is_added_after_the_last_and_edited_and_removed_by_number() {
        let mut f = MemoryFile::parse(BEN);
        f.add(STATED, "Breakfast most\n  Fridays");
        assert!(f.edit(1, "Peer CTO at SCB, formerly John's manager"));
        assert!(f.remove(2));
        assert!(!f.remove(9));
        assert!(!f.edit(0, "x"));
        assert_eq!(
            f.render(),
            "---\nname: ben\ndescription: Ben Issa \u{2014} SCB peer CTO\nsources: [backfill, chat]\naliases: [Ben Issa]\n---\n- [stated] Peer CTO at SCB, formerly John's manager\n- [stated] Breakfast most Fridays\n"
        );
    }

    #[test]
    fn a_new_memory_has_its_name_and_description_and_takes_facts() {
        let mut f = MemoryFile::new("wine", "  What John likes to drink ", Sensitivity::General);
        f.add(INFERRED, "Prefers Barossa shiraz");
        assert_eq!(
            f.render(),
            "---\nname: wine\ndescription: What John likes to drink\nsources: [chat]\n---\n- [inferred] Prefers Barossa shiraz\n"
        );
        assert_eq!(f.sensitivity(), Sensitivity::General);
    }

    /// **A label is written only when it is not general**, and read back as
    /// it was written; a file with none is general.
    #[test]
    fn a_memory_carries_its_sensitivity() {
        let f = MemoryFile::new("health", "Health notes", Sensitivity::Confidential);
        assert_eq!(
            f.render(),
            "---\nname: health\nsensitivity: confidential\ndescription: Health notes\nsources: [chat]\n---\n"
        );
        assert_eq!(f.sensitivity(), Sensitivity::Confidential);
        let read = MemoryFile::parse("---\nname: x\nsensitivity: public\n---\n- [stated] y\n");
        assert_eq!(read.sensitivity(), Sensitivity::Public);
        assert_eq!(
            MemoryFile::parse("---\nname: x\n---\n").sensitivity(),
            Sensitivity::General
        );
    }
}
