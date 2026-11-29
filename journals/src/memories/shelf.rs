//! What the memory tools do to the memory files (`docs/memories.md` §3): read
//! them as an index, a category or one memory, search them, and work out the
//! files a change writes. Nothing here writes: a change is [`Changes`], which
//! the store commits ([`crate::store::Store::write_memories`]).

use std::collections::BTreeMap;

use super::category::{Address, Category, DIR};
use super::file::{Block, MemoryFile, INFERRED, STATED};
use super::sensitivity::Sensitivity;
use crate::error::Error;
use crate::store::diff::Changes;

/// The memories, parsed, by address.
pub struct Shelf {
    files: BTreeMap<Address, MemoryFile>,
}

impl Shelf {
    /// The memories among `files` — every path in `memories/<category>/`.
    pub fn of<'a>(files: impl IntoIterator<Item = (&'a String, &'a Vec<u8>)>) -> Shelf {
        let files = files
            .into_iter()
            .filter_map(|(path, bytes)| {
                let address = Address::of_path(path)?;
                Some((address, MemoryFile::parse(&String::from_utf8_lossy(bytes))))
            })
            .collect();
        Shelf { files }
    }

    /// Every category, with its memories and what each holds.
    pub fn index(&self) -> String {
        let mut out =
            vec!["The memories, by category. Read one with its category and name.".to_string()];
        for c in Category::ALL {
            out.push(String::new());
            out.push(self.category(c));
        }
        out.join("\n")
    }

    /// One category's memories, each with its description.
    pub fn category(&self, c: Category) -> String {
        let mut out = vec![format!("{c}: {}", c.holds())];
        let held: Vec<String> = self
            .files
            .iter()
            .filter(|(a, _)| a.category == c)
            .map(|(a, f)| match f.description() {
                Some(d) => format!("- {}{} — {d}", a.name, labelled(f)),
                None => format!("- {}{}", a.name, labelled(f)),
            })
            .collect();
        match held.is_empty() {
            true => out.push("  (none yet)".to_string()),
            false => out.extend(held),
        }
        out.join("\n")
    }

    /// One memory whole, its facts numbered.
    pub fn read(&self, address: &Address) -> Result<String, Error> {
        let f = self.need(address)?;
        let mut out = vec![format!("{address}{}", labelled(f))];
        if let Some(d) = f.description() {
            out.push(format!("({d})"));
        }
        let mut n = 0;
        for block in &f.body {
            match block {
                Block::Fact { how, text } => {
                    n += 1;
                    out.push(format!("{n}. [{how}] {text}"));
                }
                Block::Prose(line) => out.push(line.clone()),
            }
        }
        Ok(out.join("\n"))
    }

    /// The facts and prose lines holding `pattern`, ignoring case — in
    /// `category` alone when it is named — the first `max`.
    pub fn grep(&self, pattern: &str, category: Option<Category>, max: usize) -> String {
        let needle = pattern.to_lowercase();
        let mut hits = Vec::new();
        for (address, f) in self
            .files
            .iter()
            .filter(|(a, _)| category.is_none_or(|c| a.category == c))
        {
            let mut n = 0;
            for block in &f.body {
                let line = match block {
                    Block::Fact { how, text } => {
                        n += 1;
                        format!("{address} {n}. [{how}] {text}")
                    }
                    Block::Prose(line) => format!("{address}: {line}"),
                };
                let said = match block {
                    Block::Fact { text, .. } => text,
                    Block::Prose(line) => line,
                };
                if said.to_lowercase().contains(&needle) {
                    hits.push(line);
                }
            }
        }
        let found = hits.len();
        hits.truncate(max);
        match found {
            0 => format!("No memory holds `{pattern}`."),
            _ if found > max => format!(
                "{}\n({} more not shown: narrow the pattern or name a category)",
                hits.join("\n"),
                found - max
            ),
            _ => hits.join("\n"),
        }
    }

    /// Add `fact`, known `how`, to `address` — opening it with
    /// `description` and `sensitivity` when it is new. A sensitivity named for
    /// a memory already open must be the one it has: a label is set when the
    /// memory is opened, or by hand.
    pub fn add(
        &self,
        address: &Address,
        how: &str,
        fact: &str,
        description: Option<&str>,
        sensitivity: Option<Sensitivity>,
    ) -> Result<Changes, Error> {
        if ![STATED, INFERRED].contains(&how) {
            return Err(Error::invalid(format!(
                "a fact is `{STATED}` or `{INFERRED}`, not `{how}`"
            )));
        }
        if fact.trim().is_empty() {
            return Err(Error::invalid("the fact is empty"));
        }
        let mut f = match (self.files.get(address), description) {
            (Some(f), _) => match sensitivity.filter(|s| *s != f.sensitivity()) {
                Some(s) => {
                    return Err(Error::refused(format!(
                        "{address} is {}, not {s}: a memory's sensitivity is set when it is \
                         opened",
                        f.sensitivity()
                    )))
                }
                None => f.clone(),
            },
            (None, Some(d)) if !d.trim().is_empty() => {
                MemoryFile::new(address.name.as_str(), d, sensitivity.unwrap_or_default())
            }
            (None, _) => {
                return Err(Error::invalid(format!(
                    "{address} is a new memory: give it a description — what it holds and \
                     when to read it"
                )))
            }
        };
        let said = fact.split_whitespace().collect::<Vec<_>>().join(" ");
        if f.facts().iter().any(|(_, _, t)| *t == said) {
            return Err(Error::refused(format!("{address} already holds that fact")));
        }
        f.add(how, fact);
        Ok(written(address, &f))
    }

    /// Rewrite fact number `n` of `address` as `text`.
    pub fn edit(&self, address: &Address, n: usize, text: &str) -> Result<Changes, Error> {
        if text.trim().is_empty() {
            return Err(Error::invalid(
                "the new text is empty: remove the fact instead",
            ));
        }
        let mut f = self.need(address)?.clone();
        let before = f.render();
        if !f.edit(n, text) {
            return Err(no_fact(address, n, &f));
        }
        if f.render() == before {
            return Err(Error::refused("that changes nothing"));
        }
        Ok(written(address, &f))
    }

    /// Remove fact number `n` of `address`, or with no `n` the whole memory.
    pub fn remove(&self, address: &Address, n: Option<usize>) -> Result<Changes, Error> {
        let f = self.need(address)?;
        let Some(n) = n else {
            return Ok(Changes::from([(address.path(), None)]));
        };
        let mut f = f.clone();
        if !f.remove(n) {
            return Err(no_fact(address, n, &f));
        }
        Ok(written(address, &f))
    }

    fn need(&self, address: &Address) -> Result<&MemoryFile, Error> {
        self.files.get(address).ok_or_else(|| {
            Error::not_found(format!(
                "there is no memory {address}: memory_read {{category: \"{}\"}} lists them",
                address.category
            ))
        })
    }
}

/// What a listing says of `f`'s sensitivity: nothing when it is general, which
/// is what no label says.
fn labelled(f: &MemoryFile) -> String {
    match f.sensitivity() {
        Sensitivity::General => String::new(),
        level => format!(" ({level})"),
    }
}

fn written(address: &Address, f: &MemoryFile) -> Changes {
    Changes::from([(address.path(), Some(f.render().into_bytes()))])
}

fn no_fact(address: &Address, n: usize, f: &MemoryFile) -> Error {
    Error::not_found(format!(
        "{address} has no fact {n}: it has {} (memory_read shows them numbered)",
        f.facts().len()
    ))
}

/// Whether `path` is a memory's file, one the memory tools may write.
pub fn is_memory_file(path: &str) -> bool {
    path.starts_with(&format!("{DIR}/")) && Address::of_path(path).is_some()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn files() -> BTreeMap<String, Vec<u8>> {
        BTreeMap::from([
            (
                "memories/people/ben.md".to_string(),
                b"---\nname: ben\ndescription: Ben, SCB peer CTO\n---\n- [stated] Peer CTO\n- [stated] Breakfast on Fridays\n".to_vec(),
            ),
            (
                "memories/topics/wine.md".to_string(),
                b"---\nname: wine\ndescription: What John drinks\n---\n- [inferred] Likes shiraz\n".to_vec(),
            ),
            ("memories/README.md".to_string(), b"not a memory".to_vec()),
            ("groups/zen/journal.md".to_string(), b"not a memory".to_vec()),
        ])
    }

    fn at(category: Category, name: &str) -> Address {
        Address::new(category, name).unwrap()
    }

    #[test]
    fn the_index_lists_every_category_and_its_memories() {
        let f = files();
        let shelf = Shelf::of(&f);
        let index = shelf.index();
        assert!(index.contains("people: one person each"), "{index}");
        assert!(index.contains("- ben — Ben, SCB peer CTO"), "{index}");
        assert!(index.contains("areas: one ongoing project"), "{index}");
        assert!(index.contains("  (none yet)"), "{index}");
        assert!(!index.contains("README"), "{index}");
    }

    #[test]
    fn a_memory_reads_with_its_facts_numbered() {
        let f = files();
        assert_eq!(
            Shelf::of(&f).read(&at(Category::People, "ben")).unwrap(),
            "people/ben\n(Ben, SCB peer CTO)\n1. [stated] Peer CTO\n2. [stated] Breakfast on Fridays"
        );
        assert!(Shelf::of(&f).read(&at(Category::People, "nobody")).is_err());
    }

    #[test]
    fn grep_finds_facts_by_memory_and_number_ignoring_case() {
        let f = files();
        let shelf = Shelf::of(&f);
        assert_eq!(
            shelf.grep("FRIDAY", None, 10),
            "people/ben 2. [stated] Breakfast on Fridays"
        );
        assert_eq!(
            shelf.grep("s", Some(Category::Topics), 10),
            "topics/wine 1. [inferred] Likes shiraz"
        );
        assert_eq!(
            shelf.grep("nothing", None, 10),
            "No memory holds `nothing`."
        );
        assert!(shelf.grep("e", None, 1).contains("more not shown"));
    }

    #[test]
    fn add_edit_and_remove_write_the_file_they_change() {
        let f = files();
        let shelf = Shelf::of(&f);
        let ben = at(Category::People, "ben");
        let added = shelf
            .add(&ben, STATED, "Formerly John's manager", None, None)
            .unwrap();
        assert_eq!(
            String::from_utf8(added["memories/people/ben.md"].clone().unwrap()).unwrap(),
            "---\nname: ben\ndescription: Ben, SCB peer CTO\n---\n- [stated] Peer CTO\n- [stated] Breakfast on Fridays\n- [stated] Formerly John's manager\n"
        );
        let edited = shelf.edit(&ben, 2, "Breakfast on Thursdays").unwrap();
        assert!(
            String::from_utf8(edited["memories/people/ben.md"].clone().unwrap())
                .unwrap()
                .contains("- [stated] Breakfast on Thursdays\n")
        );
        let removed = shelf.remove(&ben, Some(1)).unwrap();
        assert_eq!(
            String::from_utf8(removed["memories/people/ben.md"].clone().unwrap()).unwrap(),
            "---\nname: ben\ndescription: Ben, SCB peer CTO\n---\n- [stated] Breakfast on Fridays\n"
        );
        assert_eq!(
            shelf.remove(&ben, None).unwrap(),
            Changes::from([("memories/people/ben.md".to_string(), None)])
        );
    }

    #[test]
    fn a_new_memory_needs_its_description_and_a_bad_change_is_refused() {
        let f = files();
        let shelf = Shelf::of(&f);
        let tea = at(Category::Topics, "tea");
        assert!(shelf.add(&tea, STATED, "Likes oolong", None, None).is_err());
        let opened = shelf
            .add(
                &tea,
                STATED,
                "Likes oolong",
                Some("What John drinks that is not wine"),
                None,
            )
            .unwrap();
        assert_eq!(
            String::from_utf8(opened["memories/topics/tea.md"].clone().unwrap()).unwrap(),
            "---\nname: tea\ndescription: What John drinks that is not wine\nsources: [chat]\n---\n- [stated] Likes oolong\n"
        );
        let ben = at(Category::People, "ben");
        assert!(
            shelf.add(&ben, STATED, "Peer CTO", None, None).is_err(),
            "a repeat"
        );
        assert!(shelf.add(&ben, "rumoured", "x", None, None).is_err());
        assert!(shelf.edit(&ben, 1, "Peer CTO").is_err(), "no change");
        assert!(shelf.edit(&ben, 7, "x").is_err());
        assert!(shelf.remove(&ben, Some(7)).is_err());
        assert!(is_memory_file("memories/people/ben.md"));
        assert!(!is_memory_file("memories/README.md"));
    }

    /// **A memory's sensitivity is shown wherever it is listed or read**, and
    /// nothing is shown for general; it is set when the memory is opened, and
    /// a call naming another for an open memory is refused.
    #[test]
    fn a_memory_shows_its_sensitivity_and_keeps_it() {
        let mut f = files();
        f.insert(
            "memories/topics/health.md".to_string(),
            b"---\nname: health\nsensitivity: confidential\ndescription: Health notes\n---\n- [stated] Takes a tablet\n".to_vec(),
        );
        let shelf = Shelf::of(&f);
        let topics = shelf.category(Category::Topics);
        assert!(
            topics.contains("- health (confidential) — Health notes"),
            "{topics}"
        );
        assert!(topics.contains("- wine — What John drinks"), "{topics}");
        assert!(shelf
            .read(&at(Category::Topics, "health"))
            .unwrap()
            .starts_with("topics/health (confidential)\n(Health notes)\n"));

        let health = at(Category::Topics, "health");
        assert!(shelf
            .add(&health, STATED, "x", None, Some(Sensitivity::General))
            .is_err());
        assert!(shelf
            .add(&health, STATED, "x", None, Some(Sensitivity::Confidential))
            .is_ok());
        let tax = at(Category::Topics, "tax");
        let opened = shelf
            .add(
                &tax,
                STATED,
                "Files in October",
                Some("The household's tax"),
                Some(Sensitivity::Confidential),
            )
            .unwrap();
        assert_eq!(
            String::from_utf8(opened["memories/topics/tax.md"].clone().unwrap()).unwrap(),
            "---\nname: tax\nsensitivity: confidential\ndescription: The household's tax\nsources: [chat]\n---\n- [stated] Files in October\n"
        );
    }
}
