//! The fixed categories a memory is kept under (`docs/memories.md` §1.1), and
//! a memory's address in them.

use std::fmt;

use crate::slug::Slug;

/// The folder of memory files beside the journals.
pub const DIR: &str = "memories";

/// What a memory is about.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Category {
    /// Who the household's people are as a whole, how they like to work, and
    /// what the conversations established.
    Profile,
    /// One person each.
    People,
    /// One ongoing project, role, build or responsibility each.
    Areas,
    /// One standing interest or subject each.
    Topics,
}

impl Category {
    pub const ALL: [Category; 4] = [
        Category::Profile,
        Category::People,
        Category::Areas,
        Category::Topics,
    ];

    /// Its folder under [`DIR`], and the name a tool takes.
    pub fn name(self) -> &'static str {
        match self {
            Self::Profile => "profile",
            Self::People => "people",
            Self::Areas => "areas",
            Self::Topics => "topics",
        }
    }

    pub fn parse(s: &str) -> Option<Category> {
        Self::ALL.into_iter().find(|c| c.name() == s)
    }

    /// What it holds, as an index and a tool's description say it.
    pub fn holds(self) -> &'static str {
        match self {
            Self::Profile => {
                "who the household's people are as a whole, how they like to be answered and \
                 worked with, and the history their conversations established"
            }
            Self::People => {
                "one person each: who they are, how they relate to the household, what to know \
                 when they come up"
            }
            Self::Areas => {
                "one ongoing project, role, build or responsibility each: what it is, where it \
                 stands, what was decided"
            }
            Self::Topics => {
                "one standing interest or subject each: preferences, what is owned, what is wanted"
            }
        }
    }
}

impl fmt::Display for Category {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

/// One memory: its category and its name.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Address {
    pub category: Category,
    pub name: Slug,
}

impl Address {
    pub fn new(category: Category, name: &str) -> Result<Address, String> {
        Ok(Address {
            category,
            name: Slug::parse(name)?,
        })
    }

    /// Its file in the repository.
    pub fn path(&self) -> String {
        format!("{DIR}/{}/{}.md", self.category.name(), self.name)
    }

    /// The memory a repository path is, when it is one.
    pub fn of_path(path: &str) -> Option<Address> {
        let rest = path.strip_prefix(DIR)?.strip_prefix('/')?;
        let (category, file) = rest.split_once('/')?;
        let name = file.strip_suffix(".md")?;
        Address::new(Category::parse(category)?, name).ok()
    }
}

impl fmt::Display for Address {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.category, self.name)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_address_is_a_file_under_its_category() {
        let a = Address::new(Category::People, "ben").unwrap();
        assert_eq!(a.path(), "memories/people/ben.md");
        assert_eq!(a.to_string(), "people/ben");
        assert_eq!(Address::of_path("memories/people/ben.md"), Some(a));
        assert_eq!(Address::of_path("memories/rumours/ben.md"), None);
        assert_eq!(Address::of_path("memories/people/ben.txt"), None);
        assert_eq!(Address::of_path("memories/people/deep/ben.md"), None);
        assert_eq!(Address::of_path("memories/ben.md"), None);
        assert!(Address::new(Category::Topics, "Not A Name").is_err());
    }

    #[test]
    fn the_categories_are_fixed_and_named_for_their_folders() {
        let names: Vec<&str> = Category::ALL.iter().map(|c| c.name()).collect();
        assert_eq!(names, ["profile", "people", "areas", "topics"]);
        for c in Category::ALL {
            assert_eq!(Category::parse(c.name()), Some(c));
        }
        assert_eq!(Category::parse("misc"), None);
    }
}
