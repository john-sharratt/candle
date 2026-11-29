//! How sensitive a memory or a conversation is (`docs/memories.md` §1.3,
//! `docs/journal_markdown.md` §3.1): who may be told it, written in its
//! frontmatter as `sensitivity: <level>`. The levels are fixed, and one with
//! no label is [`Sensitivity::General`].
//!
//! Nothing here keeps anything from anyone: the label is carried and shown,
//! and a filter reads it.

use std::fmt;

/// The frontmatter field the label is written under.
pub const FIELD: &str = "sensitivity";

/// Who may be told a memory or a conversation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Sensitivity {
    /// Anyone, outside the household too.
    Public,
    /// Anyone in the household: what carries no label.
    #[default]
    General,
    /// Only the one it belongs to, and never volunteered.
    Confidential,
}

impl Sensitivity {
    pub const ALL: [Sensitivity; 3] = [
        Sensitivity::Public,
        Sensitivity::General,
        Sensitivity::Confidential,
    ];

    /// The word it is written as.
    pub fn name(self) -> &'static str {
        match self {
            Sensitivity::Public => "public",
            Sensitivity::General => "general",
            Sensitivity::Confidential => "confidential",
        }
    }

    /// The level `s` names.
    pub fn parse(s: &str) -> Option<Sensitivity> {
        Sensitivity::ALL.into_iter().find(|l| l.name() == s.trim())
    }

    /// The level a frontmatter value says. **A value that names no level is
    /// read as [`Sensitivity::Confidential`]**: a mistyped label errs towards
    /// telling fewer people, never more.
    pub fn of_field(value: Option<&str>) -> Sensitivity {
        match value {
            None => Sensitivity::General,
            Some(v) => Sensitivity::parse(v).unwrap_or(Sensitivity::Confidential),
        }
    }

    /// Who it may be told, in a line.
    pub fn means(self) -> &'static str {
        match self {
            Sensitivity::Public => "anyone, outside the household too",
            Sensitivity::General => "anyone in the household — what carries no label",
            Sensitivity::Confidential => "only the one it belongs to, and never volunteered",
        }
    }
}

impl fmt::Display for Sensitivity {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.name())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_level_is_named_by_its_word_and_none_is_general() {
        assert_eq!(
            Sensitivity::parse("confidential"),
            Some(Sensitivity::Confidential)
        );
        assert_eq!(Sensitivity::parse(" public "), Some(Sensitivity::Public));
        assert_eq!(Sensitivity::parse("secret"), None);
        assert_eq!(Sensitivity::of_field(None), Sensitivity::General);
        assert_eq!(Sensitivity::of_field(Some("general")), Sensitivity::General);
        assert_eq!(Sensitivity::default(), Sensitivity::General);
    }

    /// **A label that names no level tells fewer people, never more.**
    #[test]
    fn a_mistyped_label_is_read_as_confidential() {
        assert_eq!(
            Sensitivity::of_field(Some("confidentail")),
            Sensitivity::Confidential
        );
        assert_eq!(Sensitivity::of_field(Some("")), Sensitivity::Confidential);
    }
}
