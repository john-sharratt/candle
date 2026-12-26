//! Whose lessons a conversation draws on (`docs/conversation_experience.md`
//! §3.1). One rule, asked by every route a lesson reaches a prompt by, before
//! anything is scored.

use std::collections::HashMap;
use std::sync::Arc;

use candle_conversation::files::FilesReader;
use candle_conversation::projection::TimelineId;

use crate::retrieval_scope::Reader;

/// A conversation that teaches.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Source {
    /// The set it is of.
    pub set: Option<String>,
    /// The person it worked for.
    pub person: Option<String>,
}

/// Every conversation that teaches, by its timeline.
pub type Lessons = HashMap<TimelineId, Source>;

/// Which of them a conversation draws on.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Rule {
    /// This set's and no others: a holdout's.
    Set(String),
    /// Nobody's: a set's own conversation, which is chosen for by the three
    /// phases alone, so what a walk would have added can be told from what they
    /// found.
    Nobody,
    /// What the person it works for may open.
    Open(Option<String>),
}

impl Rule {
    /// Whether a conversation under this rule draws on `source`.
    pub fn admits(&self, source: &Source) -> bool {
        match self {
            Rule::Set(set) => source.set.as_ref() == Some(set),
            Rule::Nobody => false,
            Rule::Open(person) => person.is_some() && source.person == *person,
        }
    }
}

/// A conversation's reader: the files it is shown, and the lessons it draws on.
#[derive(Debug, Clone)]
pub struct Drawing {
    pub reader: Reader,
    pub rule: Rule,
    pub lessons: Arc<Lessons>,
}

impl FilesReader for Drawing {
    fn reads(&self, path: &str) -> bool {
        self.reader.reads(path)
    }

    /// A conversation nobody listed as teaching teaches nobody.
    fn draws_on(&self, source: TimelineId) -> bool {
        self.lessons
            .get(&source)
            .is_some_and(|s| self.rule.admits(s))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn source(set: Option<&str>, person: Option<&str>) -> Source {
        Source {
            set: set.map(str::to_string),
            person: person.map(str::to_string),
        }
    }

    /// **A holdout draws on its set alone**: not another set's, not a person's,
    /// its own person's among them.
    #[test]
    fn a_holdout_draws_on_its_set_alone() {
        let rule = Rule::Set("w1".into());
        assert!(rule.admits(&source(Some("w1"), None)));
        assert!(!rule.admits(&source(Some("w2"), None)));
        assert!(!rule.admits(&source(None, Some("ann"))));
        assert!(!rule.admits(&source(None, None)));
        assert!(!Rule::Nobody.admits(&source(Some("w1"), None)));
    }

    /// **Everyone else draws on their own person's**, never on another person's nor
    /// a set's; one that works for nobody, on none.
    #[test]
    fn a_conversation_draws_on_its_own_persons() {
        let ann = Rule::Open(Some("ann".into()));
        assert!(ann.admits(&source(None, Some("ann"))));
        assert!(!ann.admits(&source(Some("w1"), None)));
        assert!(!ann.admits(&source(None, Some("bob"))));
        assert!(!ann.admits(&source(None, None)));
        let nobody = Rule::Open(None);
        assert!(!nobody.admits(&source(Some("w1"), None)));
        assert!(!nobody.admits(&source(None, None)));
        assert!(!nobody.admits(&source(None, Some("ann"))));
    }

    /// **A conversation not listed as teaching teaches nobody.**
    #[test]
    fn one_not_listed_teaches_nobody() {
        let (a, b) = (
            TimelineId::from_raw(1).unwrap(),
            TimelineId::from_raw(2).unwrap(),
        );
        let d = Drawing {
            reader: Reader::nobody(),
            rule: Rule::Set("w1".into()),
            lessons: Arc::new(Lessons::from([(a, source(Some("w1"), None))])),
        };
        assert!(d.draws_on(a));
        assert!(!d.draws_on(b));
    }
}
