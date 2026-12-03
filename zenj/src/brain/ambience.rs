//! The afternoon before the party (§5.1): from the set's start to the
//! doors, music for the room to talk over — only tracks of the ambience's
//! tags, at background level. From the doors, anything, at full.

use chrono::{DateTime, Local};

use crate::library::matching::normal;
use crate::music::Profile;

/// The ambience: until when, which tags, how loud.
#[derive(Debug, Clone, PartialEq)]
pub struct Ambience {
    /// The doors: when the party proper starts.
    pub until: DateTime<Local>,
    /// The tags a track must have one of, `r&b`.
    pub tags: Vec<String>,
    /// The channel level tracks come in at, `0..=1`.
    pub level: f32,
}

impl Ambience {
    pub fn holds(&self, at: DateTime<Local>) -> bool {
        at < self.until
    }

    /// The tags a track playing at `at` must have one of; none from the
    /// doors.
    pub fn tags_at(&self, at: DateTime<Local>) -> &[String] {
        match self.holds(at) {
            true => &self.tags,
            false => &[],
        }
    }

    /// The channel level a track coming in at `at` comes in at.
    pub fn level_at(&self, at: DateTime<Local>) -> f32 {
        match self.holds(at) {
            true => self.level,
            false => 1.0,
        }
    }
}

/// Whether `p` has one of `tags`, as names are compared: case, brackets
/// and punctuation aside, `R&B` is `r&b` is `R & B`. Any track fits no tags.
pub fn tagged(p: &Profile, tags: &[String]) -> bool {
    tags.is_empty()
        || p.tags
            .iter()
            .any(|t| tags.iter().any(|w| normal(t) == normal(w)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::club;
    use chrono::{Duration, TimeZone};

    #[test]
    fn the_ambience_holds_to_the_doors() {
        let doors = Local.timestamp_opt(1_000_000, 0).unwrap();
        let a = Ambience {
            until: doors,
            tags: vec!["r&b".into()],
            level: 0.4,
        };
        let before = doors - Duration::seconds(1);
        assert_eq!((a.level_at(before), a.level_at(doors)), (0.4, 1.0));
        assert_eq!(a.tags_at(before), ["r&b".to_string()]);
        assert!(a.tags_at(doors).is_empty());
        let mut t = club("a", 62.0, "8A", 0.3);
        assert!(!tagged(&t, a.tags_at(before)));
        assert!(tagged(&t, a.tags_at(doors)), "anything from the doors");
        t.tags = vec!["chill".into(), "R & B".into()];
        assert!(tagged(&t, a.tags_at(before)));
    }
}
