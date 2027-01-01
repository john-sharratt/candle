//! What a world tells a character once, beside what stands before it
//! (`docs/perception_view.md` §6).
//!
//! What happened since it last heard, and which chapters of its life have ended. The
//! world repeats both until npcd says that they were told, so a turn that failed loses
//! nothing. npcd knows that a chapter has a name and how it ended, and nothing of what
//! it was about.

use std::time::Duration;

use serde::Deserialize;

use super::spoken;

/// How many of the things that happened are told in one turn: the newest.
const MOST: usize = 20;

/// How old what happened is before it is said how long ago it was.
const IS_NEW: Duration = Duration::from_secs(60);

/// A chapter of a character's life that has ended, as its world says it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Chapter {
    pub name: String,
    /// How, in the world's words.
    pub how: String,
}

/// One thing that happened to the character, or was written or said to it.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Happened {
    pub at_ms: u64,
    pub text: String,
    /// The world says that this cannot wait.
    #[serde(default)]
    pub pressing: bool,
}

/// What happened since the character last heard.
#[derive(Clone, Debug, Default, PartialEq, Eq, Deserialize)]
pub struct Heard {
    /// The oldest first.
    pub news: Vec<Happened>,
    /// How far this goes, as the world counts it.
    pub newest: u64,
    /// Some of it is kept no more.
    #[serde(default)]
    pub missed: bool,
}

/// What a world tells once.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct News {
    pub ended: Vec<Chapter>,
    pub heard: Option<Heard>,
}

impl News {
    /// Whether something in it cannot wait.
    pub fn presses(&self) -> bool {
        let heard = self.heard.iter().flat_map(|h| &h.news);
        heard.into_iter().any(|h| h.pressing)
    }

    /// What happened, as the character reads it at `now_ms`. `None` when nothing did.
    pub fn happened(&self, now_ms: u64) -> Option<String> {
        let heard = self.heard.as_ref()?;
        let left_out = heard.news.len().saturating_sub(MOST);
        let more = match (left_out, heard.missed) {
            (0, false) => None,
            (0, true) => Some("More happened before this, and is kept no more.".to_string()),
            (n, _) => Some(format!("{n} things and more happened before this.")),
        };
        let lines = heard.news[left_out..].iter().map(|h| {
            let text = h.text.split_whitespace().collect::<Vec<_>>().join(" ");
            let ago = Duration::from_millis(now_ms.saturating_sub(h.at_ms));
            match ago < IS_NEW {
                true => text,
                false => format!("{} ago: {text}", spoken(ago)),
            }
        });
        let all: Vec<String> = more.into_iter().chain(lines).collect();
        (!all.is_empty()).then(|| all.join("\n"))
    }

    /// What the character is asked to write down of the chapters that ended. `None` when
    /// none has.
    pub fn chapters(&self) -> Option<String> {
        if self.ended.is_empty() {
            return None;
        }
        let ended = self
            .ended
            .iter()
            .map(|c| format!("{} has ended. {}", c.name, c.how));
        Some(format!(
            "{}\nBefore you go on, write a `journal_note` of it: what came of it, what worked and \
             what did not and with which program, and what you will do otherwise next time. If it \
             failed, say above all what failed it.",
            ended.collect::<Vec<_>>().join("\n")
        ))
    }
}

/// What one character has been told of its world's news.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Told {
    /// The chapters it was told have ended, which the world may still repeat.
    pub ended: Vec<String>,
    /// How far it has heard. `None` before it has heard anything.
    pub heard_to: Option<u64>,
}

impl Told {
    /// What of the world's `said` is news to it. A chapter the world repeats no more is
    /// forgotten: another may have its name.
    pub fn new_in(&mut self, mut said: News) -> News {
        self.ended
            .retain(|name| said.ended.iter().any(|c| c.name == *name));
        said.ended.retain(|c| !self.ended.contains(&c.name));
        said
    }

    /// The character was told `news`.
    pub fn was_told(&mut self, news: &News) {
        self.ended.extend(news.ended.iter().map(|c| c.name.clone()));
        if let Some(heard) = &news.heard {
            self.heard_to = Some(heard.newest);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn happened(text: &str, at_ms: u64) -> Happened {
        Happened {
            at_ms,
            text: text.into(),
            pressing: false,
        }
    }

    fn heard(news: Vec<Happened>, missed: bool) -> News {
        News {
            ended: Vec::new(),
            heard: Some(Heard {
                news,
                newest: 9,
                missed,
            }),
        }
    }

    /// **What happened is read a line each**, with how long ago once it is not new, and
    /// what is left out is said.
    #[test]
    fn what_happened_is_a_line_each() {
        let now = 600_000;
        let news = vec![
            happened("Ann wrote:\n come", 0),
            happened("A wall fell", now - 5_000),
        ];
        let told = heard(news.clone(), false).happened(now).unwrap();
        assert_eq!(told, "10 minutes ago: Ann wrote: come\nA wall fell");
        let told = heard(news, true).happened(now).unwrap();
        assert!(told.starts_with("More happened before this, and is kept no more.\n10 "));
        let many = (0..23).map(|i| happened(&i.to_string(), now)).collect();
        let told = heard(many, false).happened(now).unwrap();
        assert!(
            told.starts_with("3 things and more happened before this.\n3\n4\n"),
            "{told}"
        );
        assert_eq!(heard(Vec::new(), false).happened(now), None);
        assert_eq!(News::default().happened(now), None);
    }

    /// **A chapter is told once while the world repeats it**, and one of the same name
    /// that ends later is another.
    #[test]
    fn a_chapter_is_told_once() {
        let said = || News {
            ended: vec![Chapter {
                name: "The wall".into(),
                how: "dropped: no stone".into(),
            }],
            heard: None,
        };
        let mut told = Told::default();
        let news = told.new_in(said());
        let text = news.chapters().unwrap();
        assert!(
            text.starts_with("The wall has ended. dropped: no stone\nBefore you go on"),
            "{text}"
        );
        assert_eq!(told.new_in(said()), said(), "until it was told");
        told.was_told(&news);
        assert_eq!(told.ended, ["The wall"]);
        assert_eq!(told.new_in(said()).chapters(), None);
        assert_eq!(told.new_in(News::default()), News::default());
        assert_eq!(told.new_in(said()), said());
    }
}
