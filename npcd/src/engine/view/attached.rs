//! A world that is somebody else's program, asked over HTTP
//! (`docs/keeper_in_the_game.md` §2).
//!
//! A world's file names where it is reached, `attached: http://127.0.0.1:8095`, and
//! that is what stands at `http://local` for the characters of that world. Every call
//! is awaited with no lock held, and answered once: nothing here retries.

use std::collections::{BTreeMap, HashMap};
use std::fmt;
use std::time::Duration;

use reqwest::redirect::Policy;
use reqwest::{Client, Url};
use serde::de::DeserializeOwned;
use serde::{Deserialize, Serialize};
use serde_json::{from_value, Value};

use super::news::{Chapter, Heard, News};

/// The host a schema names an attached world by.
const LOCAL: &str = "http://local/";

/// How long a world may take to answer before it is taken to be away. A turn waits
/// this long and no longer.
const ANSWERS_WITHIN: Duration = Duration::from_secs(10);

/// The most an answer may hold: many times a whole area's text.
const MOST_BYTES: usize = 4 << 20;

/// The path under `http://local/` that `from` names, `None` for another address.
pub fn local_path(from: &str) -> Option<&str> {
    from.strip_prefix(LOCAL).filter(|p| !p.is_empty())
}

/// What npcd asks: what stands in each slot for one character, and what of it npcd
/// holds already.
#[derive(Serialize)]
pub struct Asking<'a> {
    /// The character, by its id. A string, as an id does not fit a number of every
    /// world's language.
    #[serde(rename = "for")]
    pub character: String,
    /// The world's hash of what each spot holds.
    pub have: BTreeMap<&'a str, Vec<Option<&'a str>>>,
    /// The chapters it was told have ended.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub told: Vec<String>,
    /// How far it has heard of what happened, `null` when of nothing. Left out, it is
    /// not asked what happened.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub heard_to: Option<Option<u64>>,
}

/// One spot as the world answers it: its hash alone when npcd has that already.
#[derive(Clone, Debug, PartialEq, Eq, Deserialize)]
pub struct Answered {
    pub hash: String,
    #[serde(default)]
    pub knot: Option<String>,
    #[serde(default)]
    pub text: Option<String>,
    /// Who is in it, by name.
    #[serde(default)]
    pub names: Vec<String>,
}

/// What stands in each slot, `None` for a spot with nothing in it.
pub type Answer = HashMap<String, Vec<Option<Answered>>>;

/// The whole of what a world answers: its slots, and beside them what it tells once. What
/// else it may say is nothing npcd knows, and is let pass.
#[derive(Deserialize)]
struct Said {
    #[serde(default)]
    ended: Vec<Chapter>,
    #[serde(default)]
    heard: Option<Heard>,
    #[serde(flatten)]
    slots: HashMap<String, Value>,
}

impl Said {
    /// What it says in the slots that were asked for, and its news.
    fn of(mut self, asking: &Asking<'_>) -> Result<(Answer, News), Away> {
        let mut answer = Answer::new();
        for name in asking.have.keys() {
            let Some(spots) = self.slots.remove(*name) else {
                continue;
            };
            let spots = from_value(spots).map_err(|e| {
                Away::Refused(format!(
                    "what it says of `{name}` is not what was asked for: {e}"
                ))
            })?;
            answer.insert(name.to_string(), spots);
        }
        let news = News {
            ended: self.ended,
            heard: self.heard,
        };
        Ok((answer, news))
    }
}

/// Why a world did not answer.
#[derive(Debug)]
pub enum Away {
    /// It could not be reached, or took too long.
    Unreached(reqwest::Error),
    /// It answered with something other than was asked for.
    Refused(String),
}

impl fmt::Display for Away {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Away::Unreached(e) => write!(f, "it was not reached: {e}"),
            Away::Refused(why) => f.write_str(why),
        }
    }
}

/// One attached world.
#[derive(Debug)]
pub struct AttachedWorld {
    base: Url,
    http: Client,
    answers_within: Duration,
}

impl AttachedWorld {
    /// The world reached at `base`. `Err` says what is wrong with the address.
    pub fn at(base: &str) -> Result<Self, String> {
        Self::answering_within(base, ANSWERS_WITHIN)
    }

    /// [`Self::at`], taken to be away after `answers_within`.
    pub(super) fn answering_within(base: &str, answers_within: Duration) -> Result<Self, String> {
        // With its last slash, or joining a path would replace its last part.
        let base = Url::parse(&format!("{}/", base.trim_end_matches('/')))
            .map_err(|e| format!("`{base}` is no address: {e}"))?;
        if !matches!(base.scheme(), "http" | "https") {
            return Err(format!("`{base}` is not reached over HTTP"));
        }
        let http = Client::builder()
            .redirect(Policy::none())
            .build()
            .map_err(|e| format!("no HTTP client: {e}"))?;
        Ok(Self {
            base,
            http,
            answers_within,
        })
    }

    /// Where it is reached.
    pub fn base(&self) -> &str {
        self.base.as_str()
    }

    /// Ask it what stands before a character, at `path` ([`local_path`]).
    pub async fn perceive(&self, path: &str, asking: &Asking<'_>) -> Result<(Answer, News), Away> {
        let said: Said = self.ask(path, asking, Duration::ZERO).await?;
        said.of(asking)
    }

    /// Put `asking` to it at `path`. It may take `most` before it answers, and is away
    /// when it takes longer than that by what any answer is given.
    pub async fn ask<A: DeserializeOwned>(
        &self,
        path: &str,
        asking: &impl Serialize,
        most: Duration,
    ) -> Result<A, Away> {
        let url = self
            .base
            .join(path)
            .map_err(|e| Away::Refused(format!("`{path}` is no path of it: {e}")))?;
        let mut response = self
            .http
            .post(url)
            .timeout(self.answers_within + most)
            .json(asking)
            .send()
            .await
            .map_err(Away::Unreached)?;
        let status = response.status();
        if !status.is_success() {
            return Err(Away::Refused(format!("it answered {status}")));
        }
        let mut body = Vec::new();
        while let Some(part) = response.chunk().await.map_err(Away::Unreached)? {
            if body.len() + part.len() > MOST_BYTES {
                return Err(Away::Refused(format!(
                    "its answer is longer than {MOST_BYTES} bytes"
                )));
            }
            body.extend_from_slice(&part);
        }
        serde_json::from_slice(&body)
            .map_err(|e| Away::Refused(format!("its answer is not what was asked for: {e}")))
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// **A schema names a path of the world's**, and nothing at another host is one.
    #[test]
    fn a_path_is_under_local() {
        assert_eq!(local_path("http://local/perceive"), Some("perceive"));
        assert_eq!(local_path("http://local/"), None);
        assert_eq!(local_path("https://example.com/perceive"), None);
    }

    /// An address keeps its own path, with its last slash or without.
    #[test]
    fn a_world_is_reached_under_its_base() {
        for base in ["http://127.0.0.1:1/game", "http://127.0.0.1:1/game/"] {
            let w = AttachedWorld::at(base).unwrap();
            assert_eq!(w.base(), "http://127.0.0.1:1/game/");
        }
        assert!(AttachedWorld::at("nowhere").is_err());
        assert!(AttachedWorld::at("file:///x").is_err());
    }

    /// **The question as it goes out**: the character, and a hash or `null` a spot.
    #[test]
    fn a_question_says_who_and_what_it_has() {
        let asking = Asking {
            character: "7".into(),
            have: [("ground", vec![Some("a"), None]), ("now", vec![None])]
                .into_iter()
                .collect(),
            told: Vec::new(),
            heard_to: None,
        };
        let have = json!({"ground": ["a", null], "now": [null]});
        assert_eq!(
            serde_json::to_value(&asking).unwrap(),
            json!({"for": "7", "have": have})
        );
        let listening = Asking {
            told: vec!["The wall".into()],
            heard_to: Some(None),
            ..asking
        };
        assert_eq!(
            serde_json::to_value(&listening).unwrap(),
            json!({"for": "7", "have": have, "told": ["The wall"], "heard_to": null})
        );
    }
}
