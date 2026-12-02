//! The dependency battery's questions, as the captures read them.

use std::fs;
use std::path::Path;

use anyhow::Context;
use serde::Deserialize;

/// A battery question.
#[derive(Deserialize)]
pub struct BatteryQuestion {
    pub id: String,
    pub question: String,
    #[serde(default)]
    pub files: Vec<String>,
}

#[derive(Deserialize)]
struct Battery {
    questions: Vec<BatteryQuestion>,
}

/// A battery answer file — relative to the candle checkout, another
/// repository's named through `..` — as the knowledge base names it, under
/// its repository: `docs/x.md` is `candle/docs/x.md`, `../yenbot/Cargo.toml`
/// is `yenbot/Cargo.toml`.
pub fn kb_path(file: &str) -> String {
    match file.strip_prefix("../") {
        Some(other) => other.to_string(),
        None => format!("candle/{}", file.trim_start_matches("./")),
    }
}

/// `batteries`' questions that name answer files, in order, the first `limit`.
pub fn read_questions(batteries: &[&Path], limit: usize) -> anyhow::Result<Vec<BatteryQuestion>> {
    let mut questions: Vec<BatteryQuestion> = Vec::new();
    for b in batteries {
        let battery: Battery = serde_yaml::from_str(
            &fs::read_to_string(b).with_context(|| format!("reading {}", b.display()))?,
        )
        .with_context(|| format!("parsing {}", b.display()))?;
        questions.extend(
            battery
                .questions
                .into_iter()
                .filter(|q| !q.files.is_empty()),
        );
    }
    questions.truncate(limit);
    Ok(questions)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An answer file is named under its repository**: candle's own by the
    /// checkout's name, another's through `..`.
    #[test]
    fn an_answer_file_is_named_under_its_repository() {
        assert_eq!(kb_path("docs/x.md"), "candle/docs/x.md");
        assert_eq!(kb_path("./zend/Cargo.toml"), "candle/zend/Cargo.toml");
        assert_eq!(kb_path("../yenbot/Cargo.toml"), "yenbot/Cargo.toml");
    }
}
