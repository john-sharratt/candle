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
