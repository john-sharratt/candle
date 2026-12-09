//! A battery's questions through a running daemon's
//! `POST /v1/substrate/zend/selection-probe` (`docs/provenance_selection_v2.md`
//! §9.10): the three phases on the member's real path, its dump written to a
//! file for `evaluate`, and what each step cost.

use std::fs;
use std::io::Read;
use std::path::Path;

use anyhow::Context;
use serde_json::json;

use crate::battery::{kb_path, read_questions};
use crate::daemon::Daemon;

/// The text a question is asked as: the question alone, or after an
/// `instruction` and a blank line, as the battery's memory arms ask it.
pub fn asked(instruction: Option<&str>, question: &str) -> String {
    match instruction {
        Some(i) => format!("{i}\n\n{question}"),
        None => question.to_string(),
    }
}

/// `settings` — a JSON object of the route's optional settings (`shortlist`,
/// `cut_tau`, `theta`, `lock_beta`, `questions_per_section`, …) — over the
/// body: each it names is sent, the rest left to the member's production. A
/// `shortlist` of 0 runs phase 1 alone: its locks, no section read by phases 2
/// and 3. `instruction`, when given, is set ahead of every question
/// ([`asked`]).
pub fn run(
    question_files: &[&Path],
    out: &Path,
    max_depth: Option<usize>,
    settings: Option<&str>,
    instruction: Option<&str>,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let questions = read_questions(question_files, usize::MAX)?;
    // Selection reads the question alone; one decoded token is the least
    // a capture takes.
    let mut body = json!({
        "decode": 1,
        "max_depth": max_depth,
        "questions": questions
            .iter()
            .map(|q| json!({
                "id": q.id,
                "text": asked(instruction, &q.question),
                "answers": q.files.iter().map(|f| kb_path(f)).collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
    });
    if let Some(s) = settings {
        let extra: serde_json::Map<String, serde_json::Value> =
            serde_json::from_str(s).context("the settings are not a JSON object")?;
        for (k, v) in extra {
            body[k] = v;
        }
    }
    let mut req = ureq::AgentBuilder::new()
        .build()
        .post(&format!("{}/v1/substrate/zend/selection-probe", daemon.url))
        .set("x-tokera-node", &daemon.node)
        .set("content-type", "application/json");
    for (k, v) in daemon.admin_headers() {
        req = req.set(k, v);
    }
    let resp = match req.send_string(&body.to_string()) {
        Ok(resp) => resp,
        Err(ureq::Error::Status(code, resp)) => anyhow::bail!(
            "the daemon refused the probe: {code} {}",
            resp.into_string().unwrap_or_default()
        ),
        Err(e) => return Err(e).context("reaching the daemon"),
    };
    let timings = resp.header("x-selection-timings").unwrap_or("").to_string();
    let mut bytes = Vec::new();
    resp.into_reader()
        .read_to_end(&mut bytes)
        .context("reading the dump")?;
    fs::write(out, &bytes).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "{} questions probed; dump of {:.1} MB written to {}",
        questions.len(),
        bytes.len() as f64 / 1e6,
        out.display()
    );
    println!("timings: {timings}");
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A question is asked alone, or after its instruction and a blank
    /// line**, as the battery's memory arms send it.
    #[test]
    fn a_question_is_asked_after_its_instruction() {
        assert_eq!(asked(None, "Where?"), "Where?");
        assert_eq!(
            asked(Some("Answer briefly."), "Where?"),
            "Answer briefly.\n\nWhere?"
        );
    }
}
