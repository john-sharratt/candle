//! A battery's questions through a running daemon's
//! `POST /v1/substrate/zend/lock-score` with `dump`
//! (`docs/provenance_selection_v2.md` §5.8): each question's candidates laid
//! open — its rows, and its candidate files' best runs and exact matches —
//! written as the route's JSON for `rescore`.

use std::fs;
use std::path::Path;

use anyhow::Context;
use serde_json::json;

use crate::battery::{kb_path, read_questions};
use crate::daemon::Daemon;

/// Dump `question_files`' questions, each with its best `top` files by the
/// lock and its answers and rare exact matches, to `out`.
pub fn run(
    question_files: &[&Path],
    out: &Path,
    top: usize,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let questions = read_questions(question_files, usize::MAX)?;
    let body = json!({
        "dump": top,
        "top": 0,
        "questions": questions
            .iter()
            .map(|q| json!({
                "id": q.id,
                "text": q.question,
                "answers": q.files.iter().map(|f| kb_path(f)).collect::<Vec<_>>(),
            }))
            .collect::<Vec<_>>(),
    });
    let mut req = ureq::AgentBuilder::new()
        .build()
        .post(&format!("{}/v1/substrate/zend/lock-score", daemon.url))
        .set("x-tokera-node", &daemon.node)
        .set("content-type", "application/json");
    for (k, v) in daemon.admin_headers() {
        req = req.set(k, v);
    }
    let text = match req.send_string(&body.to_string()) {
        Ok(resp) => resp.into_string().context("reading the dump")?,
        Err(ureq::Error::Status(code, resp)) => anyhow::bail!(
            "the daemon refused the dump: {code} {}",
            resp.into_string().unwrap_or_default()
        ),
        Err(e) => return Err(e).context("reaching the daemon"),
    };
    fs::write(out, &text).with_context(|| format!("writing {}", out.display()))?;
    println!(
        "{} questions dumped, {:.1} MB, to {}",
        questions.len(),
        text.len() as f64 / 1e6,
        out.display()
    );
    Ok(())
}
