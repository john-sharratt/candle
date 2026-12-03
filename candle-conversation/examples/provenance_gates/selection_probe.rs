//! A battery's questions through a running daemon's
//! `POST /v1/substrate/zend/selection-probe` (`docs/provenance_selection_v2.md`
//! §9.10): the three phases on the member's real path, its dump written to a
//! file for `evaluate`, and what each step cost.

use std::fs;
use std::io::Read;
use std::path::Path;

use anyhow::Context;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;
use serde_json::json;

use crate::battery::{kb_path, read_questions};
use crate::daemon::Daemon;

pub fn run(
    questions_file: &Path,
    out: &Path,
    max_depth: Option<usize>,
    daemon: &Daemon,
) -> anyhow::Result<()> {
    let questions = read_questions(&[questions_file], usize::MAX)?;
    let body = json!({
        "decode": REPROJECT_MAX_PROBE_TOKENS,
        "max_depth": max_depth,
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
