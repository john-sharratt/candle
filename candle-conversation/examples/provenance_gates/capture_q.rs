//! Each battery question's raw Q, captured once from a running daemon's
//! `POST /v1/substrate/zend/probe-q`: the question prefilled as a chat's
//! opening prefills it, the reasoning decoded after it as `probe_parts`
//! decodes it, and every token's R16 Q at every capture layer. One
//! `<question id>.json` a question is written to `dir`, as the daemon answered
//! it, for `attend` to read; a question already there is not asked again.

use std::fs;
use std::path::Path;

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::decode_wide_sigs;
use candle_conversation::REPROJECT_MAX_PROBE_TOKENS;
use serde_json::json;

use crate::battery_sample::read_questions;
use crate::remote_gallery::{Daemon, ADMIN_HEADERS};

pub fn run(batteries: &[&Path], limit: usize, dir: &Path, daemon: &Daemon) -> anyhow::Result<()> {
    fs::create_dir_all(dir).with_context(|| format!("making {}", dir.display()))?;
    let questions = read_questions(batteries, limit)?;
    for (i, q) in questions.iter().enumerate() {
        let path = dir.join(format!("{}.json", q.id));
        if path.exists() {
            continue;
        }
        let mut req = ureq::AgentBuilder::new()
            .build()
            .post(&format!("{}/v1/substrate/zend/probe-q", daemon.url))
            .set("x-tokera-node", &daemon.node)
            .set("content-type", "application/json");
        for (k, v) in ADMIN_HEADERS {
            req = req.set(k, v);
        }
        let body = json!({ "text": q.question, "decode": REPROJECT_MAX_PROBE_TOKENS });
        let answer = match req.send_string(&body.to_string()) {
            Ok(resp) => resp.into_string().context("reading the daemon's answer")?,
            Err(ureq::Error::Status(code, resp)) => anyhow::bail!(
                "the daemon refused {}: {code} {}",
                q.id,
                resp.into_string().unwrap_or_default()
            ),
            Err(e) => return Err(e).context("reaching the daemon"),
        };
        let v: serde_json::Value = serde_json::from_str(&answer).context("parsing the answer")?;
        let tokens = v["tokens"].as_u64().unwrap_or(0) as usize;
        let question = v["question"].as_u64().unwrap_or(0) as usize;
        anyhow::ensure!(tokens > 0, "{}: the daemon captured no Q", q.id);
        anyhow::ensure!(
            tokens >= question,
            "{}: Q for {tokens} tokens, short of the question's {question}",
            q.id
        );
        let sigs = v["sigs"]
            .as_str()
            .and_then(|s| STANDARD.decode(s).ok())
            .and_then(|b| decode_wide_sigs(&b))
            .map_or(0, |s| s.len());
        fs::write(&path, &answer).with_context(|| format!("writing {}", path.display()))?;
        println!(
            "  captured {} ({} of {}): Q for {tokens} of the turn's {sigs} tokens, {question} the question's",
            q.id,
            i + 1,
            questions.len(),
        );
    }
    Ok(())
}
