//! `lock`: the battery's questions scored by the phase lock against the
//! member's whole knowledge base (`POST /v1/substrate/zend/lock-score`,
//! `docs/provenance_selection_v2.md` §5) — no answer asked, only where each
//! question's answer file ranks among every file of the knowledge base. Writes
//! the member's answer whole, and prints top-1, top-5, top-10, MRR and what the
//! launches cost.
//!
//! The route is an admin's, so the request states an admin's identity, given
//! on the command line: a real account's subject and email, never an invented
//! subject beside a real email (a read under one binds the email to it).

use std::path::Path;
use std::time::Duration;

use anyhow::{bail, Context};
use cluster::gateway::NODE_HEADER;
use reqwest::Client;
use serde_json::{json, Value};

use crate::battery::Question;

/// The longest one pass may take: every question captured, the knowledge base
/// made resident, the launches.
const PASS_TIMEOUT: Duration = Duration::from_secs(3_600);

/// An admin's identity, as the member believes it from its own address.
pub struct Admin {
    pub sub: String,
    pub provider: String,
    pub email: String,
}

/// A battery answer file — relative to the candle checkout, another
/// repository's named through `..` — as the knowledge base names it, under its
/// repository: `docs/x.md` is `candle/docs/x.md`, `../yenbot/Cargo.toml` is
/// `yenbot/Cargo.toml`.
pub fn kb_path(file: &str) -> String {
    match file.strip_prefix("../") {
        Some(other) => other.to_string(),
        None => format!("candle/{}", file.trim_start_matches("./")),
    }
}

/// `(top-1, top-5, top-10, MRR)` over every question, one whose answer does not
/// lock counting as a miss.
pub fn summary(ranks: &[Option<usize>]) -> (usize, usize, usize, f64) {
    let ranked: Vec<usize> = ranks.iter().flatten().copied().collect();
    let within = |k: usize| ranked.iter().filter(|&&r| r <= k).count();
    let mrr = if ranks.is_empty() {
        0.0
    } else {
        ranked.iter().map(|&r| 1.0 / r as f64).sum::<f64>() / ranks.len() as f64
    };
    (within(1), within(5), within(10), mrr)
}

/// A question's signatures from a capture `provenance_gates capture-q` wrote
/// (`<dir>/<id>.json`): its `sigs` and how many of them are the question's.
pub fn captured_sigs(dir: &Path, id: &str) -> anyhow::Result<(String, usize)> {
    let path = dir.join(format!("{id}.json"));
    let text =
        std::fs::read_to_string(&path).with_context(|| format!("reading {}", path.display()))?;
    let v: Value =
        serde_json::from_str(&text).with_context(|| format!("parsing {}", path.display()))?;
    let sigs = v["sigs"]
        .as_str()
        .with_context(|| format!("{}: no signatures", path.display()))?;
    let n = v["question"]
        .as_u64()
        .with_context(|| format!("{}: no question token count", path.display()))?;
    Ok((sigs.to_string(), n as usize))
}

/// How a pass is asked.
pub struct Pass<'a> {
    pub top: usize,
    pub max_depth: Option<usize>,
    /// Score the questions' captured signatures, not their text.
    pub captured: Option<&'a Path>,
    /// Have the member check its scores against the host reference.
    pub check: bool,
}

pub async fn run(
    base: &str,
    node: &str,
    admin: &Admin,
    questions: &[Question],
    pass: &Pass<'_>,
    out: &Path,
) -> anyhow::Result<()> {
    let mut asked = Vec::with_capacity(questions.len());
    for q in questions {
        let mut one = json!({
            "id": q.id,
            "text": q.question,
            "answers": q.files.iter().map(|f| kb_path(f)).collect::<Vec<_>>(),
        });
        if let Some(dir) = pass.captured {
            let (sigs, n) = captured_sigs(dir, &q.id)?;
            one["sigs"] = json!(sigs);
            one["tokens"] = json!(n);
        }
        asked.push(one);
    }
    let body = json!({
        "questions": asked,
        "top": pass.top,
        "max_depth": pass.max_depth,
        "check": pass.check,
    });
    let resp = Client::builder()
        .timeout(PASS_TIMEOUT)
        .build()?
        .post(format!(
            "{}/v1/substrate/zend/lock-score",
            base.trim_end_matches('/')
        ))
        .header("x-tokera-user", &admin.sub)
        .header("x-tokera-provider", &admin.provider)
        .header("x-tokera-email", &admin.email)
        .header(NODE_HEADER, node)
        .json(&body)
        .send()
        .await
        .context("reaching the member")?;
    let status = resp.status();
    let text = resp.text().await.context("reading the member's answer")?;
    if !status.is_success() {
        bail!("the member answered {status}: {text}");
    }
    if let Some(dir) = out.parent() {
        std::fs::create_dir_all(dir)?;
    }
    std::fs::write(out, &text).with_context(|| format!("writing {}", out.display()))?;
    let v: Value = serde_json::from_str(&text).context("parsing the member's answer")?;
    if let Some(e) = v["error"].as_str() {
        bail!("the pass failed: {e}");
    }
    let qs = v["questions"].as_array().cloned().unwrap_or_default();
    let ranks: Vec<Option<usize>> = qs
        .iter()
        .map(|q| q["answer_rank"].as_u64().map(|r| r as usize))
        .collect();
    let mut mismatched = 0usize;
    let mut checked = 0u64;
    for q in &qs {
        let best = q["top"][0].clone();
        println!(
            "{:5} rank {:>6} answer {:<40} best {} ({}), {} files locked, {} rows",
            q["id"].as_str().unwrap_or("?"),
            q["answer_rank"]
                .as_u64()
                .map_or("—".to_string(), |r| r.to_string()),
            q["answer_scores"].to_string(),
            best[0].as_str().unwrap_or("—"),
            best[1],
            q["locked_files"],
            q["rows"],
        );
        checked += q["checked"].as_u64().unwrap_or(0);
        if pass.check {
            println!(
                "      answer's float score {}; {} levels at the clamp in its {} checked sections",
                q["answer_float"], q["clamped"], q["checked"]
            );
        }
        for m in q["mismatches"].as_array().cloned().unwrap_or_default() {
            mismatched += 1;
            if mismatched <= 20 {
                println!(
                    "      MISMATCH {}: device {} host {}",
                    m[0].as_str().unwrap_or("?"),
                    m[1],
                    m[2]
                );
            }
        }
    }
    if pass.check {
        println!("check: {mismatched} of {checked} sections scored otherwise than the host");
        for (i, s) in v["spreads"]
            .as_array()
            .cloned()
            .unwrap_or_default()
            .iter()
            .enumerate()
        {
            println!(
                "spread, launch {i}'s first row, L15/L43/L47: device {} host {}",
                s[0], s[1]
            );
        }
    }
    let (t1, t5, t10, mrr) = summary(&ranks);
    let n = ranks.len();
    println!(
        "over {} files ({} sections): top1 {t1} top5 {t5} top10 {t10} of {n}, MRR {mrr:.3}",
        v["pool_files"], v["pool_sections"]
    );
    for l in v["launches"].as_array().cloned().unwrap_or_default() {
        println!(
            "launch: {} rows × {} tokens ({} pages); uploaded {} turns, {:.0} MB; gallery {:.0} MB; \
             ensure {:.0} ms, tables {:.0} ms, kernel {:.0} ms",
            l["rows"],
            l["tokens"],
            l["pages"],
            l["uploaded_turns"],
            l["uploaded_bytes"].as_f64().unwrap_or(0.0) / 1e6,
            l["gallery_bytes"].as_f64().unwrap_or(0.0) / 1e6,
            l["ensure_ms"].as_f64().unwrap_or(0.0),
            l["tables_ms"].as_f64().unwrap_or(0.0),
            l["kernel_ms"].as_f64().unwrap_or(0.0),
        );
    }
    println!("wrote {}", out.display());
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn an_answer_file_is_named_under_its_repository() {
        assert_eq!(kb_path("docs/x.md"), "candle/docs/x.md");
        assert_eq!(kb_path("./docs/x.md"), "candle/docs/x.md");
        assert_eq!(kb_path("../yenbot/Cargo.toml"), "yenbot/Cargo.toml");
    }

    /// **Ranks summarise as the harness's**: ranks 1, 3, 7, 12 and one that
    /// does not lock are top-1 1, top-5 2, top-10 3 of five, MRR
    /// (1 + 1/3 + 1/7 + 1/12 + 0) / 5.
    #[test]
    fn ranks_summarise_as_top_k_and_mrr() {
        let (t1, t5, t10, mrr) = summary(&[Some(1), Some(3), None, Some(7), Some(12)]);
        assert_eq!((t1, t5, t10), (1, 2, 3));
        assert_eq!(mrr, (1.0 + 1.0 / 3.0 + 1.0 / 7.0 + 1.0 / 12.0) / 5.0);
        assert_eq!(summary(&[None]), (0, 0, 0, 0.0));
    }
}
