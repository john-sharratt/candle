//! A question's capture as `capture-q` wrote it: the probe-q route's answer,
//! read back as its Q (and K, where the capture holds it) per token, and the
//! turn's version-2 signature records.

use std::fs;
use std::path::{Path, PathBuf};

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::provenance::sig_v2::{decode_records, SigRecord};
use candle_conversation::provenance::ProbeBand;
use serde::Deserialize;

/// A question's capture as the probe-q route answers it. A capture made
/// before the route returned K has none.
#[derive(Deserialize)]
struct CapturedQ {
    question: usize,
    layers: usize,
    n_kv_head: usize,
    head_dim: usize,
    q: String,
    #[serde(default)]
    k: String,
    #[serde(default)]
    sigs: String,
}

/// `dir`'s capture for question `id`, when it holds one.
fn read_capture(dir: &Path, id: &str) -> anyhow::Result<Option<(CapturedQ, PathBuf)>> {
    let path = dir.join(format!("{id}.json"));
    let Ok(text) = fs::read_to_string(&path) else {
        return Ok(None);
    };
    let c: CapturedQ =
        serde_json::from_str(&text).with_context(|| format!("reading {}", path.display()))?;
    Ok(Some((c, path)))
}

/// One band of a capture, decoded.
fn band(c: &CapturedQ, b64: &str, path: &Path) -> anyhow::Result<ProbeBand> {
    let bytes = STANDARD.decode(b64)?;
    ProbeBand::decode_f16(&bytes, c.layers, c.n_kv_head, c.head_dim)
        .with_context(|| format!("{}: a band of no whole tokens", path.display()))
}

/// `dir`'s captured Q for question `id`, and the tokens that are its question,
/// when it holds one.
pub fn read_captured(dir: &Path, id: &str) -> anyhow::Result<Option<(ProbeBand, usize)>> {
    let Some((c, path)) = read_capture(dir, id)? else {
        return Ok(None);
    };
    Ok(Some((band(&c, &c.q, &path)?, c.question)))
}

/// `dir`'s captured K for question `id`, when it holds a capture made with K.
pub fn read_captured_k(dir: &Path, id: &str) -> anyhow::Result<Option<ProbeBand>> {
    let Some((c, path)) = read_capture(dir, id)? else {
        return Ok(None);
    };
    if c.k.is_empty() {
        return Ok(None);
    }
    Ok(Some(band(&c, &c.k, &path)?))
}

/// `dir`'s captured signature records for question `id`, one a token of the
/// turn from its first, when it holds a capture made with them.
pub fn read_captured_sigs(dir: &Path, id: &str) -> anyhow::Result<Option<Vec<SigRecord>>> {
    let Some((c, path)) = read_capture(dir, id)? else {
        return Ok(None);
    };
    if c.sigs.is_empty() {
        return Ok(None);
    }
    let bytes = STANDARD.decode(&c.sigs)?;
    let records = decode_records(&bytes)
        .map_err(|e| anyhow::anyhow!("{}: the signatures: {e:?}", path.display()))?;
    Ok(Some(records))
}
