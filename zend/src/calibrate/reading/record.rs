//! The reading cascade's records (`docs/kv_placed_unmask.md` §12): the keyed
//! object `reading_cascade/<trunk>` the pass writes — `{"b": <base64 of the
//! cascade's bytes>, "frame", "share", "draws"}`, the bytes
//! `candle_conversation::reading_adapter::runoff::cascade_store`'s — read by
//! every member, with a digest of its bytes so a member installs a record
//! once; and `reading_cascade_fit/<trunk>`, the last pass's frame and share,
//! so a pass is not run again until the frame it was fitted behind changes.

use std::collections::hash_map::DefaultHasher;
use std::fmt::Write as _;
use std::hash::{Hash, Hasher};

use anyhow::Context;
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::persistence::record::CustomObjectPayload;
use candle_conversation::projection::Conversation;
use candle_conversation::reading_adapter::runoff::cascade_store::{decode_map, encode_map};
use candle_conversation::reading_adapter::runoff::CascadeMap;
use serde_json::{json, Value};

/// Every key the cascade is kept under begins with this.
const PREFIX: &str = "reading_cascade/";

/// Every key a pass's attempt is kept under begins with this.
const ATTEMPT_PREFIX: &str = "reading_cascade_fit/";

/// Lowercase hex of `bytes`.
pub fn hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 2);
    for b in bytes {
        let _ = write!(out, "{b:02x}");
    }
    out
}

fn key(trunk: &[u8; 32]) -> String {
    format!("{PREFIX}{}", hex(trunk))
}

fn attempt_key(trunk: &[u8; 32]) -> String {
    format!("{ATTEMPT_PREFIX}{}", hex(trunk))
}

/// The frame and held share of the last pass for `trunk`, stored or not.
pub fn attempted(conversation: &Conversation, trunk: &[u8; 32]) -> Option<(ContentHash, f64)> {
    let obj = conversation.shared().custom_object(&attempt_key(trunk))?;
    if obj.ceased {
        return None;
    }
    let frame = serde_json::from_value(obj.blob.get("frame")?.clone()).ok()?;
    Some((frame, obj.blob.get("share")?.as_f64()?))
}

/// Record a pass for `trunk` behind `frame` that removed `share` of its held
/// draws' error.
pub fn note_attempt(
    conversation: &Conversation,
    trunk: &[u8; 32],
    frame: ContentHash,
    share: f64,
) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::new(
            attempt_key(trunk),
            json!({ "frame": frame, "share": share }),
        ))?;
    Ok(())
}

/// A stored cascade's record, its bytes not yet decoded.
pub struct Stored {
    /// The frame the knowledge base was addressed behind when it was fitted.
    pub frame: ContentHash,
    /// The share of its held draws' error it removed.
    pub share: f64,
    /// What tells one stored cascade from the next.
    pub digest: u64,
    blob: Value,
}

impl Stored {
    /// The cascade the record holds.
    pub fn map(&self) -> anyhow::Result<CascadeMap> {
        let b = self
            .blob
            .get("b")
            .and_then(Value::as_str)
            .context("a record with no bytes")?;
        decode_map(&STANDARD.decode(b).context("the record's bytes")?)
    }
}

/// The cascade stored for `trunk`; none with none stored, or one whose
/// record this build cannot read.
pub fn stored(conversation: &Conversation, trunk: &[u8; 32]) -> Option<Stored> {
    let obj = conversation.shared().custom_object(&key(trunk))?;
    if obj.ceased {
        return None;
    }
    let frame = serde_json::from_value(obj.blob.get("frame")?.clone()).ok()?;
    let share = obj.blob.get("share")?.as_f64()?;
    let digest = digest(obj.blob.get("b")?.as_str()?);
    Some(Stored {
        frame,
        share,
        digest,
        blob: obj.blob.clone(),
    })
}

/// Store `map` as `trunk`'s cascade, fitted behind `frame` on `draws` draws
/// and removing `share` of its held draws' error.
pub fn store(
    conversation: &Conversation,
    trunk: &[u8; 32],
    frame: ContentHash,
    share: f64,
    draws: usize,
    map: &CascadeMap,
) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::new(
            key(trunk),
            json!({
                "b": STANDARD.encode(encode_map(map)),
                "frame": frame,
                "share": share,
                "draws": draws,
            }),
        ))?;
    Ok(())
}

/// A record's bytes' digest.
fn digest(b: &str) -> u64 {
    let mut h = DefaultHasher::new();
    b.hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The records are keyed by their trunk's hex**, the cascade and its
    /// attempt apart.
    #[test]
    fn the_records_are_keyed_by_their_trunk() {
        let mut trunk = [0u8; 32];
        trunk[0] = 0xab;
        assert!(key(&trunk).starts_with("reading_cascade/ab00"));
        assert!(attempt_key(&trunk).starts_with("reading_cascade_fit/ab00"));
        assert_eq!(key(&trunk).len(), PREFIX.len() + 64);
    }

    /// **Two records digest apart, and one digests alike every time.**
    #[test]
    fn a_record_digests_as_itself() {
        assert_eq!(digest("AAAA"), digest("AAAA"));
        assert_ne!(digest("AAAA"), digest("AAAB"));
    }
}
