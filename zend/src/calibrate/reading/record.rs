//! The reading adapter's records (`docs/kv_reading_adapter.md` §8.1): the keyed
//! object `reading_adapter/<trunk>` the pass writes
//! (`candle_conversation::reading_adapter::stored`), read by every member, with
//! a digest of its blob so a member installs a record once; and
//! `reading_adapter_fit/<trunk>`, the last pass's frame and share, so a fit
//! under the floor — which stores no adapter — is not run again until the
//! frame it was fitted behind changes.

use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use candle_conversation::persistence::content_hash::ContentHash;
use candle_conversation::persistence::record::CustomObjectPayload;
use candle_conversation::projection::Conversation;
use candle_conversation::reading_adapter::stored::{hex, key};
use candle_conversation::reading_adapter::StoredAdapter;
use serde_json::json;

/// Every key a pass's attempt is kept under begins with this.
const ATTEMPT_PREFIX: &str = "reading_adapter_fit/";

fn attempt_key(trunk: &[u8; 32]) -> String {
    format!("{ATTEMPT_PREFIX}{}", hex(trunk))
}

/// The frame and held-out share of the last pass for `trunk`, stored or not.
pub fn attempted(conversation: &Conversation, trunk: &[u8; 32]) -> Option<(ContentHash, f64)> {
    let obj = conversation.shared().custom_object(&attempt_key(trunk))?;
    if obj.ceased {
        return None;
    }
    let frame = serde_json::from_value(obj.blob.get("frame")?.clone()).ok()?;
    Some((frame, obj.blob.get("share")?.as_f64()?))
}

/// Record a pass for `trunk` behind `frame` that explained `share`.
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

/// The adapter stored for `trunk`, and its blob's digest; none with none
/// stored, or one this build cannot read (logged).
pub fn stored(conversation: &Conversation, trunk: &[u8; 32]) -> Option<(StoredAdapter, u64)> {
    let obj = conversation.shared().custom_object(&key(trunk))?;
    if obj.ceased {
        return None;
    }
    match StoredAdapter::from_json(&obj.blob) {
        Ok(adapter) => Some((adapter, digest(&obj.blob))),
        Err(e) => {
            tracing::warn!(
                target: "zend::calibrate",
                "the stored reading adapter could not be read: {e:#}",
            );
            None
        }
    }
}

/// Store `adapter` as its trunk's record.
pub fn store(conversation: &Conversation, adapter: &StoredAdapter) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::new(
            key(&adapter.fitted.trunk),
            adapter.to_json()?,
        ))?;
    Ok(())
}

/// A record's digest: what tells one stored adapter from the next.
pub fn digest(blob: &serde_json::Value) -> u64 {
    let mut h = DefaultHasher::new();
    blob.to_string().hash(&mut h);
    h.finish()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **An attempt is keyed by its trunk's hex.**
    #[test]
    fn an_attempt_is_keyed_by_its_trunk() {
        let mut trunk = [0u8; 32];
        trunk[0] = 0xab;
        assert!(attempt_key(&trunk).starts_with("reading_adapter_fit/ab00"));
        assert_eq!(attempt_key(&trunk).len(), ATTEMPT_PREFIX.len() + 64);
    }

    /// **Two records digest apart, and one digests alike every time.**
    #[test]
    fn a_record_digests_as_itself() {
        let a = json!({"b": "AAAA"});
        assert_eq!(digest(&a), digest(&json!({"b": "AAAA"})));
        assert_ne!(digest(&a), digest(&json!({"b": "AAAB"})));
    }
}
