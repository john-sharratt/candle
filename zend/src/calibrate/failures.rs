//! How often a unit's calibration has failed, recorded in the substrate.
//!
//! A file of the knowledge base is a record, not a conversation, so the count
//! lives in a keyed object of its own — `calibration/failed/{unit}`, holding
//! `"{marker} {n}"` — which replicates as the record does: a member that
//! takes the unit over knows how often it failed elsewhere.

use candle_conversation::persistence::record::CustomObjectPayload;
use candle_conversation::projection::Conversation;
use serde_json::Value;

const PREFIX: &str = "calibration/failed/";

/// What `unit`'s failures have recorded, if any: `"{marker} {n}"`.
pub fn recorded(conversation: &Conversation, unit: &str) -> Option<String> {
    let obj = conversation
        .shared()
        .custom_object(&format!("{PREFIX}{unit}"))?;
    if obj.ceased {
        return None;
    }
    obj.blob.as_str().map(str::to_owned)
}

/// Every unit's failures: `(unit, "{marker} {n}")`, in unit order.
pub fn all(conversation: &Conversation) -> Vec<(String, String)> {
    conversation
        .shared()
        .custom_objects_under(PREFIX)
        .into_iter()
        .filter(|(obj, _)| !obj.ceased)
        .filter_map(|(obj, _)| {
            let unit = obj.key.strip_prefix(PREFIX)?.to_string();
            Some((unit, obj.blob.as_str()?.to_owned()))
        })
        .collect()
}

/// Forget `unit`'s failures, so its next calibration has every try again.
pub fn clear(conversation: &Conversation, unit: &str) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::ceased(format!("{PREFIX}{unit}")))?;
    Ok(())
}

/// Record that `unit` has failed `n` times under `marker`.
pub fn record(conversation: &Conversation, unit: &str, marker: &str, n: u32) -> anyhow::Result<()> {
    conversation
        .shared()
        .put_custom_object(CustomObjectPayload::new(
            format!("{PREFIX}{unit}"),
            Value::String(format!("{marker} {n}")),
        ))?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A unit's failures read back as written, and another unit has none.**
    #[test]
    fn a_units_failures_read_back_as_written() {
        let conversation = Conversation::new();
        assert_eq!(recorded(&conversation, "empty:v7:a@1"), None);
        record(
            &conversation,
            "empty:v7:a@1",
            "code_reading|ab|empty:v7:a@1",
            2,
        )
        .unwrap();
        assert_eq!(
            recorded(&conversation, "empty:v7:a@1").as_deref(),
            Some("code_reading|ab|empty:v7:a@1 2")
        );
        assert_eq!(recorded(&conversation, "target:v7:a@1"), None);
    }

    /// **Every unit's failures are listed, and a cleared one is gone.**
    #[test]
    fn failures_are_listed_and_a_cleared_one_is_gone() {
        let conversation = Conversation::new();
        record(
            &conversation,
            "v8:b.rs@2#1-9",
            "code_reading|cd|v8:b.rs@2#1-9",
            3,
        )
        .unwrap();
        record(
            &conversation,
            "v8:a.rs@1#1-4",
            "code_reading|ab|v8:a.rs@1#1-4",
            1,
        )
        .unwrap();
        assert_eq!(
            all(&conversation),
            vec![
                (
                    "v8:a.rs@1#1-4".to_string(),
                    "code_reading|ab|v8:a.rs@1#1-4 1".to_string()
                ),
                (
                    "v8:b.rs@2#1-9".to_string(),
                    "code_reading|cd|v8:b.rs@2#1-9 3".to_string()
                ),
            ]
        );
        clear(&conversation, "v8:b.rs@2#1-9").unwrap();
        assert_eq!(recorded(&conversation, "v8:b.rs@2#1-9"), None);
        assert_eq!(all(&conversation).len(), 1);
    }
}
