//! The battery's conversations tombstoned, and proven gone.
//!
//! A battery conversation holds a question and the files that answer it. Left
//! in the substrate, it is memory a later answer can be placed: the dialogue
//! a question is asked on can retrieve the turn that asked it before, and a
//! T1 answer's tool reads name its answer files outright. So no battery
//! conversation may outlive its run. Each answer's conversation is deleted
//! once read (`run.rs`), but an answer cut off by a stopped launch, or a delete
//! that failed, leaves one behind — archived or not.
//!
//! A sweep lists every conversation the battery's identity holds under its
//! thread, archived ones included (`GET /v1/conversations?include_archived=
//! true`), deletes each — a tombstone, permanent (`DELETE
//! /v1/conversations/{id}`) — and lists them again: a run starts only once
//! the listing holds none, and ends the same way.
//!
//! The probe arms' passthrough conversations are keyed by their context, not
//! named under the thread, so a sweep does not find them; each is deleted as
//! it is answered.

use anyhow::bail;
use serde_json::Value;

use crate::client::{owner_key, Zend};

/// The prefix every conversation of the battery's under `thread` is named
/// with (`client::conv_id`).
pub fn thread_prefix(thread: &str) -> String {
    format!("mcp:{}:{thread}/", owner_key())
}

/// The ids of `listing` — a conversations listing as the route answers it —
/// that begin with `prefix`, in listing order.
pub fn ids_under(listing: &Value, prefix: &str) -> Vec<String> {
    listing
        .get("conversations")
        .and_then(Value::as_array)
        .map(|rows| {
            rows.iter()
                .filter_map(|r| r.get("id").and_then(Value::as_str))
                .filter(|id| id.starts_with(prefix))
                .map(str::to_string)
                .collect()
        })
        .unwrap_or_default()
}

/// Tombstone every conversation of the battery's under `thread`, and fail
/// unless the listing then holds none. How many it tombstoned.
pub async fn sweep(zend: &Zend, thread: &str) -> anyhow::Result<usize> {
    let prefix = thread_prefix(thread);
    let left = ids_under(&zend.conversations().await?, &prefix);
    let mut refused = Vec::new();
    for id in &left {
        if let Err(e) = zend.delete(id).await {
            refused.push(format!("{id}: {e:#}"));
        }
    }
    let still = ids_under(&zend.conversations().await?, &prefix);
    if !still.is_empty() {
        bail!(
            "{} of the battery's conversations under {prefix} are still listed after their \
             delete: {}{}",
            still.len(),
            still.join(", "),
            if refused.is_empty() {
                String::new()
            } else {
                format!(" (refused: {})", refused.join("; "))
            }
        );
    }
    Ok(left.len())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// **A sweep takes the thread's conversations, archived or not, and
    /// nothing else**: another thread's, another owner's and a row with no id
    /// are left out.
    #[test]
    fn a_sweep_takes_only_the_threads_conversations() {
        let prefix = thread_prefix("battery-128");
        let listing = json!({"conversations": [
            {"id": format!("{prefix}c1-r1-a32-6b1f0dcc-a1"), "archived": false},
            {"id": format!("mcp:{}:other/c1-r1-a32", owner_key()), "archived": false},
            {"id": format!("{prefix}d1-r1-a07-6b1f0dcc-a1"), "archived": true},
            {"id": "mcp:0000000000000000:battery-128/c1-r1-a01", "archived": false},
            {"label": "no id"},
        ]});
        assert_eq!(
            ids_under(&listing, &prefix),
            vec![
                format!("{prefix}c1-r1-a32-6b1f0dcc-a1"),
                format!("{prefix}d1-r1-a07-6b1f0dcc-a1"),
            ]
        );
        assert!(ids_under(&json!({}), &prefix).is_empty());
    }

    /// **The prefix is the one every answer's conversation is named under.**
    #[test]
    fn the_prefix_is_the_answers_own() {
        use crate::arms::Arm;
        use crate::client::conv_id;
        let id = conv_id("battery-128", Arm::C1, 2, "a07-6b1f0dcc-a1");
        assert!(id.starts_with(&thread_prefix("battery-128")));
        assert!(!id.starts_with(&thread_prefix("battery-12")));
    }
}
