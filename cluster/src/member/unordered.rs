//! A request that reads no replicated record (§6.4): its stream is opened
//! towards [`UNORDERED_TARGET`], and the member serves it at once, not behind
//! the records the gateway relayed ahead of it.
//!
//! Every other stream waits until each record that arrived before it is
//! applied, so the request sees what those records wrote. A member's own
//! status reads none of them. Held behind a member applying a backlog, it
//! missed the gateway's 3 s deadline and the member read as not answering
//! while it served (WhiteWorld, 2026-12-23: `records ahead of a request are
//! not applied after 10s`).

use super::listener::STATUS_PATH;

/// The target a gateway opens a stream towards for a request
/// [`reads_no_records`] says may skip the wait.
pub const UNORDERED_TARGET: &str = "unordered";

/// Whether a request for `method` on `path` reads no replicated record: a
/// member's own `/v1/status`.
pub fn reads_no_records(method: &str, path: &str) -> bool {
    method == "GET" && path == STATUS_PATH
}

/// The target a gateway opens a stream for `method` on `path` to a member of
/// `app` towards.
pub fn stream_target<'a>(app: &'a str, method: &str, path: &str) -> &'a str {
    match reads_no_records(method, path) {
        true => UNORDERED_TARGET,
        false => app,
    }
}

/// Whether a stream opened towards `target` waits for the records ahead of it.
pub fn waits_for_records(target: &str) -> bool {
    target != UNORDERED_TARGET
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only a status read skips the wait**: every other route, a status
    /// request by another method, and a path under status, wait as before.
    #[test]
    fn only_a_status_read_skips_the_wait() {
        assert_eq!(stream_target("zend", "GET", "/v1/status"), "unordered");
        assert_eq!(stream_target("zend", "POST", "/v1/status"), "zend");
        assert_eq!(stream_target("zend", "GET", "/v1/status/x"), "zend");
        assert_eq!(stream_target("zend", "GET", "/v1/conversations"), "zend");
        assert_eq!(
            stream_target("npcd", "POST", "/v1/chat/completions"),
            "npcd"
        );
        assert!(!waits_for_records("unordered"));
        assert!(waits_for_records("zend"));
        assert!(waits_for_records("group:zend"));
    }
}
