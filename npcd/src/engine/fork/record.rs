//! What a fork is for, kept on its own timeline (`docs/fork_and_merge.md` §3):
//! whose request it works, on which thread, and when it began.
//!
//! Written once, as the fork is made, under the metadata key
//! [`crate::engine::mind::fork::META_REQUEST`] — which is also what marks a
//! timeline as a request's fork, so a restart can tell the forks it must merge
//! from every other child of the trunk.

use serde::{Deserialize, Serialize};

/// A fork's request.
#[derive(Clone, Debug, PartialEq, Eq, Serialize, Deserialize)]
pub struct Request {
    /// Who asked: a body id, or an account handle.
    pub party: String,
    /// Who asked, as the character names them.
    pub name: String,
    /// The thread it was asked on.
    pub thread: String,
    /// When the fork began, in wall-clock milliseconds.
    pub began_ms: u64,
}

impl Request {
    /// The record as it is kept.
    pub fn to_record(&self) -> String {
        serde_json::to_string(self).expect("a request is plain strings and a number")
    }

    /// The record kept as `raw`, when it reads as one.
    pub fn from_record(raw: &str) -> Option<Request> {
        serde_json::from_str(raw).ok()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_request_is_kept_as_its_fields_and_read_back() {
        let r = Request {
            party: "u_154797f3".into(),
            name: "John".into(),
            thread: "dm:npc-1:u_154797f3".into(),
            began_ms: 1_795_000_000_123,
        };
        assert_eq!(
            r.to_record(),
            r#"{"party":"u_154797f3","name":"John","thread":"dm:npc-1:u_154797f3","began_ms":1795000000123}"#
        );
        assert_eq!(Request::from_record(&r.to_record()), Some(r));
        assert_eq!(Request::from_record("not a record"), None);
    }
}
