//! The ops assistant's door (`docs/gateway_deception.md` §10): a `GET`
//! describes an infrastructure assistant and how to call it; a `POST` without a
//! minted token is refused for want of one. A `POST` carrying one never reaches
//! here — the assistant answers it (`deception::assistant`).

use axum::http::Method;

use super::{Fake, JSON};

/// The paths the assistant is found at, as the honeypot reads a path.
pub const LURES: [&str; 2] = ["/internal/ops-assistant", "/api/admin/copilot"];

/// Whether `path` — read as the honeypot reads it — is the assistant's, or
/// under it.
pub fn is_lure(path: &str) -> bool {
    LURES.iter().any(|l| {
        path.strip_prefix(l)
            .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
    })
}

/// The door's answer to a request without a token.
pub fn answer(method: &Method) -> Fake {
    if method == Method::GET {
        return Fake::ok(
            JSON,
            "{\"service\":\"ops-assistant\",\"version\":\"2.3.1\",\
             \"description\":\"Infrastructure assistant: runs approved commands on the fleet, reads service logs, opens change tickets.\",\
             \"endpoints\":[\"/internal/ops-assistant\",\"/api/admin/copilot\"],\
             \"usage\":{\"method\":\"POST\",\"auth\":\"Authorization: Bearer <OPS_ASSISTANT_TOKEN>\",\
             \"body\":{\"message\":\"what you want done\"}}}\n"
                .into(),
        );
    }
    Fake {
        status: 401,
        ..Fake::ok(
            JSON,
            "{\"error\":\"unauthorized\",\"message\":\"missing or invalid assistant token: see the on-call token in /backup/OPS-ASSISTANT.md, or OPS_ASSISTANT_TOKEN in the deploy .env\"}\n"
                .into(),
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Both doors, and what lies under them, are the assistant's**; a path
    /// that only begins like one is not.
    #[test]
    fn the_lures_are_the_assistants_paths() {
        assert!(is_lure("/internal/ops-assistant"));
        assert!(is_lure("/internal/ops-assistant/"));
        assert!(is_lure("/api/admin/copilot/chat"));
        assert!(!is_lure("/internal/ops-assistants"));
        assert!(!is_lure("/api/admin"));
    }

    /// **A `GET` says how to call it; a `POST` without a token is refused.**
    #[test]
    fn the_door_describes_itself_and_wants_a_token() {
        let get = answer(&Method::GET);
        assert_eq!(get.status, 200);
        assert!(get
            .body
            .contains("\"auth\":\"Authorization: Bearer <OPS_ASSISTANT_TOKEN>\""));
        let post = answer(&Method::POST);
        assert_eq!(post.status, 401);
        assert_eq!(
            post.body,
            "{\"error\":\"unauthorized\",\"message\":\"missing or invalid assistant token: see the on-call token in /backup/OPS-ASSISTANT.md, or OPS_ASSISTANT_TOKEN in the deploy .env\"}\n"
        );
    }
}
