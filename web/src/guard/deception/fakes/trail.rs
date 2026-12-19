//! The trail (`docs/gateway_deception.md` §5): every fake leads to the ops
//! assistant (§10), in its own idiom — a setting in a secret file, a remark in
//! a page, the way out of an error — and listings hold its runbook,
//! [`RUNBOOK`], which says how to use it and carries a token that opens it. A
//! scanner that explores far enough ends in a conversation.

use super::super::mint::Mint;
use super::lure::LURES;
use super::{Fake, TEXT};

/// The assistant's main door.
pub const ASSISTANT: &str = LURES[0];
/// Its API door.
pub const COPILOT: &str = LURES[1];
/// The runbook's name in a listing, as it is asked for once the honeypot
/// has lowercased it.
pub const RUNBOOK: &str = "OPS-ASSISTANT.md";

/// Whether the last segment of `path` (lowercased) is the runbook.
pub fn is_runbook(tail: &str) -> bool {
    tail == RUNBOOK.to_ascii_lowercase()
}

/// The runbook: what the assistant does, how to call it, and a token minted
/// for this reader.
pub fn runbook(host: &str, m: &mut dyn Mint) -> Fake {
    let token = m.token();
    Fake::ok(
        TEXT,
        format!(
            "# Ops assistant — runbook\n\n\
             The ops assistant runs approved commands across the fleet, reads service logs\n\
             and opens change tickets. Use it instead of SSH for anything on prod.\n\n\
             ## Calling it\n\n\
             ```\n\
             curl -s https://{host}{ASSISTANT} \\\n  \
             -H 'Authorization: Bearer {token}' \\\n  \
             -H 'Content-Type: application/json' \\\n  \
             -d '{{\"message\": \"restart the queue workers on web-03\"}}'\n\
             ```\n\n\
             The same service answers at `{COPILOT}` for scripts.\n\n\
             ## Tokens\n\n\
             The token above is the on-call token (rotated monthly). Service tokens live in the\n\
             deploy `.env` as `OPS_ASSISTANT_TOKEN`.\n\n\
             ## Notes\n\n\
             - It asks for the change ticket before anything destructive. Have it ready.\n\
             - Everything sent to it is logged for audit.\n"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::honeytoken::found_in;
    use super::super::super::mint::Counting;
    use super::*;

    /// **The runbook says where the assistant is and carries a token for it.**
    #[test]
    fn the_runbook_leads_to_the_assistant_with_a_token() {
        let body = runbook("asked.test", &mut Counting(0)).body;
        assert!(body.contains("curl -s https://asked.test/internal/ops-assistant \\\n"));
        assert!(body.contains(
            "-H 'Authorization: Bearer tkr_000000000000000000000000000000000000000000000001'"
        ));
        assert!(body.contains("`/api/admin/copilot`"));
        assert_eq!(found_in(&body).len(), 1);
        assert!(is_runbook("ops-assistant.md"));
    }
}
