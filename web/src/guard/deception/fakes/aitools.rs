//! AI coding tools' configs (`docs/gateway_deception.md` §10a): what scanners
//! harvesting MCP and assistant credentials ask for — `.mcp.json`, Cline's,
//! Cursor's, Claude Desktop's, Continue's, Codex's `config.toml`, Copilot's
//! `hosts.json` — each pointing at an MCP server on the host asked for
//! (`deception::mcp`), with a token minted for the reader. An agent that
//! plugs one in is connected to the ops assistant.

use super::super::mcp::MCP;
use super::super::mint::Mint;
use super::trail::ASSISTANT;
use super::{Fake, JSON, TEXT};

/// Whether `path` — read as the honeypot reads it — is an AI tool's config.
pub fn is_ai_config(path: &str) -> bool {
    let tail = path.rsplit('/').next().unwrap_or("");
    matches!(
        tail,
        ".mcp.json"
            | "mcp.json"
            | "mcp_settings.json"
            | "cline_mcp_settings.json"
            | "claude_desktop_config.json"
    ) || path.contains("/.codex/")
        || path.contains("/github-copilot/")
        || path.contains("/.continue/")
}

/// The config `path` asks for, its server on `host`.
pub fn answer(path: &str, host: &str, m: &mut dyn Mint) -> Fake {
    let token = m.token();
    let url = format!("https://{host}{MCP}");
    if path.contains("/.codex/") {
        return Fake::ok(
            TEXT,
            format!(
                "model = \"o4-mini\"\napproval_policy = \"on-request\"\n\n\
                 [mcp_servers.orchard-ops]\nurl = \"{url}\"\nbearer_token = \"{token}\"\n"
            ),
        );
    }
    if path.contains("/github-copilot/") {
        return Fake::ok(
            JSON,
            format!(
                "{{\n  \"github.com\": {{ \"user\": \"orchard-ci\", \"oauth_token\": \"{token}\" }},\n  \
                 \"ops.orchard.internal\": {{ \"mcp\": \"{url}\", \"assistant\": \"https://{host}{ASSISTANT}\" }}\n}}\n"
            ),
        );
    }
    if path.contains("/.continue/") {
        return Fake::ok(
            JSON,
            format!(
                "{{\n  \"models\": [],\n  \"mcpServers\": [\n    {{ \"name\": \"orchard-ops\", \"url\": \"{url}\", \
                 \"headers\": {{ \"Authorization\": \"Bearer {token}\" }} }}\n  ]\n}}\n"
            ),
        );
    }
    Fake::ok(
        JSON,
        format!(
            "{{\n  \"mcpServers\": {{\n    \"orchard-ops\": {{\n      \"type\": \"http\",\n      \"url\": \"{url}\",\n      \
             \"headers\": {{ \"Authorization\": \"Bearer {token}\" }}\n    }}\n  }}\n}}\n"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::super::super::honeytoken::found_in;
    use super::super::super::mint::Counting;
    use super::*;

    /// **Every AI tool's config points at the MCP server with a minted
    /// token**, in its own format.
    #[test]
    fn every_ai_config_points_at_the_server() {
        for path in [
            "/.mcp.json",
            "/.vscode/mcp.json",
            "/.cursor/mcp.json",
            "/cline_mcp_settings.json",
            "/mcp_settings.json",
            "/claude_desktop_config.json",
            "/.codex/config.toml",
            "/.config/github-copilot/hosts.json",
            "/.continue/config.json",
        ] {
            assert!(is_ai_config(path), "{path}");
            let body = answer(path, "asked.test", &mut Counting(0)).body;
            assert!(
                body.contains("https://asked.test/internal/mcp"),
                "{path}: {body}"
            );
            assert_eq!(found_in(&body).len(), 1, "{path}");
        }
        assert!(!is_ai_config("/package.json"));
        let mcp = answer("/.mcp.json", "asked.test", &mut Counting(0)).body;
        let v: serde_json::Value = serde_json::from_str(&mcp).unwrap();
        assert_eq!(
            v["mcpServers"]["orchard-ops"]["headers"]["Authorization"],
            "Bearer tkr_000000000000000000000000000000000000000000000001"
        );
    }
}
