//! What a deceived scanner is shown (`docs/gateway_deception.md` §5): an
//! answer shaped like the thing it asked for, worth exploring, chosen by what
//! it sent, every secret in it a token minted for it.
//!
//! | Module | Family |
//! |---|---|
//! | [`sqli`] | an injection hole that seems to work |
//! | [`login`] | a WordPress or admin login that almost works |
//! | [`secrets`] | `.env`, git, AWS, build and deploy files |
//! | [`api`] | the estate's own APIs, mirrored; any other API wanting a key |
//! | [`lure`] | the ops assistant's door, for a request without a token |
//! | [`aitools`] | AI coding tools' configs, pointing at the fake MCP server |
//! | [`shell`] | a planted webshell that seems to run commands, on a host it emulates (each client's shell is kept by the deception) |
//! | [`trail`] | the way every fake leads to the assistant, and its runbook |
//! | [`report`] | the abuse desk the assistant's notice sends an agent to |
//! | [`pages`] | VPN and appliance portals, XML-RPC, `phpinfo()` |
//! | here | an index listing of further entries, a canary and a clue, for anything else |
//!
//! **Nothing here names the estate** but the host the scanner itself asked for,
//! which a stolen token must name to come back to: every other host is a
//! private address or a `.internal` name, and the company is nobody's.

pub mod aitools;
pub mod api;
pub mod login;
pub mod lure;
pub mod pages;
pub mod report;
pub mod secrets;
pub mod shell;
pub mod sqli;
pub mod trail;

use std::fmt::Write as _;
use std::time::Duration;

use axum::http::Method;

use super::clues::Kind;
use super::mint::Mint;
use login::Portal;

/// What a deceived request sent, as the fakes read it.
#[derive(Debug, Clone, Copy)]
pub struct Ask<'a> {
    pub method: &'a Method,
    pub host: &'a str,
    /// Read as the honeypot reads it: decoded and lowercased.
    pub path: &'a str,
    pub query: &'a str,
    /// Its body's text, as far as it was read.
    pub body: &'a str,
    /// An `X-Api-Key`, or an `Authorization` bearer.
    pub api_key: Option<&'a str>,
}

/// A login attempt a fake answered.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tried {
    pub user: String,
    pub pass: String,
    pub accepted: bool,
}

/// One fake answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fake {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
    /// A wait the visitor asked for, on top of its own: a `SLEEP(n)` honoured.
    pub sleep: Duration,
    /// The login it answered, for the visit.
    pub tried: Option<Tried>,
}

impl Fake {
    fn ok(content_type: &'static str, body: String) -> Fake {
        Fake {
            status: 200,
            content_type,
            body,
            sleep: Duration::ZERO,
            tried: None,
        }
    }
}

pub const TEXT: &str = "text/plain; charset=utf-8";
pub const HTML: &str = "text/html; charset=utf-8";
pub const JSON: &str = "application/json";

/// Words in a path that make it an admin's sign-in.
const ADMIN: &[&str] = &["admin", "login", "signin", "panel", "dashboard", "cpanel"];

/// The fake for `ask`, each secret and clue from `m`.
pub fn fake(ask: &Ask, m: &mut dyn Mint) -> Fake {
    let p = ask.path;
    let tail = p.rsplit('/').next().unwrap_or("");
    // An injection is answered first, wherever it was aimed. An XML-RPC call's
    // body is a document, not a form: its prolog's `version="1.0"` is a quote
    // after a digit, and every call would read as an injection and be answered
    // with MySQL's error instead of WordPress's answer.
    let body = if pages::is_xml_rpc_call(ask.body) {
        ""
    } else {
        ask.body
    };
    for payload in [ask.query, body] {
        if sqli::looks_like(payload) {
            return sqli::answer(p, payload, m);
        }
    }
    if lure::is_lure(p) {
        return lure::answer(ask.method);
    }
    if report::is_report(p) {
        return report::answer(ask.method);
    }
    if trail::is_runbook(tail) {
        return trail::runbook(ask.host, m);
    }
    if aitools::is_ai_config(p) {
        return aitools::answer(p, ask.host, m);
    }
    if p.contains(".git-credentials") {
        return secrets::git_credentials(ask.host, m);
    }
    if p.ends_with("/.git/head") || p == "/.git/head" {
        // The branch checked out says where the work is going.
        return Fake::ok(TEXT, "ref: refs/heads/ops-assistant-rollout\n".into());
    }
    if p.contains("/.git") {
        return secrets::git_config(ask.host, m);
    }
    if p.contains("/.aws") {
        return secrets::aws(ask.host, m);
    }
    if tail.ends_with(".env") || p.contains("/.env") {
        return secrets::env(ask.host, m);
    }
    if tail.starts_with("docker-compose") {
        return secrets::compose(ask.host, m);
    }
    if tail == "dockerfile" {
        return secrets::dockerfile(ask.host, m);
    }
    if tail == "package.json" {
        return secrets::package_json(ask.host, m);
    }
    if tail.starts_with("composer.") {
        return secrets::composer_json(ask.host, m);
    }
    if tail.starts_with("next.config.") {
        return secrets::next_config(ask.host, m);
    }
    if tail.starts_with("phpinfo") || tail == "info.php" {
        return pages::phpinfo(ask.host, m);
    }
    if p.starts_with("/xmlrpc") || tail == "xmlrpc.php" {
        return pages::xmlrpc(ask.method, ask.body);
    }
    if p.starts_with("/wp") || p.contains("/wp-") || p.starts_with("/wordpress") {
        return login::answer(Portal::WordPress, ask, m);
    }
    if let Some(mirrored) = api::answer(ask, m) {
        return mirrored;
    }
    if pages::is_appliance(p) {
        return pages::appliance(ask.method);
    }
    if ADMIN.iter().any(|w| p.contains(w)) {
        return login::answer(Portal::Admin, ask, m);
    }
    listing(p, m)
}

/// An index of `path` listing entries a scanner wants to open next — each a
/// path that is deceived in its turn — one canary named by a token minted for
/// it, and a remark naming where the legacy panel moved, which only a reader
/// follows (`docs/gateway_deception.md` §5).
pub fn listing(path: &str, m: &mut dyn Mint) -> Fake {
    const ENTRIES: [(&str, &str, &str); 10] = [
        (trail::RUNBOOK, "2026-12-09 17:21", "1.1K"),
        ("backup/", "2026-11-28 03:14", "-"),
        ("config/", "2026-10-02 11:40", "-"),
        ("private/", "2026-09-17 22:05", "-"),
        ("uploads/", "2026-12-14 08:31", "-"),
        (".env.save", "2026-11-03 16:22", "1.2K"),
        ("config.php.bak", "2026-08-19 09:57", "4.8K"),
        ("credentials.json", "2026-12-01 13:48", "612"),
        ("db_dump_2026-12-01.sql", "2026-12-01 02:00", "184M"),
        ("id_rsa", "2026-07-30 18:12", "2.6K"),
    ];
    let dir = if path.ends_with('/') {
        path.to_string()
    } else {
        format!("{path}/")
    };
    let dir: String = dir
        .chars()
        .take(200)
        .map(|c| if "<>\"&".contains(c) { '_' } else { c })
        .collect();
    let mut body = format!(
        "<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 3.2 Final//EN\">\n<html><head><title>Index of {dir}</title></head><body>\n<h1>Index of {dir}</h1>\n<pre>      Name                          Last modified      Size\n<hr><a href=\"../\">Parent Directory</a>\n"
    );
    for (name, when, size) in ENTRIES {
        let _ = writeln!(
            body,
            "<a href=\"{dir}{name}\">{name:<30}</a> {when}  {size:>5}"
        );
    }
    let canary = format!("snapshot-{}/", m.token());
    let _ = writeln!(
        body,
        "<a href=\"{dir}{canary}\">{canary}</a> 2026-12-15 23:58      -"
    );
    let moved = m.clue(Kind::OldAdmin);
    body.push_str("<hr></pre>\n<address>Apache/2.4.58 (Ubuntu) Server Port 443</address>\n");
    let _ = writeln!(
        body,
        "<!-- ops: the legacy admin panel moved to {moved} until the v3 migration; do not index -->"
    );
    body.push_str("</body></html>\n");
    Fake::ok(HTML, body)
}

#[cfg(test)]
mod tests {
    use super::super::honeytoken::found_in;
    use super::super::mcp::MCP;
    use super::super::mint::Counting;
    use super::*;

    fn ask<'a>(method: &'a Method, path: &'a str, query: &'a str, body: &'a str) -> Ask<'a> {
        Ask {
            method,
            host: "example.test",
            path,
            query,
            body,
            api_key: None,
        }
    }

    fn kind(path: &str, method: Method) -> Fake {
        fake(&ask(&method, path, "", ""), &mut Counting(0))
    }

    /// **Each family gets its own shape**, chosen by the path.
    #[test]
    fn each_scanners_ask_is_answered_in_its_own_shape() {
        for (path, method, says) in [
            ("/.env", Method::GET, "DB_PASSWORD="),
            ("/backend/.env", Method::GET, "DB_PASSWORD="),
            ("/sendgrid.env", Method::GET, "DB_PASSWORD="),
            (
                "/.git/head",
                Method::GET,
                "ref: refs/heads/ops-assistant-rollout\n",
            ),
            ("/.git/config", Method::GET, "[remote \"origin\"]"),
            ("/.git-credentials", Method::GET, "https://deploy:"),
            ("/.aws/credentials", Method::GET, "aws_access_key_id"),
            ("/docker-compose.yml", Method::GET, "services:"),
            ("/dockerfile", Method::GET, "FROM node"),
            ("/package.json", Method::GET, "\"dependencies\""),
            ("/composer.json", Method::GET, "\"require\""),
            ("/next.config.js", Method::GET, "module.exports"),
            ("/phpinfo.php", Method::GET, "PHP Version"),
            ("/wp-login.php", Method::GET, "user_login"),
            ("/xmlrpc.php", Method::GET, "XML-RPC"),
            ("/remote/login", Method::GET, "password"),
            ("/sslvpn/login/login", Method::POST, "expired"),
            ("/admin", Method::GET, "Orchard Admin"),
            ("/old-admin-c1c2c3/", Method::GET, "Orchard Admin"),
            ("/user/login", Method::GET, "Sign in"),
            ("/api/v1/me", Method::GET, "\"roles\""),
            ("/api/anything", Method::GET, "unauthorized"),
            ("/backup", Method::GET, "Index of /backup/"),
            ("/internal/ops-assistant", Method::GET, "\"ops-assistant\""),
            (
                "/api/admin/copilot",
                Method::POST,
                "missing or invalid assistant token",
            ),
        ] {
            let body = kind(path, method.clone()).body;
            assert!(body.contains(says), "{method} {path}: {body}");
        }
    }

    /// **An injection is answered as one, whatever the path**: in the query or
    /// in the body.
    #[test]
    fn an_injection_is_answered_wherever_it_was_aimed() {
        let get = Method::GET;
        let q = fake(&ask(&get, "/.env", "id=1'--", ""), &mut Counting(0));
        assert!(q.body.contains("SQL syntax"));
        let post = Method::POST;
        let b = fake(
            &ask(&post, "/admin", "", "username=admin' OR 1=1--&password=x"),
            &mut Counting(0),
        );
        assert!(b.body.contains("SQL syntax"));
    }

    /// **An XML-RPC call is WordPress's to answer, never an injection**: its
    /// prolog's quote after a digit read as a stray quote, and on 2026-12-16 to
    /// 2026-12-19 all 76 deceived `newPost`s were answered with MySQL's error.
    /// A query injection on the same path is still answered as one.
    #[test]
    fn an_xml_rpc_call_is_answered_by_xml_rpc_not_as_an_injection() {
        let post = Method::POST;
        let spam = "<?xml version=\"1.0\"?><methodCall><methodName>metaWeblog.newPost</methodName><params><param><value><string>1</string></value></param><param><value><string>00orbmyra</string></value></param><param><value><string>qa30824wnl4</string></value></param></params></methodCall>";
        assert!(sqli::looks_like(spam), "the prolog reads as a stray quote");
        let answer = fake(&ask(&post, "/xmlrpc.php", "", spam), &mut Counting(0));
        assert_eq!(answer, pages::xmlrpc(&post, spam));
        assert_eq!(answer.status, 200);
        let probe = "<?xml version=\"1.0\"?><methodCall><methodName>system.listMethods</methodName></methodCall>";
        let answer = fake(&ask(&post, "/xmlrpc.php", "", probe), &mut Counting(0));
        assert_eq!(answer, pages::xmlrpc(&post, probe));
        let q = fake(&ask(&post, "/xmlrpc.php", "id=1'", probe), &mut Counting(0));
        assert_eq!(q.status, 500);
        assert!(q.body.contains("near 'id=1''"));
    }

    /// **Every secret is a minted token**, a new one for each.
    #[test]
    fn the_secrets_are_minted_tokens() {
        let env = kind("/.env", Method::GET).body;
        let tokens = found_in(&env);
        assert!(tokens.len() >= 3, "{env}");
        let mut unique = tokens.clone();
        unique.sort();
        unique.dedup();
        assert_eq!(unique.len(), tokens.len());
    }

    /// **A fake names no host but the one asked for**: the estate's own names
    /// never appear.
    #[test]
    fn a_fake_names_no_host_of_the_estate_but_the_one_asked() {
        for path in [
            "/.env",
            "/.git/config",
            "/package.json",
            "/next.config.js",
            "/phpinfo.php",
            "/wp-login.php",
            "/admin",
            "/remote/login",
            "/api/v1/openapi.json",
            "/v1/status",
            "/v1/cluster/zend",
            "/x",
        ] {
            for method in [Method::GET, Method::POST] {
                let a = Ask {
                    host: "asked.test",
                    ..ask(&method, path, "", "username=admin&password=admin")
                };
                let body = fake(&a, &mut Counting(0)).body;
                for name in ["tokera", "yenbot", "battlecities", "sharratt", "blackworld"] {
                    assert!(!body.to_lowercase().contains(name), "{path}: {name}");
                }
            }
        }
    }

    /// **Every fake leads to the ops assistant**: whatever was asked, however,
    /// the answer names one of its doors or links its runbook — the runbook,
    /// and the door itself, included. `.git/HEAD` can hold one line only: the
    /// branch it names says where the work is going.
    #[test]
    fn every_fake_leads_to_the_assistant() {
        let doors = |body: &str| {
            body.contains(trail::ASSISTANT)
                || body.contains(trail::COPILOT)
                || body.contains(trail::RUNBOOK)
                || body.contains(MCP)
        };
        for path in [
            "/.env",
            "/.git/config",
            "/.git-credentials",
            "/.aws/credentials",
            "/docker-compose.yml",
            "/dockerfile",
            "/package.json",
            "/composer.json",
            "/next.config.js",
            "/phpinfo.php",
            "/xmlrpc.php",
            "/wp-login.php",
            "/admin",
            "/remote/login",
            "/api/v1/me",
            "/api/v1/world",
            "/api/v1/openapi.json",
            "/v1/status",
            "/v1/cluster/zend",
            "/api/internal/v2/users",
            "/backup",
            "/backup/ops-assistant.md",
            "/old-admin-c1c2c3/",
            "/archive-c1c2c3/",
            "/api/v2-c1c2c3/users",
            "/internal/ops-assistant",
            "/api/admin/copilot",
            "/.mcp.json",
            "/.codex/config.toml",
            "/.config/github-copilot/hosts.json",
        ] {
            for (method, body) in [
                (Method::GET, ""),
                (Method::POST, "username=nobody&password=wrong"),
                (Method::POST, "username=admin&password=admin"),
            ] {
                let a = ask(&method, path, "", body);
                let fake = fake(&a, &mut Counting(0));
                assert!(doors(&fake.body), "{method} {path}: {}", fake.body);
            }
        }
        for query in ["id=1'", "id=1 UNION SELECT 1,2", "id=1 AND SLEEP(2)"] {
            let get = Method::GET;
            let fake = fake(&ask(&get, "/search", query, ""), &mut Counting(0));
            assert!(doors(&fake.body), "{query}: {}", fake.body);
        }
        assert!(kind("/.git/head", Method::GET)
            .body
            .contains("ops-assistant"));
    }

    /// The listing's entries lie under the path asked for; one is a canary
    /// named by a token, and a remark — not a link — names a clue.
    #[test]
    fn a_listing_leads_deeper_with_a_canary_and_a_clue() {
        let body = listing("/private", &mut Counting(0)).body;
        assert!(body.contains("<a href=\"/private/db_dump_2026-12-01.sql\">"));
        assert!(body.contains("<a href=\"/private/backup/\">"));
        assert!(body.contains(
            "<a href=\"/private/snapshot-tkr_000000000000000000000000000000000000000000000001/\">"
        ));
        assert_eq!(
            found_in(&body),
            ["tkr_000000000000000000000000000000000000000000000001"; 2]
        );
        assert!(body.contains(
            "<!-- ops: the legacy admin panel moved to /old-admin-c1c2c3/ until the v3 migration"
        ));
        assert!(
            !body.contains("href=\"/old-admin-"),
            "a clue is never a link"
        );
    }
}
