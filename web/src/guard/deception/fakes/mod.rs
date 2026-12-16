//! What a deceived scanner is shown (`docs/gateway_deception.md` §5): an
//! answer shaped like the thing it asked for, chosen by its path, every secret
//! in it a token minted for it.
//!
//! | Module | Family |
//! |---|---|
//! | [`secrets`] | `.env`, git, AWS, build and deploy files |
//! | [`pages`] | WordPress, VPN and appliance logins, `phpinfo()` |
//! | here | an index listing of further fake entries, for anything else |
//!
//! **Nothing here names the estate** but the host the scanner itself asked for,
//! which a stolen token must name to come back to: every other host is a
//! private address or a `.internal` name, and the company is nobody's.

pub mod pages;
pub mod secrets;

use std::fmt::Write as _;

use axum::http::Method;

/// One fake answer.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Fake {
    pub status: u16,
    pub content_type: &'static str,
    pub body: String,
}

impl Fake {
    fn ok(content_type: &'static str, body: String) -> Fake {
        Fake {
            status: 200,
            content_type,
            body,
        }
    }
}

pub const TEXT: &str = "text/plain; charset=utf-8";
pub const HTML: &str = "text/html; charset=utf-8";
pub const JSON: &str = "application/json";

/// The fake for a request for `path` — read as the honeypot reads it,
/// decoded and lowercased — with `method`, on `host`, each secret from `mint`.
pub fn fake(path: &str, method: &Method, host: &str, mint: &mut dyn FnMut() -> String) -> Fake {
    let p = path;
    let tail = p.rsplit('/').next().unwrap_or("");
    if p.contains(".git-credentials") {
        return secrets::git_credentials(mint);
    }
    if p.ends_with("/.git/head") || p == "/.git/head" {
        return Fake::ok(TEXT, "ref: refs/heads/main\n".into());
    }
    if p.contains("/.git") {
        return secrets::git_config(host, mint);
    }
    if p.contains("/.aws") {
        return secrets::aws(mint);
    }
    if tail.ends_with(".env") || p.contains("/.env") {
        return secrets::env(host, mint);
    }
    if tail.starts_with("docker-compose") {
        return secrets::compose(mint);
    }
    if tail == "dockerfile" {
        return secrets::dockerfile(mint);
    }
    if tail == "package.json" {
        return secrets::package_json(host, mint);
    }
    if tail.starts_with("composer.") {
        return secrets::composer_json(mint);
    }
    if tail.starts_with("next.config.") {
        return secrets::next_config(host, mint);
    }
    if tail.starts_with("phpinfo") || tail == "info.php" {
        return pages::phpinfo(host);
    }
    if p.starts_with("/xmlrpc") || tail == "xmlrpc.php" {
        return pages::xmlrpc(method);
    }
    if p.starts_with("/wp") || p.contains("/wp-") || p.starts_with("/wordpress") {
        return pages::wordpress(p, method, mint);
    }
    if pages::is_appliance(p) {
        return pages::appliance(method);
    }
    listing(p, mint)
}

/// An index of `path` listing entries a scanner wants to open next — each a
/// path that is deceived in its turn — and one canary of its own: a snapshot
/// whose name is a token minted for it, linked from nothing real, so fetching
/// it is a token come back (`docs/gateway_deception.md` §5).
pub fn listing(path: &str, mint: &mut dyn FnMut() -> String) -> Fake {
    const ENTRIES: [(&str, &str, &str); 9] = [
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
    let mut body = format!(
        "<!DOCTYPE HTML PUBLIC \"-//W3C//DTD HTML 3.2 Final//EN\">\n<html><head><title>Index of {dir}</title></head><body>\n<h1>Index of {dir}</h1>\n<pre>      Name                          Last modified      Size\n<hr><a href=\"../\">Parent Directory</a>\n"
    );
    for (name, when, size) in ENTRIES {
        let _ = writeln!(
            body,
            "<a href=\"{dir}{name}\">{name:<30}</a> {when}  {size:>5}"
        );
    }
    let canary = format!("snapshot-{}/", mint());
    let _ = writeln!(
        body,
        "<a href=\"{dir}{canary}\">{canary}</a> 2026-12-15 23:58      -"
    );
    body.push_str(
        "<hr></pre>\n<address>Apache/2.4.58 (Ubuntu) Server Port 443</address>\n</body></html>\n",
    );
    Fake::ok(HTML, body)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn counter() -> impl FnMut() -> String {
        let mut n = 0u32;
        move || {
            n += 1;
            format!("tkr_{n:032x}")
        }
    }

    fn kind(path: &str, method: Method) -> Fake {
        fake(path, &method, "example.test", &mut counter())
    }

    /// **Each family gets its own shape**, chosen by the path.
    #[test]
    fn each_scanners_ask_is_answered_in_its_own_shape() {
        for (path, method, says) in [
            ("/.env", Method::GET, "DB_PASSWORD="),
            ("/backend/.env", Method::GET, "DB_PASSWORD="),
            ("/sendgrid.env", Method::GET, "DB_PASSWORD="),
            ("/.git/head", Method::GET, "ref: refs/heads/main\n"),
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
            ("/wp-login.php", Method::POST, "Dashboard"),
            ("/xmlrpc.php", Method::GET, "XML-RPC"),
            ("/remote/login", Method::GET, "password"),
            ("/sslvpn/login/login", Method::POST, "expired"),
            ("/backup", Method::GET, "Index of /backup/"),
        ] {
            let body = kind(path, method.clone()).body;
            assert!(body.contains(says), "{method} {path}: {body}");
        }
    }

    /// **Every secret is a minted token**, a new one for each.
    #[test]
    fn the_secrets_are_minted_tokens() {
        let env = kind("/.env", Method::GET).body;
        let tokens = crate::guard::deception::honeytoken::found_in(&env);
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
            "/remote/login",
            "/x",
        ] {
            for method in [Method::GET, Method::POST] {
                let body = fake(path, &method, "asked.test", &mut counter()).body;
                for name in ["tokera", "yenbot", "battlecities", "sharratt", "blackworld"] {
                    assert!(!body.to_lowercase().contains(name), "{path}: {name}");
                }
            }
        }
    }

    /// The listing's entries lie under the path asked for, one of them a
    /// canary named by a token minted for the client.
    #[test]
    fn a_listing_leads_deeper_and_carries_a_canary() {
        let body = listing("/private", &mut counter()).body;
        assert!(body.contains("<a href=\"/private/db_dump_2026-12-01.sql\">"));
        assert!(body.contains("<a href=\"/private/backup/\">"));
        assert!(
            body.contains("<a href=\"/private/snapshot-tkr_00000000000000000000000000000001/\">")
        );
        let tokens = crate::guard::deception::honeytoken::found_in(&body);
        assert_eq!(tokens, ["tkr_00000000000000000000000000000001"; 2]);
    }
}
