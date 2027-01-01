//! Paths no site of the estate serves and every scanner asks for: a request for
//! one is a scan, answered as missing and its client banned.
//!
//! The estate serves no PHP, ASP, JSP or CGI, keeps no dotfiles, secrets or
//! build files on the web, and runs none of the CMSes, admin consoles or VPN
//! appliances scanners look for, so none of these is ever a visitor's mistake.
//! The lists are what the gateway's own access log showed scanners asking for
//! (`web/logs/access-*.log`, 2026-12-15 and 16), the paths a banned scanner went
//! on to ask for included, and what later scans were answered as visitors for
//! (a Vite dev server's `/@vite/`, `/@id/` and `/@fs/`, 2026-12-19; developers'
//! credential files and framework debug pages, 2026-12-26 to 31).
//!
//! **The path is read as a router would read it**: decoded once and twice,
//! lowercased, its repeated slashes collapsed — scanners spell `/.env` as
//! `/%2eenv` and `/%2f%2eenv` to step past a match on the raw path.
//!
//! Generic words a site may one day serve — `/admin`, `/api`, `/assets`,
//! `/blog`, `/docs`, `/login` — are never here: Battle Cities serves `/api/v1/…`
//! and Yen Bots `/_admin`, and a trap that bans a visitor is worse than none.

use super::hygiene::percent_decode;

/// Prefixes only a scanner asks for, at the root.
const PREFIXES: &[&str] = &[
    // Dotfiles and secrets.
    "/.env",
    "/.git",
    "/.svn",
    "/.hg/",
    "/.aws",
    "/.ssh",
    "/.ds_store",
    "/.htaccess",
    "/.htpasswd",
    "/.vscode/",
    "/.idea/",
    "/.npmrc",
    "/.dockerenv",
    "/.tmb",
    "/.trash",
    "/.bod/",
    "/id_rsa",
    "/sendgrid.env",
    "/sftp-config.json",
    // Build and deploy files.
    "/dockerfile",
    "/docker-compose",
    "/package.json",
    "/package-lock.json",
    "/composer.json",
    "/composer.lock",
    "/next.config.",
    "/app.py",
    "/application.log",
    // A Vite dev server's routes: its client, its module ids and its file
    // reads (`/@fs/…`). The estate serves built sites, never a dev server.
    "/@vite/",
    "/@id/",
    "/@fs/",
    "/web-inf",
    "/meta-inf",
    "/backup",
    // WordPress and its fingerprints.
    "/wp-",
    "/wp/",
    "/wordpress",
    "/xmlrpc",
    "/license.txt",
    "/readme.html",
    // PHP tooling, frameworks, other CMSes, web shells and file managers.
    "/phpmyadmin",
    "/pma/",
    "/phpinfo",
    "/vendor/",
    "/laravel",
    "/storage/framework",
    "/_ignition",
    "/administrator",
    "/components/com_",
    "/templates/beez",
    "/admin/controller",
    "/apps/admin/",
    "/alfa_data",
    "/tinyfilemanager",
    "/elfinder",
    "/cgi-bin/",
    // Admin consoles and application servers.
    "/server-status",
    "/actuator",
    "/manager/",
    "/jmx-console",
    "/solr/",
    "/geoserver",
    "/boaform",
    "/hnap1",
    "/api/v1/auto_login",
    // Mail, VPN and remote-access appliances.
    "/owa/",
    "/autodiscover/",
    "/_layouts/",
    "/remote/fgt_lang",
    "/remote/login",
    "/remote/logincheck",
    "/sslvpn",
    "/ssl-vpn",
    "/sonicui",
    "/vpn/",
    "/logon/logonpoint",
    "/global-protect",
    "/dana-na",
    "/php/",
    "/mifs/",
    "/rdweb",
    "/wsman",
    "/webui/",
    "/webconsole",
    "/webclient/",
    "/portal/webclient",
    "/showlogin",
    "/secure/dashboard",
    "/mftp",
    // The deception's ops assistant (`deception::fakes::lure`): named only in
    // its fakes, so only a scanner can ask for it.
    "/internal/ops-assistant",
    "/api/admin/copilot",
    // Its abuse desk (`deception::fakes::report`), named only in its notice.
    "/internal/abuse-report",
    // The fake MCP server (`deception::mcp`), named only in fake configs.
    "/internal/mcp",
    // The remote of the fake `.git/config` (`deception::fakes::secrets`), named
    // only there: a clone of it is a harvest being used.
    "/git/orchard/",
];

/// Whole paths only a scanner asks for.
const EXACT: &[&str] = &["/wp", "/bk"];

/// Segments that mark a scan wherever they stand — `/backend/.env`,
/// `/app/.git/config` — outside the API prefixes, whose paths may name a
/// repository's own files.
const ANYWHERE: &[&str] = &[
    "/.env",
    "/.git/",
    "/.git-credentials",
    "/.aws/",
    "/.ssh/",
    "/.svn/",
    // Developers' credential files — a Cloudflare Worker's, a registry's,
    // PyPI's — asked for by scanners never banned otherwise, 2026-12-27.
    "/.dev.vars",
    "/.docker/",
    "/.pypirc",
    // Framework debug pages and configuration, and the `..;` a Java server's
    // router is slipped past with: a sweep of one or two requests an address
    // was answered as visitors, 2026-12-26 and 29. Symfony's two front
    // controllers are named whole: `/index.php/…` is an ordinary address form.
    "/_profiler",
    "/debug/default/",
    "/parameters.yml",
    "/app_dev.php/",
    "/frontend_dev.php/",
    "/..;/",
    "/wp-admin",
    "/wp-content",
    "/wp-includes",
    "/wp-json",
    "/phpunit",
    "/alfa_data",
    // A deception listing's canary (`deception::fakes::listing`): linked from
    // nothing but a fake, so only a scanner can ask for it.
    "/snapshot-tkr_",
    // AI coding tools' configs (`deception::fakes::aitools`), asked for by
    // scanners harvesting MCP and assistant credentials, 2026-12-16.
    "/.mcp.json",
    "/mcp.json",
    "/mcp_settings.json",
    "/cline_mcp_settings.json",
    "/claude_desktop_config.json",
    "/.claude/",
    "/.codex/",
    "/github-copilot/",
    "/.continue/",
    "/.cursor/",
];

/// API prefixes whose paths can carry a repository's file names.
const API: &[&str] = &["/v1/", "/ws/"];

/// File types the estate never serves.
const EXTENSIONS: &[&str] = &[
    ".php", ".asp", ".aspx", ".jsp", ".jspa", ".action", ".cgi", ".pl", ".sql", ".bak", ".swp",
];

/// `path` as a router reads it: decoded twice, lowercased, its runs of slashes
/// collapsed to one. The deception reads a path the same way (`deception`).
pub fn normal(path: &str) -> String {
    let decoded = percent_decode(&percent_decode(path)).to_ascii_lowercase();
    let mut out = String::with_capacity(decoded.len());
    for c in decoded.chars() {
        if c == '/' && out.ends_with('/') {
            continue;
        }
        out.push(c);
    }
    out
}

/// Whether `path` is one only a scanner asks for.
pub fn is_honeypot(path: &str) -> bool {
    let p = normal(path);
    PREFIXES.iter().any(|pre| p.starts_with(pre))
        || EXACT.iter().any(|e| p == *e)
        || EXTENSIONS.iter().any(|ext| p.ends_with(ext))
        || (!API.iter().any(|a| p.starts_with(a)) && ANYWHERE.iter().any(|s| p.contains(s)))
}

#[cfg(test)]
mod tests {
    use super::super::deception::fakes::secrets;
    use super::super::deception::mint::Counting;
    use super::*;

    #[test]
    fn scanner_paths_are_honeypots() {
        for p in [
            "/.env",
            "/.env.production",
            "/.git/config",
            "/wp-login.php",
            "/WP-ADMIN/",
            "/index.php",
            "/cgi-bin/luci",
            "/vendor/phpunit/phpunit/src/Util/PHP/eval-stdin.php",
            "/actuator/health",
            "/default.aspx",
            "/internal/ops-assistant",
            "/API/Admin/Copilot",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
    }

    /// **What scanners asked the gateway for, 2026-12-15 and 16**: the paths
    /// that answered 404 without a ban, and those banned scanners went on to.
    #[test]
    fn the_paths_scanners_asked_this_gateway_for_are_honeypots() {
        for p in [
            // Got a free 404 before these lists.
            "/wp-json/gravitysmtp/v1/tests/mock-data",
            "/api/v1/auto_login",
            "/apps/admin/view/default/images/logo.png",
            "/license.txt",
            "/wordpress",
            "/wp",
            "/backup",
            "/bk",
            // Banned scanners' further asks.
            "/sendgrid.env",
            "/.git-credentials",
            "/Dockerfile",
            "/docker-compose.yml",
            "/WEB-INF",
            "/next.config.mjs",
            "/package.json",
            "/app.py",
            "/application.log",
            "/phpinfo.php",
            "/ALFA_DATA/alfacgiapi/",
            "/tinyfilemanager/",
            "/.tmb/",
            "/.trash7309/",
            "/.bod/.ll/",
            "/components/com_newsfeeds/models/",
            "/templates/beez5/",
            "/admin/controller/extension/extension/",
            "/wordpress/wp-content/uploads/",
            "/remote/login",
            "/remote/fgt_lang",
            "/sonicui/7/login/",
            "/sslvpn/Login/Login",
            "/vpn/index.html",
            "/logon/LogonPoint/tmindex.html",
            "/php/ztp_gate.php/.js.map",
            "/mifs/login.jsp",
            "/rdweb",
            "/wsman",
            "/webui/",
            "/webconsole",
            "/webclient/Login.xhtml",
            "/portal/webclient/index.html",
            "/showLogin.cc",
            "/secure/Dashboard.jspa",
            "/_layouts/15/error.aspx",
            "/mftp",
            "/manager/html",
            "/storage/framework/views/core.php",
            // Wherever they stand.
            "/backend/.env",
            "/app/.git/config",
            "/a/x/.env.local",
            "/themes/x/wp-content/plugins/y/",
            // A deception listing's canary, fetched by anyone.
            "/private/snapshot-tkr_0123456789abcdef0123456789abcdef0123456789abcdef/",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
    }

    /// **A Vite dev server's routes, 2026-12-18 and 19**: 91.92.47.126 and
    /// 2a05:4140:3::2bcf asked for `/@fs/.env*` and `/@vite/env`; 45.138.12.47
    /// fingerprinted `/@vite/client` and `/@id/__vite-browser-external:NxTest` on
    /// two hosts and was answered as a visitor.
    #[test]
    fn a_vite_dev_servers_routes_are_honeypots() {
        for p in [
            "/@vite/client",
            "/@vite/env",
            "/@id/__vite-browser-external:NxTest",
            "/@fs/.env",
            "/@fs/etc/passwd",
            "/%40vite/client",
            "/@FS/x",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
        for p in ["/@", "/@vitest", "/a/@vite/client"] {
            assert!(!is_honeypot(p), "{p}");
        }
    }

    /// **Developers' credential files, 2026-12-27 and 31**: one scanner asked for
    /// `/.dev.vars` and `/.docker/config.json`, another for `/.dev.vars` alone,
    /// and both were answered as visitors.
    #[test]
    fn a_developers_credential_files_are_honeypots() {
        for p in [
            "/.dev.vars",
            "/.docker/config.json",
            "/.pypirc",
            "/.claude/.credentials.json",
            "/.claude/settings.local.json",
            "/app/.dev.vars",
            "/%2edev.vars",
            "/.DOCKER/config.json",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
        for p in [
            "/dev.vars",
            "/docker/config.json",
            "/claude/settings.json",
            "/config.yaml",
            "/config.json",
            "/v1/repo/candle/.docker/config.json",
            "/v1/repo/candle/.claude/settings.json",
        ] {
            assert!(!is_honeypot(p), "{p}");
        }
    }

    /// **A sweep of one or two requests an address, 2026-12-29**: a block of
    /// forty addresses asked for these, and seven of them were never banned. A
    /// crawler's `/index.php/sitemap_index.xml`, 2026-12-30, is not a scan.
    #[test]
    fn a_block_sweeps_debug_pages_are_honeypots() {
        for p in [
            "/..;/env.js",
            "/_profiler/phpinfo",
            "/symfony/public/_profiler/phpinfo",
            "/app_dev.php/_profiler/open",
            "/app_dev.php/x",
            "/frontend_dev.php/$",
            "/debug/default/view",
            "/web/debug/default/view",
            "/config/parameters.yml",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
        for p in [
            "/debug",
            "/parameters",
            "/blog/profiler",
            "/index.php/sitemap_index.xml",
            "/v1/repo/candle/config/parameters.yml",
        ] {
            assert!(!is_honeypot(p), "{p}");
        }
    }

    /// **A clone of the fake `.git/config`'s remote, 2026-12-22**: `git/2.47.3`
    /// on ten Google Cloud addresses asked for the decoy's own repository on
    /// tokera.com and battlecities.net, 28 times over eight hours, and was
    /// answered as a visitor. The remote is named in that fake and nowhere else.
    #[test]
    fn the_fake_repositorys_remote_is_a_honeypot() {
        for p in [
            "/git/orchard/platform.git/info/refs",
            "/git/orchard/platform.git/info/refs?service=git-upload-pack",
            "/git/orchard/platform.git/git-upload-pack",
            "/Git/Orchard/platform.git",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
        for p in ["/git", "/git/", "/git/orchard", "/github/orchard/"] {
            assert!(!is_honeypot(p), "{p}");
        }
        let remote = secrets::git_config("h.test", &mut Counting(0)).body;
        assert!(
            remote.contains("@h.test/git/orchard/platform.git\n"),
            "{remote}"
        );
    }

    /// **An encoded path is read as a router reads it**: `/%2eenv` is `/.env`,
    /// decoded once or twice, and a doubled slash is one.
    #[test]
    fn an_encoded_or_doubled_path_is_read_as_routed() {
        for p in [
            "/%2eenv",
            "/%2Eenv",
            "/%252eenv",
            "/%2egit",
            "/%2f%2eenv",
            "/%2f%2eaws%2fcredentials",
            "/%2fbackend%2f%2eenv",
            "//.git/config",
            "/%77p-login.php",
        ] {
            assert!(is_honeypot(p), "{p}");
        }
    }

    #[test]
    fn the_estates_own_paths_are_not() {
        for p in [
            "/",
            "/papers/one-card-v2",
            "/blog",
            "/mcp",
            "/auth/login",
            "/oauth/token",
            "/gateway/status.json",
            "/v1/cluster/zend",
            "/.well-known/acme-challenge/abc",
            "/.well-known/oauth-authorization-server",
            "/.well-known/security.txt",
            "/robots.txt",
            "/sitemap.xml",
            "/favicon.ico",
            "/assets/app.js",
            "/environment",
            "/github/repos",
            // Battle Cities' API and download.
            "/api/v1/me",
            "/api/v1/openapi.json",
            "/battle-cities.exe",
            // Yen Bots' platform and apps.
            "/_admin",
            "/_design/x.css",
            "/a/notes/index.html",
            "/hooks/notes/daily",
            // The consoles' API, whose paths may name a repository's files.
            "/v1/files/candle/.github/workflows/ci.yml",
            "/v1/repo/candle/.git/HEAD",
            "/ws/logs",
            // Words a scanner tries that a site may serve.
            "/admin",
            "/api",
            "/contact",
            "/about",
            "/home",
            "/main",
            "/docs",
        ] {
            assert!(!is_honeypot(p), "{p}");
        }
    }
}
