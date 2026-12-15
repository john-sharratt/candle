//! Paths no site of the estate serves and every scanner asks for: a request for
//! one is a scan, answered as missing and its client banned.
//!
//! The estate serves no PHP, ASP, JSP or CGI, keeps no dotfiles on the web,
//! and runs none of the admin consoles scanners look for, so none of these is
//! ever a visitor's mistake.

/// Prefixes only a scanner asks for, compared lowercased.
const PREFIXES: [&str; 26] = [
    "/.env",
    "/.git",
    "/.svn",
    "/.hg/",
    "/.aws",
    "/.ssh",
    "/.ds_store",
    "/.htaccess",
    "/.htpasswd",
    "/wp-admin",
    "/wp-login",
    "/wp-content",
    "/wp-includes",
    "/xmlrpc",
    "/phpmyadmin",
    "/pma/",
    "/cgi-bin/",
    "/vendor/phpunit",
    "/server-status",
    "/actuator",
    "/boaform",
    "/hnap1",
    "/owa/",
    "/autodiscover/",
    "/manager/html",
    "/_ignition",
];

/// File types the estate never serves.
const EXTENSIONS: [&str; 6] = [".php", ".asp", ".aspx", ".jsp", ".cgi", ".pl"];

/// Whether `path` is one only a scanner asks for.
pub fn is_honeypot(path: &str) -> bool {
    let p = path.to_ascii_lowercase();
    PREFIXES.iter().any(|pre| p.starts_with(pre)) || EXTENSIONS.iter().any(|ext| p.ends_with(ext))
}

#[cfg(test)]
mod tests {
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
        ] {
            assert!(is_honeypot(p), "{p}");
        }
    }

    #[test]
    fn the_estates_own_paths_are_not() {
        for p in [
            "/",
            "/papers/one-card-v2",
            "/mcp",
            "/auth/login",
            "/oauth/token",
            "/gateway/status.json",
            "/v1/cluster/zend",
            "/.well-known/acme-challenge/abc",
            "/.well-known/oauth-authorization-server",
            "/assets/app.js",
            "/environment",
            "/github/repos",
        ] {
            assert!(!is_honeypot(p), "{p}");
        }
    }
}
