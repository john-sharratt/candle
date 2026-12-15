//! A basic rule set after the OWASP Core Rule Set's families — scanners,
//! traversal, remote file inclusion, command injection, PHP, cross-site
//! scripting, SQL injection, Java/Log4Shell and template injection — matched
//! as fixed patterns over the request's path, query and user agent, each
//! percent-decoded twice and lowercased.
//!
//! **Bodies are not inspected.** The estate's apps carry code and prose in
//! their bodies — a chat about SQL, a file edit with a `<script>` in it — and
//! no fixed pattern tells those from an attack. Cloudflare's managed rules sit
//! in front of all of it; this set is the origin's own floor beneath them.
//!
//! The query and the user agent are read only for a caller who is not signed
//! in: a signed-in person's search can quote code, and they are on the role
//! table already. The path is read for everyone.

use super::hygiene::percent_decode;

/// One rule that matched: its CRS-style id, and its family.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Hit {
    pub id: u32,
    pub family: &'static str,
}

/// A family of patterns and where it looks.
struct Rule {
    id: u32,
    family: &'static str,
    patterns: &'static [&'static str],
    /// Read the path, the query, the user agent.
    path: bool,
    query: bool,
    agent: bool,
}

const RULES: &[Rule] = &[
    Rule {
        id: 913100,
        family: "scanner",
        patterns: &[
            "sqlmap",
            "nikto",
            "nmap",
            "masscan",
            "zgrab",
            "nuclei",
            "acunetix",
            "wpscan",
            "dirbuster",
            "gobuster",
            "feroxbuster",
            "ffuf",
            "wfuzz",
            "hydra",
            "nessus",
            "openvas",
            "jaeles",
            "fuzz faster",
            "netsparker",
            "appscan",
            "w3af",
            "arachni",
        ],
        path: false,
        query: false,
        agent: true,
    },
    Rule {
        id: 930100,
        family: "traversal",
        patterns: &[
            "../",
            "..\\",
            "/etc/passwd",
            "/etc/shadow",
            "win.ini",
            "boot.ini",
            "/proc/self/",
            "c:\\windows",
        ],
        path: true,
        query: true,
        agent: false,
    },
    Rule {
        id: 931100,
        family: "file-inclusion",
        patterns: &[
            "php://",
            "phar://",
            "expect://",
            "data://text",
            "file:///",
            "zip://",
        ],
        path: true,
        query: true,
        agent: false,
    },
    Rule {
        id: 932100,
        family: "command-injection",
        patterns: &[
            ";cat ",
            "|cat ",
            ";wget ",
            "|wget ",
            ";curl ",
            "|curl ",
            "/bin/sh",
            "/bin/bash",
            "cmd.exe",
            "powershell -",
            "${ifs}",
            "nc -e ",
            "$(wget",
            "$(curl",
        ],
        path: true,
        query: true,
        agent: true,
    },
    Rule {
        id: 933100,
        family: "php",
        patterns: &[
            "<?php",
            "base64_decode(",
            "allow_url_include",
            "auto_prepend_file",
        ],
        path: true,
        query: true,
        agent: true,
    },
    Rule {
        id: 941100,
        family: "xss",
        patterns: &[
            "<script",
            "javascript:",
            "onerror=",
            "onload=",
            "<iframe",
            "<svg/onload",
            "document.cookie",
            "<img src=x",
        ],
        path: true,
        query: true,
        agent: true,
    },
    Rule {
        id: 942100,
        family: "sqli",
        patterns: &[
            "union select",
            "union all select",
            "' or '1'='1",
            "' or 1=1",
            "\" or 1=1",
            "or 1=1--",
            "sleep(",
            "benchmark(",
            "information_schema",
            "load_file(",
            "into outfile",
            "waitfor delay",
            "xp_cmdshell",
            "pg_sleep",
        ],
        path: true,
        query: true,
        agent: true,
    },
    Rule {
        id: 944100,
        family: "java",
        patterns: &["${jndi:", "${${", "class.module.classloader"],
        path: true,
        query: true,
        agent: true,
    },
    Rule {
        id: 934100,
        family: "template-injection",
        patterns: &["{{7*7}}", "${7*7}", "<%="],
        path: true,
        query: true,
        agent: true,
    },
];

/// What a request offers to be read: its path, its query and its user agent.
pub struct Inspected<'a> {
    pub path: &'a str,
    pub query: Option<&'a str>,
    pub agent: &'a str,
    /// Whether the caller is signed in: the query and the agent are then not read.
    pub signed_in: bool,
}

/// The first rule `req` matches.
pub fn inspect(req: &Inspected<'_>) -> Option<Hit> {
    let path = normal(req.path);
    let query = (!req.signed_in)
        .then(|| req.query.map(|q| normal(&q.replace('+', " "))))
        .flatten();
    let agent = (!req.signed_in).then(|| req.agent.to_ascii_lowercase());
    RULES.iter().find_map(|r| {
        let mut fields: Vec<&str> = Vec::with_capacity(3);
        if r.path {
            fields.push(&path);
        }
        if r.query {
            if let Some(q) = &query {
                fields.push(q);
            }
        }
        if r.agent {
            if let Some(a) = &agent {
                fields.push(a);
            }
        }
        fields
            .iter()
            .any(|f| r.patterns.iter().any(|p| f.contains(p)))
            .then_some(Hit {
                id: r.id,
                family: r.family,
            })
    })
}

/// `s` decoded twice and lowercased.
fn normal(s: &str) -> String {
    percent_decode(&percent_decode(s)).to_lowercase()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn anon<'a>(path: &'a str, query: Option<&'a str>, agent: &'a str) -> Inspected<'a> {
        Inspected {
            path,
            query,
            agent,
            signed_in: false,
        }
    }

    fn id(req: &Inspected<'_>) -> Option<u32> {
        inspect(req).map(|h| h.id)
    }

    #[test]
    fn each_family_is_caught() {
        assert_eq!(id(&anon("/", None, "sqlmap/1.7")), Some(913100));
        assert_eq!(
            id(&anon("/x", Some("f=..%2F..%2Fetc%2Fpasswd"), "")),
            Some(930100)
        );
        assert_eq!(id(&anon("/x", Some("page=php://filter"), "")), Some(931100));
        assert_eq!(id(&anon("/x", Some("q=1;cat%20/etc"), "")), Some(932100));
        assert_eq!(id(&anon("/x", Some("a=%3C%3Fphp"), "")), Some(933100));
        assert_eq!(
            id(&anon("/x", Some("q=%3Cscript%3Ealert(1)"), "")),
            Some(941100)
        );
        assert_eq!(
            id(&anon("/x", Some("id=1+UNION+SELECT+1"), "")),
            Some(942100)
        );
        assert_eq!(id(&anon("/x", None, "${jndi:ldap://e/a}")), Some(944100));
        assert_eq!(id(&anon("/x", Some("n=%7B%7B7*7%7D%7D"), "")), Some(934100));
    }

    /// Double encoding does not hide a pattern.
    #[test]
    fn double_encoding_is_read_through() {
        assert_eq!(
            id(&anon("/x", Some("q=%253Cscript%253E"), "")),
            Some(941100)
        );
    }

    /// Ordinary traffic matches nothing.
    #[test]
    fn ordinary_requests_pass() {
        let agent = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/131";
        assert_eq!(
            id(&anon("/papers/one-card-v2", Some("v=2&lang=en"), agent)),
            None
        );
        assert_eq!(id(&anon("/mcp", None, "claude-user")), None);
        assert_eq!(id(&anon("/search", Some("q=select+a+card"), agent)), None);
        assert_eq!(id(&anon("/assets/app.js", Some("h=ab12"), agent)), None);
    }

    /// A signed-in caller's query and agent are not read; their path still is.
    #[test]
    fn a_signed_in_callers_query_is_theirs() {
        let mut r = anon("/api/search", Some("q=union+select+from+t"), "curl/8");
        r.signed_in = true;
        assert_eq!(id(&r), None);
        let mut t = anon("/a/..%2Fetc%2Fpasswd", None, "");
        t.signed_in = true;
        assert_eq!(id(&t), Some(930100));
    }
}
