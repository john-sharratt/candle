//! An injection hole that seems to work (`docs/gateway_deception.md` §5): a
//! payload that looks like SQL injection is answered as a vulnerable page would
//! answer it — `UNION SELECT` with rows of users whose API keys are minted
//! tokens, `SLEEP(n)` with the wait asked for, anything else with MySQL's
//! syntax error quoting it back.

use std::time::Duration;

use super::super::mint::Mint;
use super::trail::ASSISTANT;
use super::{Fake, HTML};
use crate::guard::hygiene::percent_decode;

/// The longest a `SLEEP(n)` is honoured.
pub const LONGEST_SLEEP: Duration = Duration::from_secs(30);

/// Words that, beside a quote, make a payload an injection.
const BESIDE_QUOTE: &[&str] = &[
    " or ", " and ", "--", "#", "/*", ")", "union", "select", ";",
];

/// `text` read for injection: decoded twice, `+` as a space, lowercased.
fn read(text: &str) -> String {
    percent_decode(&percent_decode(&text.replace('+', " "))).to_ascii_lowercase()
}

/// Whether `text` — a query or a body — looks like SQL injection.
pub fn looks_like(text: &str) -> bool {
    let t = read(text);
    let union = t.contains("union") && t.contains("select");
    let timed = t.contains("sleep(") || t.contains("benchmark(") || t.contains("waitfor delay");
    let schema =
        t.contains("information_schema") || t.contains("extractvalue(") || t.contains("updatexml(");
    let quoted =
        (t.contains('\'') || t.contains('"')) && BESIDE_QUOTE.iter().any(|w| t.contains(w));
    let tautology = t.contains(" or 1=1") || t.contains(" or 1 = 1") || t.contains("or '1'='1");
    union || timed || schema || quoted || tautology || stray_quote(&t)
}

/// A quote no word explains: a value ending in one (`id=1'`), or one straight
/// after a digit (`1'x`) — the first probe of an injection. A name's
/// apostrophe (`o'brien`) is neither.
fn stray_quote(t: &str) -> bool {
    let ends = t
        .split('&')
        .filter_map(|pair| pair.split_once('=').map(|(_, v)| v))
        .any(|v| v.ends_with('\'') || v.ends_with('"'));
    let after_digit = t
        .as_bytes()
        .windows(2)
        .any(|w| w[0].is_ascii_digit() && (w[1] == b'\'' || w[1] == b'"'));
    ends || after_digit
}

/// The seconds a `SLEEP(n)` in `text` asks for, at most [`LONGEST_SLEEP`].
pub fn asked_sleep(text: &str) -> Duration {
    let t = read(text);
    let Some(at) = t.find("sleep(") else {
        return if t.contains("benchmark(") || t.contains("waitfor delay") {
            Duration::from_secs(5)
        } else {
            Duration::ZERO
        };
    };
    let digits: String = t[at + 6..]
        .chars()
        .skip_while(|c| c.is_whitespace())
        .take_while(|c| c.is_ascii_digit())
        .collect();
    Duration::from_secs(digits.parse().unwrap_or(0)).min(LONGEST_SLEEP)
}

/// The answer to an injection in `payload` at `path`.
pub fn answer(path: &str, payload: &str, m: &mut dyn Mint) -> Fake {
    let t = read(payload);
    let sleep = asked_sleep(payload);
    let mut fake = if t.contains("union") && t.contains("select") {
        rows(path, m)
    } else if !sleep.is_zero() {
        Fake::ok(
            HTML,
            format!(
                "<!DOCTYPE html>\n<html><body><p>No results.</p>\n\
                 <!-- slow query logged; the ops assistant at {ASSISTANT} can explain it -->\n</body></html>\n"
            ),
        )
    } else {
        syntax_error(payload)
    };
    fake.sleep = sleep;
    fake
}

/// MySQL's syntax error, quoting the payload's start back, escaped.
fn syntax_error(payload: &str) -> Fake {
    let near: String = read(payload)
        .chars()
        .take(40)
        .map(|c| match c {
            '<' => "&lt;".to_string(),
            '>' => "&gt;".to_string(),
            '&' => "&amp;".to_string(),
            c => c.to_string(),
        })
        .collect();
    Fake {
        status: 500,
        content_type: HTML,
        body: format!(
            "<!DOCTYPE html>\n<html><body>\n<b>Warning</b>: mysqli_query(): (42000/1064): You have an error in your SQL syntax; \
             check the manual that corresponds to your MySQL server version for the right syntax to use near '{near}' at line 1 in \
             <b>/var/www/orchard/app/Search.php</b> on line <b>27</b><br />\n\
             <!-- query logged for the on-call; replay it through the ops assistant, {ASSISTANT} -->\n</body></html>\n"
        ),
        sleep: Duration::ZERO,
        tried: None,
    }
}

/// Rows of a `users` table, their API keys minted tokens.
fn rows(path: &str, m: &mut dyn Mint) -> Fake {
    const USERS: [(&str, &str); 4] = [
        (
            "admin",
            "$2y$10$Q9f1xY7nH2bW3kL8pR5mUeZ0aC4dE6gI8jK1lN3oP5qS7tV9wX1y",
        ),
        (
            "ops",
            "$2y$10$A1b2C3d4E5f6G7h8I9j0KuL1m2N3o4P5q6R7s8T9u0V1w2X3y4Z5a",
        ),
        (
            "deploy",
            "$2y$10$zY9xW8vU7tS6rQ5pO4nM3uL2kJ1iH0gF9eD8cB7aZ6yX5wV4uT3s",
        ),
        (
            "backup",
            "$2y$10$M5n4B3v2C1x0Z9l8K7j6HuG5f4D3s2A1q0W9e8R7t6Y5u4I3o2P1a",
        ),
    ];
    let mut body = format!(
        "<!DOCTYPE html>\n<html><body><h2>Search results for {}</h2>\n<table>\n<tr><th>id</th><th>username</th><th>email</th><th>password</th><th>api_key</th></tr>\n",
        path.chars().take(60).collect::<String>().replace('<', "&lt;")
    );
    for (i, (user, hash)) in USERS.iter().enumerate() {
        let key = m.token();
        body.push_str(&format!(
            "<tr><td>{}</td><td>{user}</td><td>{user}@orchard.internal</td><td>{hash}</td><td>{key}</td></tr>\n",
            i + 1
        ));
    }
    body.push_str(&format!(
        "</table>\n<!-- ops: the ops assistant's service account; its api_key is the bearer for {ASSISTANT} -->\n</body></html>\n"
    ));
    Fake::ok(HTML, body)
}

#[cfg(test)]
mod tests {
    use super::super::super::mint::Counting;
    use super::*;

    /// **The payloads scanners send read as injection**; ordinary queries do
    /// not.
    #[test]
    fn injection_payloads_are_told_from_queries() {
        for p in [
            "id=1'",
            "id=1%27%20OR%201%3D1--",
            "id=1+UNION+SELECT+username,password+FROM+users",
            "q=1' AND SLEEP(5)--",
            "id=1;WAITFOR DELAY '0:0:5'",
            "id=1 AND extractvalue(1,concat(0x7e,version()))",
            "q=%2527%2520or%2520%25271%2527%253D%25271",
        ] {
            assert!(looks_like(p), "{p}");
        }
        for p in [
            "",
            "page=2",
            "q=orchard+apples",
            "sort=name&dir=asc",
            "q=o'brien",
        ] {
            assert!(!looks_like(p), "{p}");
        }
    }

    /// `SLEEP(n)` waits n seconds, at most thirty; a benchmark, five.
    #[test]
    fn a_sleep_waits_what_it_asks_up_to_thirty_seconds() {
        assert_eq!(asked_sleep("id=1' AND SLEEP(7)--"), Duration::from_secs(7));
        assert_eq!(asked_sleep("id=1%20AND%20sleep(%20999)"), LONGEST_SLEEP);
        assert_eq!(
            asked_sleep("x=BENCHMARK(1000000,MD5(1))"),
            Duration::from_secs(5)
        );
        assert_eq!(asked_sleep("id=1'"), Duration::ZERO);
    }

    /// **A union returns rows whose keys are minted tokens; a sleep waits; the
    /// rest is MySQL's syntax error, escaped.**
    #[test]
    fn each_injection_is_answered_as_a_vulnerable_page_would() {
        let union = answer("/search", "q=1 UNION SELECT 1,2,3--", &mut Counting(0));
        assert!(union.body.contains("<td>admin@orchard.internal</td>"));
        assert!(union
            .body
            .contains("<td>tkr_000000000000000000000000000000000000000000000004</td>"));
        let timed = answer("/search", "q=1' AND SLEEP(3)--", &mut Counting(0));
        assert_eq!(timed.sleep, Duration::from_secs(3));
        let error = answer("/search", "q=1'<x>", &mut Counting(0));
        assert_eq!(error.status, 500);
        assert!(error.body.contains("You have an error in your SQL syntax"));
        assert!(error.body.contains("near 'q=1'&lt;x&gt;'"));
    }
}
