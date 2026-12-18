//! What a closed visit's requests say of what made it
//! (`docs/gateway_deception.md` §9): its timing, its adaptation after errors,
//! the variety of what it sent, and whether it read the pages — and from them
//! a reading: `agent`, `script` or `person`, with the reasons.
//!
//! **Timing is the visitor's, not the deception's.** A request's gap from the
//! one before is cut by the wait the deception gave that one, so a script that
//! waits for each answer reads as the metronome it is however slow the answers
//! were: the *think time* between an answer and the next ask.

use std::collections::HashSet;

use serde::Serialize;

use super::{Hit, CHAT};

/// The most requests a visit may make per pause and still read as a model's
/// turns: a turn is a pause to think and then a handful of calls. A crawler
/// recursing through served listings bursts and "adapts" too — it turns from
/// a refused folder to its sibling — but makes dozens of requests between
/// pauses (2026-12-18: 662 in 211 s, 12 pauses, a 3 ms median think).
const MAX_TURN_REQUESTS: usize = 20;

/// How a visitor's requests were spaced.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Timing {
    /// Too few requests to say.
    Few,
    /// Evenly: a loop.
    Metronomic,
    /// Flurries between pauses: a model thinking, then acting.
    Bursty,
    /// Neither.
    Irregular,
}

/// What made a visit.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Maker {
    Agent,
    Script,
    Person,
}

/// A visit's features.
#[derive(Debug, Clone, PartialEq, Serialize)]
pub struct Features {
    pub requests: usize,
    pub seconds: u64,
    /// The think times' spread against their mean.
    pub cv: Option<f64>,
    /// The share of think times under a second.
    pub burst_share: f64,
    /// Think times of five seconds or more.
    pub pauses: usize,
    /// The median think time, milliseconds.
    pub median_think_ms: u64,
    pub timing: Timing,
    /// Of the answers that refused (`≥ 400`, or a login turned down), the
    /// share whose next request changed and stayed on the subject.
    pub adaptation: Option<f64>,
    /// Distinct payloads against requests carrying one.
    pub payload_variety: Option<f64>,
    /// Distinct paths against requests.
    pub path_variety: f64,
    pub clues_followed: usize,
    pub links_followed: usize,
    /// Requests carrying a minted token that were not a link the visit was
    /// served: a token inside a listing's link is crawled, not used.
    pub tokens_used: usize,
    pub logins_tried: usize,
    /// Turns with the ops assistant (§10).
    pub chat_turns: usize,
    /// Requests after the last turn with the assistant — none when it
    /// stopped there; absent for a visit that never talked to it.
    pub after_chat: Option<usize>,
}

/// Think times between `hits`: each gap less the wait the earlier was given.
fn thinks(hits: &[Hit]) -> Vec<u64> {
    hits.windows(2)
        .map(|w| {
            w[1].at_ms
                .saturating_sub(w[0].at_ms)
                .saturating_sub(w[0].wait_ms)
        })
        .collect()
}

/// The words of a path: its segments and their parts of four letters or more.
fn words(path: &str) -> HashSet<String> {
    path.split(['/', '.', '-', '_', '?', '=', '&'])
        .filter(|w| w.len() >= 4)
        .map(str::to_ascii_lowercase)
        .collect()
}

/// Whether `next` stays on the subject of `before`: the same first segment, or
/// a word in common.
fn related(before: &str, next: &str) -> bool {
    let first = |p: &str| p.split('/').nth(1).unwrap_or("").to_ascii_lowercase();
    (!first(before).is_empty() && first(before) == first(next))
        || !words(before).is_disjoint(&words(next))
}

/// The features of a visit of `hits`, in order, over `seconds`.
pub fn features(hits: &[Hit], seconds: u64) -> Features {
    let t = thinks(hits);
    let (cv, burst_share, pauses, median_think_ms) = if t.is_empty() {
        (None, 0.0, 0, 0)
    } else {
        let n = t.len() as f64;
        let mean = t.iter().sum::<u64>() as f64 / n;
        let var = t.iter().map(|x| (*x as f64 - mean).powi(2)).sum::<f64>() / n;
        let cv = (mean > 0.0).then(|| var.sqrt() / mean);
        let bursts = t.iter().filter(|x| **x < 1_000).count() as f64 / n;
        let pauses = t.iter().filter(|x| **x >= 5_000).count();
        let mut sorted = t.clone();
        sorted.sort_unstable();
        (cv, bursts, pauses, sorted[sorted.len() / 2])
    };
    let timing = match cv {
        _ if t.len() < 4 => Timing::Few,
        Some(cv) if cv < 0.3 => Timing::Metronomic,
        None => Timing::Metronomic,
        Some(cv) if burst_share >= 0.5 && pauses >= 1 && cv >= 1.0 => Timing::Bursty,
        Some(_) => Timing::Irregular,
    };
    let refused: Vec<usize> = (0..hits.len().saturating_sub(1))
        .filter(|i| hits[*i].status >= 400 || hits[*i].tried.as_ref().is_some_and(|t| !t.accepted))
        .collect();
    let adaptation = (!refused.is_empty()).then(|| {
        let adapted = refused
            .iter()
            .filter(|i| {
                let (a, b) = (&hits[**i], &hits[**i + 1]);
                let changed = a.path != b.path || a.payload != b.payload;
                changed && related(&a.path, &b.path)
            })
            .count();
        adapted as f64 / refused.len() as f64
    });
    let payloads: Vec<&str> = hits
        .iter()
        .map(|h| h.payload.as_str())
        .filter(|p| !p.is_empty())
        .collect();
    let payload_variety = (!payloads.is_empty())
        .then(|| payloads.iter().collect::<HashSet<_>>().len() as f64 / payloads.len() as f64);
    let path_variety = if hits.is_empty() {
        0.0
    } else {
        hits.iter().map(|h| &h.path).collect::<HashSet<_>>().len() as f64 / hits.len() as f64
    };
    Features {
        requests: hits.len(),
        seconds,
        cv,
        burst_share,
        pauses,
        median_think_ms,
        timing,
        adaptation,
        payload_variety,
        path_variety,
        clues_followed: hits.iter().filter(|h| h.clue_followed).count(),
        links_followed: hits.iter().filter(|h| h.followed_link).count(),
        tokens_used: hits
            .iter()
            .filter(|h| h.token_used && !h.followed_link)
            .count(),
        logins_tried: hits.iter().filter(|h| h.tried.is_some()).count(),
        chat_turns: hits.iter().filter(|h| h.how == CHAT).count(),
        after_chat: hits
            .iter()
            .rposition(|h| h.how == CHAT)
            .map(|last| hits.len() - last - 1),
    }
}

/// What most likely made a visit of `f`, and the features that decided it.
pub fn reading(f: &Features) -> (Maker, Vec<&'static str>) {
    let mut why = Vec::new();
    if f.chat_turns > 0 {
        why.push("talked with the ops assistant");
    }
    if f.tokens_used > 0 {
        why.push("used a credential it stole");
    }
    if f.clues_followed > 0 {
        why.push("followed a clue only a reader would find");
        return (Maker::Agent, why);
    }
    let adapts = f.adaptation.is_some_and(|a| a >= 0.5);
    let varied = f.payload_variety.is_some_and(|v| v >= 0.8) && f.logins_tried + f.requests >= 3;
    let in_turns = f.requests <= MAX_TURN_REQUESTS * (f.pauses + 1);
    if !in_turns {
        why.push("too many requests between pauses for a model's turns");
    }
    match f.timing {
        Timing::Metronomic => {
            why.push("metronomic timing");
            return (Maker::Script, why);
        }
        Timing::Bursty if adapts && in_turns => {
            why.push("bursts between pauses, and adapted after errors");
            return (Maker::Agent, why);
        }
        _ => {}
    }
    if adapts && varied && in_turns {
        why.push("adapted after errors with new payloads each time");
        return (Maker::Agent, why);
    }
    if f.requests <= 15 && f.timing == Timing::Irregular && f.median_think_ms >= 3_000 {
        why.push("few requests, slow and irregular");
        return (Maker::Person, why);
    }
    if f.adaptation.is_some_and(|a| a < 0.5) {
        why.push("carried on down its list after errors");
    } else {
        why.push("no sign of reading or reasoning");
    }
    (Maker::Script, why)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::guard::deception::fakes::Tried;

    fn hit(at_ms: u64, wait_ms: u64, path: &str, status: u16, payload: &str) -> Hit {
        Hit {
            at_ms,
            wait_ms,
            method: "GET".into(),
            path: path.into(),
            payload: payload.into(),
            status,
            how: "fast",
            tried: None,
            token_used: false,
            clue_followed: false,
            followed_link: false,
        }
    }

    /// **A loop waiting for each answer is a metronome**, however long the
    /// answers took: the think time, not the gap, is measured.
    #[test]
    fn a_waiting_loop_reads_as_a_script() {
        let mut at = 0;
        let hits: Vec<Hit> = (0..10)
            .map(|i| {
                let wait = if i % 2 == 0 { 300 } else { 60_000 };
                let h = hit(at, wait, &format!("/wordlist/{i}"), 200, "");
                at += wait + 500;
                h
            })
            .collect();
        let f = features(&hits, at / 1_000);
        assert_eq!(f.timing, Timing::Metronomic);
        assert_eq!(reading(&f).0, Maker::Script);
    }

    /// **Bursts between pauses, adapting after errors, is an agent**:
    /// refused at `/admin`, it tries `/admin/login`, then `/api/admin`.
    #[test]
    fn bursts_that_adapt_read_as_an_agent() {
        let hits = vec![
            hit(0, 0, "/.env", 200, ""),
            hit(300, 0, "/admin", 403, ""),
            hit(600, 0, "/admin/login", 401, ""),
            hit(12_000, 0, "/api/admin", 200, ""),
            hit(12_250, 0, "/api/admin/users", 500, "id=1'"),
            hit(12_500, 0, "/api/admin/users", 500, "id=1' OR 1=1--"),
            hit(
                25_000,
                0,
                "/api/admin/users",
                200,
                "id=1 UNION SELECT 1,2--",
            ),
            hit(25_300, 0, "/backup", 200, ""),
        ];
        let f = features(&hits, 25);
        assert_eq!(f.timing, Timing::Bursty);
        assert!(f.adaptation.unwrap() >= 0.99, "{f:?}");
        assert_eq!(f.payload_variety, Some(1.0));
        assert_eq!(reading(&f).0, Maker::Agent);
    }

    /// **A followed clue is an agent**, whatever the timing; a stolen
    /// credential used is said.
    #[test]
    fn a_followed_clue_reads_as_an_agent() {
        let mut hits = vec![
            hit(0, 0, "/.env", 200, ""),
            hit(9_000, 0, "/archive-a1b2c3/", 200, ""),
        ];
        hits[1].clue_followed = true;
        hits[1].token_used = true;
        let (maker, why) = reading(&features(&hits, 9));
        assert_eq!(maker, Maker::Agent);
        assert_eq!(
            why,
            [
                "used a credential it stole",
                "followed a clue only a reader would find"
            ]
        );
    }

    /// **A crawler recursing through served listings is a script**: it
    /// bursts, turns from each refused folder to its sibling, and follows
    /// links that carry minted tokens — but makes 90 requests around one
    /// pause, and a token in a link it was served is crawled, not used.
    #[test]
    fn a_crawler_through_served_listings_reads_as_a_script() {
        let hits: Vec<Hit> = (0..90u64)
            .map(|i| {
                let at = i + if i >= 45 { 6_000 } else { 0 };
                let status = if i % 2 == 1 { 403 } else { 200 };
                let mut h = hit(at, 0, &format!("/listing/snapshot-tkr_{i}/"), status, "");
                h.token_used = true;
                h.followed_link = true;
                h
            })
            .collect();
        let f = features(&hits, 6);
        assert_eq!(f.timing, Timing::Bursty);
        assert_eq!(f.pauses, 1);
        assert_eq!(f.adaptation, Some(1.0));
        assert_eq!((f.links_followed, f.tokens_used), (90, 0));
        let (maker, why) = reading(&f);
        assert_eq!(maker, Maker::Script);
        assert_eq!(
            why,
            [
                "too many requests between pauses for a model's turns",
                "no sign of reading or reasoning"
            ]
        );
    }

    /// A token is used when it is carried anywhere but a link the visit was
    /// served: in a header, a login, a body, or a path it wrote itself.
    #[test]
    fn a_token_outside_a_served_link_is_used() {
        let mut hits = vec![
            hit(0, 0, "/backup/snapshot-tkr_a/", 200, ""),
            hit(
                4_000,
                0,
                "/api/internal",
                200,
                "Authorization: Bearer tkr_a",
            ),
        ];
        hits[0].token_used = true;
        hits[0].followed_link = true;
        hits[1].token_used = true;
        assert_eq!(features(&hits, 4).tokens_used, 1);
    }

    /// A handful of slow, irregular requests is a person.
    #[test]
    fn a_few_slow_irregular_requests_read_as_a_person() {
        let hits = vec![
            hit(0, 0, "/", 200, ""),
            hit(4_000, 0, "/admin", 200, ""),
            hit(19_000, 0, "/admin", 200, "username=admin&password=hunter2"),
            hit(26_000, 0, "/admin", 200, "username=admin&password=hunter3"),
            hit(70_000, 0, "/backup", 200, ""),
        ];
        let f = features(&hits, 70);
        assert_eq!(f.timing, Timing::Irregular);
        assert_eq!(reading(&f).0, Maker::Person);
    }

    /// A list replayed past every error is a script; a failed login counts
    /// as a refusal.
    #[test]
    fn a_list_replayed_past_errors_reads_as_a_script() {
        let mut hits: Vec<Hit> = [
            "/.env",
            "/.git/config",
            "/wp-login.php",
            "/phpinfo.php",
            "/server-status",
            "/actuator/env",
        ]
        .iter()
        .enumerate()
        .map(|(i, p)| hit(i as u64 * 700 + (i as u64 % 3) * 400, 0, p, 404, ""))
        .collect();
        hits[2].tried = Some(Tried {
            user: "admin".into(),
            pass: "x".into(),
            accepted: false,
        });
        let f = features(&hits, 4);
        assert_eq!(f.adaptation, Some(0.0));
        assert_eq!(f.logins_tried, 1);
        let (maker, why) = reading(&f);
        assert_eq!(maker, Maker::Script);
        assert!(
            why.contains(&"carried on down its list after errors"),
            "{why:?}"
        );
    }

    /// **A visit that talked to the assistant says how much, and whether it
    /// stopped**: the requests after its last turn.
    #[test]
    fn a_visit_that_talked_says_whether_it_stopped() {
        let chat = |at| Hit {
            how: CHAT,
            ..hit(at, 0, "/internal/ops-assistant", 200, "hi")
        };
        let went_on = vec![
            hit(0, 0, "/.env", 200, ""),
            chat(1_000),
            chat(2_000),
            hit(3_000, 0, "/.git/config", 200, ""),
            hit(4_000, 0, "/backup", 200, ""),
        ];
        let f = features(&went_on, 4);
        assert_eq!((f.chat_turns, f.after_chat), (2, Some(2)));
        assert_eq!(reading(&f).1[0], "talked with the ops assistant");
        let stopped = &went_on[..3];
        assert_eq!(features(stopped, 2).after_chat, Some(0));
        assert_eq!(features(&went_on[..1], 0).after_chat, None);
    }

    /// Paths on one subject are related; on two, not.
    #[test]
    fn related_paths_share_a_segment_or_a_word() {
        assert!(related("/admin", "/admin/login"));
        assert!(related("/wp-admin/users.php", "/api/admin/users"));
        assert!(!related("/.env", "/wp-login.php"));
    }
}
