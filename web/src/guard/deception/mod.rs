//! A client the gateway is sure is attacking is answered with what looks like
//! success, each answer slower than the last, the credentials in it traps of
//! their own (`docs/gateway_deception.md`).
//!
//! | Module | What |
//! |---|---|
//! | [`ladder`] | how long each deceived request takes, and how it is paced |
//! | [`caps`] | how many deceived responses may be in flight |
//! | [`fakes`] | what a scanner is shown, by what it asked for |
//! | [`honeytoken`] | the credentials minted into fakes, and the alert when one comes back |
//! | [`trickle`] | a fake sent at its pace |

pub mod caps;
pub mod fakes;
pub mod honeytoken;
pub mod ladder;
pub mod trickle;

use std::net::IpAddr;
use std::time::Instant;

use axum::http::Method;
use axum::response::Response;

use super::bans::Key;
use super::honeypot::normal;
use caps::Caps;
use honeytoken::{found_in, Tokens};
use ladder::{pace, Ladder};

/// The ban reasons a client is deceived for (`docs/gateway_deception.md` §2):
/// the offenses only a scanner commits. A client banned for its rate or for
/// too many `403`s and `404`s is refused plainly.
pub const DECEIVED_FOR: [&str; 4] = ["honeypot", "around cloudflare", "rule", "unfit request"];

/// The gateway's deception: its ladder, its caps and its tokens, the tokens'
/// key made when it is.
#[derive(Default)]
pub struct Deception {
    ladder: Ladder,
    caps: Caps,
    tokens: Tokens,
}

impl Deception {
    /// The fake for `client`'s request of `method` for `path` on `host`, at its
    /// pace; `None` past the caps, for a plain refusal.
    pub async fn respond(
        &self,
        client: IpAddr,
        method: &Method,
        host: &str,
        path: &str,
    ) -> Option<Response> {
        let key = Key::of(client);
        let held = self.caps.take(key)?;
        let delay = self.ladder.next(key, Instant::now());
        let fake = fakes::fake(&normal(path), method, host, &mut || {
            self.tokens.mint(client, path)
        });
        Some(trickle::paced(fake, pace(delay), held).await)
    }

    /// Log every token a request from `client` carries in `texts` — its path,
    /// its query, its `Authorization` — naming who each was issued to.
    pub fn caught(&self, client: IpAddr, host: &str, path: &str, texts: &[&str]) {
        for text in texts {
            for token in found_in(text) {
                let issued = self.tokens.issued(token);
                tracing::warn!(
                    target: "web::guard",
                    token,
                    used_by = %client,
                    issued_to = %issued.as_ref().map_or_else(|| "-".to_string(), |i| i.client.to_string()),
                    issued_at = issued.as_ref().map_or("-", |i| i.path.as_str()),
                    host,
                    path,
                    "honeytoken used"
                );
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::time::Duration;

    use http_body_util::BodyExt;

    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **A deceived scan gets its fake, slower each time**: 1 s, then 2 s,
    /// then 4 s — and the `.env` it gets carries tokens minted for it.
    #[tokio::test(start_paused = true)]
    async fn each_deceived_request_is_slower_and_its_secrets_are_minted() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let mut took = Vec::new();
        let mut body = String::new();
        for _ in 0..3 {
            let start = tokio::time::Instant::now();
            let res = d
                .respond(who, &Method::GET, "asked.test", "/%2eenv")
                .await
                .unwrap();
            body = String::from_utf8(res.into_body().collect().await.unwrap().to_bytes().to_vec())
                .unwrap();
            took.push(start.elapsed());
        }
        assert_eq!(
            took,
            [
                Duration::from_secs(1),
                Duration::from_secs(2),
                Duration::from_secs(4)
            ]
        );
        let tokens = found_in(&body);
        assert!(!tokens.is_empty());
        assert_eq!(d.tokens.issued(tokens[0]).unwrap().client, who);
    }

    /// **Past a client's cap, no fake**: the caller refuses it plainly.
    #[tokio::test(start_paused = true)]
    async fn past_the_cap_there_is_no_fake() {
        let d = Deception::default();
        let who = ip("203.0.113.9");
        let held: Vec<_> = (0..caps::PER_CLIENT)
            .map(|_| d.caps.take(Key::of(who)).unwrap())
            .collect();
        assert!(d.respond(who, &Method::GET, "h", "/.env").await.is_none());
        drop(held);
        assert!(d.respond(who, &Method::GET, "h", "/.env").await.is_some());
    }
}
