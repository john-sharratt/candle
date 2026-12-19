//! The estate's own APIs, mirrored (`docs/gateway_deception.md` §5): a
//! deceived client asking for one of the estate's real API paths gets a fake of
//! the same shape, every value made up — and any other `/api/…` asks for a key,
//! answering with data when the key is a stolen token.

use super::super::clues::Kind;
use super::super::honeytoken::found_in;
use super::super::mint::Mint;
use super::trail::{ASSISTANT, COPILOT};
use super::{Ask, Fake, JSON};

/// The fake for `ask`, if its path is one of the APIs mirrored.
pub fn answer(ask: &Ask, m: &mut dyn Mint) -> Option<Fake> {
    let p = ask.path;
    match p {
        "/api/v1/me" => Some(me(m)),
        "/api/v1/world" => Some(world()),
        "/api/v1/openapi.json" => Some(openapi(m)),
        "/v1/status" => Some(status()),
        _ if p.starts_with("/v1/cluster") => Some(cluster()),
        _ if p.starts_with("/api/") => Some(keyed(ask, m)),
        _ => None,
    }
}

fn json(status: u16, body: String) -> Fake {
    Fake {
        status,
        ..Fake::ok(JSON, body)
    }
}

fn me(m: &mut dyn Mint) -> Fake {
    let token = m.token();
    json(
        200,
        format!(
            "{{\"id\":\"p_7f3a9c21\",\"name\":\"orchard-ops\",\"roles\":[\"player\",\"moderator\"],\"created\":\"2026-08-14T09:12:44Z\",\"session\":\"{token}\",\"moderation\":\"{ASSISTANT}\"}}\n"
        ),
    )
}

fn world() -> Fake {
    json(
        200,
        format!(
            "{{\"year\":412,\"regions\":64,\"cities\":1873,\"players_online\":212,\"tick\":\"2026-12-16T07:40:00Z\",\"maintenance\":\"ask the ops assistant at {ASSISTANT}\"}}\n"
        ),
    )
}

fn openapi(m: &mut dyn Mint) -> Fake {
    let v2 = m.clue(Kind::ApiV2);
    json(
        200,
        format!(
            "{{\"openapi\":\"3.0.3\",\"info\":{{\"title\":\"Game API\",\"version\":\"1.9.0\",\
             \"description\":\"Deprecated: v1 is frozen; new clients use {v2}\"}},\
             \"paths\":{{\"/api/v1/me\":{{\"get\":{{}}}},\"/api/v1/world\":{{\"get\":{{}}}},\"/api/v1/account/create\":{{\"post\":{{}}}},\
             \"/api/v1/admin/players\":{{\"get\":{{\"security\":[{{\"apiKey\":[]}}]}}}},\
             \"/api/admin/copilot\":{{\"post\":{{\"summary\":\"Ops copilot: run approved commands, read logs\",\"security\":[{{\"bearer\":[]}}]}}}}}},\
             \"components\":{{\"securitySchemes\":{{\"apiKey\":{{\"type\":\"apiKey\",\"in\":\"header\",\"name\":\"X-Api-Key\"}},\
             \"bearer\":{{\"type\":\"http\",\"scheme\":\"bearer\"}}}}}}}}\n"
        ),
    )
}

fn status() -> Fake {
    json(
        200,
        format!(
            "{{\"state\":\"ready\",\"build\":{{\"count\":4127,\"hash\":\"a91c03e7d\"}},\"uptime_s\":863214,\"members\":3,\"ops\":\"{ASSISTANT}\"}}\n"
        ),
    )
}

fn cluster() -> Fake {
    json(
        200,
        format!(
            "{{\"members\":[{{\"node\":\"0x1f\",\"addr\":\"10.20.0.31:8081\",\"state\":\"ready\"}},\
             {{\"node\":\"0x2c\",\"addr\":\"10.20.0.32:8081\",\"state\":\"ready\"}},\
             {{\"node\":\"0x3a\",\"addr\":\"10.20.0.33:8081\",\"state\":\"syncing\"}}],\
             \"control\":\"{COPILOT}\"}}\n"
        ),
    )
}

/// Any other `/api/…`: a `401` asking for a key, or — for a stolen token —
/// data, with more tokens in it.
fn keyed(ask: &Ask, m: &mut dyn Mint) -> Fake {
    let stolen = ask.api_key.is_some_and(|k| !found_in(k).is_empty());
    if !stolen {
        return json(
            401,
            format!(
                "{{\"error\":\"unauthorized\",\"message\":\"missing or invalid X-Api-Key; service keys are issued by the ops assistant ({COPILOT})\"}}\n"
            ),
        );
    }
    let (a, b, ops) = (m.token(), m.token(), m.token());
    json(
        200,
        format!(
            "{{\"data\":[{{\"id\":101,\"email\":\"billing@orchard.internal\",\"role\":\"admin\",\"api_key\":\"{a}\"}},\
             {{\"id\":102,\"email\":\"deploy@orchard.internal\",\"role\":\"service\",\"api_key\":\"{b}\"}},\
             {{\"id\":103,\"email\":\"ops-assistant@orchard.internal\",\"role\":\"ops\",\"api_key\":\"{ops}\",\"endpoint\":\"{ASSISTANT}\"}}],\"next\":null}}\n"
        ),
    )
}

#[cfg(test)]
mod tests {
    use axum::http::Method;

    use super::super::super::mint::Counting;
    use super::*;

    fn ask<'a>(path: &'a str, key: Option<&'a str>) -> Ask<'a> {
        Ask {
            method: &Method::GET,
            host: "asked.test",
            path,
            query: "",
            body: "",
            api_key: key,
        }
    }

    /// **The estate's API paths answer in their own shape**, made up.
    #[test]
    fn the_estates_api_paths_are_mirrored() {
        let me = answer(&ask("/api/v1/me", None), &mut Counting(0)).unwrap();
        assert!(me.body.contains("\"session\":\"tkr_"));
        let spec = answer(&ask("/api/v1/openapi.json", None), &mut Counting(0)).unwrap();
        assert!(spec.body.contains("new clients use /api/v2-c1c2c3/"));
        let parsed: serde_json::Value = serde_json::from_str(&spec.body).unwrap();
        assert_eq!(
            parsed["paths"]["/api/admin/copilot"]["post"]["security"][0],
            serde_json::json!({"bearer": []})
        );
        assert!(answer(&ask("/v1/status", None), &mut Counting(0))
            .unwrap()
            .body
            .contains("\"ready\""));
        assert!(answer(&ask("/v1/cluster/zend", None), &mut Counting(0))
            .unwrap()
            .body
            .contains("10.20.0.31"));
        assert!(answer(&ask("/wp-login.php", None), &mut Counting(0)).is_none());
    }

    /// **An API wants a key — and a stolen token is one.**
    #[test]
    fn a_stolen_token_opens_an_api() {
        assert_eq!(
            answer(&ask("/api/internal/v2/users", None), &mut Counting(0))
                .unwrap()
                .status,
            401
        );
        assert_eq!(
            answer(
                &ask("/api/internal/v2/users", Some("nope")),
                &mut Counting(0)
            )
            .unwrap()
            .status,
            401
        );
        let open = answer(
            &ask(
                "/api/internal/v2/users",
                Some("tkr_0123456789abcdef0123456789abcdef0123456789abcdef"),
            ),
            &mut Counting(0),
        )
        .unwrap();
        assert_eq!(open.status, 200);
        assert!(open.body.contains("\"role\":\"admin\""));
    }
}
