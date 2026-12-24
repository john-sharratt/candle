//! `zenj_hands`: who has the decks. Back to a person is immediate; toward
//! ZenJ needs a person's yes in the chat first (§6.3), which the caller
//! states with `confirmed`.

use serde_json::{json, Value};
use tokio::sync::oneshot;

use super::{text, Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::hands::Holder;

pub struct HandsTool;

impl Tool for HandsTool {
    const NAME: &'static str = "zenj_hands";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Hand the decks between a person and ZenJ: `human` (a person mixes; ZenJ only keeps the next track ready), `assist` (ZenJ also loads and cues the next on the idle deck), `zenj` (ZenJ mixes). Moving to assist or zenj needs a person at the party to have said yes in this chat: set `confirmed` only then.",
            "inputSchema": {"type": "object", "properties": {
                "hands": {"type": "string", "enum": ["human", "assist", "zenj"]},
                "confirmed": {"type": "boolean", "description": "A person at the party said yes to this, in this chat."},
                "rehearse_from": {"type": "string", "description": "HH:MM of the night, with `zenj` or `assist`: a rehearsal. The night's clock is set there and runs on — the curve, the ranking's pace, midnight and all — with nothing played yet, and the house's stereo is never taken while it lasts. `human` ends it."}
            }, "required": ["hands"]},
        })
    }
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let holder = match text(args, "hands").map(Holder::parse) {
        Ok(Some(h)) => h,
        Ok(None) => return Answer::error("`hands` is human, assist or zenj"),
        Err(a) => return a,
    };
    let confirmed = args
        .get("confirmed")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    if holder != Holder::Human && !confirmed {
        return Answer::error(format!(
            "handing the decks to {} needs a person at the party to say yes first: ask them, then call again with confirmed",
            holder.name()
        ));
    }
    let Some(from) = args.get("rehearse_from").and_then(Value::as_str) else {
        return dj.ask(|reply| Ask::Hands { holder, reply }).await;
    };
    if holder == Holder::Human {
        return Answer::error("a rehearsal is ZenJ's: `rehearse_from` goes with zenj or assist");
    }
    let from = from.to_string();
    let (reply, rx) = oneshot::channel();
    if dj.asks.send(Ask::Rehearse { from, reply }).await.is_err() {
        return Answer::error("the brain is not running");
    }
    match rx.await {
        Ok(Ok(line)) => {
            let handed = dj.ask(|reply| Ask::Hands { holder, reply }).await;
            Answer {
                text: format!("{line}; {}", handed.text),
                ..handed
            }
        }
        Ok(Err(why)) => Answer::error(why),
        Err(_) => Answer::error("the brain did not answer"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fixture::dj;

    /// **A rehearsal sets the clock, then hands the decks over**: ZenJ's
    /// only, with the same yes, and not begun from a time it refuses.
    #[tokio::test]
    async fn a_rehearsal_sets_the_clock_then_hands_over() {
        let (dj, mut rx) = dj();
        let from =
            |hands: &str, t: &str| json!({"hands": hands, "confirmed": true, "rehearse_from": t});
        assert!(call(&dj, &from("human", "20:00")).await.is_error);
        let brain = tokio::spawn(async move {
            for t in ["09:00", "20:00"] {
                match rx.recv().await.unwrap() {
                    Ask::Rehearse { from, reply } => {
                        assert_eq!(from, t);
                        let said = match t {
                            "09:00" => Err("no time of the night".to_string()),
                            _ => Ok("rehearsing".to_string()),
                        };
                        reply.send(said).unwrap();
                    }
                    _ => panic!(),
                }
            }
            match rx.recv().await.unwrap() {
                Ask::Hands { holder, reply } => {
                    assert_eq!(holder, Holder::Zenj);
                    reply.send("the decks are now zenj's".into()).unwrap();
                }
                _ => panic!(),
            }
        });
        assert_eq!(
            call(&dj, &from("zenj", "09:00")).await,
            Answer::error("no time of the night")
        );
        assert_eq!(
            call(&dj, &from("zenj", "20:00")).await,
            Answer::ok("rehearsing; the decks are now zenj's")
        );
        brain.await.unwrap();
    }

    #[tokio::test]
    async fn more_zenj_needs_a_yes_and_back_to_a_person_does_not() {
        let (dj, mut rx) = dj();
        let refused = call(&dj, &json!({"hands": "zenj"})).await;
        assert!(refused.is_error && refused.text.starts_with("handing the decks to zenj needs"));
        assert!(call(&dj, &json!({"hands": "loud"})).await.is_error);
        let brain = tokio::spawn(async move {
            for want in [Holder::Human, Holder::Zenj] {
                match rx.recv().await.unwrap() {
                    Ask::Hands { holder, reply } => {
                        assert_eq!(holder, want);
                        reply.send(holder.name().into()).unwrap();
                    }
                    _ => panic!(),
                }
            }
        });
        assert_eq!(
            call(&dj, &json!({"hands": "human"})).await,
            Answer::ok("human")
        );
        assert_eq!(
            call(&dj, &json!({"hands": "zenj", "confirmed": true})).await,
            Answer::ok("zenj")
        );
        brain.await.unwrap();
    }
}
