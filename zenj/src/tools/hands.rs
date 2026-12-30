//! `zenj_hands`: who has the decks. Back to a person is immediate; toward
//! ZenJ needs a person's yes in the chat first (§6.3), which the caller
//! states with `confirmed`. It also starts, pauses and stops the set for the
//! whole house ([`crate::party`]).

use serde_json::{json, Value};
use tokio::sync::oneshot;

use super::{text, Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::hands::Holder;
use crate::next::Source;
use crate::party::run::How;

pub struct HandsTool;

impl Tool for HandsTool {
    const NAME: &'static str = "zenj_hands";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Hand the decks between a person and ZenJ: `human` (a person mixes; ZenJ only keeps the next track ready) until somebody hands them back, `lend` (the same, as a touch on the decks does it: ZenJ has them back by itself once nobody has touched them for a while, and a rehearsal goes on), `assist` (ZenJ also loads and cues the next on the idle deck), `zenj` (ZenJ mixes). For the whole house: `start` (the stereo on at the night's level, the TV on ZenJ's screen, the lights following the music, rekordbox opened, and ZenJ mixing; all kept so until it is stopped), `pause` (the decks stop, the lights are the house's own, the rest stays ready), `resume`, `stop` (the music ends and the stereo, the TV, the lights and rekordbox go back as they were before the start). Moving to assist or zenj, and `start`, need a person at the party to have said yes in this chat: set `confirmed` only then.",
            "inputSchema": {"type": "object", "properties": {
                "hands": {"type": "string", "enum": ["human", "lend", "assist", "zenj", "start", "pause", "resume", "stop"]},
                "confirmed": {"type": "boolean", "description": "A person at the party said yes to this, in this chat."},

                "source": {"type": "string", "enum": ["spotify", "tidal"], "description": "The service the decks play from, from the next track on: each song as it was mirrored there, those rekordbox has analysed there. ZenJ turns to the other one itself when Spotify gives no songs."},
                "rehearse_from": {"type": "string", "description": "HH:MM of the night, with `start`, `zenj` or `assist`: a rehearsal. The night's clock is set there and runs on — the curve, the ranking's pace, midnight and all — with nothing played yet. With `zenj` or `assist` the house's stereo is not taken for it; with `start` it is, and stays at the level it starts on. `human` and `stop` end it."}
            }, "required": ["hands"]},
        })
    }
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let holder = match text(args, "hands") {
        Ok("lend") => return lend(dj).await,
        Ok("start") => return start(dj, args),
        Ok("pause") => return answer(dj.party.pause()),
        Ok("resume") => return answer(dj.party.resume()),
        Ok("stop") => return answer(dj.party.stop().await),
        Ok(name) => match Holder::parse(name) {
            Some(h) => h,
            None => {
                return Answer::error(
                    "`hands` is human, lend, assist, zenj, start, pause, resume or stop",
                )
            }
        },
        Err(a) => return a,
    };
    if holder != Holder::Human && !confirmed(args) {
        return Answer::error(format!(
            "handing the decks to {} needs a person at the party to say yes first: ask them, then call again with confirmed",
            holder.name()
        ));
    }
    let served = match args
        .get("source")
        .and_then(Value::as_str)
        .map(Source::parse)
    {
        None => None,
        Some(None) => return Answer::error("`source` is spotify or tidal"),
        Some(Some(source)) => {
            let (reply, rx) = oneshot::channel();
            if dj.asks.send(Ask::Serve { source, reply }).await.is_err() {
                return Answer::error("the brain is not running");
            }
            match rx.await {
                Ok(Ok(line)) => Some(line),
                Ok(Err(why)) => return Answer::error(why),
                Err(_) => return Answer::error("the brain did not answer"),
            }
        }
    };

    let handed = hand(dj, args, holder).await;
    Answer {
        text: served
            .into_iter()
            .chain([handed.text])
            .collect::<Vec<_>>()
            .join("; "),
        ..handed
    }
}

/// Whether a person said yes.
fn confirmed(args: &Value) -> bool {
    args.get("confirmed").and_then(Value::as_bool) == Some(true)
}

fn answer(said: Result<String, String>) -> Answer {
    said.map_or_else(Answer::error, Answer::ok)
}

/// The set started for the whole house.
fn start(dj: &Dj, args: &Value) -> Answer {
    if !confirmed(args) {
        return Answer::error(
            "starting the set puts the TV on and the lights to the music, and needs a person at the \
             party to say yes first: ask them, then call again with confirmed",
        );
    }
    let named = |key: &str| args.get(key).and_then(Value::as_str);
    let source = match named("source").map(Source::parse) {
        Some(None) => return Answer::error("`source` is spotify or tidal"),
        source => source.flatten(),
    };
    let rehearse = named("rehearse_from").map(str::to_string);
    answer(dj.party.start(How { source, rehearse }))
}

/// The decks lent to a person.
async fn lend(dj: &Dj) -> Answer {
    let (reply, rx) = oneshot::channel();
    if dj.asks.send(Ask::Lend { reply }).await.is_err() {
        return Answer::error("the brain is not running");
    }
    match rx.await {
        Ok(Ok(line)) => Answer::ok(line),
        Ok(Err(why)) => Answer::error(why),
        Err(_) => Answer::error("the brain did not answer"),
    }
}

/// The decks handed to `holder`, the night rehearsed when it is asked for.
async fn hand(dj: &Dj, args: &Value, holder: Holder) -> Answer {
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
    use crate::party::kept::Phase;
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

    /// **A service is taken up before the decks are handed over**, and they
    /// are not when it cannot be; one that is none is refused.
    #[tokio::test]
    async fn a_service_is_taken_up_then_the_decks_handed_over() {
        let (dj, mut rx) = dj();
        let on = |s: &str| json!({"hands": "zenj", "confirmed": true, "source": s});
        assert!(call(&dj, &on("apple")).await.is_error);
        let brain = tokio::spawn(async move {
            for said in [Err("too few".to_string()), Ok("from TIDAL".to_string())] {
                match rx.recv().await.unwrap() {
                    Ask::Serve { source, reply } => {
                        assert_eq!(source, Source::Tidal);
                        reply.send(said).unwrap();
                    }
                    _ => panic!(),
                }
            }
            match rx.recv().await.unwrap() {
                Ask::Hands { reply, .. } => reply.send("zenj's".into()).unwrap(),
                _ => panic!(),
            }
        });
        assert_eq!(call(&dj, &on("tidal")).await, Answer::error("too few"));
        assert_eq!(
            call(&dj, &on("tidal")).await,
            Answer::ok("from TIDAL; zenj's")
        );
        brain.await.unwrap();
    }

    /// **The house's set needs a yes to start**, and is neither paused nor
    /// gone on with when it does not play.
    #[tokio::test]
    async fn a_set_for_the_house_needs_a_yes() {
        let (dj, _rx) = dj();
        let refused = call(&dj, &json!({"hands": "start"})).await;
        assert!(refused.is_error && refused.text.contains("needs a person"));
        assert_eq!(dj.party.phase(), Phase::Off);
        assert!(call(&dj, &json!({"hands": "pause"})).await.is_error);
        assert!(call(&dj, &json!({"hands": "resume"})).await.is_error);
        let bad = json!({"hands": "start", "confirmed": true, "source": "apple"});
        assert!(call(&dj, &bad).await.is_error);
        let yes = json!({"hands": "start", "confirmed": true, "source": "tidal"});
        assert!(!call(&dj, &yes).await.is_error);
        assert_eq!(dj.party.phase(), Phase::Starting);
    }

    /// **The decks are lent to a person** with no yes needed, and what the
    /// brain says of it is the answer.
    #[tokio::test]
    async fn the_decks_are_lent_to_a_person() {
        let (dj, mut rx) = dj();
        let args = json!({"hands": "lend"});
        let brain = tokio::spawn(async move {
            for said in [Ok("lent".to_string()), Err("theirs already".to_string())] {
                match rx.recv().await.unwrap() {
                    Ask::Lend { reply } => reply.send(said).unwrap(),
                    _ => panic!(),
                }
            }
        });
        assert_eq!(call(&dj, &args).await, Answer::ok("lent"));
        assert_eq!(call(&dj, &args).await, Answer::error("theirs already"));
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
