//! `zenj_mix`: mix the track waiting on the other deck into the one on air,
//! now — ZenJ takes the decks and runs the transition its planner makes for
//! the pair (`brain::transition`): on a phrase, bass swapped in one move,
//! as long as the tracks' outro and intro allow.

use serde_json::{json, Value};

use super::{Answer, Dj, Tool};
use crate::brain::run::Ask;

pub struct MixTool;

impl Tool for MixTool {
    const NAME: &'static str = "zenj_mix";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Mix the track loaded on the other deck into the one playing, now: ZenJ takes the decks, plans the transition from both tracks' beat grids, phrases, keys and energy, and plays it on the beat — starting on the playing track's next suitable phrase, the incoming bass swapped in on a phrase. Says which style, where it starts and why. A touch on the decks hands them back at once. Needs a person's yes in this chat first: it makes ZenJ the DJ.",
            "inputSchema": {"type": "object", "properties": {}},
        })
    }
}

pub async fn call(dj: &Dj) -> Answer {
    dj.ask(|reply| Ask::Mix { reply }).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fixture::dj;

    /// **The ask goes to the brain, and its line is the answer.**
    #[tokio::test]
    async fn the_brain_answers_the_mix() {
        let (dj, mut asks) = dj();
        let answering = tokio::spawn(async move {
            if let Some(Ask::Mix { reply }) = asks.recv().await {
                let _ = reply.send("nothing is on air to mix from".into());
            }
        });
        assert_eq!(call(&dj).await, Answer::ok("nothing is on air to mix from"));
        answering.await.unwrap();
    }
}
