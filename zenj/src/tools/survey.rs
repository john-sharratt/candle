//! `zenj_survey`: every playlist of a source read into the inventory
//! (`MidiHands::survey`): each opened by the browse keys and its rows read,
//! the browser busy meanwhile. Answered as it starts; what came of it is an
//! event (`zenj_events`).

use serde_json::{json, Value};

use super::{text, Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::next::Source;

pub struct SurveyTool;

impl Tool for SurveyTool {
    const NAME: &'static str = "zenj_survey";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Read every playlist of a source in rekordbox's browser on BlackWorld into ZenJ's inventory: both tabs' playlists, each opened by the virtual controller's keys and its rows read, a few seconds each — minutes for a large library, the browser busy meanwhile. Answers as it starts; zenj_events says when it is done, and zenj_inventory reads what it found.",
            "inputSchema": {"type": "object", "properties": {
                "source": {"type": "string", "enum": ["spotify", "tidal"]}
            }, "required": ["source"]},
        })
    }
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let source = match text(args, "source").map(str::to_lowercase).as_deref() {
        Ok("spotify") => Source::Spotify,
        Ok("tidal") => Source::Tidal,
        Ok(_) => return Answer::error("`source` is spotify or tidal"),
        Err(a) => return a.clone(),
    };
    dj.ask(|reply| Ask::Survey { source, reply }).await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::tools::fixture::dj;

    /// **A survey of the source named is asked of the brain**; another
    /// source is refused.
    #[tokio::test]
    async fn a_survey_is_asked_of_the_brain() {
        let (dj, mut rx) = dj();
        assert!(call(&dj, &json!({"source": "apple"})).await.is_error);
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Survey { source, reply } => {
                    assert_eq!(source, Source::Tidal);
                    reply.send("surveying".into()).unwrap();
                }
                _ => panic!(),
            }
        });
        assert_eq!(
            call(&dj, &json!({"source": "TIDAL"})).await,
            Answer::ok("surveying")
        );
        brain.await.unwrap();
    }
}
