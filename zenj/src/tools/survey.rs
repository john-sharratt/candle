//! `zenj_survey`: every playlist of a source read into the inventory
//! (`MidiHands::survey`): each opened by the browse keys and its rows read,
//! the browser busy meanwhile. Or, with `playlist`, that one studied: each of
//! its songs rekordbox has not analysed loaded in turn until it has
//! (`rekordbox::study`), over hours, until `stop`. Answered as it starts;
//! what came of it is an event (`zenj_events`).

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
            "description": "Read every playlist of a source in rekordbox's browser on BlackWorld into ZenJ's inventory: both tabs' playlists, each opened by the virtual controller's keys and its rows read, a few seconds each — minutes for a large library, the browser busy meanwhile. With `playlist`, study that one instead: each of its songs rekordbox has not analysed is loaded to deck 2 in turn, about a minute each, until rekordbox has analysed it — hours for a long one, waiting while a deck plays and for a long while when Spotify refuses; `stop` ends it after the song it is on, and asking again goes on where it was. Answers as it starts; zenj_events says when it is done, and zenj_inventory reads what it found.",
            "inputSchema": {"type": "object", "properties": {
                "source": {"type": "string", "enum": ["spotify", "tidal"]},
                "playlist": {"type": "string", "description": "Study this playlist's songs instead of reading every playlist: its name, e.g. NYE Ascent."},
                "stop": {"type": "boolean", "description": "Stop the study under way."}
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
    if args.get("stop").and_then(Value::as_bool) == Some(true) {
        return dj.ask(|reply| Ask::StudyStop { reply }).await;
    }
    match text(args, "playlist") {
        // Only a Spotify stream's analysis is found by its id.
        Ok(_) if source == Source::Tidal => Answer::error("only a Spotify playlist is studied"),
        Ok(playlist) => {
            let playlist = playlist.to_string();
            dj.ask(|reply| Ask::Study {
                source,
                playlist,
                reply,
            })
            .await
        }
        Err(_) => dj.ask(|reply| Ask::Survey { source, reply }).await,
    }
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

    /// **A playlist named is studied, and a study is stopped**; TIDAL's are
    /// not studied.
    #[tokio::test]
    async fn a_playlist_is_studied_until_stopped() {
        let (dj, mut rx) = dj();
        let tidal = json!({"source": "tidal", "playlist": "NYE"});
        assert!(call(&dj, &tidal).await.is_error);
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Study {
                    playlist, reply, ..
                } => {
                    assert_eq!(playlist, "NYE Ascent");
                    reply.send("studying".into()).unwrap();
                }
                _ => panic!(),
            }
            match rx.recv().await.unwrap() {
                Ask::StudyStop { reply } => reply.send("stopping".into()).unwrap(),
                _ => panic!(),
            }
        });
        let study = json!({"source": "spotify", "playlist": "NYE Ascent"});
        assert_eq!(call(&dj, &study).await, Answer::ok("studying"));
        let stop = json!({"source": "spotify", "stop": true});
        assert_eq!(call(&dj, &stop).await, Answer::ok("stopping"));
        brain.await.unwrap();
    }
}
