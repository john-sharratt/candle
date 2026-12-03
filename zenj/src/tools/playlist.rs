//! `zenj_playlist`: a playlist played through, strictly as listed
//! (`brain::play_through`) — each row loaded to the deck not on air while the
//! one before plays, and mixed in at its outro — in place of the night's
//! choosing, until it is let go; after its last row the decks stay quiet.
//! It makes ZenJ the DJ,
//! so it needs a person's yes in the chat first (§6.3), which the caller
//! states with `confirmed`; letting go needs none. Over the 30 ms rule:
//! it answers once the playlist's rows are read, a few seconds.

use serde_json::{json, Value};

use super::{text, Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::rekordbox::scenario::target::parse;

pub struct PlaylistTool;

impl Tool for PlaylistTool {
    const NAME: &'static str = "zenj_playlist";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Play a playlist through, strictly in its listed order, in place of ZenJ choosing: from row `from` (0 the first), each row is loaded through rekordbox's browser to the deck not on air while the one before plays, and mixed in at that track's outro; the set ends with the last row, and the decks stay quiet until `stop`. Starts by mixing out of whatever is on air; with nothing on air, the first row is loaded to deck 1 and started. A row that will not load twice is passed over and said. It makes ZenJ the DJ: set `confirmed` only once a person at the party has said yes in this chat. `stop` lets the playlist go, and the night chooses again. Answers once the rows are read.",
            "inputSchema": {"type": "object", "properties": {
                "playlist": {"type": "string", "description": "Source/playlist, e.g. Spotify/NYE 2027."},
                "from": {"type": "integer", "minimum": 0, "description": "The row to start from, 0 the first; 0 when not given."},
                "confirmed": {"type": "boolean", "description": "A person at the party said yes to this, in this chat."},
                "stop": {"type": "boolean", "description": "Let the playlist being played through go."}
            }},
        })
    }
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    if args.get("stop").and_then(Value::as_bool).unwrap_or(false) {
        return dj.ask(|reply| Ask::PlaylistStop { reply }).await;
    }
    let named = match text(args, "playlist") {
        Ok(p) => p,
        Err(a) => return a,
    };
    let from = match args.get("from") {
        None => 0,
        Some(v) => match v.as_u64() {
            Some(n) => n as usize,
            None => return Answer::error("`from` is a row number, 0 the first"),
        },
    };
    let Ok(at) = parse(&format!("{named}/#{from}")) else {
        return Answer::error(format!(
            "{named:?}: a playlist is <source>/<playlist>, e.g. Spotify/NYE 2027"
        ));
    };
    if !args
        .get("confirmed")
        .and_then(Value::as_bool)
        .unwrap_or(false)
    {
        return Answer::error(
            "playing a playlist through makes ZenJ the DJ: a person at the party must say yes first; ask them, then call again with confirmed",
        );
    }
    dj.ask(|reply| Ask::Playlist {
        source: at.source,
        playlist: at.playlist,
        from,
        reply,
    })
    .await
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next::Source;
    use crate::tools::fixture::dj;

    /// **A playlist is asked of the brain only with a person's yes**, by
    /// its source and name, a `/` in the name kept; one not named so is
    /// refused, and letting go needs no yes.
    #[tokio::test]
    async fn a_playlist_is_played_through_with_a_yes() {
        let (dj, mut rx) = dj();
        let refused = call(&dj, &json!({"playlist": "Spotify/NYE 2027"})).await;
        assert!(
            refused.is_error
                && refused
                    .text
                    .starts_with("playing a playlist through makes ZenJ")
        );
        assert_eq!(
            call(&dj, &json!({"playlist": "NYE 2027", "confirmed": true})).await,
            Answer::error("\"NYE 2027\": a playlist is <source>/<playlist>, e.g. Spotify/NYE 2027")
        );
        assert!(
            call(
                &dj,
                &json!({"playlist": "Spotify/X", "from": -1, "confirmed": true})
            )
            .await
            .is_error
        );
        assert!(call(&dj, &json!({})).await.is_error);
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Playlist {
                    source,
                    playlist,
                    from,
                    reply,
                } => {
                    assert_eq!(
                        (source, playlist.as_str(), from),
                        (Source::Spotify, "Dance / EDM", 3)
                    );
                    reply.send("playing".into()).unwrap();
                }
                _ => panic!(),
            }
            match rx.recv().await.unwrap() {
                Ask::PlaylistStop { reply } => reply.send("let go".into()).unwrap(),
                _ => panic!(),
            }
        });
        assert_eq!(
            call(
                &dj,
                &json!({"playlist": "spotify/Dance / EDM", "from": 3, "confirmed": true})
            )
            .await,
            Answer::ok("playing")
        );
        assert_eq!(
            call(&dj, &json!({"stop": true})).await,
            Answer::ok("let go")
        );
        brain.await.unwrap();
    }
}
