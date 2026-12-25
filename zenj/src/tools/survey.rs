//! `zenj_survey`: every playlist of a source read into the inventory
//! (`MidiHands::survey`): each opened by the browse keys and its rows read,
//! the browser busy meanwhile. Or, with `playlist`, that one studied, or with
//! `songs`, those, found by rekordbox's own search of Spotify: each of the
//! songs rekordbox has not analysed loaded in turn until it has
//! (`rekordbox::study`), over hours, until `stop`. Or, with `mirror`, that
//! playlist of Spotify's made again on TIDAL (`rekordbox::mirror`), any
//! `songs` named matched afresh. Answered as it starts;
//! what came of it is an event (`zenj_events`).

use serde_json::{json, Value};

use super::{text, Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::brain::studying::Of;
use crate::deck::browser::Row;
use crate::library::streams::stream_id;
use crate::next::Source;
use crate::rekordbox::mirror::Again;

pub struct SurveyTool;

impl Tool for SurveyTool {
    const NAME: &'static str = "zenj_survey";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Read every playlist of a source in rekordbox's browser on BlackWorld into ZenJ's inventory: both tabs' playlists, each opened by the virtual controller's keys and its rows read, a few seconds each — minutes for a large library, the browser busy meanwhile. With `playlist`, study that one instead: each of its songs rekordbox has not analysed is loaded to deck 2 in turn, about a minute each, until rekordbox has analysed it — hours for a long one, waiting while a deck plays and for a long while when Spotify refuses; `stop` ends it after the song it is on, and asking again goes on where it was. A playlist mirrored on TIDAL is studied there too, before it is played from there. With `songs` in place of a playlist, study those, each found by rekordbox's own search of Spotify and taken only when its very id is among the results. With `mirror`, make that Spotify playlist again on `source`, tidal: each song is searched for there and the same recording, or a longer DJ cut of the same mix, added to the playlist of the same name, which must be there already; about half a minute a song, going on where it was when asked again; `songs` with it are matched afresh, for one mirrored as the wrong version, or as the track its `instead` names. Answers as it starts; zenj_events says when it is done, and zenj_inventory reads what it found.",
            "inputSchema": {"type": "object", "properties": {
                "source": {"type": "string", "enum": ["spotify", "tidal"]},
                "playlist": {"type": "string", "description": "Study this playlist's songs instead of reading every playlist: its name, e.g. NYE Ascent."},
                "songs": {"type": "array", "description": "Study these songs, whatever playlist holds them; with `mirror`, match these afresh.", "items": {"type": "object", "properties": {
                    "id": {"type": "string", "description": "Its Spotify track id."},
                    "artist": {"type": "string", "description": "Its artists, parted by commas."},
                    "title": {"type": "string", "description": "Its title as Spotify has it, its mix with it."},
                    "instead": {"type": "object", "description": "With `mirror`: the track to take in its place, as TIDAL has it.", "properties": {
                        "artist": {"type": "string"},
                        "title": {"type": "string"}
                    }, "required": ["artist", "title"]}
                }, "required": ["id", "artist", "title"]}},
                "mirror": {"type": "string", "description": "Mirror this playlist of Spotify's on TIDAL: its name on both, e.g. NYE Ascent."},
                "stop": {"type": "boolean", "description": "Stop the study or the mirroring under way."}
            }, "required": ["source"]},
        })
    }
}

/// `songs` as the rows a study is of.
fn songs_of(songs: &Value) -> Result<Vec<Row>, String> {
    let row = |s: &Value| {
        let has = |k: &str| s.get(k)?.as_str().filter(|t| !t.is_empty());
        Some(Row {
            title: has("title")?.into(),
            artist: has("artist")?.into(),
            path: format!("spotify:track:{}", has("id")?),
        })
    };
    songs
        .as_array()
        .filter(|a| !a.is_empty())
        .and_then(|a| a.iter().map(row).collect())
        .ok_or_else(|| "`songs` is a list, each with its id, artist and title".into())
}

/// `songs` as the songs a mirroring matches afresh, each `instead` the track
/// to take for it.
fn again_of(songs: &Value) -> Result<Vec<Again>, String> {
    let ids = songs_of(songs)?;
    let given = songs.as_array().into_iter().flatten();
    let one = |(row, s): (Row, &Value)| {
        let instead = match s.get("instead") {
            None => None,
            Some(i) => {
                let has = |k: &str| Some(i.get(k)?.as_str()?.to_string()).filter(|t| !t.is_empty());
                let named = has("artist").zip(has("title"));
                Some(named.ok_or("`instead` is an artist and a title")?)
            }
        };
        let id = stream_id(&row.path).unwrap_or_default().to_string();
        Ok(Again { id, instead })
    };
    ids.into_iter().zip(given).map(one).collect()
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
    if let Ok(playlist) = text(args, "mirror") {
        if source == Source::Spotify {
            return Answer::error("Spotify is what is mirrored: `source` is tidal");
        }
        let playlist = playlist.to_string();
        let again = match args.get("songs").map(again_of) {
            None => Vec::new(),
            Some(Err(e)) => return Answer::error(e),
            Some(Ok(again)) => again,
        };
        let ask = |reply| Ask::Mirror {
            source,
            playlist,
            again,
            reply,
        };
        return dj.ask(ask).await;
    }
    if let Some(songs) = args.get("songs") {
        let of = match (source, songs_of(songs)) {
            (Source::Tidal, _) => return Answer::error("only Spotify's songs are studied"),
            (_, Err(e)) => return Answer::error(e),
            (_, Ok(rows)) => Of::Songs(rows),
        };
        return dj.ask(|reply| Ask::Study { source, of, reply }).await;
    }
    match text(args, "playlist") {
        Ok(playlist) => {
            let of = Of::Playlist(playlist.to_string());
            dj.ask(|reply| Ask::Study { source, of, reply }).await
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

    /// **Songs named are studied by their ids**; one without an id is said.
    #[tokio::test]
    async fn songs_named_are_studied() {
        let (dj, mut rx) = dj();
        let bad = json!({"source": "spotify", "songs": [{"artist": "A", "title": "T"}]});
        assert!(call(&dj, &bad).await.is_error);
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Study { of, reply, .. } => {
                    let row = Row {
                        title: "T".into(),
                        artist: "A".into(),
                        path: "spotify:track:x1".into(),
                    };
                    assert_eq!(of, Of::Songs(vec![row]));
                    reply.send("studying".into()).unwrap();
                }
                _ => panic!(),
            }
        });
        let songs = json!([{"id": "x1", "artist": "A", "title": "T"}]);
        let ask = json!({"source": "spotify", "songs": songs});
        assert_eq!(call(&dj, &ask).await, Answer::ok("studying"));
        brain.await.unwrap();
    }

    /// **A playlist named is studied, on either service, and a study is**
    /// **stopped.**
    #[tokio::test]
    async fn a_playlist_is_studied_until_stopped() {
        let (dj, mut rx) = dj();
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Study { source, of, reply } => {
                    assert_eq!(
                        (source, of),
                        (Source::Tidal, Of::Playlist("NYE Ascent".into()))
                    );
                    reply.send("studying".into()).unwrap();
                }
                _ => panic!(),
            }
            match rx.recv().await.unwrap() {
                Ask::StudyStop { reply } => reply.send("stopping".into()).unwrap(),
                _ => panic!(),
            }
        });
        let study = json!({"source": "tidal", "playlist": "NYE Ascent"});
        assert_eq!(call(&dj, &study).await, Answer::ok("studying"));
        let stop = json!({"source": "spotify", "stop": true});
        assert_eq!(call(&dj, &stop).await, Answer::ok("stopping"));
        brain.await.unwrap();
    }

    /// **A playlist is mirrored on TIDAL, never on Spotify**, the songs named
    /// matched afresh.
    #[tokio::test]
    async fn a_playlist_is_mirrored_on_tidal() {
        let (dj, mut rx) = dj();
        let back = json!({"source": "spotify", "mirror": "NYE Ascent"});
        assert!(call(&dj, &back).await.is_error);
        let brain = tokio::spawn(async move {
            match rx.recv().await.unwrap() {
                Ask::Mirror {
                    source,
                    playlist,
                    again,
                    reply,
                } => {
                    assert_eq!((source, playlist.as_str()), (Source::Tidal, "NYE Ascent"));
                    let of = |id: &str, instead| Again {
                        id: id.into(),
                        instead,
                    };
                    let named = ("A".to_string(), "T (Club Mix)".to_string());
                    assert_eq!(again, [of("x1", None), of("x2", Some(named))]);
                    reply.send("mirroring".into()).unwrap();
                }
                _ => panic!(),
            }
        });
        let half = json!([{"id": "x2", "artist": "A", "title": "T", "instead": {"title": "U"}}]);
        let ask = json!({"source": "tidal", "mirror": "NYE Ascent", "songs": half});
        assert!(call(&dj, &ask).await.is_error);
        let songs = json!([
            {"id": "x1", "artist": "A", "title": "T"},
            {"id": "x2", "artist": "A", "title": "T",
             "instead": {"artist": "A", "title": "T (Club Mix)"}},
        ]);
        let ask = json!({"source": "tidal", "mirror": "NYE Ascent", "songs": songs});
        assert_eq!(call(&dj, &ask).await, Answer::ok("mirroring"));
        brain.await.unwrap();
    }
}
