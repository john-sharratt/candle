//! `zenj_load`: a song loaded to a deck through rekordbox's browser, by
//! where it is — a target, `Spotify/NYE 2027/Rihanna` — or by words of it,
//! found in the inventory (`rekordbox::scenario::inventory`), or the row
//! selected in the list rekordbox shows, which is how a file of rekordbox's
//! own collection is loaded. The brain
//! has the MIDI hands do it, steered by rekordbox's memory, and answers once
//! the deck shows it; a deck that plays is never loaded. Over the 30 ms
//! rule: a load takes the seconds a playlist takes to fetch.

use serde_json::{json, Value};

use super::{Answer, Dj, Tool};
use crate::brain::run::Ask;
use crate::rekordbox::scenario::inventory::{Found, Inventory};
use crate::rekordbox::scenario::target::{parse, Target, Wanted};

/// Targets named when words find more than one song.
const NAMED: usize = 5;

pub struct LoadTool;

impl Tool for LoadTool {
    const NAME: &'static str = "zenj_load";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Load a song onto deck 1 or 2 through rekordbox's browser on BlackWorld, by the virtual controller's keys steered by rekordbox's memory: `target` names where it is — Source/playlist/song, the song its title, words one row alone holds, or #n the row n from 0, e.g. Spotify/NYE 2027/Rihanna — or `song` gives words of its artist and title, found in what zenj_inventory holds; or `selected` loads the row selected in the list rekordbox shows, for a file of its own collection. Answers once the deck shows it, a few seconds; a deck that is playing is refused.",
            "inputSchema": {"type": "object", "properties": {
                "target": {"type": "string", "description": "Source/playlist/song: Spotify or TIDAL, a playlist's name, and its title, words, or #n."},
                "song": {"type": "string", "description": "Instead of a target: words of the song's artist and title, as zenj_inventory finds them."},
                "selected": {"type": "boolean", "description": "Instead of a target: the row selected in the list rekordbox shows."},
                "deck": {"type": "integer", "enum": [1, 2]}
            }, "required": ["deck"]},
        })
    }
}

/// The target `song`'s words find in `inv`: the one song they find, from
/// the first playlist that holds it; else why not, naming what they find.
pub fn target_of(inv: &Inventory, song: &str) -> Result<Target, String> {
    let all = inv.find(song);
    let first = all
        .first()
        .ok_or_else(|| format!("no playlist read holds \"{song}\": zenj_survey reads them"))?;
    let same = |f: &Found| f.row.title == first.row.title && f.row.artist == first.row.artist;
    if all.iter().all(same) {
        return Ok(first.target.clone());
    }
    let named: Vec<String> = all
        .iter()
        .take(NAMED)
        .map(|f| format!("{} ({} — {})", f.target, f.row.artist, f.row.title))
        .collect();
    Err(format!(
        "\"{song}\" finds {} rows of more than one song: {}; name a target",
        all.len(),
        named.join("; ")
    ))
}

pub async fn call(dj: &Dj, args: &Value) -> Answer {
    let deck = match args.get("deck").and_then(Value::as_u64) {
        Some(d @ 1..=2) => d as u8,
        _ => return Answer::error("`deck` is 1 or 2"),
    };
    let named = |k: &str| {
        args.get(k)
            .and_then(Value::as_str)
            .map(str::trim)
            .filter(|s| !s.is_empty())
    };
    let selected = args.get("selected").and_then(Value::as_bool) == Some(true);
    let wanted = match (named("target"), named("song")) {
        (Some(t), _) => parse(t).map(Wanted::At),
        (None, Some(s)) => {
            let inv = dj.inventory.lock().unwrap_or_else(|e| e.into_inner());
            target_of(&inv, s).map(Wanted::At)
        }
        (None, None) if selected => Ok(Wanted::Selected),
        (None, None) => Err("`target`, `song` or `selected` is required".into()),
    };
    match wanted {
        Ok(wanted) => {
            dj.ask(|reply| Ask::Load {
                wanted,
                deck,
                reply,
            })
            .await
        }
        Err(e) => Answer::error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::next::Source;
    use crate::rekordbox::scenario::fake_keys::row;
    use crate::tools::fixture::dj;

    /// **A song's words are its target when they find one song**, from the
    /// first playlist holding it; more songs are named back.
    #[test]
    fn words_find_one_song() {
        let mut inv = Inventory::default();
        inv.read(
            Source::Spotify,
            "NYE 2027",
            vec![row("The Pact", "Anyma"), row("Voices", "Anyma")],
            1,
        );
        inv.read(Source::Tidal, "NYE Next", vec![row("The Pact", "Anyma")], 1);
        assert_eq!(
            target_of(&inv, "pact").map(|t| t.to_string()),
            Ok("Spotify/NYE 2027/The Pact".into())
        );
        let e = target_of(&inv, "anyma").unwrap_err();
        assert!(
            e.starts_with("\"anyma\" finds 3 rows of more than one song: "),
            "{e}"
        );
        assert_eq!(
            target_of(&inv, "adele"),
            Err("no playlist read holds \"adele\": zenj_survey reads them".into())
        );
    }

    /// **A target is sent to the brain, and its answer given**; a deck
    /// other than 1 or 2, or no song named in any way, is refused.
    #[tokio::test]
    async fn a_load_is_asked_of_the_brain() {
        let (dj, mut rx) = dj();
        assert!(
            call(&dj, &json!({"deck": 3, "target": "Spotify/X/#0"}))
                .await
                .is_error
        );
        assert!(call(&dj, &json!({"deck": 1})).await.is_error);
        assert!(
            call(&dj, &json!({"deck": 1, "target": "Spotify/X"}))
                .await
                .is_error
        );
        let brain = tokio::spawn(async move {
            for want in [("Spotify/NYE 2027/#5", 2), ("the row selected", 1)] {
                match rx.recv().await.unwrap() {
                    Ask::Load {
                        wanted,
                        deck,
                        reply,
                    } => {
                        assert_eq!((wanted.to_string().as_str(), deck), want);
                        reply.send("loaded".into()).unwrap();
                    }
                    _ => panic!(),
                }
            }
        });
        assert_eq!(
            call(&dj, &json!({"deck": 2, "target": "spotify/NYE 2027/#5"})).await,
            Answer::ok("loaded")
        );
        assert_eq!(
            call(&dj, &json!({"deck": 1, "selected": true})).await,
            Answer::ok("loaded")
        );
        brain.await.unwrap();
    }
}
