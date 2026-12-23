//! What was added to a person's playlists since a day, as `zenj library
//! recent` prints it: each playlist with songs added since, the one added to
//! last first, and each song with when it was added and who by. Spotify keeps
//! no date for a playlist itself, only for each song in it. It reads pages of
//! playlists and their items, and searches for nothing.

use std::collections::BTreeMap;

use super::api::{Item, Playlist, Spotify};

/// A playlist and its items.
pub type Held = (Playlist, Vec<Item>);

/// What the person's playlists hold.
pub struct Read {
    pub held: Vec<Held>,
    /// The playlists Spotify gives no items of to a development-mode app:
    /// other people's that are not collaborative.
    pub refused: Vec<Playlist>,
}

/// Every playlist in `spotify`'s person's library, with the items of those
/// it may read.
pub async fn read(spotify: &Spotify) -> Result<Read, String> {
    let me = spotify.me().await?;
    let (own, refused): (Vec<_>, Vec<_>) = spotify
        .playlists()
        .await?
        .into_iter()
        .partition(|p| p.readable_by(&me.id));
    let mut held = Vec::new();
    for p in own {
        let items = spotify.items(&p.id).await?;
        held.push((p, items));
    }
    Ok(Read { held, refused })
}

/// The lines for what was added at or after `since`, a date or a time as
/// Spotify writes it (`2026-12-05`, `2026-12-05T09:00:00Z`). Each playlist is
/// `# <name>\t<id>\t<owner>\t<songs added since>` followed by those songs,
/// newest first: when, who by, artists and title, tab-separated. After them,
/// each playlist that could not be read is `! <name>\t<id>\t<owner>`.
pub fn lines(read: &Read, since: &str) -> Vec<String> {
    let names = names(read);
    let mut lists: Vec<(&str, &Playlist, Vec<&Item>)> = Vec::new();
    for (p, items) in &read.held {
        let mut added: Vec<&Item> = items.iter().filter(|i| at(i) >= since).collect();
        added.sort_by(|a, b| at(b).cmp(at(a)));
        if let Some(newest) = added.first() {
            lists.push((at(newest), p, added));
        }
    }
    lists.sort_by(|a, b| b.0.cmp(a.0));
    let mut out = Vec::new();
    for (_, p, added) in lists {
        out.push(format!(
            "# {}\t{}\t{}\t{}",
            p.name,
            p.id,
            owner(p),
            added.len()
        ));
        for i in added {
            let by = i.added_by.as_ref().map_or("", |u| u.id.as_str());
            let (artists, title) = i.track.as_ref().map_or_else(Default::default, |t| {
                let artists: Vec<&str> = t.artists.iter().map(|a| a.name.as_str()).collect();
                (artists.join(", "), t.name.as_str())
            });
            out.push(format!(
                "{}\t{}\t{artists}\t{title}",
                at(i),
                names.get(by).copied().unwrap_or(by)
            ));
        }
    }
    out.extend(
        read.refused
            .iter()
            .map(|p| format!("! {}\t{}\t{}", p.name, p.id, owner(p))),
    );
    out
}

/// When an item was added; empty, before every date, when Spotify does not
/// say.
fn at(item: &Item) -> &str {
    item.added_at.as_deref().unwrap_or("")
}

/// A playlist's owner by display name, or by id when they have none.
fn owner(p: &Playlist) -> &str {
    p.owner
        .as_ref()
        .map_or("", |o| o.display_name.as_deref().unwrap_or(&o.id))
}

/// Display names by user id, from the playlists' owners: an item's adder
/// comes with an id alone.
fn names(read: &Read) -> BTreeMap<&str, &str> {
    read.held
        .iter()
        .map(|(p, _)| p)
        .chain(&read.refused)
        .filter_map(|p| p.owner.as_ref())
        .filter_map(|o| Some((o.id.as_str(), o.display_name.as_deref()?)))
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn playlist(id: &str, name: &str, owner: &str, shown: &str) -> Playlist {
        serde_json::from_value(serde_json::json!({
            "id": id, "name": name, "snapshot_id": "s",
            "owner": {"id": owner, "display_name": shown}
        }))
        .unwrap()
    }

    fn item(at: Option<&str>, by: &str, artist: &str, title: &str) -> Item {
        serde_json::from_value(serde_json::json!({
            "added_at": at, "added_by": {"id": by},
            "item": {"id": "T", "name": title, "artists": [{"name": artist}]}
        }))
        .unwrap()
    }

    /// **Songs added since the day are listed newest first under their
    /// playlist, the playlist added to last leading**, each adder by name
    /// where a playlist's owner gives it; one added to only before is left
    /// out, an undated song too, and a playlist not read is named at the end.
    #[test]
    fn the_playlist_added_to_last_leads() {
        let read = Read {
            held: vec![
                (
                    playlist("P1", "Old", "u1", "John"),
                    vec![item(Some("2024-01-01T00:00:00Z"), "u1", "ABBA", "Waterloo")],
                ),
                (
                    playlist("P2", "NYE 2027", "u1", "John"),
                    vec![
                        item(Some("2026-12-05T01:00:00Z"), "u1", "Avicii", "Levels"),
                        item(None, "u1", "Lost", "Undated"),
                    ],
                ),
                (
                    playlist("P3", "Party", "u2", "Yen"),
                    vec![
                        item(Some("2026-12-20T01:00:00Z"), "u2", "ABBA", "Dancing Queen"),
                        item(Some("2026-12-21T01:00:00Z"), "u3", "Cher", "Believe"),
                    ],
                ),
            ],
            refused: vec![playlist("P4", "Yen 2019", "u2", "Yen")],
        };
        assert_eq!(
            lines(&read, "2026-12-05"),
            [
                "# Party\tP3\tYen\t2",
                "2026-12-21T01:00:00Z\tu3\tCher\tBelieve",
                "2026-12-20T01:00:00Z\tYen\tABBA\tDancing Queen",
                "# NYE 2027\tP2\tJohn\t1",
                "2026-12-05T01:00:00Z\tJohn\tAvicii\tLevels",
                "! Yen 2019\tP4\tYen",
            ]
        );
    }
}
