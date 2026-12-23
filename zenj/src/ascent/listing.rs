//! The ranked songs met with the rows of their playlist as rekordbox lists it
//! (`deck::listed`): each takes the tempo its row shows, and the id. Spotify
//! gives rekordbox another id than its Web API for some recordings, and the
//! row's is the one the song is streamed and analysed under, so a song whose
//! own id no row has takes that of the row of its name.

use std::collections::HashMap;

use super::ranking::Ranking;
use super::studied::Studied;
use crate::deck::listed::Listed;
use crate::library::streams::stream_id;

/// Each of `studied`, `ranking`'s songs, given its row's tempo and id. The
/// Spotify rows that are no ranked song's, as `artist – title`.
pub fn take_rows(studied: &mut [Studied], ranking: &Ranking, rows: &[Listed]) -> Vec<String> {
    let by_id: HashMap<&str, &Listed> = rows
        .iter()
        .filter_map(|l| Some((stream_id(&l.row.path)?, l)))
        .collect();
    let named = |l: &Listed| {
        let rank = l
            .row
            .artist
            .split(", ")
            .find_map(|a| ranking.rank_named(a, &l.row.title))?;
        ranking.get(rank).map(|r| r.song.as_str())
    };
    let mut met: HashMap<String, &str> = HashMap::new();
    for s in studied.iter() {
        if let Some((id, _)) = s.id.as_deref().and_then(|id| by_id.get_key_value(id)) {
            met.insert(s.song.clone(), id);
        }
    }
    let mut strays = Vec::new();
    for l in rows {
        let Some(id) = stream_id(&l.row.path) else {
            continue;
        };
        if met.values().any(|m| *m == id) {
            continue;
        }
        match named(l).filter(|song| !met.contains_key(*song)) {
            Some(song) => {
                met.insert(song.into(), id);
            }
            None => strays.push(format!("{} – {}", l.row.artist, l.row.title)),
        }
    }
    for s in studied {
        if let Some(id) = met.get(&s.song) {
            s.id = Some(id.to_string());
            s.listed_bpm = by_id[id].bpm.or(s.listed_bpm);
        }
    }
    strays
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;
    use crate::ascent::studied::ranked;
    use crate::deck::browser::Row;

    fn row(id: &str, artist: &str, title: &str, bpm: f32) -> Listed {
        Listed {
            row: Row {
                title: title.into(),
                artist: artist.into(),
                path: format!("spotify:track:{id}"),
            },
            bpm: Some(bpm),
        }
    }

    /// **A song is its id's row, else the row of its name, whose id it
    /// takes**; a song already met keeps its own row, and a row that is no
    /// ranked song's is named.
    #[test]
    fn a_song_takes_its_rows_tempo_and_id() {
        let r = nye();
        let mut all = ranked(&r, Vec::new());
        let at = |all: &[Studied], song: &str| all.iter().position(|s| s.song == song).unwrap();
        let (fast, eyes) = (
            at(&all, "Tracy Chapman – Fast Car"),
            at(&all, "Billie Eilish – ocean eyes"),
        );
        all[fast].id = Some("car".into());
        all[eyes].id = Some("web".into());
        let rows = [
            row("live", "Tracy Chapman", "Fast Car (Live)", 99.0),
            row("car", "Tracy Chapman", "Fast Car", 104.0),
            row("eyes", "Billie Eilish", "ocean eyes", 86.0),
        ];
        assert_eq!(
            take_rows(&mut all, &r, &rows),
            ["Tracy Chapman – Fast Car (Live)"]
        );
        let got = |i: usize| (all[i].id.as_deref(), all[i].listed_bpm);
        assert_eq!(got(fast), (Some("car"), Some(104.0)));
        assert_eq!(got(eyes), (Some("eyes"), Some(86.0)));
        assert_eq!(all.iter().filter(|s| s.listed_bpm.is_some()).count(), 2);
    }
}
