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
    let titled = |l: &Listed| {
        let mut artists = l.row.artist.split(", ");
        let rank = artists.find_map(|a| ranking.rank_titled(a, &l.row.title))?;
        ranking.get(rank).map(|r| r.song.as_str())
    };
    let mut met: HashMap<String, &str> = HashMap::new();
    for s in studied.iter() {
        if let Some((id, _)) = s.id.as_deref().and_then(|id| by_id.get_key_value(id)) {
            met.insert(s.song.clone(), id);
        }
    }
    let mut left: Vec<(&str, &Listed)> = rows
        .iter()
        .filter_map(|l| Some((stream_id(&l.row.path)?, l)))
        .filter(|(id, _)| !met.values().any(|m| m == id))
        .collect();
    left.retain(
        |(id, l)| match titled(l).filter(|song| !met.contains_key(*song)) {
            Some(song) => met.insert(song.into(), id).is_some(),
            None => true,
        },
    );
    // What is left is another mix than the ranking writes: the first mix of
    // its song still without a row takes it.
    left.retain(|(id, l)| {
        let song = l
            .row
            .artist
            .split(", ")
            .flat_map(|a| ranking.mixes(a, &l.row.title))
            .find(|r| !met.contains_key(&r.song));
        match song {
            Some(r) => met.insert(r.song.clone(), id).is_some(),
            None => true,
        }
    });
    for s in studied {
        if let Some(id) = met.get(&s.song) {
            s.id = Some(id.to_string());
            s.listed_bpm = by_id[id].bpm.or(s.listed_bpm);
        }
    }
    left.iter()
        .map(|(_, l)| format!("{} – {}", l.row.artist, l.row.title))
        .collect()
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
            length_ms: 0,
            bpm: Some(bpm),
        }
    }

    /// **A song ranked in two mixes takes two rows**: each mix the row that
    /// names it, whichever is listed first, and the other row goes to the mix
    /// still without one.
    #[test]
    fn two_mixes_of_a_song_take_a_row_each() {
        let r = nye();
        let mut all = ranked(&r, Vec::new());
        let gogh = "Silence - Niels van Gogh vs Thomas Gold Remix [Radio Edit]";
        let sunrise = "Silence - (Dj Tiësto's in Search of Sunrise Edit)";
        let rows = [
            row("sunrise", "Delerium, Sarah McLachlan", sunrise, 130.0),
            row("gogh", "Delerium, Sarah McLachlan", gogh, 128.0),
        ];
        assert!(take_rows(&mut all, &r, &rows).is_empty());
        assert_eq!(all[287].id.as_deref(), Some("gogh"));
        assert_eq!(all[407].id.as_deref(), Some("sunrise"));
        assert_eq!(all[407].song, "Delerium – Silence");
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
