//! What the house will do for a ranked song, for a person to read before it
//! plays: the plan the lights make of it (`effector_bridge::show::looks`),
//! from the knowledge base alone, at the song's own tempo.

use effector_bridge::show::arrange::plan;
use effector_bridge::show::looks::table::table;

use super::feed::map;
use crate::ascent::studied::Studied;
use crate::ascent::Ranking;
use crate::library::ranked::studied_profile;
use crate::music::feel::genre;

/// The plan of every song of `ranking` whose name has all of `words`, each
/// under its name; or why it has none.
pub fn planned(ranking: &Ranking, songs: &[Studied], words: &[String]) -> Vec<String> {
    let words: Vec<String> = words.iter().map(|w| w.to_lowercase()).collect();
    let named = |s: &Studied| {
        let song = s.song.to_lowercase();
        words.iter().all(|w| song.contains(w))
    };
    songs
        .iter()
        .zip(ranking.tracks())
        .filter(|(s, _)| named(s))
        .map(|(s, r)| {
            let Some(p) = studied_profile(s, r) else {
                return format!("## {}\nnot analysed", s.song);
            };
            let (bpm, first) = (f64::from(p.grid.bpm), p.grid.first_beat_ms);
            let song = map(&p, bpm, first);
            let of = genre(&p).unwrap_or("no genre");
            match plan(&song) {
                Ok(slices) => format!(
                    "## {}\n{bpm:.1} BPM, {of}, energy {}\n\n{}",
                    s.song,
                    p.energy,
                    table(&slices, bpm, first)
                ),
                Err(e) => format!("## {}\n{e}", s.song),
            }
        })
        .collect()
}
