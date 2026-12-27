//! The words of the ranked songs with the time each line is sung from, kept in
//! ZenJ's data folder (`lyrics::store`) and never in the repository.

use std::collections::HashMap;
use std::path::Path;

use crate::ascent::studied::Studied;
use crate::ascent::{studied, Ranking};
use crate::library::matching::LENGTH_SLACK_MS;
use crate::lyrics::lrc::{is_sung, parse, Line};
use crate::lyrics::store::{Found, Lyrics, FILE};
use crate::music::Profile;

/// The least a line is sung for, in milliseconds: of lines closer together than
/// this, as some files stamp a verse they did not time, only the last is.
const LINE_LEAST_MS: u32 = 600;

/// By song, as the ranking names it, how long the recording is that the times
/// are of, and its lines.
#[derive(Debug, Default)]
pub struct Words(HashMap<String, (u64, Vec<Line>)>);

/// The lines of `lrc` that are sung at the time they are given.
fn timed(lrc: &str) -> Vec<Line> {
    let mut lines = parse(lrc);
    lines.retain(is_sung);
    let next: Vec<u32> = lines.iter().skip(1).map(|l| l.at_ms).collect();
    let mut next = next.into_iter();
    lines.retain(|l| next.next().is_none_or(|n| n - l.at_ms >= LINE_LEAST_MS));
    lines
}

impl Words {
    /// The words in `data` of the songs studied in `kb`.
    pub fn load(kb: &Path, data: &Path) -> Result<Words, String> {
        let lyrics = Lyrics::load(&data.join(FILE))?;
        let of = |s: Studied| {
            let Some(Found::Timed { lrc, .. }) = lyrics.0.get(s.id.as_ref()?) else {
                return None;
            };
            Some((s.song, (s.length_ms?, timed(lrc))))
        };
        Ok(Words(
            studied::load(kb)?.into_iter().filter_map(of).collect(),
        ))
    }

    /// The lines of `p`, ranked in `r`: those of a recording as long as it;
    /// none when they are not known.
    pub fn of(&self, r: &Ranking, p: &Profile) -> &[Line] {
        let song = r.rank_of(p).and_then(|rank| r.get(rank));
        let kept = song.and_then(|t| self.0.get(&t.song));
        kept.filter(|(ms, _)| ms.abs_diff(p.duration_ms) <= LENGTH_SLACK_MS)
            .map_or(&[], |(_, lines)| lines)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Lines stamped on top of each other are none but the last**; a break
    /// is no line.
    #[test]
    fn lines_on_top_of_each_other_are_the_last_of_them() {
        let l = |at_ms, words: &str| Line {
            at_ms,
            words: words.into(),
        };
        assert_eq!(
            timed("[00:01.00] one\n[00:04.00] two\n[00:04.10] three\n[00:04.20] four\n[00:09.00]\n[00:12.00] five\n"),
            [l(1_000, "one"), l(4_200, "four"), l(12_000, "five")]
        );
    }
}
