//! A song's timed words carried from one edit of it to another. LRCLIB has a
//! radio edit's words and often not its extended mix's, or has them under the
//! mix's length with the edit's times. The two are one recording cut
//! differently, so each bar of the edit is found in the mix by how loud its
//! bands are ([`along`]), and each line is sung as far into the bar it is
//! found in as it was into its own ([`carried`]). What comes of it is kept
//! only when the voice rekordbox heard in the mix bears it out
//! (`ascent::agree`).

use super::lrc::{parse, sung, written, Line};
use super::store::{Found, Lyrics};
use crate::ascent::agree::better;
use crate::ascent::measured::{Measured, BAR};
use crate::ascent::studied::Studied;
use crate::library::matching::LENGTH_SLACK_MS;

/// The most two bars can be apart: past it they are simply not the same.
const APART: u32 = 120;
/// What going on from any other bar than the next costs: less than one bar
/// not the same, so a cut is followed, and more than bars nearly the same
/// differ by, so nothing else is.
const CUT: u32 = 60;

fn apart(a: &[u8; 4], b: &[u8; 4]) -> u32 {
    let sum: u32 = a
        .iter()
        .zip(b)
        .map(|(a, b)| u32::from(a.abs_diff(*b)))
        .sum();
    sum.min(APART)
}

/// The bar of `to` each bar of `from` is found in: in order but for the cuts,
/// the way that leaves the bars least apart.
fn along(from: &[[u8; 4]], to: &[[u8; 4]]) -> Vec<usize> {
    if from.is_empty() || to.is_empty() {
        return Vec::new();
    }
    let mut cost: Vec<u32> = to.iter().map(|t| apart(&from[0], t)).collect();
    let mut came: Vec<Vec<usize>> = vec![Vec::new()];
    for bar in &from[1..] {
        let mut now = Vec::with_capacity(to.len());
        let mut by = Vec::with_capacity(to.len());
        // The cheapest bar before this one, and the cost of ending there.
        let mut cheapest: Option<(u32, usize)> = None;
        for (j, t) in to.iter().enumerate() {
            if j > 0 && cheapest.is_none_or(|(c, _)| cost[j - 1] < c) {
                cheapest = Some((cost[j - 1], j - 1));
            }
            let on = j.checked_sub(1).map(|p| (cost[p], p));
            let cut = cheapest.map(|(c, p)| (c + CUT, p));
            // Nothing is before the first bar: it is reached at the cost of a
            // bar not the same, and never from a later one.
            let (c, p) = on
                .into_iter()
                .chain(cut)
                .min()
                .unwrap_or((cost[0] + APART, 0));
            now.push(c + apart(bar, t));
            by.push(p);
        }
        cost = now;
        came.push(by);
    }
    let mut at = (0..to.len()).min_by_key(|j| cost[*j]).unwrap_or(0);
    let mut out = vec![0; from.len()];
    for i in (0..from.len()).rev() {
        out[i] = at;
        if i > 0 {
            at = came[i][at];
        }
    }
    out
}

/// How long a bar of `m` lasts, in milliseconds.
fn bar_ms(m: &Measured) -> f64 {
    BAR as f64 * 60_000.0 / f64::from(m.bpm)
}

/// `lines`, sung in `from`, as they are sung in `to`; those past its last
/// bar are let go.
pub fn carried(lines: &[Line], from: &Measured, to: &Measured) -> Vec<Line> {
    let bars = along(&from.levels.bars(), &to.levels.bars());
    let mut out: Vec<Line> = lines
        .iter()
        .filter_map(|l| {
            let at = (f64::from(l.at_ms) - from.first_beat_ms) / bar_ms(from);
            // What is sung before the first bar leads into it.
            let bar = at.max(0.0) as usize;
            let found = *bars.get(bar)? as f64 + (at - bar as f64);
            let ms = to.first_beat_ms + found * bar_ms(to);
            Some(Line {
                at_ms: ms.round().max(0.0) as u32,
                words: l.words.clone(),
            })
        })
        .collect();
    out.sort_by_key(|l| l.at_ms);
    out
}

/// Each of `studied` that `was` had as another edit, given that edit's words
/// from `kept` where the voice heard bears them out better than what it has;
/// they are kept as its own. The songs given them.
pub fn carry_over(studied: &mut [Studied], was: &[Studied], kept: &mut Lyrics) -> Vec<String> {
    let mut out = Vec::new();
    for s in studied {
        let (Some(id), Some(to), Some(length)) = (&s.id, &s.analysis, s.length_ms) else {
            continue;
        };
        let found = was.iter().filter(|w| w.song == s.song).find_map(|w| {
            let from = w.analysis.as_ref()?;
            if w.length_ms?.abs_diff(length) <= LENGTH_SLACK_MS {
                return None;
            }
            let Some(Found::Timed { entry, lrc }) = kept.0.get(w.id.as_ref()?) else {
                return None;
            };
            let lines = carried(&parse(lrc), from, to);
            let has = s.vocals.as_ref().map_or(&[][..], |v| &v.sung);
            better(&sung(&lines), has, to.sung.as_deref()?).then(|| Found::Timed {
                entry: *entry,
                lrc: written(&lines),
            })
        });
        if let Some(found) = found {
            kept.0.insert(id.clone(), found.clone());
            s.hear(&found);
            out.push(s.song.clone());
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::studied::Words;

    /// Bars told apart by one number each.
    fn bars(of: &[u8]) -> Vec<[u8; 4]> {
        of.iter().map(|b| [*b; 4]).collect()
    }

    /// A song of `bars` at 120 BPM, 2 s a bar, a voice heard over `sung`.
    fn measured(bars: &[u8], first_beat_ms: f64, sung: &str) -> Measured {
        let hex: String = bars.iter().map(|b| format!("{b:02x}")).collect();
        serde_json::from_str(&format!(
            "{{\"bpm\":120.0,\"bpm_range\":[120.0,120.0],\"key\":null,\
             \"first_beat_ms\":{first_beat_ms:?},\"last_beat_ms\":9,\"mood\":null,\"energy\":0.5,\
             \"phrases\":[],\"cues\":[],\"arrives\":null,\"sung\":{sung},\
             \"levels\":{{\"low\":\"{hex}\",\"mid\":\"{hex}\",\"high\":\"{hex}\",\"held\":\"{hex}\"}}}}"
        ))
        .unwrap()
    }

    const EDIT: [u8; 6] = [40, 80, 120, 160, 200, 240];
    /// The edit with an intro of three bars, and two more put into it.
    const MIX: [u8; 11] = [10, 10, 10, 40, 80, 120, 10, 10, 160, 200, 240];

    /// **Each bar is found where it is in the longer mix**, over an intro and
    /// a break put in.
    #[test]
    fn bars_are_followed_over_a_cut() {
        assert_eq!(along(&bars(&EDIT), &bars(&MIX)), [3, 4, 5, 8, 9, 10]);
        assert_eq!(along(&bars(&EDIT), &bars(&EDIT)), [0, 1, 2, 3, 4, 5]);
        assert_eq!(along(&[], &bars(&MIX)), Vec::<usize>::new());
        assert_eq!(along(&bars(&EDIT), &[]), Vec::<usize>::new());
        assert_eq!(along(&bars(&EDIT), &bars(&[40])), [0; 6]);
    }

    /// **A line is sung as far into its bar as it was**, whatever the first
    /// beat of either; one past the last bar is let go.
    #[test]
    fn a_line_keeps_its_place_in_its_bar() {
        let line = |at_ms: u32| Line {
            at_ms,
            words: "la".into(),
        };
        let (edit, mix) = (measured(&EDIT, 100.0, "null"), measured(&MIX, 50.0, "null"));
        assert_eq!(
            carried(
                &[line(0), line(2_600), line(6_100), line(12_200)],
                &edit,
                &mix
            ),
            [line(5_950), line(8_550), line(16_050)]
        );
    }

    /// **The edit's words are given to the mix where its voice bears them
    /// out**, and kept as its own; where it does not, nothing changes.
    #[test]
    fn words_are_carried_where_the_voice_bears_them_out() {
        let song = |id: &str, ms: u64, analysis| Studied {
            song: "A – B".into(),
            id: Some(id.into()),
            length_ms: Some(ms),
            analysis: Some(analysis),
            ..Studied::default()
        };
        let was = [song("edit", 12_000, measured(&EDIT, 0.0, "null"))];
        let mut kept = Lyrics::default();
        let lrc = "[00:02.00] a b c d e f g h i j k l m n o p q r s t\n[00:12.00] \n";
        kept.0.insert(
            "edit".into(),
            Found::Timed {
                entry: 7,
                lrc: lrc.into(),
            },
        );
        let mut all = [song("mix", 22_000, measured(&MIX, 0.0, "[[8000,19500]]"))];
        assert_eq!(carry_over(&mut all, &was, &mut kept), ["A – B"]);
        assert_eq!(all[0].words, Some(Words::Timed));
        assert_eq!(all[0].vocals.as_ref().unwrap().lines, [8_000]);
        assert!(matches!(&kept.0["mix"], Found::Timed { entry: 7, .. }));

        let mut elsewhere = [song("mix", 22_000, measured(&MIX, 0.0, "[[0,8000]]"))];
        let had = elsewhere.clone();
        assert_eq!(
            carry_over(&mut elsewhere, &was, &mut kept),
            Vec::<String>::new()
        );
        assert_eq!(elsewhere, had);
    }
}
