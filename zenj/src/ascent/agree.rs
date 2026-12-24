//! How far the two tellings of when a song is sung agree: the voice
//! rekordbox heard in the audio and the song's timed words, which know
//! nothing of each other. Where they are far apart one of them is wrong — the
//! words another edit's, or an instrument heard as a voice — and the song is
//! worth a listen.

use std::slice;

use super::studied::{Studied, Words};

/// The least of the words' time heard as voice that is agreement.
const AGREES: f64 = 0.7;

/// The least of the time either tells of that both do, for words to be taken
/// on the voice's word.
const BOTH: f64 = 0.4;
/// How much more of it one set of words has than another to be the better.
const MORE: f64 = 0.03;
/// The least voice heard, in milliseconds, that words are judged by.
const HEARD_MS: u64 = 8_000;

/// How much of the time `words` tell of a voice was `heard` in, and how much
/// of the time either tells of both do.
fn matched(words: &[(u32, u32)], heard: &[(u32, u32)]) -> (f64, f64) {
    let (w, h, both) = (
        shared(words, words),
        shared(heard, heard),
        shared(words, heard),
    );
    match w {
        0 => (0.0, 0.0),
        _ => (both as f64 / w as f64, both as f64 / (w + h - both) as f64),
    }
}

/// Whether the voice `heard` in a song casts doubt on when `words` are sung:
/// enough was heard to tell, and too little of them in it.
pub fn doubtful(words: &[(u32, u32)], heard: &[(u32, u32)]) -> bool {
    shared(heard, heard) >= HEARD_MS && matched(words, heard).0 < AGREES
}

/// Whether the voice `heard` in a song bears `words` out, and better than
/// it does `others`.
pub fn better(words: &[(u32, u32)], others: &[(u32, u32)], heard: &[(u32, u32)]) -> bool {
    let (share, both) = matched(words, heard);
    shared(heard, heard) >= HEARD_MS
        && share >= AGREES
        && both >= BOTH
        && both > matched(others, heard).1 + MORE
}

/// One song told both ways.
#[derive(Debug, Clone, PartialEq)]
pub struct Told<'a> {
    pub song: &'a str,
    /// The share of the time its words are sung in which a voice was heard.
    pub heard: f64,
    /// How long after its first word a voice was first heard, in
    /// milliseconds; below nothing when before it.
    pub late_ms: i64,
}

/// How many milliseconds of `a`'s stretches are in `b`'s, each list's own
/// stretches apart from each other.
fn shared(a: &[(u32, u32)], b: &[(u32, u32)]) -> u64 {
    a.iter()
        .flat_map(|x| b.iter().map(move |y| (x.0.max(y.0), x.1.min(y.1))))
        .map(|(from, to)| u64::from(to.saturating_sub(from)))
        .sum()
}

/// Each song of `studied` told both ways, once however often it is ranked;
/// one with no voice heard at all is told as none of its words heard.
pub fn told(studied: &[Studied]) -> Vec<Told<'_>> {
    let mut out: Vec<Told> = Vec::new();
    for s in studied {
        let heard = s.analysis.as_ref().and_then(|m| m.sung.as_deref());
        let (Some(heard), Some(v)) = (heard, &s.vocals) else {
            continue;
        };
        let words = shared(&v.sung, &v.sung);
        let Some(first) = v.sung.first().filter(|_| words > 0) else {
            continue;
        };
        if out.iter().any(|t| t.song == s.song) {
            continue;
        }
        out.push(Told {
            song: &s.song,
            heard: shared(&v.sung, heard) as f64 / words as f64,
            late_ms: heard
                .first()
                .map_or(0, |h| i64::from(h.0) - i64::from(first.0)),
        });
    }
    out
}

/// The stretches a song is sung, to keep another voice off them: as
/// rekordbox heard them in the audio the decks play, or as its timed words
/// have them where it heard none or is not analysed. Where the two disagree
/// it is sung whenever either says so — rekordbox misses a voice sampled or
/// put through a machine, and silence said wrongly lets two voices meet.
pub fn stretches(s: &Studied) -> Vec<(u32, u32)> {
    let heard = s.analysis.as_ref().and_then(|m| m.sung.as_deref());
    let heard = heard.unwrap_or_default();
    let words = s.vocals.as_ref().map_or(&[][..], |v| &v.sung);
    let agree = told(slice::from_ref(s)).iter().all(|t| t.heard >= AGREES);
    match (heard, words) {
        ([], words) => words.to_vec(),
        (heard, []) => heard.to_vec(),
        (heard, _) if agree => heard.to_vec(),
        (heard, words) => either(heard, words),
    }
}

/// Whatever is in `a` or in `b`, in order, stretches that meet made one.
fn either(a: &[(u32, u32)], b: &[(u32, u32)]) -> Vec<(u32, u32)> {
    let mut all = [a, b].concat();
    all.sort_unstable();
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (from, to) in all {
        match out.last_mut() {
            Some(last) if from <= last.1 => last.1 = last.1.max(to),
            _ => out.push((from, to)),
        }
    }
    out
}

/// What the two tellings come to: the songs they disagree on, the least
/// heard first, the songs said to have no words and heard sung, and a line
/// for the whole.
pub fn said(studied: &[Studied]) -> Vec<String> {
    let mut all = told(studied);
    all.sort_by(|a, b| a.heard.total_cmp(&b.heard));
    let mut out: Vec<String> = all
        .iter()
        .filter(|t| t.heard < AGREES)
        .map(|t| {
            format!(
                "{}: a voice heard in {:.0}% of its words, first {:+.1} s from them",
                t.song,
                t.heard * 100.0,
                t.late_ms as f64 / 1000.0
            )
        })
        .collect();
    let apart = out.len();
    for s in studied {
        let sung = s.analysis.as_ref().and_then(|m| m.sung.as_deref());
        if let (Some(Words::Instrumental), Some([_, ..])) = (s.words, sung) {
            out.push(format!("{}: said to have no words, and heard sung", s.song));
        }
    }
    let mut late: Vec<i64> = all.iter().map(|t| t.late_ms.abs()).collect();
    late.sort_unstable();
    if let (Some(mid), Some(t)) = (all.get(all.len() / 2), late.get(late.len() / 2)) {
        out.push(format!(
            "{} songs told both ways: {} agree, {apart} do not; half are heard in {:.0}% of their words or more, \
             their first within {:.1} s",
            all.len(),
            all.len() - apart,
            mid.heard * 100.0,
            *t as f64 / 1000.0
        ));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::super::studied::Vocals;
    use super::*;

    fn song(name: &str, words: &[(u32, u32)], heard: Option<&[(u32, u32)]>) -> Studied {
        let analysis = heard.map(|h| {
            serde_json::from_str(&format!(
                "{{\"bpm\":128.0,\"bpm_range\":[128.0,128.0],\"key\":null,\"first_beat_ms\":0.0,\
                 \"last_beat_ms\":9,\"mood\":null,\"energy\":0.5,\"phrases\":[],\"cues\":[],\
                 \"arrives\":null,\"sung\":{},\
                 \"levels\":{{\"low\":\"\",\"mid\":\"\",\"high\":\"\",\"held\":\"\"}}}}",
                serde_json::to_string(h).unwrap()
            ))
            .unwrap()
        });
        Studied {
            song: name.into(),
            words: Some(Words::Timed),
            vocals: Some(Vocals {
                sung: words.to_vec(),
                ..Vocals::default()
            }),
            analysis,
            ..Studied::default()
        }
    }

    /// **The heard voice serves where the two agree, the words where none was
    /// heard, and both where they disagree**, so no singing is said to be
    /// silence.
    #[test]
    fn a_voice_either_tells_of_is_kept_where_they_disagree() {
        let words = [(10_000, 20_000), (30_000, 40_000)];
        let of = |heard: Option<&[(u32, u32)]>| stretches(&song("A – B", &words, heard));
        assert_eq!(of(Some(&[(11_000, 40_000)])), [(11_000, 40_000)]);
        assert_eq!(of(Some(&[])), words);
        assert_eq!(of(None), words);
        assert_eq!(
            of(Some(&[(1_000, 2_000), (35_000, 60_000)])),
            [(1_000, 2_000), (10_000, 20_000), (30_000, 60_000)]
        );
        let mut wordless = song("A – B", &words, Some(&[(1_000, 5_000)]));
        wordless.vocals = None;
        assert_eq!(stretches(&wordless), [(1_000, 5_000)]);
        assert_eq!(stretches(&Studied::default()), []);
    }

    /// **Words are judged by the voice heard**: borne out, in doubt, or, with
    /// next to no voice heard, neither.
    #[test]
    fn words_are_judged_by_the_voice_heard() {
        let heard = [(10_000, 20_000), (30_000, 40_000)];
        let right = [(11_000, 20_000), (30_000, 40_000)];
        let wrong = [(15_000, 35_000)];
        assert_eq!(matched(&wrong, &heard), (0.5, 1.0 / 3.0));
        assert!(better(&right, &wrong, &heard) && better(&right, &[], &heard));
        assert!(!better(&wrong, &[], &heard) && !better(&right, &right, &heard));
        assert!(doubtful(&wrong, &heard) && !doubtful(&right, &heard));
        let hardly = [(10_000, 12_000)];
        assert!(!doubtful(&wrong, &hardly) && !better(&hardly, &[], &hardly));
    }

    /// **Each song told both ways is measured once**, one with no analysis
    /// left out, and what the two disagree on is named.
    #[test]
    fn the_two_tellings_are_compared() {
        let words = [(10_000, 20_000), (30_000, 40_000)];
        let near: &[(u32, u32)] = &[(11_000, 40_000)];
        let mut none = song("E – F", &words, Some(&[(1_000, 5_000)]));
        (none.words, none.vocals) = (Some(Words::Instrumental), None);
        let all = [
            song("A – B", &words, Some(near)),
            song("A – B", &words, Some(near)),
            song("C – D", &words, Some(&[(35_000, 60_000)])),
            song("G – H", &words, None),
            song("I – J", &words, Some(&[])),
            none,
        ];
        let t = |song, heard, late_ms| Told {
            song,
            heard,
            late_ms,
        };
        assert_eq!(
            told(&all),
            [
                t("A – B", 0.95, 1_000),
                t("C – D", 0.25, 25_000),
                t("I – J", 0.0, 0)
            ]
        );
        assert_eq!(
            said(&all),
            [
                "I – J: a voice heard in 0% of its words, first +0.0 s from them",
                "C – D: a voice heard in 25% of its words, first +25.0 s from them",
                "E – F: said to have no words, and heard sung",
                "3 songs told both ways: 1 agree, 2 do not; half are heard in 25% of their words or more, \
                 their first within 1.0 s",
            ]
        );
        assert_eq!(said(&[]), Vec::<String>::new());
    }
}
