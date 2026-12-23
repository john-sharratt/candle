//! A card given what was measured of its song ([`super::studied`]): the tempo
//! and the key rekordbox heard, where the card knows none — a published one
//! stands, and the tempo its list shows serves until it is measured —
//! whether it is sung, and a line saying when ([`VOICE`]), so Zen knows how
//! long a mix has before two voices meet.

use std::cmp::Reverse;

use super::card::{facts, is_sound, Facts, Voice};
use super::place::{sound_line, tempo_line, UNKNOWN};
use super::studied::{Studied, Words};
use crate::music::Camelot;

/// What the line of when a song is sung starts with.
const VOICE: &str = "Voice: ";
/// The shortest break in the singing worth saying: four bars at 120 BPM.
const BREAK_MS: u32 = 8_000;
/// The most breaks said.
const BREAKS: usize = 6;

/// `ms` as `m:ss`.
fn clock(ms: u32) -> String {
    let s = ms / 1000;
    format!("{}:{:02}", s / 60, s % 60)
}

/// The stretches a song is sung: as rekordbox heard them in the audio the
/// decks play, else as its timed words have them.
fn stretches(s: &Studied) -> Option<&[(u32, u32)]> {
    let heard = s.analysis.as_ref().and_then(|m| m.sung.as_deref());
    heard
        .filter(|sung| !sung.is_empty())
        .or(s.vocals.as_ref().map(|v| v.sung.as_slice()))
}

/// When a song is sung over `sung`: where the voice first comes in and last
/// ends, and its longest breaks in the order they come.
fn voice_line(sung: &[(u32, u32)]) -> Option<String> {
    let (first, last) = (sung.first()?, sung.last()?);
    let mut breaks: Vec<(u32, u32)> = sung
        .windows(2)
        .map(|w| (w[0].1, w[1].0))
        .filter(|(from, to)| to - from >= BREAK_MS)
        .collect();
    breaks.sort_by_key(|(from, to)| (Reverse(to - from), *from));
    breaks.truncate(BREAKS);
    breaks.sort_unstable();
    let mut line = format!(
        "{VOICE}comes in at {}, ends at {}",
        clock(first.0),
        clock(last.1)
    );
    if !breaks.is_empty() {
        let said: Vec<String> = breaks
            .iter()
            .map(|(from, to)| format!("{}–{}", clock(*from), clock(*to)))
            .collect();
        line += &format!("; silent {}", said.join(", "));
    }
    Some(line + ".")
}

/// `card` with what `s` measured of its song.
pub fn heard(card: &str, s: &Studied) -> String {
    let had = facts(card);
    let measured = s.analysis.as_ref();
    // The listed tempo on a card gives way to the measured one.
    let published = had.bpm.filter(|_| had.bpm != s.listed_bpm);
    let now = Facts {
        bpm: published.or(measured.map(|m| m.bpm)).or(s.listed_bpm),
        key: had
            .key
            .or(measured.and_then(|m| Camelot::parse(m.key.as_deref()?))),
        voice: match (had.voice, s.words) {
            (Voice::Unknown, Some(Words::Timed | Words::Untimed)) => Voice::Vocal,
            (Voice::Unknown, Some(Words::Instrumental)) => Voice::Instrumental,
            (v, _) => v,
        },
        ..had
    };
    let new_tempo = (now.bpm, now.key) != (had.bpm, had.key);
    let new_sound = now.voice != had.voice;
    let singalong = card
        .lines()
        .any(|l| is_sound(l) && l.contains("a sing-along"));
    let mut out: Vec<String> = Vec::new();
    for line in card.lines() {
        let learned = line == UNKNOWN && (new_tempo || new_sound);
        if line.starts_with(VOICE) || learned || (new_sound && is_sound(line)) {
            continue;
        }
        if !line.starts_with("Tempo ") {
            out.push(line.into());
            continue;
        }
        out.push(match new_tempo {
            true => tempo_line(now.bpm, now.key),
            false => line.into(),
        });
        out.extend(stretches(s).and_then(voice_line));
        if new_sound {
            out.extend(sound_line(&now, singalong));
        }
    }
    out.join("\n") + "\n"
}

#[cfg(test)]
mod tests {
    use super::super::studied::Vocals;
    use super::*;

    /// **What rekordbox heard is said before the timed words**, which serve
    /// when it heard no voice.
    #[test]
    fn the_heard_voice_comes_before_the_words() {
        let mut s = sung(&[(12_400, 60_000)]);
        let analysed = |stretches: &str| {
            serde_json::from_str(&format!(
                "{{\"bpm\":128.0,\"bpm_range\":[128.0,128.0],\"key\":null,\"first_beat_ms\":0.0,\
                 \"last_beat_ms\":9,\"mood\":null,\"energy\":0.5,\"phrases\":[],\"cues\":[],\
                 \"arrives\":null,\"sung\":{stretches},\
                 \"levels\":{{\"low\":\"\",\"mid\":\"\",\"high\":\"\",\"held\":\"\"}}}}"
            ))
            .unwrap()
        };
        s.analysis = Some(analysed("[[14000,62000]]"));
        assert!(heard(CARD, &s).contains("\nVoice: comes in at 0:14, ends at 1:02.\n"));
        for none in ["[]", "null"] {
            s.analysis = Some(analysed(none));
            assert!(heard(CARD, &s).contains("\nVoice: comes in at 0:12, ends at 1:00.\n"));
        }
    }

    const CARD: &str = "# A – B\n\nNYE Ascent rank #1 of 1, house.\nTempo unknown. Key unknown.\nNo research on file: only its rank and stage are known.\n";

    fn sung(sung: &[(u32, u32)]) -> Studied {
        Studied {
            words: Some(Words::Timed),
            vocals: Some(Vocals {
                sung: sung.to_vec(),
                ..Vocals::default()
            }),
            ..Studied::default()
        }
    }

    /// **When a song is sung is said on its card**, short breaths left out,
    /// and saying it again changes nothing.
    #[test]
    fn a_card_says_when_its_song_is_sung() {
        let s = sung(&[(12_400, 60_000), (63_000, 90_000), (125_000, 184_000)]);
        let card = heard(CARD, &s);
        assert_eq!(
            card,
            "# A – B\n\nNYE Ascent rank #1 of 1, house.\nTempo unknown. Key unknown.\n\
             Voice: comes in at 0:12, ends at 3:04; silent 1:30–2:05.\na vocal.\n"
        );
        assert_eq!(heard(&card, &s), card);
    }

    /// **A published tempo and key stand; unknown ones are the measured**,
    /// and a card whose song is not studied is left as it is.
    #[test]
    fn only_what_is_unknown_is_filled() {
        let m = serde_json::from_str(
            "{\"bpm\":128.0,\"bpm_range\":[128.0,128.0],\"key\":\"7A\",\"first_beat_ms\":0.0,\
             \"last_beat_ms\":9,\"mood\":null,\"energy\":0.5,\"phrases\":[],\"cues\":[],\
             \"arrives\":null,\"levels\":{\"low\":\"\",\"mid\":\"\",\"high\":\"\",\"held\":\"\"}}",
        )
        .unwrap();
        let s = Studied {
            analysis: Some(m),
            ..Studied::default()
        };
        assert!(heard(CARD, &s).contains("\nTempo 128 BPM. Key 7A; mixes cleanly with 7A, "));
        let known = CARD.replace("Tempo unknown", "Tempo 126 BPM");
        assert!(heard(&known, &s).contains("\nTempo 126 BPM. Key 7A; "));
        let listed = Studied {
            listed_bpm: Some(127.5),
            ..Studied::default()
        };
        let card = heard(CARD, &listed);
        assert!(card.contains("\nTempo 127.5 BPM. Key unknown.\n"));
        let both = Studied {
            listed_bpm: Some(127.5),
            ..s
        };
        assert!(heard(&card, &both).contains("\nTempo 128 BPM. Key 7A; "));
        assert_eq!(heard(CARD, &Studied::default()), CARD);
    }
}
