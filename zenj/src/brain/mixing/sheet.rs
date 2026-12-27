//! What Zen is shown of a pair: each song's map in bars with the words sung in
//! it, cropped to what a mix can reach, and each way of laying the two together
//! told as it would be heard, in the order it happens. Bars count from one, as
//! rekordbox counts them.

use std::fmt::Write;

use super::ways::{plays, within, Told, Way};
use crate::brain::entry::Entry;
use crate::brain::method::traits::bass;
use crate::brain::transition::{Enter, Pair};
use crate::lyrics::lrc::{is_sung, Line};
use crate::music::feel::{genre, strength};
use crate::music::{PhraseKind, Profile};
use crate::plan::Style;

/// How far past the last mix the playing song is shown, in beats.
const PAST: u32 = 32;
/// The least of the next that is shown.
const OPENING: u32 = 192;

/// The bar beat `b` is in, from one.
fn bar(b: u32) -> u32 {
    b / 4 + 1
}

/// `beats` in bars, as they are said: `16 bars`, `a bar`, `2 beats`.
fn bars(beats: u32) -> String {
    match (beats / 4, beats % 4) {
        (0, 1) => "1 beat".into(),
        (0, n) => format!("{n} beats"),
        (1, 0 | 1) => "1 bar".into(),
        (n, r) => format!("{} bars", n + r / 2),
    }
}

fn kind(k: PhraseKind) -> &'static str {
    match k {
        PhraseKind::Intro => "intro",
        PhraseKind::Up => "verse or build",
        PhraseKind::Bridge => "bridge",
        PhraseKind::Down => "breakdown",
        PhraseKind::Chorus => "CHORUS",
        PhraseKind::Outro => "outro",
    }
}

/// The beat of `p` a line is sung from.
fn sung_at(p: &Profile, l: &Line) -> u32 {
    p.grid.beat_at(f64::from(l.at_ms)).max(0.0).round() as u32
}

/// The line of `p` being sung on beat `b`: the last begun by a beat after it.
fn line_at<'a>(p: &Profile, words: &'a [Line], b: u32) -> Option<&'a str> {
    let begun = |l: &&Line| is_sung(l) && sung_at(p, l) <= b + 2;
    words.iter().rev().find(begun).map(|l| l.words.trim())
}

/// `p`'s map from beat `from` to `to`: a line a phrase, with how loud it is,
/// whether it has its bass, its melody and its voice, and the words begun in it.
fn map(out: &mut String, p: &Profile, words: &[Line], from: u32, to: u32) {
    for ph in within(p, from, to) {
        let len = (ph.end - ph.start).max(1);
        let share = |f: &dyn Fn(u32) -> bool| {
            (ph.start..ph.end).filter(|&b| f(b)).count() as u32 * 100 / len
        };
        let sung = share(&|b| p.sound.sings(b));
        let tune = share(&|b| p.sound.full(b));
        let low = bass(p, ph.start, len).unwrap_or(0.0);
        let _ = write!(
            out,
            "  bars {}-{} {}: energy {:.0}%, bass {:.0}%, full {tune}%, voice {sung}%",
            bar(ph.start),
            bar(ph.end.saturating_sub(1)),
            kind(ph.kind),
            strength(p, ph) * 100.0,
            low * 100.0
        );
        let said: Vec<String> = words
            .iter()
            .filter(|l| is_sung(l) && (ph.start..ph.end).contains(&sung_at(p, l)))
            .map(|l| format!("[{}] {}", bar(sung_at(p, l)), l.words.trim()))
            .collect();
        match said.is_empty() {
            true => out.push('\n'),
            false => {
                let _ = writeln!(out, "\n    words: {}", said.join(" / "));
            }
        }
    }
}

fn song(p: &Profile) -> String {
    let key = p.key.map_or("key unknown".into(), |k| k.to_string());
    let genre = genre(p).unwrap_or("dance");
    format!(
        "{} — {} ({:.0} BPM, {key}, {genre})",
        p.artist_line(),
        p.title,
        p.grid.bpm
    )
}

/// How the next enters, as it is said.
fn entering(e: &Entry) -> String {
    let first = bar(e.at);
    let last = bar(e.at + e.beats - 1);
    let what = match e.beats {
        b if b < 4 => format!("a loop of {b} beats at its bar {first}"),
        4 => format!("a loop of its bar {first}"),
        _ => format!("a loop of its bars {first}-{last}"),
    };
    match e.held() {
        0 => format!("from its bar {first}, running straight through"),
        held => format!("on {what}, round for {}, then it runs on", bars(held)),
    }
}

/// When beat `x` of the blend falls, against its landmarks.
fn when(w: &Way, x: u32) -> String {
    let lay = w.offer.lay;
    match x {
        x if x < lay.swap => format!("{} before the bass changes hands", bars(lay.swap - x)),
        x if x < lay.swap + 2 => "right as the bass changes hands".into(),
        x if x < lay.len => format!(
            "{} after the bass changes hands, the old song still fading",
            bars(x - lay.swap)
        ),
        x if x < lay.len + 2 => "right as the old song is gone".into(),
        x => format!("{} after the old song is gone", bars(x - lay.len)),
    }
}

/// What is heard of the voices of way `w`.
fn voices(out: &mut String, pair: &Pair<'_>, w: &Way, from: &[Line], to: &[Line]) {
    let t: &Told = &w.told;
    let quote = |s: Option<&str>| s.map_or(String::new(), |s| format!(" (\"{s}\")"));
    let last = t.last.filter(|&b| b >= w.offer.lay.start);
    let _ = match last {
        Some(b) => writeln!(
            out,
            "  Old song's last words{}: {}.{}",
            quote(line_at(pair.from, from, b)),
            when(w, b - w.offer.lay.start),
            match t.cut {
                true => " ITS VOICE IS CUT OFF part way through what it is singing.",
                false => "",
            }
        ),
        None => writeln!(out, "  Old song is not singing during the mix."),
    };
    let _ = match t.first {
        Some((x, own)) => writeln!(
            out,
            "  New song's first words{}: {}.",
            quote(line_at(pair.to, to, own)),
            when(w, x)
        ),
        None => writeln!(out, "  New song does not sing until long after the mix."),
    };
    let gap = last
        .zip(t.first)
        .map(|(b, (x, _))| i64::from(x) - i64::from(b - w.offer.lay.start));
    let _ = match (t.both, gap) {
        (0, Some(g)) if g > 0 => writeln!(
            out,
            "  Never sung over each other; {} between the two voices.",
            bars(g as u32)
        ),
        (0, _) => writeln!(out, "  Never sung over each other."),
        (n, _) => writeln!(out, "  BOTH VOICES AT ONCE for {}.", bars(n)),
    };
}

/// Way `w`, the `n`th, told in the order it is heard.
fn way(out: &mut String, n: usize, pair: &Pair<'_>, w: &Way, from: &[Line], to: &[Line]) {
    let (lay, t) = (w.offer.lay, &w.told);
    let gives = lay.start + lay.swap;
    let phrase = pair.from.phrases.iter().find(|p| p.end > gives);
    let at = phrase.map_or(String::new(), |p| match p.start == gives {
        true => format!(", the start of its {}", kind(p.kind)),
        false => format!(", inside its {}", kind(p.kind)),
    });
    let secs = (t.heard_ms / 1000.0).max(0.0) as u32;
    let style = match w.offer.style {
        Style::Blend => "long blend",
        Style::Drums => "drums-only blend (keys clash: the new song's melody stays out until the old one's is gone)",
        s => s.name(),
    };
    let _ = writeln!(out, "Mix {n}: {style}");
    let _ = writeln!(
        out,
        "  New song starts under the old at the old one's bar {}, {}.",
        bar(lay.start),
        match &w.offer.enter {
            Enter::Looped(e) => entering(e),
            Enter::Run(at) => format!("from its bar {}, running straight through", bar(*at)),
        }
    );
    let _ = writeln!(
        out,
        "  They play together for {}, then the bass changes hands at the old song's bar {}{at}; the old song has had {}:{:02}.",
        bars(lay.swap),
        bar(gives),
        secs / 60,
        secs % 60
    );
    let held = match lay.hold {
        0 => String::new(),
        h => format!("is held up {} more over the new beat, then ", bars(h)),
    };
    let _ = writeln!(
        out,
        "  Old song {held}fades over {}, gone at its bar {}.",
        bars(lay.len - lay.swap - lay.hold),
        bar(lay.start + lay.len)
    );
    voices(out, pair, w, from, to);
    if t.tunes > 0 {
        let _ = writeln!(out, "  Both songs full at once for {}.", bars(t.tunes));
    }
    if t.bare > 0 {
        let _ = writeln!(
            out,
            "  Between the old song going down and the new one filling in: {} with neither full nor sung.",
            bars(t.bare)
        );
    }
    let _ = writeln!(
        out,
        "  New song's bass as it takes over: {:.0}% of its fullest.",
        t.bass * 100.0
    );
    if let Some(d) = t.drop {
        let _ = writeln!(out, "  New song's first chorus lands {}.", when(w, d));
    }
}

/// The whole sheet: both songs, then the ways, numbered from one.
pub fn sheet(pair: &Pair<'_>, ways: &[Way], from: &[Line], to: &[Line]) -> String {
    let mut out = String::new();
    let now = pair.now.max(0.0) as u32;
    let end = |w: &Way| w.offer.lay.start + w.offer.lay.len;
    let reach = ways.iter().map(end).max().unwrap_or(now) + PAST;
    let into = |w: &Way| plays(&w.offer.enter, w.offer.lay.len) + PAST;
    let shown = ways.iter().map(into).max().unwrap_or(0).max(OPENING);
    out.push_str(
        "In the maps: energy is how hard a part hits; bass is against the song's fullest; \
full is the share of it with the whole band in, where a low one is drums or a thin breakdown; \
voice is the share sung. A line of words has the bar it begins in.\n\n",
    );
    let _ = writeln!(out, "OLD SONG, playing: {}", song(pair.from));
    let _ = writeln!(
        out,
        "Now at its bar {} of {}. From here:",
        bar(now),
        bar(pair.from.beats())
    );
    map(&mut out, pair.from, from, now, reach);
    let _ = writeln!(out, "\nNEW SONG, next: {}", song(pair.to));
    out.push_str("Its opening:\n");
    map(&mut out, pair.to, to, 0, shown);
    let _ = writeln!(out, "\nTHE {} MIXES THE DECKS CAN PLAY\n", ways.len());
    for (i, w) in ways.iter().enumerate() {
        way(&mut out, i + 1, pair, w, from, to);
        out.push('\n');
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn beats_are_said_in_bars() {
        let said: Vec<String> = [1, 2, 4, 5, 6, 16, 66].into_iter().map(bars).collect();
        assert_eq!(
            said,
            ["1 beat", "2 beats", "1 bar", "1 bar", "2 bars", "4 bars", "17 bars"]
        );
        assert_eq!((bar(0), bar(3), bar(4)), (1, 1, 2));
    }
}
