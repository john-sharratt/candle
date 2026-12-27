//! LRC: a line of words after the time it is sung from, `[01:02.35] words`.
//! A line with no words says the singing stopped there. From the lines come
//! the stretches that are sung ([`sung`]) and the line the song keeps coming
//! back to ([`hook`]).

use std::collections::HashMap;

/// One line: when it is sung from, in milliseconds, and its words, none when
/// the singing stops.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub at_ms: u32,
    pub words: String,
}

/// How long a line is sung for at most, by its words: one with no line after
/// it for a while does not run through the break that follows.
const LINE_MS: u32 = 1500;
const WORD_MS: u32 = 500;
/// The longest breath between two lines of one stretch.
const BREATH_MS: u32 = 2000;
/// The fewest words a line that is a hook has.
const HOOK_WORDS: usize = 2;
/// The fewest times it is sung.
const HOOK_TIMES: usize = 3;

/// `mm:ss`, `mm:ss.x`, `mm:ss.xx` or `mm:ss.xxx` in milliseconds.
fn stamp(s: &str) -> Option<u32> {
    let (min, rest) = s.split_once(':')?;
    let (sec, part) = rest.split_once('.').unwrap_or((rest, "0"));
    let digits = |s: &str| !s.is_empty() && s.chars().all(|c| c.is_ascii_digit());
    if !digits(min) || !digits(sec) || !digits(part) || part.len() > 3 {
        return None;
    }
    let part: u32 = format!("{part:0<3}").parse().ok()?;
    Some(min.parse::<u32>().ok()? * 60_000 + sec.parse::<u32>().ok()? * 1000 + part)
}

/// The lines of `text`, in the order sung; one with several times is a line
/// at each. What is no timed line — a tag such as `[ar:…]` — is passed over.
pub fn parse(text: &str) -> Vec<Line> {
    let mut out = Vec::new();
    for line in text.lines() {
        let mut rest = line.trim();
        let mut at = Vec::new();
        while let Some((s, after)) = rest.strip_prefix('[').and_then(|r| r.split_once(']')) {
            let Some(ms) = stamp(s) else { break };
            at.push(ms);
            rest = after.trim_start();
        }
        out.extend(at.into_iter().map(|at_ms| Line {
            at_ms,
            words: rest.trim().to_string(),
        }));
    }
    out.sort_by_key(|l| l.at_ms);
    out
}

/// `lines` as LRC, to the hundredth of a second.
pub fn written(lines: &[Line]) -> String {
    lines
        .iter()
        .map(|l| {
            let c = (l.at_ms + 5) / 10;
            let (min, sec, part) = (c / 6000, c / 100 % 60, c % 100);
            format!("[{min:02}:{sec:02}.{part:02}] {}\n", l.words)
        })
        .collect()
}

/// Whether `l` is sung: it has a letter, where a break is blank or a `♪`.
pub fn is_sung(l: &Line) -> bool {
    l.words.chars().any(char::is_alphanumeric)
}

/// When each line that is sung begins.
pub fn starts(lines: &[Line]) -> Vec<u32> {
    lines
        .iter()
        .filter(|l| is_sung(l))
        .map(|l| l.at_ms)
        .collect()
}

/// The stretches of the song that are sung, from and to: each line from its
/// time to the next one's, or as long as its words take, and lines a breath
/// apart one stretch.
pub fn sung(lines: &[Line]) -> Vec<(u32, u32)> {
    let mut out: Vec<(u32, u32)> = Vec::new();
    for (i, l) in lines.iter().enumerate().filter(|(_, l)| is_sung(l)) {
        let words = l.words.split_whitespace().count() as u32;
        let long = l.at_ms + LINE_MS + WORD_MS * words;
        let next = lines[i + 1..].iter().find(|n| n.at_ms > l.at_ms);
        let to = next.map_or(long, |n| n.at_ms.min(long));
        match out.last_mut() {
            Some(last) if l.at_ms <= last.1 + BREATH_MS => last.1 = last.1.max(to),
            _ => out.push((l.at_ms, to)),
        }
    }
    out
}

/// When the line sung most often is sung, each time: what a room sings back.
/// None when no line of [`HOOK_WORDS`] is sung [`HOOK_TIMES`]; of two sung as
/// often, the one sung first.
pub fn hook(lines: &[Line]) -> Vec<u32> {
    let plain = |l: &Line| {
        l.words
            .to_lowercase()
            .split_whitespace()
            .map(|w| {
                w.chars()
                    .filter(|c| c.is_alphanumeric())
                    .collect::<String>()
            })
            .filter(|w| !w.is_empty())
            .collect::<Vec<_>>()
    };
    let mut at: HashMap<Vec<String>, Vec<u32>> = HashMap::new();
    for l in lines {
        let words = plain(l);
        if words.len() >= HOOK_WORDS {
            at.entry(words).or_default().push(l.at_ms);
        }
    }
    at.into_values()
        .filter(|t| t.len() >= HOOK_TIMES)
        .max_by(|a, b| a.len().cmp(&b.len()).then(b[0].cmp(&a[0])))
        .unwrap_or_default()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn line(at_ms: u32, words: &str) -> Line {
        Line {
            at_ms,
            words: words.into(),
        }
    }

    /// **Lines are read with their times**, hundredths or thousandths, one
    /// line at several, tags passed over, a blank line kept as a stop.
    #[test]
    fn lines_are_read_with_their_times() {
        assert_eq!(
            parse("[ar:Someone]\n[00:12.5] one two\n[01:02.35][00:03.250] three\n[01:05.00] \nplain\n"),
            [
                line(3_250, "three"),
                line(12_500, "one two"),
                line(62_350, "three"),
                line(65_000, ""),
            ]
        );
        assert_eq!(stamp("1:2:3"), None);
        assert_eq!(stamp("00:01.2345"), None);
    }

    /// **Lines written are read back**, to the hundredth.
    #[test]
    fn lines_written_are_read_back() {
        let lines = [line(3_250, "three"), line(719_996, ""), line(720_010, "x")];
        let text = written(&lines);
        assert_eq!(text, "[00:03.25] three\n[12:00.00] \n[12:00.01] x\n");
        assert_eq!(
            parse(&text),
            [line(3_250, "three"), line(720_000, ""), line(720_010, "x")]
        );
    }

    /// **A stretch runs over breaths and ends at a stop or when its words
    /// run out**, not at the next line far off.
    #[test]
    fn stretches_are_sung_between_breaks() {
        let lines = [
            line(1_000, "one two three"),
            line(3_000, "four five six"),
            line(5_000, ""),
            line(20_000, "seven eight"),
            line(60_000, "nine"),
            line(63_000, "♪"),
        ];
        assert_eq!(
            sung(&lines),
            [(1_000, 5_000), (20_000, 22_500), (60_000, 62_000)]
        );
        assert_eq!(starts(&lines), [1_000, 3_000, 20_000, 60_000]);
    }

    /// **The hook is the line sung most**, punctuation and case aside; a
    /// single word or a line sung twice is none.
    #[test]
    fn the_hook_is_the_line_sung_most() {
        let lines = [
            line(1, "Hey"),
            line(2, "Hey"),
            line(3, "Hey"),
            line(4, "La da, dee"),
            line(5, "la da dee"),
            line(6, "Once only here"),
            line(7, "LA DA DEE!"),
        ];
        assert_eq!(hook(&lines), [4, 5, 7]);
        assert_eq!(hook(&lines[..5]), Vec::<u32>::new());
    }
}
