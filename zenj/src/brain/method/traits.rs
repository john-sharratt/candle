//! What the special methods read of a song: how hard a drop lands, how much
//! bass a stretch has, where its choruses begin, and whether two songs sing
//! at once. A song whose sound is not known has none of it to read, and is
//! mixed by the ordinary methods.

use crate::music::{Phrase, PhraseKind, Profile};

/// The beats either side of a drop its bass is compared over: two bars.
const SIDE: u32 = 8;
/// A phrase of four bars, in beats: what a start must lie on.
const FOUR_BARS: u32 = 16;
/// How far into a song it may be let in on its drop, in milliseconds: past
/// that too much of it would go unheard.
const DROP_WITHIN_MS: f64 = 75_000.0;

/// The mean bass of `t` over `beats` from `at`, as a share of its fullest;
/// `None` with its sound unknown or the stretch past its end.
pub fn bass(t: &Profile, at: u32, beats: u32) -> Option<f32> {
    let of = t.sound.beats.get(at as usize..(at + beats) as usize)?;
    let full = t.sound.deepest();
    if of.is_empty() || full <= 0.0 {
        return None;
    }
    let sum: f32 = of.iter().map(|b| f32::from(b.low)).sum();
    Some((sum / of.len() as f32 / full).min(1.0))
}

/// How hard `t` lands on beat `drop`, `0..=1`: how much its bass rises there.
pub fn punch(t: &Profile, drop: u32) -> Option<f32> {
    let before = bass(t, drop.checked_sub(SIDE)?, SIDE)?;
    Some((bass(t, drop, SIDE)? - before).max(0.0))
}

/// The beats `t`'s choruses begin on, one that runs on from another none.
pub fn choruses(t: &Profile) -> impl Iterator<Item = u32> + '_ {
    let runs_on = |i: usize| i > 0 && t.phrases[i - 1].kind == PhraseKind::Chorus;
    t.phrases
        .iter()
        .enumerate()
        .filter(move |(i, p)| p.kind == PhraseKind::Chorus && !runs_on(*i))
        .map(|(_, p)| p.start)
}

/// How long the chorus of `t` that begins at `start` runs, in beats.
pub fn chorus_len(t: &Profile, start: u32) -> u32 {
    let mut end = start;
    for p in &t.phrases {
        if p.kind == PhraseKind::Chorus && p.start == end {
            end = p.end;
        }
    }
    end - start
}

/// The drop `t` is let in on, and how hard it lands: its first chorus, on a
/// bar and early enough in it.
pub fn first_drop(t: &Profile) -> Option<(u32, f32)> {
    let d = choruses(t).next()?;
    let soon = t.grid.ms_at(f64::from(d)) <= DROP_WITHIN_MS;
    if !soon || !d.is_multiple_of(4) {
        return None;
    }
    Some((d, punch(t, d)?))
}

/// The beats `t`'s phrases begin on, and every four bars into each; none of a
/// phrase measured to begin inside a bar, since nothing is let in or left there.
pub fn four_bars(t: &Profile) -> impl Iterator<Item = u32> + '_ {
    let into = |p: &Phrase| (p.start..p.end).step_by(FOUR_BARS as usize);
    t.phrases
        .iter()
        .filter(|p| p.start.is_multiple_of(4))
        .flat_map(into)
}

/// Whether beat `b` of `t` begins a phrase, or four bars into one.
pub fn on_phrase(t: &Profile, b: u32) -> bool {
    t.phrases
        .iter()
        .any(|p| (p.start..=p.end).contains(&b) && (b - p.start).is_multiple_of(FOUR_BARS))
}

/// The beats of `beats` that both sing on, `a` from its beat `at` and `b`
/// from its beat `from`.
pub fn both_sing(a: &Profile, at: u32, b: &Profile, from: u32, beats: u32) -> u32 {
    (0..beats)
        .filter(|x| a.sound.sings(at + x) && b.sound.sings(from + x))
        .count() as u32
}

#[cfg(test)]
mod tests {
    use super::super::fixture::dropper;
    use super::*;
    use crate::music::track::fixture::club;

    /// **A drop is read from the bass that comes in on it**; a song whose sound
    /// is not known has none.
    #[test]
    fn a_drop_is_read_from_its_bass() {
        let t = dropper("a", 128.0, "8A");
        assert_eq!(first_drop(&t), Some((96, 1.0)));
        assert_eq!(punch(&t, 160), Some(0.0));
        assert_eq!(choruses(&t).collect::<Vec<_>>(), [96, 320]);
        assert_eq!(chorus_len(&t, 320), 64);
        assert_eq!(first_drop(&club("b", 128.0, "8A", 0.5)), None);
    }

    /// **A start lies on a phrase or four bars into one.**
    #[test]
    fn a_start_lies_on_four_bars() {
        let t = dropper("a", 128.0, "8A");
        assert!(on_phrase(&t, 288) && on_phrase(&t, 304));
        assert!(!on_phrase(&t, 296));
    }

    /// **Two songs sing at once on the beats both do.**
    #[test]
    fn two_songs_sing_at_once() {
        let mut a = dropper("a", 120.0, "8A");
        let mut b = dropper("b", 120.0, "8A");
        // 500 ms a beat: beats 100 to 110, and 10 to 16.
        a.sound = a.sound.sung(&[(50_000, 55_000)], &a.grid);
        b.sound = b.sound.sung(&[(5_000, 8_000)], &b.grid);
        assert_eq!(both_sing(&a, 96, &b, 0, 32), 4);
    }
}
