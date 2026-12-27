//! How a pair is mixed, chosen as it comes (`docs/zenj.md` §5.3): every
//! method that can mix the pair is scored on it, and the best is taken. The
//! ordinary ones ([`ordinary`]) are always in it. A special one is in it only
//! when the pair is among the best there are for it ([`bars`]) — a share that
//! shrinks to nothing just after it was used and comes back with time
//! ([`used`]), and that opens and shuts with the night's energy.
//!
//! | Module | Method |
//! |---|---|
//! | [`ordinary`] | blend, drums in, cut, echo out, filter sweep |
//! | [`double_drop`] | both songs' drops on one beat |
//! | [`bass_tease`] | the bass lent to the next, taken back, then given |
//! | [`loop_roll`] | the playing song looped ever shorter into the next's drop |
//! | [`fake_out`] | a beat of nothing where a chorus was due, then the next's |
//! | [`quick_cut`] | R&B and hip hop: out after the hook, cut on the one |
//!
//! What they read of a song is in [`traits`].

pub mod bars;
pub mod bass_tease;
pub mod double_drop;
pub mod fake_out;
pub mod loop_roll;
pub mod ordinary;
pub mod quick_cut;
pub mod traits;
pub mod used;

use chrono::{DateTime, Local};

use self::bars::Bars;
use self::used::Used;
use super::transition::{build, heard_out, plan, rides, Enter, Lay, Pair};
use crate::plan::{Plan, Style};

/// What a special method scores at the edge of its share; at the best pair
/// there is for it, 1. An ordinary one scores 0.8 at most
/// ([`ordinary::BEST`]), so a special one that only just qualifies gives way
/// to a good blend.
const EDGE: f32 = 0.6;

/// The most of the pairs a method can mix that it is ever for: the better three
/// quarters.
const MOST: f32 = 0.75;

/// How long before the one a next cut in on it is started, in beats, its fader
/// down: it is in time by then, and the one is heard from its attack.
pub const UNHEARD: u32 = 4;

/// The special methods.
pub const SPECIAL: [Style; 5] = [
    Style::DoubleDrop,
    Style::FakeOut,
    Style::LoopRoll,
    Style::BassTease,
    Style::QuickCut,
];

/// A special method's way of mixing a pair.
#[derive(Debug, Clone, PartialEq)]
pub struct Offer {
    pub style: Style,
    /// How well the pair suits it, `0..=1`: compared only with other pairs'
    /// for the same method.
    pub fit: f32,
    /// How the two lie together; of a method not laid together, only its start
    /// is its own.
    pub lay: Lay,
    pub enter: Enter,
    pub why: String,
}

/// `style`'s way of mixing `pair`, when it can and the next, let in as deep as
/// it says, is still heard ([`heard_out`]).
pub fn offer(style: Style, pair: &Pair<'_>) -> Option<Offer> {
    let offer = match style {
        Style::DoubleDrop => double_drop::offer(pair),
        Style::FakeOut => fake_out::offer(pair),
        Style::LoopRoll => loop_roll::offer(pair),
        Style::BassTease => bass_tease::offer(pair),
        Style::QuickCut => quick_cut::offer(pair),
        _ => None,
    };
    offer.filter(|o| match o.enter {
        Enter::Run(from) => heard_out(pair.to, from + o.lay.len),
        Enter::Looped(_) => true,
    })
}

/// The share of the night's pairs a special method is for, rested.
fn share(style: Style) -> f32 {
    match style {
        Style::DoubleDrop | Style::FakeOut | Style::LoopRoll => 0.03,
        Style::BassTease => 0.04,
        Style::QuickCut => 0.25,
        _ => 0.0,
    }
}

/// How far the night, its target energy at `night`, is one for `style`,
/// `0..=1`.
fn moment(style: Style, night: f32) -> f32 {
    let from = |lo: f32, hi: f32| ((night - lo) / (hi - lo)).clamp(0.0, 1.0);
    match style {
        Style::DoubleDrop => from(0.5, 0.85),
        Style::FakeOut => from(0.45, 0.75),
        Style::LoopRoll => from(0.4, 0.7),
        Style::BassTease => from(0.35, 0.6),
        _ => 1.0,
    }
}

/// What the special methods are held to: the night's pairs, and what was
/// used when.
#[derive(Clone, Copy)]
pub struct Form<'a> {
    pub bars: &'a Bars,
    pub used: &'a Used,
    pub now: DateTime<Local>,
}

impl Form<'_> {
    /// What `o` scores in the contest at the night's `energy`; `None` while
    /// the pair is not good enough for it, as the night is and as lately as it
    /// was used.
    pub fn score(&self, o: &Offer, energy: f32) -> Option<f32> {
        let whole = self.bars.among(o.style, share(o.style))?.min(MOST);
        let open = whole * moment(o.style, energy) * self.used.rested(o.style, self.now);
        let off = self.bars.better(o.style, o.fit);
        (open > 0.0 && off <= open).then(|| 1.0 - (1.0 - EDGE) * off / open)
    }

    /// The special method that beats every ordinary one on `pair`, and its
    /// score.
    pub fn best(&self, pair: &Pair<'_>) -> Option<(Style, f32)> {
        let (_, ordinary, _) = ordinary::best(pair);
        SPECIAL
            .iter()
            .filter_map(|&s| Some((s, self.score(&offer(s, pair)?, pair.night)?)))
            .filter(|(_, s)| *s > ordinary)
            .max_by(|a, b| a.1.total_cmp(&b.1))
    }
}

/// The ordinary method that suits `pair` best.
pub fn ordinary(pair: &Pair<'_>) -> Style {
    ordinary::best(pair).0
}

/// The plan for `pair` by the method that scores best on it, saying what the
/// others scored.
pub fn contest(pair: &Pair<'_>, form: &Form<'_>) -> Plan {
    let (ordinary, scored, _) = ordinary::best(pair);
    let mut said = vec![(scored, format!("{} {scored:.2}", ordinary.name()))];
    let mut best: Option<(f32, Offer)> = None;
    for o in SPECIAL.iter().filter_map(|&s| offer(s, pair)) {
        match form.score(&o, pair.night) {
            Some(s) => {
                said.push((s, format!("{} {s:.2}", o.style.name())));
                if s > best.as_ref().map_or(scored, |b| b.0) {
                    best = Some((s, o));
                }
            }
            None => said.push((0.0, format!("{} held back", o.style.name()))),
        }
    }
    said.sort_by(|a, b| b.0.total_cmp(&a.0));
    let said: Vec<String> = said.into_iter().map(|(_, s)| s).collect();
    let mut p = match best {
        Some((_, o)) => planned(pair, o),
        None => plan(pair),
    };
    p.why = format!("{} [{}]", p.why, said.join(", "));
    p
}

/// The special method's way of laying `pair` together that `form` allows in
/// `style`.
pub fn allowed(style: Style, pair: &Pair<'_>, form: &Form<'_>) -> Option<Offer> {
    offer(style, pair).filter(|o| form.score(o, pair.night).is_some())
}

/// `o` as a plan, its tempo rides with it.
pub fn planned(pair: &Pair<'_>, o: Offer) -> Plan {
    let mut p = build(pair, o.style, o.why, o.lay, &o.enter);
    p.steps.extend(rides(pair, p.start, p.end - p.start));
    p.steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    p
}

#[cfg(test)]
pub mod fixture {
    use super::*;
    use crate::music::sound::BeatSound;
    use crate::music::track::fixture::track;
    use crate::music::{PhraseKind, Profile, Sound};

    /// A club song at `bpm` in `key`, 512 beats: bass everywhere but its two
    /// builds, `[64, 96)` and `[288, 320)`, a chorus of 64 beats after each,
    /// nobody singing.
    pub fn dropper(id: &str, bpm: f32, key: &str) -> Profile {
        use PhraseKind::*;
        let mut t = track(
            id,
            bpm,
            key,
            0.8,
            512,
            &[
                (Intro, 0, 32),
                (Up, 32, 64),
                (Down, 64, 96),
                (Chorus, 96, 160),
                (Up, 160, 288),
                (Down, 288, 320),
                (Chorus, 320, 384),
                (Up, 384, 448),
                (Outro, 448, 512),
            ],
        );
        let build = |b: u32| (64..96).contains(&b) || (288..320).contains(&b);
        let beat = |b: u32| BeatSound {
            low: if build(b) { 0 } else { 100 },
            mid: 40,
            high: 40,
            held: if b < 32 { 0 } else { 60 },
        };
        t.sound = Sound::from_beats((0..512).map(beat).collect());
        t
    }

    pub fn pair<'a>(from: &'a Profile, to: &'a Profile) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now: 32.0,
            entered: 0,
            night: 0.9,
            level: 1.0,
            early: true,
            urban: false,
        }
    }
}

#[cfg(test)]
mod tests {
    use chrono::{Duration, TimeZone};

    use super::fixture::{dropper, pair};
    use super::*;

    fn at(minutes: i64) -> DateTime<Local> {
        Local.with_ymd_and_hms(2026, 12, 31, 23, 0, 0).unwrap() + Duration::minutes(minutes)
    }

    /// **A song let in deep is heard two minutes before its outro**, where it
    /// is mixed out, not before its last beat: 256 beats at 128 BPM.
    #[test]
    fn a_song_let_in_deep_is_heard_to_its_outro() {
        let t = dropper("a", 128.0, "8A");
        assert!(heard_out(&t, 192));
        assert!(!heard_out(&t, 193));
    }

    /// **The best pair there is opens a double drop; it rests once used, and
    /// comes back**: at first not at all, later for a pair as good as this.
    #[test]
    fn a_special_method_wins_rests_and_comes_back() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        let p = pair(&a, &b);
        // A hundred pairs, this the best of them.
        let fit = offer(Style::DoubleDrop, &p).unwrap().fit;
        let mut fits = vec![0.1; 99];
        fits.push(fit);
        let bars = Bars::of([(Style::DoubleDrop, fits)]);
        let mut used = Used::default();
        let mixed = |used: &Used, m| {
            contest(
                &p,
                &Form {
                    bars: &bars,
                    used,
                    now: at(m),
                },
            )
        };
        assert_eq!(mixed(&used, 0).style, Style::DoubleDrop);
        used.push(Style::DoubleDrop, at(0));
        assert_ne!(mixed(&used, 1).style, Style::DoubleDrop);
        assert_ne!(mixed(&used, 60).style, Style::DoubleDrop);
        used.push(Style::Blend, at(3));
        let later = mixed(&used, 60);
        assert_eq!(later.style, Style::DoubleDrop);
        assert!(later.why.contains("[double drop "), "{}", later.why);
    }

    /// **A pair that is not among the best is blended**, and early in the
    /// night so is the best.
    #[test]
    fn a_common_pair_is_blended() {
        let (a, b) = (dropper("a", 128.0, "8A"), dropper("b", 128.0, "8A"));
        let mut p = pair(&a, &b);
        let used = Used::default();
        let style = |p: &Pair<'_>, others: f32| {
            let bars = Bars::of(SPECIAL.map(|s| (s, vec![others; 100])));
            let form = Form {
                bars: &bars,
                used: &used,
                now: at(0),
            };
            contest(p, &form).style
        };
        assert_eq!(style(&p, 2.0), Style::Blend);
        assert_ne!(style(&p, 0.1), Style::Blend);
        p.night = 0.3;
        assert_eq!(style(&p, 0.1), Style::Blend);
    }
}
