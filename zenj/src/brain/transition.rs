//! The transition planner (§5.3): from both tracks' phrase maps, their keys,
//! tempos and the energy step between them, where to leave the playing track,
//! how to mix the next one in, and every move of it on the beat.
//!
//! The next track enters where [`super::entry`] finds it best, the cued deck
//! sought there.
//!
//! A blend is mixed as DJs mix one (`docs/zenj.md` §5.3), so that nobody can say
//! when one song became the next. The next comes in under the playing track up to
//! 16 bars before it gives way, its fader rising all the way, its bass out, key
//! locked and synced, the two tempos meeting before it is heard; its intro is
//! looped on its opening bars to fill that when shorter. The treble changes hands,
//! then the mids, then the bass, done on the phrase the playing track gives way
//! on, so two basslines never play together nor two sets of hats; and the playing
//! track then slides away over up to 16 bars more ([`Lay`]). A voice of the
//! playing track's is let finish its line and its mids then turned out, never
//! faded out in the middle of one.
//!
//! Two keys that clash are mixed on the beat all the same ([`Style::Drums`]):
//! the next comes in with its mids out, its drums alone, and its melody once
//! the other is gone.
//!
//! A voice or a melody is taken out by the mid EQ, never by rekordbox's stems:
//! rekordbox separates no stems of a track it streams from Spotify.

use super::entry::{entry, Entry};
use super::heart::heart;
use super::method::ordinary::best;
use super::method::{bass_tease, double_drop, fake_out, loop_roll, quick_cut};
use super::opening::counted_from;
use super::stay::{Stay, HEARD_MS};
use crate::control::{Band, Button, Knob};
use crate::music::{Camelot, Phrase, PhraseKind, Profile};
use crate::plan::{Move, Plan, Step, Style};

/// The beats of track a mix not laid together needs past its start.
const CLEAR: u32 = 8;

/// The fewest beats between now and the transition's start: time to load,
/// cue and arm.
pub const LEAD: f64 = 32.0;

/// A blend's length bounds, in beats: four bars to 32.
pub const BLEND_MIN: u32 = 16;
pub const BLEND_MAX: u32 = 128;
/// A blend's length when neither track's phrases say: 16 bars.
pub const BLEND_DEFAULT: u32 = 64;
/// How long the next is under the playing track before the bass changes hands,
/// the pair dance music, in beats: 16 bars.
pub const LAY_IN: u32 = 64;
/// How long a clashing next's drums hold the floor alone after that, in beats.
const DRUMS_TAIL: u32 = 32;
/// How long after the bass changes hands the next's song begins at the latest,
/// in beats: eight bars.
const ARRIVES: u32 = 32;
/// The longest a band takes to change hands, in beats: four bars for the treble
/// and for the mids, two for the bass, the two basslines never both up.
const TRADE: f64 = 16.0;
const TRADE_BASS: f64 = 8.0;
/// A phrase, in beats: what a blend's length and its bass swap land on.
const PHRASE: u32 = 16;
/// Where a track's highs stand while the other's are up, and where the
/// playing track's mids end up as it gives way.
pub const HIGH_OUT: f32 = 0.2;
pub const MID_OUT: f32 = 0.3;

/// How fast the playing track's mids are turned out, in beats: from under a
/// next whose key clashes with it, and with a voice that would sing on.
const MELODY_OUT: f64 = 4.0;
/// How long before the bass changes hands a voice's last line may end for its
/// mids to go out from there, in beats: eight bars.
const LAST_LINE: u32 = 32;
/// How long nobody may sing from where a song is left early, in beats.
const QUIET: u32 = 16;
/// How far past the end of its chorus a song may be left for that, in beats.
const OUT_AFTER: u32 = 64;
/// The least a song waited on for its voice slides away over, in beats.
const SLIDE: u32 = 8;

/// The tempo gap past which a pair is not blended: one of them would be
/// stretched audibly for the length of the blend. Real mixes stay inside
/// it — 94.5% of tempo changes under 10% (Kim et al., ISMIR 2020) — and the
/// next is key locked, so its key holds while its tempo moves.
pub const TEMPO_BLEND: f32 = 0.08;
/// The tempo gap a pair ridden to meet in the middle may blend across: each
/// track stays within 6% of its own tempo, short of where a stretch is heard.
/// Only when the playing deck has the beats before the start to ride half of
/// it unheard.
pub const TEMPO_RIDE: f32 = 0.12;
/// Where a filter sweep takes the playing track's filter, and where the next
/// one's starts from.
const SWEEP_LOW: f32 = 0.1;
/// How long the next is filtered in over after a sweep, in beats.
const SWEEP_IN: f64 = 8.0;
/// What a clash a semitone puts right is worth: under every key that mixes as
/// it is, over a lift.
pub const NUDGED: f32 = 0.7;
/// The least tempo gap a blend rides out: under a BPM, the sync alone is
/// not heard.
const RIDE_MIN: f32 = 1.0;
/// How slowly a tempo is ridden, in beats per BPM: one BPM every eight bars
/// goes unnoticed on a dancefloor.
const RIDE_BEATS_PER_BPM: f64 = 32.0;

/// How long a ride of `bpm` BPM takes, in beats.
pub fn ride_beats(bpm: f32) -> f64 {
    bpm.abs() as f64 * RIDE_BEATS_PER_BPM
}

/// `beats` at a tempo riding from `a` to `b`, in seconds.
pub fn seconds(beats: f64, a: f32, b: f32) -> f64 {
    beats * 60.0 / ((a + b) as f64 / 2.0)
}

/// What the planner is given.
pub struct Pair<'a> {
    pub from: &'a Profile,
    pub from_deck: u8,
    pub to: &'a Profile,
    pub to_deck: u8,
    /// The playing track's beat now.
    pub now: f64,
    /// The night's target energy now, `0..=1`: where the next enters.
    pub night: f32,
    /// The channel level the next comes in at: full, or the ambience's
    /// background before the doors.
    pub level: f32,
    /// Whether the playing track may be left before its outro, for a next
    /// that blends ([`early_out`]).
    pub early: bool,
    /// The beat of its own the playing track was let in on: what it has
    /// played is counted from there ([`played`]).
    pub entered: u32,
    /// Whether both are R&B or hip hop, which are cut quickly.
    pub urban: bool,
}

impl Pair<'_> {
    /// How long a song stays at this hour of the night.
    pub fn stay(&self) -> Stay {
        Stay::at(self.night)
    }
}

/// The beat of `track` by which it has played `ms`, let in on `entered`: a
/// long opening made for mixing is not counted ([`counted_from`]).
pub fn played(track: &Profile, entered: u32, ms: f64) -> f64 {
    counted_from(track, entered) + ms / track.grid.ms_per_beat()
}

/// The beat `track`, let in on its beat `entered`, may be left from: it has
/// been heard ([`Stay::heard`]), and its high point is over ([`heart`]) unless
/// that is more than [`Stay::heart`] of it away.
pub fn leaves_from(track: &Profile, entered: u32, stay: Stay) -> f64 {
    let heard = played(track, entered, stay.heard());
    let most = played(track, entered, stay.heart());
    let over = heart(track).map(|h| f64::from(h.to));
    over.filter(|&to| to <= most)
        .map_or(heard, |to| to.max(heard))
}

/// The beat from which a chorus of `track`, let in on `entered`, may be given
/// over to the next's: as [`leaves_from`], its high point's own among them.
pub fn drops_from(track: &Profile, entered: u32, stay: Stay) -> f64 {
    let heard = played(track, entered, stay.heard());
    let most = played(track, entered, stay.heart());
    let high = heart(track).map(|h| f64::from(h.high));
    high.filter(|&at| at <= most)
        .map_or(heard, |at| at.max(heard))
}

/// Where `track`, let in on its beat `entered`, may be left before its outro:
/// the end of the first chorus to finish past `earliest` and once its high
/// point is over ([`leaves_from`]). The crowd has had what it came for, and
/// what follows a chorus is thinner, so the next lies over it. When it is still sung there, the next phrase nobody sings from for
/// four bars is taken instead, or four bars into one; with none near, the
/// chorus's end stands and the voice is turned out ([`hush`]). When that chorus
/// ends, or the outro starts, past [`Stay::longest`], the last phrase before then
/// that nobody sings from is taken, one that is no chorus before one that is;
/// with none, and that end past [`Stay::latest`], the last phrase before then,
/// its voice turned out. None when no chorus is left to end there.
pub fn early_out(track: &Profile, earliest: f64, entered: u32, stay: Stay) -> Option<u32> {
    let from = earliest.max(leaves_from(track, entered, stay));
    let late = played(track, entered, stay.longest());
    let chorus = chorus_out(track, from);
    let leaves = chorus.unwrap_or_else(|| out_point(track, earliest, BLEND_DEFAULT));
    let within = |b: f64| b >= from && b <= late;
    // The last phrase to start before then that `suits`.
    let sooner = |suits: &dyn Fn(&Phrase) -> bool| {
        let mut back = track.phrases.iter().rev();
        back.find(|p| within(f64::from(p.start)) && suits(p))
            .map(|p| p.start)
    };
    if f64::from(leaves) <= late {
        return chorus;
    }
    let sung = f64::from(leaves) > played(track, entered, stay.latest());
    sooner(&|p| p.kind != PhraseKind::Chorus && quiet(track, p.start))
        .or_else(|| sooner(&|p| quiet(track, p.start)))
        .or_else(|| sooner(&|_| sung))
        .or(chorus)
}

/// Whether nobody sings in `track` for four bars from beat `b`.
fn quiet(track: &Profile, b: u32) -> bool {
    !(b..b + QUIET).any(|x| track.sound.sings(x))
}

/// The end of the first chorus of `track` to finish at `from` or after, or
/// the quiet place just after it ([`early_out`]).
fn chorus_out(track: &Profile, from: f64) -> Option<u32> {
    let end = track
        .phrases
        .windows(2)
        .filter(|w| w[0].kind == PhraseKind::Chorus && w[1].kind != PhraseKind::Chorus)
        .map(|w| w[1].start)
        .find(|&b| b as f64 >= from)?;
    if quiet(track, end) {
        return Some(end);
    }
    let last = (end + OUT_AFTER).min(track.beats().saturating_sub(BLEND_MIN));
    let near = |b: &u32| (end..=last).contains(b) && quiet(track, *b);
    let open = || {
        track
            .phrases
            .iter()
            .filter(|p| p.kind != PhraseKind::Chorus)
    };
    let start = open().map(|p| p.start).find(near);
    let within = || {
        open()
            .flat_map(|p| (p.start..p.end).step_by(PHRASE as usize))
            .find(near)
    };
    start.or_else(within).or(Some(end))
}

/// The beat of a blend of `len` from `start`, the bass swapping at `half`,
/// that the playing track's voice is turned out from: past the last line it
/// finishes before the swap, or the swap when it sings all the way there.
/// None when nobody sings from there to the blend's end.
pub fn hush(track: &Profile, start: u32, half: u32, len: u32) -> Option<u32> {
    let sings = |b: &u32| track.sound.sings(start + b);
    // Swapped in silence, it waits for the swap itself.
    let at = match sings(&half) {
        true => (half.saturating_sub(LAST_LINE)..half)
            .rfind(|b| !sings(b))
            .unwrap_or(half),
        false => half,
    };
    (at..len).any(|b| sings(&b)).then_some(at)
}

/// The length of a blend that leaves `track` early at `start`: over before
/// its next chorus, 16 bars at most, in whole phrases.
fn early_len(track: &Profile, start: u32) -> u32 {
    let clear = track
        .phrase_from(PhraseKind::Chorus, start)
        .map_or(left_after(track, start), |p| p.start - start);
    (clear / PHRASE * PHRASE).clamp(BLEND_MIN, BLEND_DEFAULT)
}

/// How far apart two tempos are, allowing half and double time.
pub fn tempo_gap(a: f32, b: f32) -> f32 {
    [b, b * 2.0, b / 2.0]
        .iter()
        .map(|x| (x / a - 1.0).abs())
        .fold(f32::INFINITY, f32::min)
}

/// The beat `track` has music to: its end, or where it falls silent for good
/// before that ([`crate::music::sound::Sound::over`]).
fn plays_to(track: &Profile) -> u32 {
    track.sound.over().unwrap_or(track.beats()).min(track.beats())
}

/// The phrase boundary of `track` where the transition starts: its outro if
/// it has one far enough ahead with music in it, else the last boundary that leaves `room`
/// beats of music after it, half of a blend's in a track that falls silent
/// before its end, else the first past `earliest` that leaves the
/// shortest blend's; and with the track that near its end, the next bar.
fn out_point(track: &Profile, earliest: f64, room: u32) -> u32 {
    let earliest_beat = earliest.ceil().max(0.0) as u32;
    if let Some(outro) = track
        .phrases
        .iter()
        .rev()
        .find(|p| p.kind == PhraseKind::Outro && p.start >= earliest_beat)
        .filter(|p| p.start + BLEND_MIN <= plays_to(track) || track.sound.over().is_none())
    {
        return outro.start;
    }
    let total = plays_to(track);
    let room = match total < track.beats() {
        true => room.min(BLEND_DEFAULT / 2),
        false => room,
    };
    let bounds = track.boundaries();
    bounds
        .iter()
        .rev()
        .find(|&&b| b >= earliest_beat && b + room <= total)
        .or_else(|| {
            bounds
                .iter()
                .find(|&&b| b >= earliest_beat && b + BLEND_MIN <= total)
        })
        .copied()
        .unwrap_or_else(|| earliest_beat.div_ceil(4) * 4)
}

/// Where `track`, to give way at `out`, does so with its voice at rest: `out`
/// when nobody sings from there for four bars, else the bar nearest the first
/// beat past it that nobody does. An outro is often sung or rapped into, and
/// the bass changing hands on a voice in full swing is heard as a song cut
/// off. `out` all the same when it is sung to its last bars, leaving no
/// [`SLIDE`]: its voice is turned out ([`hush`]).
fn past_voice(track: &Profile, out: u32) -> u32 {
    let end = plays_to(track);
    let last = end.saturating_sub(SLIDE);
    let rest = (out..end).find(|&b| quiet(track, b));
    rest.map(|b| ((b + 2) / 4 * 4).max(out))
        .filter(|&b| b <= last)
        .unwrap_or(out)
}

/// Whether `track`, alone from its beat `from`, has [`HEARD_MS`] to play before
/// the beat it is mixed out on at the latest: with less it is hardly heard, and
/// the one after it has to be chosen and made ready in a hurry.
pub fn heard_out(track: &Profile, from: u32) -> bool {
    let out = out_point(track, f64::from(from), BLEND_DEFAULT);
    played(track, from, HEARD_MS) <= f64::from(out)
}

/// How many beats of music the playing track has from `start`.
fn left_after(track: &Profile, start: u32) -> u32 {
    plays_to(track).saturating_sub(start)
}

/// The blend's length: the playing track's outro, within bounds, in whole
/// phrases once there are two and whole bars below; with no outro there,
/// [`BLEND_DEFAULT`]; and no longer than the track has left. The next
/// track's entry loop fills it, however short its lead-in.
fn blend_len(from: &Profile, start: u32) -> u32 {
    let len = from
        .phrases
        .iter()
        .find(|p| p.start == start && p.kind == PhraseKind::Outro)
        .map_or(BLEND_DEFAULT, |p| p.beats())
        .min(left_after(from, start))
        .clamp(BLEND_MIN, BLEND_MAX);
    match len >= 2 * PHRASE {
        true => len / PHRASE * PHRASE,
        false => len / 4 * 4,
    }
}

/// Where in a blend of `len` beats the bass swaps: the phrase boundary
/// nearest half way, or the bar nearest it in a blend shorter than two
/// phrases.
pub fn swap_at(len: u32) -> u32 {
    match len >= 2 * PHRASE {
        true => {
            ((len as f64 / 2.0 / PHRASE as f64).round() as u32 * PHRASE).clamp(PHRASE, len - PHRASE)
        }
        false => len / 2 / 4 * 4,
    }
}

/// The soonest beat of the playing track the next of `pair` may come in under it:
/// ready, and the tempos met; none for a pair not laid together.
pub fn begins_from(pair: &Pair<'_>) -> Option<f64> {
    let ready = laid_from(pair, tempo_gap(pair.from.grid.bpm, pair.to.grid.bpm))?;
    Some(ridden(pair).map_or(ready, |r| r.max(ready)))
}

/// How a pair lies together: from the playing track's beat `start` for `len`
/// beats, the bass changing hands `swap` beats in, and the playing track kept
/// up `hold` beats more before it goes, its last lines over the next's beat.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Lay {
    pub start: u32,
    pub swap: u32,
    pub hold: u32,
    pub len: u32,
}

impl Lay {
    /// `len` beats from `start`, the bass changing hands half way ([`swap_at`]).
    pub fn even(start: u32, len: u32) -> Lay {
        Lay {
            start,
            swap: swap_at(len),
            hold: 0,
            len,
        }
    }

    /// Out of a track that gives way at `out` and has `room` beats for it: the
    /// next is under it up to `most` before, in whole phrases and not
    /// before `from`, so the bass changes hands where the track itself
    /// changes, and up to `tail` beats are left for it to slide away. A track
    /// with more room than that changes hands that much later. With no phrase
    /// before `out` to come in under, as [`Lay::even`].
    fn under(out: u32, room: u32, tail: u32, from: f64, most: u32) -> Lay {
        let swap = out + room.saturating_sub(tail);
        let from = from.ceil().max(0.0) as u32;
        let before = (swap.saturating_sub(from)).min(most) / PHRASE * PHRASE;
        match before {
            0 => Lay::even(out, room.min(tail.max(LAY_IN))),
            _ => Lay {
                start: swap - before,
                swap: before,
                hold: 0,
                len: before + room.min(tail),
            },
        }
    }
}

/// The first bar after the playing track's beat `now`.
pub fn first_bar(now: f64) -> f64 {
    (now / 4.0).floor() * 4.0 + 4.0
}

/// The soonest beat of the playing track `pair`, `gap` apart in tempo, may be
/// laid together from: within 8%, once the next is ready; within 12%, when the
/// two meet in the middle, once the playing deck has ridden its half unheard
/// too. None for a pair further apart.
fn laid_from(pair: &Pair<'_>, gap: f32) -> Option<f64> {
    let ready = pair.now + LEAD;
    if gap <= TEMPO_BLEND {
        return Some(ready);
    }
    ridden(pair).map(|rode| ready.max(rode))
}

/// The beat by which the playing deck has ridden its half of the way to the
/// next's tempo at a pace nobody hears; none for a pair too far apart to meet.
fn ridden(pair: &Pair<'_>) -> Option<f64> {
    let (a, b) = (pair.from.grid.bpm, pair.to.grid.bpm);
    let rode = first_bar(pair.now) + ride_beats((a - b) / 2.0);
    ((b / a - 1.0).abs() <= TEMPO_RIDE).then_some(rode)
}

/// Whether a pair `gap` apart may blend: within 8%, or within 12% when the
/// playing deck has the beats before its last blend's start to ride its half
/// ([`laid_from`]).
pub fn blendable(pair: &Pair<'_>, gap: f32) -> bool {
    let last = || f64::from(out_point(pair.from, pair.now + LEAD, BLEND_DEFAULT));
    gap <= TEMPO_BLEND || laid_from(pair, gap).is_some_and(|from| last() >= from)
}

pub fn at(at: f64, act: Move) -> Step {
    Step { at, act }
}

/// `knob` put to `to` at beat `x`.
pub fn set(x: f64, knob: Knob, to: f32) -> Step {
    at(x, Move::Set { knob, to })
}

/// `knob` moved to `to` over `beats` from beat `x`.
pub fn ramp(x: f64, knob: Knob, to: f32, beats: f64) -> Step {
    at(x, Move::Ramp { knob, to, beats })
}

/// Where the next enters: at an entry point, looped there while the blend
/// fills; or run straight from a beat, for a next that must reach a beat of
/// its own at a set time (`landing`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum Enter {
    Looped(Entry),
    Run(u32),
}

/// How long before the next starts its deck is sought to beat `from`, in
/// beats of the playing track: over by the time it is synced, sixteen beats
/// before, the seek going by jumps of sixteen beats and then shorter, five a
/// second at least.
pub fn seek_lead(from: u32) -> f64 {
    24.0 + f64::from(from / 32)
}

/// The moves that bring deck `b` in as `enter` says, the next starting at
/// `s`: the cued deck sought to where it enters, be that its first beat, as
/// rekordbox cues it where its file starts, off its bars; looped, its loop
/// set there before it is synced and left half way through its last pass.
fn entering(enter: &Enter, b: u8, s: f64) -> Vec<Step> {
    let from = match enter {
        Enter::Looped(e) => e.at,
        Enter::Run(beat) => *beat,
    };
    let seek = Move::Seek {
        deck: b,
        beat: from,
    };
    let mut out = vec![at(s - seek_lead(from), seek)];
    let Enter::Looped(e) = enter else {
        return out;
    };
    out.push(at(
        s - 16.0,
        Move::Loop {
            deck: b,
            beats: e.beats,
        },
    ));
    let exit = s + f64::from(e.exit());
    if e.halved.is_some() {
        // A beat into the pass it is halved on, so the deck stands inside
        // what is left of the loop.
        let on = s + f64::from(e.passes * e.beats) + 1.0;
        let halves = (e.beats / 4).ilog2();
        out.extend((0..halves).map(|_| {
            at(
                on,
                Move::Press {
                    button: Button::LoopHalf(b),
                },
            )
        }));
    }
    out.push(at(exit, Move::ExitLoop { deck: b }));
    out
}

/// The beat of a blend its next's mids come back on, when `enter` or the
/// style has them out: with the loop that needed them out left, and — keys
/// that clash — once the playing track's melody is out, which goes as the
/// bass has swapped, at `gives`.
fn mids_back(style: Style, enter: &Enter, gives: f64) -> Option<f64> {
    let left = match enter {
        Enter::Looped(e) if e.mids_out => Some(f64::from(e.exit())),
        _ => None,
    };
    match style {
        Style::Drums => Some(left.unwrap_or(0.0).max(gives + MELODY_OUT)),
        _ => left,
    }
}

/// The tempo rides of a synced next: the two tracks meet in the middle, so
/// neither is stretched by the whole gap. The playing track rides to the
/// midpoint before the next comes in, arriving as it starts; the next, synced
/// to it, plays at the midpoint while they overlap (`len` beats — a blend,
/// an echo's tail, a cut's) and rides back to its own tempo once alone.
/// Each ride moves a BPM every eight bars, or as fast as the beats before the
/// start allow; the ride back takes half the next track at most, so a short
/// one is at its own tempo in time to be mixed out of. None for a pair under
/// a BPM apart, or matched at half or double time.
pub fn rides(pair: &Pair<'_>, s: f64, len: f64) -> Vec<Step> {
    let (a, b) = (pair.from.grid.bpm, pair.to.grid.bpm);
    if (a - b).abs() < RIDE_MIN || (b / a - 1.0).abs() > TEMPO_RIDE {
        return Vec::new();
    }
    let mid = (a + b) / 2.0;
    let from = (s - ride_beats(a - mid)).max(first_bar(pair.now)).min(s);
    let after = ride_beats(mid - b).min(f64::from(pair.to.beats()) / 2.0);
    let mut out = vec![at(
        s + len,
        Move::Ride {
            deck: pair.to_deck,
            bpm: b,
            seconds: seconds(after, mid, b),
        },
    )];
    if from < s {
        out.push(at(
            from,
            Move::Ride {
                deck: pair.from_deck,
                bpm: mid,
                seconds: seconds(s - from, a, mid),
            },
        ));
    }
    out
}

/// Where `pair` is mixed in `style`, and whether the playing track is left
/// before its outro for it. Dance music is laid together the long way
/// ([`Lay::under`]); R&B and hip hop over the change alone. One played to its
/// outro finishes what it sings there first ([`past_voice`]), the next coming
/// in under its last lines.
fn span(pair: &Pair<'_>, style: Style) -> (Lay, bool) {
    let gap = tempo_gap(pair.from.grid.bpm, pair.to.grid.bpm);
    let soonest = laid_from(pair, gap);
    let early = soonest
        .filter(|_| pair.early && style.lays())
        .and_then(|from| early_out(pair.from, from, pair.entered, pair.stay()));
    let room = match style.lays() {
        true => BLEND_DEFAULT,
        false => CLEAR,
    };
    let outro = || out_point(pair.from, pair.now + LEAD, room);
    let out = early.unwrap_or_else(|| past_voice(pair.from, outro()));
    let waited = early.is_none() && out != outro();
    let len = match early {
        Some(out) => early_len(pair.from, out),
        None if waited => blend_len(pair.from, out).min(left_after(pair.from, out) / 4 * 4),
        None => blend_len(pair.from, out),
    };
    let lay = match (style, soonest) {
        (_, Some(from)) if style.lays() && !pair.urban => {
            let tail = match style {
                Style::Drums => DRUMS_TAIL,
                _ => BLEND_DEFAULT,
            };
            // The run-in waits for the tempos to have met.
            let from = ridden(pair).map_or(from, |r| r.max(from));
            Lay::under(out, len, tail, from, LAY_IN)
        }
        (_, Some(from)) if style.lays() && waited => {
            Lay::under(out, len, PHRASE, from, PHRASE)
        }
        // Drums alone hold a floor for sixteen bars, not thirty-two.
        (Style::Drums, _) => Lay::even(out, len.min(BLEND_DEFAULT)),
        _ => Lay::even(out, len),
    };
    (lay, early.is_some())
}

impl Lay {
    /// The beat the next's song is to have begun by: the end, or eight bars
    /// after the change when the playing track takes longer than that to go.
    /// Half way down its fader it no longer carries the floor.
    pub fn arrive_by(&self) -> u32 {
        self.len.min(self.swap + self.hold + ARRIVES)
    }
}

/// How a blend of `pair` lies, and where the next enters it.
pub fn blended(pair: &Pair<'_>) -> (Lay, Entry) {
    let (lay, _) = span(pair, Style::Blend);
    (lay, entry(pair.to, lay.arrive_by(), pair.night))
}

/// Where the playing track is left for a next not laid over it.
pub fn out_at(pair: &Pair<'_>) -> u32 {
    let earliest = pair.now + LEAD;
    Some(pair)
        .filter(|p| p.early)
        .and_then(|p| early_out(p.from, earliest, p.entered, p.stay()))
        .unwrap_or_else(|| past_voice(pair.from, out_point(pair.from, earliest, CLEAR)))
}

/// How well two keys sound together, `0..=1`, the second brought in a semitone
/// off where that puts a clash right; none when they clash all the same.
pub fn keys_together(a: Camelot, b: Camelot) -> Option<f32> {
    match a.fit(b).mixes() {
        true => Some(a.fit(b).score()),
        false => a.nudge(b).map(|_| NUDGED),
    }
}

/// The plan for `pair` by the best of the ordinary methods.
pub fn plan(pair: &Pair<'_>) -> Plan {
    let (style, _, mut why) = best(pair);
    let (lay, early) = span(pair, style);
    if early {
        why = format!("they beat-mix: out after the chorus, {why}");
    }
    laid(pair, style, why, lay)
}

/// The plan for `pair` by the best of the ordinary methods for a person who
/// has heard enough of the playing track: it is left at the soonest two bars
/// the next can be made ready by, however little of it has played, and gone
/// four bars on.
pub fn plan_soonest(pair: &Pair<'_>) -> Plan {
    let (style, _, why) = best(pair);
    let by = |lead: f64| {
        let start = soonest(pair.from, pair.now + lead);
        let why = format!("skipped: {why}");
        laid(pair, style, why, Lay::even(start, BLEND_MIN))
    };
    let first = by(READY);
    let enters = first.steps.iter().find_map(|s| match s.act {
        Move::Seek { beat, .. } => Some(beat),
        _ => None,
    });
    let lead = 1.0 + sought_in(enters.unwrap_or(0), pair.from.grid.bpm) + READY;
    let p = match first.start - pair.now >= lead {
        true => first,
        false => by(lead),
    };
    hurried(p, pair.now)
}

/// How long before a next skipped to starts it is looped, synced and
/// silenced, in beats.
const READY: f64 = 4.0;

/// The beats of a track at `bpm` a seek to beat `from` is over in, a deck
/// jumping five times a second at least.
fn sought_in(from: u32, bpm: f32) -> f64 {
    let jumps = from / 16 + from % 16 / 4 + from % 4 + 1;
    (f64::from(jumps) * 0.2 * f64::from(bpm) / 60.0).ceil()
}

/// `p`, armed at `now`, with what is done before its start done as late as it
/// can be: the next sought a beat from now, and the rest [`READY`] beats before
/// the start. A sweep then takes those beats.
fn hurried(mut p: Plan, now: f64) -> Plan {
    let ready = p.start - READY;
    for s in &mut p.steps {
        match &mut s.act {
            Move::Seek { .. } => s.at = now + 1.0,
            Move::Ride { .. } => {}
            act if s.at < ready => {
                if let Move::Ramp { beats, .. } = act {
                    *beats = (*beats - (ready - s.at)).max(1.0);
                }
                s.at = ready;
            }
            _ => {}
        }
    }
    p.steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    p
}

/// The first two bars of `track`, counted from the start of the phrase they
/// are in, to begin at `earliest` or after; near its end, where its last
/// blend would start.
fn soonest(track: &Profile, earliest: f64) -> u32 {
    let e = earliest.ceil().max(0.0) as u32;
    let starts = || track.phrases.iter().map(|p| p.start);
    let phrase = starts().rev().find(|&s| s <= e).unwrap_or(0);
    let mark = phrase + (e - phrase).div_ceil(CLEAR) * CLEAR;
    let next = starts().find(|&s| s >= e).unwrap_or(mark);
    let start = mark.min(next);
    match left_after(track, start) >= BLEND_MIN {
        true => start,
        false => out_point(track, earliest, BLEND_MIN),
    }
}

/// The plan for `pair` mixed in `style` for `why`, lying as `lay` says, with
/// the tempo rides it needs.
fn laid(pair: &Pair<'_>, style: Style, why: String, lay: Lay) -> Plan {
    let enter = match style {
        Style::Blend | Style::Drums => Enter::Looped(entry(pair.to, lay.arrive_by(), pair.night)),
        _ => Enter::Run(0),
    };
    let mut p = build(pair, style, why, lay, &enter);
    // A synced next meets the playing one in the middle whatever the style;
    // a sweep's comes in at its own tempo.
    let together = match style {
        Style::Blend | Style::Drums => f64::from(lay.len),
        Style::FilterSweep => return p,
        _ => p.end - p.start,
    };
    p.steps.extend(rides(pair, p.start, together));
    p.steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    p
}

/// The plan for `pair` mixed in `style` for `why`, the next starting as `lay`
/// and entering as `enter` says; a style not laid together has a length of its
/// own. No tempo rides: the caller adds the ones it needs.
pub fn build(pair: &Pair<'_>, style: Style, why: String, lay: Lay, enter: &Enter) -> Plan {
    let Lay {
        start,
        swap,
        hold,
        len,
    } = lay;
    let (a, b) = (pair.from_deck, pair.to_deck);
    let s = start as f64;
    let low = |deck| Knob::Eq(deck, Band::Low);
    let mid = |deck| Knob::Eq(deck, Band::Mid);
    let high = |deck| Knob::Eq(deck, Band::High);
    // Before any style: the next deck silent, key locked, and synced — or,
    // too far in tempo to meet the playing one, at its own tempo.
    let tempo = match style {
        Style::FilterSweep => Move::Own {
            deck: b,
            bpm: pair.to.grid.bpm,
        },
        _ => Move::Match { deck: b },
    };
    // Its mids are out for as long as only its drums should be heard. Laid over
    // the playing one, its treble waits for the swap — unless its mids are
    // out: its hats are then all there is to hear of it before the bass.
    let drums = style == Style::Drums || matches!(enter, Enter::Looped(e) if e.mids_out);
    let treble = match style.lays() && !drums {
        true => HIGH_OUT,
        false => 0.5,
    };
    // So do its mids, dipped: only one track leads in them.
    let body = match (drums, style) {
        (true, _) => 0.0,
        (_, Style::Blend | Style::BassTease) => MID_OUT,
        _ => 0.5,
    };
    let mut steps = vec![
        at(s - 16.0, Move::KeyLock { deck: b }),
        at(s - 16.0, tempo),
        at(
            s - 16.0,
            Move::Set {
                knob: Knob::Fader(b),
                to: 0.0,
            },
        ),
        at(
            s - 16.0,
            Move::Set {
                knob: Knob::Filter(b),
                to: 0.5,
            },
        ),
        at(
            s - 16.0,
            Move::Set {
                knob: high(b),
                to: treble,
            },
        ),
        at(
            s - 16.0,
            Move::Set {
                knob: mid(b),
                to: body,
            },
        ),
        // Both decks reach the master, wherever a hand left the crossfader.
        at(
            s - 16.0,
            Move::Set {
                knob: Knob::Crossfader,
                to: 0.5,
            },
        ),
    ];
    // Two melodies laid together: one that clashes comes in a semitone off.
    let nudge = match (style, pair.from.key, pair.to.key) {
        (s, Some(x), Some(y)) if s.sings_along() => x.nudge(y),
        _ => None,
    };
    if let Some(semitones) = nudge {
        steps.insert(1, at(s - 16.0, Move::Nudge { deck: b, semitones }));
    }
    // Sought, and looped, after the key lock, before it is synced.
    steps.splice(1..1, entering(enter, b, s));
    let end = match style {
        Style::Blend | Style::Drums | Style::BassTease => {
            let len_beats = len;
            let len = len_beats as f64;
            let half = swap as f64;
            // Where the playing track begins to go.
            let gives = f64::from(swap + hold);
            if let Some(back) = mids_back(style, enter, gives) {
                steps.push(at(
                    s + back,
                    Move::Set {
                        knob: mid(b),
                        to: 0.5,
                    },
                ));
            }
            // The playing track's mids: out from under a melody that clashes,
            // once the bass has swapped; out with a voice that would sing on,
            // as its last line ends; else giving way with its fader.
            let hushed = hush(pair.from, start, swap + hold, len_beats);
            let (from, mids, over) = match (style, hushed) {
                (Style::Drums, _) => (gives, 0.0, MELODY_OUT),
                (_, Some(on)) => (on as f64, 0.0, MELODY_OUT),
                _ => (gives, MID_OUT, len - gives),
            };
            // The next is up in whole by the time its bass is first heard.
            let up = match style {
                Style::BassTease => {
                    steps.extend(bass_tease::steps(pair, s, half));
                    half - f64::from(bass_tease::LENT)
                }
                _ => half,
            };
            // One band after another, the treble first and the bass last, whole
            // on the phrase.
            let trade = (half / 4.0).floor().min(TRADE);
            let treble = s + half - 2.0 * trade;
            steps.extend([
                ramp(treble, high(a), HIGH_OUT, trade),
                ramp(treble, high(b), 0.5, trade),
            ]);
            if !drums {
                steps.push(ramp(s + half - trade, mid(b), 0.5, trade));
            }
            match style {
                // Lent and taken back, it goes over for good at once.
                Style::BassTease => {
                    steps.extend([set(s + half, low(a), 0.0), set(s + half, low(b), 0.5)]);
                }
                _ => {
                    let over = trade.min(TRADE_BASS);
                    steps.extend([
                        ramp(s + half - over, low(a), 0.0, over),
                        ramp(s + half - over, low(b), 0.5, over),
                    ]);
                }
            }
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.0,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Ramp {
                        knob: Knob::Fader(b),
                        to: pair.level,
                        beats: up,
                    },
                ),
                at(
                    s + from,
                    Move::Ramp {
                        knob: mid(a),
                        to: mids,
                        beats: over,
                    },
                ),
                at(
                    s + gives,
                    Move::Ramp {
                        knob: Knob::Fader(a),
                        to: 0.0,
                        beats: len - gives,
                    },
                ),
                at(s + len, Move::Stop { deck: a }),
                // The stopped deck's EQ back at rest for the track after.
                at(
                    s + len,
                    Move::Set {
                        knob: low(a),
                        to: 0.5,
                    },
                ),
                at(
                    s + len,
                    Move::Set {
                        knob: mid(a),
                        to: 0.5,
                    },
                ),
                at(
                    s + len,
                    Move::Set {
                        knob: high(a),
                        to: 0.5,
                    },
                ),
            ]);
            s + len
        }
        Style::Cut => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(b),
                        to: pair.level,
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                at(s + 4.0, Move::Stop { deck: a }),
            ]);
            s + 4.0
        }
        Style::EchoOut => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(
                    s - 4.0,
                    Move::Set {
                        knob: Knob::FxLevel,
                        to: 0.7,
                    },
                ),
                at(
                    s - 4.0,
                    Move::Press {
                        button: Button::Fx(a),
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                at(s, Move::Start { deck: b }),
                // In whole on the one, over the echo: a fade would leave a hole.
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(b),
                        to: pair.level,
                    },
                ),
                at(
                    s + 8.0,
                    Move::Press {
                        button: Button::Fx(a),
                    },
                ),
                at(s + 8.0, Move::Stop { deck: a }),
            ]);
            s + 8.0
        }
        Style::FilterSweep => {
            steps.extend([
                at(
                    s - 16.0,
                    Move::Set {
                        knob: low(b),
                        to: 0.5,
                    },
                ),
                at(
                    s - 16.0,
                    Move::Ramp {
                        knob: Knob::Filter(a),
                        to: SWEEP_LOW,
                        beats: 16.0,
                    },
                ),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(a),
                        to: 0.0,
                    },
                ),
                // The next filtered in from where the playing one was
                // filtered out to, so the level never jumps.
                at(
                    s,
                    Move::Set {
                        knob: Knob::Filter(b),
                        to: SWEEP_LOW,
                    },
                ),
                at(s, Move::Start { deck: b }),
                at(
                    s,
                    Move::Set {
                        knob: Knob::Fader(b),
                        to: pair.level,
                    },
                ),
                at(
                    s,
                    Move::Ramp {
                        knob: Knob::Filter(b),
                        to: 0.5,
                        beats: SWEEP_IN,
                    },
                ),
                // The playing deck, unheard, keeps the plan's beat until the
                // next is filtered in.
                at(
                    s + SWEEP_IN,
                    Move::Set {
                        knob: Knob::Filter(a),
                        to: 0.5,
                    },
                ),
                at(s + SWEEP_IN, Move::Stop { deck: a }),
            ]);
            s + SWEEP_IN
        }
        Style::DoubleDrop => {
            steps.extend(double_drop::steps(pair, s, f64::from(len)));
            s + f64::from(len)
        }
        Style::LoopRoll | Style::FakeOut | Style::QuickCut => {
            let (own, end) = match style {
                Style::LoopRoll => loop_roll::steps(pair, s),
                Style::FakeOut => fake_out::steps(pair, s),
                _ => quick_cut::steps(pair, s),
            };
            steps.extend(own);
            end
        }
    };
    steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    Plan {
        from: pair.from.id.clone(),
        to: pair.to.id.clone(),
        from_deck: a,
        to_deck: b,
        style,
        start: s,
        end,
        steps,
        why,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::sound::{BeatSound, Sound};
    use crate::music::track::fixture::{club, track};

    fn pair<'a>(from: &'a Profile, to: &'a Profile, now: f64) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now,
            night: 0.7,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        }
    }

    /// A 128 BPM song of verses and choruses: its second chorus ends at
    /// beat 256, two minutes in, its third at 384.
    fn song() -> Profile {
        use PhraseKind::*;
        track(
            "song",
            128.0,
            "8A",
            0.6,
            448,
            &[
                (Intro, 0, 32),
                (Up, 32, 96),
                (Chorus, 96, 128),
                (Up, 128, 192),
                (Chorus, 192, 224),
                (Chorus, 224, 256),
                (Down, 256, 288),
                (Up, 288, 320),
                (Chorus, 320, 384),
                (Outro, 384, 448),
            ],
        )
    }

    /// **A song that beat-mixes is left before its end**: at the first
    /// chorus's end past two minutes, the next under it 16 bars before and the
    /// blend over before its next chorus;
    /// a next armed later leaves it at the chorus after, and so does one let
    /// in part way through, which has played two minutes only then.
    #[test]
    fn a_pair_that_beat_mixes_leaves_the_song_early() {
        let (a, b) = (song(), club("b", 126.0, "8A", 0.6));
        assert_eq!(
            [0.0, 256.0, 257.0, 385.0].map(|beat| early_out(&a, beat, 0, Stay::HEIGHT)),
            [Some(256), Some(256), Some(384), None]
        );
        assert_eq!(early_out(&a, 0.0, 32, Stay::HEIGHT), Some(384));
        let early = |now| Pair {
            early: true,
            entered: 0,
            urban: false,
            ..pair(&a, &b, now)
        };
        let p = plan(&early(0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 192.0, 320.0));
        assert_eq!(
            p.why,
            "they beat-mix: out after the chorus, outro over intro (same keys)"
        );
        assert_eq!(plan(&early(230.0)).start, 320.0);
        assert_eq!(plan(&pair(&a, &b, 0.0)).start, 320.0, "may not be left");
    }

    /// **A song skipped is left at the next two bars of its phrase** the next
    /// can be ready by, however little of it has played, and gone four bars
    /// on; with too little of it left for that, at its last.
    #[test]
    fn a_song_skipped_is_left_at_the_soonest_phrase() {
        let (a, b) = (song(), club("b", 126.0, "8A", 0.6));
        let from = |now| {
            let p = plan_soonest(&pair(&a, &b, now));
            (p.style, p.start, p.end)
        };
        assert_eq!(from(0.0), (Style::Blend, 8.0, 24.0));
        assert_eq!(from(1.0), (Style::Blend, 8.0, 24.0));
        assert_eq!(from(3.0), (Style::Blend, 16.0, 32.0));
        assert_eq!(from(150.0), (Style::Blend, 160.0, 176.0));
        assert_eq!(from(400.0), (Style::Blend, 408.0, 424.0));
        assert_eq!(
            plan_soonest(&pair(&a, &b, 0.0)).why,
            "skipped: outro over intro (same keys)"
        );
    }

    /// **All that makes a next skipped to ready is still to come when it is
    /// armed**: none before is run. It is sought first, over by the time it is
    /// looped and synced, and that before it starts.
    #[test]
    fn a_next_skipped_to_is_made_ready_in_time() {
        let (a, b) = (song(), club("b", 126.0, "8A", 0.6));
        for now in [0.0, 1.0, 3.0, 150.0, 153.5, 400.0] {
            let p = plan_soonest(&pair(&a, &b, now));
            assert!(p.steps.iter().all(|s| s.at > now), "at {now}");
            let when = |want: fn(&Move) -> bool| {
                let found = p.steps.iter().find(|s| want(&s.act));
                found.map(|s| s.at).unwrap()
            };
            let seek = when(|m| matches!(m, Move::Seek { .. }));
            let sync = when(|m| matches!(m, Move::Match { .. }));
            let start = when(|m| matches!(m, Move::Start { .. }));
            assert_eq!((seek, sync, start), (now + 1.0, p.start - 4.0, p.start));
            assert!(sync - seek >= sought_in(0, 128.0), "at {now}");
        }
        assert_eq!(
            [0, 64, 87].map(|from| sought_in(from, 120.0)),
            [1.0, 2.0, 4.0]
        );
    }

    /// **A song the next cannot be beat-mixed with plays to its outro**: a
    /// tempo too far. Keys that clash are mixed on the drums, so it is left
    /// early for them too.
    #[test]
    fn a_pair_that_does_not_beat_mix_plays_the_song_out() {
        let a = song();
        let into = |b: &Profile| {
            let p = plan(&Pair {
                early: true,
                entered: 0,
                urban: false,
                ..pair(&a, b, 0.0)
            });
            (p.style, p.start, p.end)
        };
        assert_eq!(
            into(&club("far", 95.0, "8A", 0.6)),
            (Style::FilterSweep, 384.0, 392.0)
        );
        assert_eq!(
            into(&club("clash", 128.0, "2B", 0.6)),
            (Style::Drums, 224.0, 320.0)
        );
    }

    /// **A pair that meets in the middle leaves the song early too**: one
    /// more than 8% apart in tempo, once the playing deck has the beats before
    /// a chorus's end to ride its half; without them, at the chorus after; and
    /// one that may not be left early, at its outro.
    #[test]
    fn a_pair_that_meets_in_the_middle_leaves_the_song_early() {
        let (a, b) = (song(), club("b", 116.0, "8A", 0.6));
        let from = |early, now| {
            let p = plan(&Pair {
                early,
                ..pair(&a, &b, now)
            });
            (p.style, p.start, p.end)
        };
        // Half of the 12 BPM between them takes 192 beats, from the next bar;
        // the next comes in once it is ridden.
        assert_eq!(from(true, 0.0), (Style::Blend, 208.0, 320.0));
        assert_eq!(from(true, 59.0), (Style::Blend, 256.0, 320.0));
        assert_eq!(from(true, 64.0).1, 320.0);
        assert_eq!(from(false, 0.0).1, 320.0);
    }

    /// `song` sung from beat 32, as its verse begins, and over `beats`, each
    /// from and to.
    fn sung(beats: &[(u32, u32)]) -> Profile {
        let s = song();
        let ms = |b: u32| s.grid.ms_at(f64::from(b)).round() as u32;
        let lines = [(32, 48)].iter().chain(beats);
        let stretches: Vec<(u32, u32)> = lines.map(|&(a, b)| (ms(a), ms(b))).collect();
        let sound = s.sound.clone().sung(&stretches, &s.grid);
        Profile { sound, ..s }
    }

    /// **A song is left where nobody sings**: at its chorus's end when the
    /// voice stops with it; when the voice runs on, at the next phrase that
    /// is quiet for four bars, never one before the chorus; with no such
    /// phrase, four bars into one; and with none at all, at the chorus's end.
    #[test]
    fn a_song_is_left_where_nobody_sings() {
        let out = |beats: &[(u32, u32)]| early_out(&sung(beats), 0.0, 0, Stay::HEIGHT);
        assert_eq!(out(&[(100, 256)]), Some(256));
        assert_eq!(out(&[(192, 270)]), Some(288), "the next phrase");
        assert_eq!(out(&[(192, 270), (290, 320)]), Some(272), "in the phrase");
        assert_eq!(out(&[(192, 448)]), Some(256), "sung throughout");
    }

    /// **A song played to its outro finishes what it sings there**: rapped 48
    /// beats into it, the bass changes hands as the voice ends, the next under
    /// its last lines, and it slides away over the 16 left, and nothing of it
    /// is turned out before; R&B likewise, the next under it for four bars. An
    /// outro nobody sings in is left as it starts, and so is one sung to its
    /// last beat, its voice turned out.
    #[test]
    fn a_song_sung_into_its_outro_finishes_first() {
        let b = club("b", 128.0, "8A", 0.6);
        let lay = |a: &Profile, urban| {
            let p = Pair {
                urban,
                ..pair(a, &b, 200.0)
            };
            let (lay, _) = span(&p, Style::Blend);
            (lay.start, lay.start + lay.swap, lay.start + lay.len)
        };
        let rapped = sung(&[(300, 390), (394, 432)]);
        assert_eq!(lay(&rapped, false), (368, 432, 448));
        assert_eq!(lay(&rapped, true), (416, 432, 448));
        assert_eq!(hush(&rapped, 368, 64, 80), None);
        assert_eq!(lay(&song(), false), (320, 384, 448));
        assert_eq!(lay(&song(), true), (384, 416, 448));
        assert_eq!(lay(&sung(&[(300, 448)]), false), (320, 384, 448));
        assert_eq!(out_at(&pair(&rapped, &b, 200.0)), 432);
    }

    /// **A song is left while it still plays**: one that falls silent at beat
    /// 368 with a faint tail after is mixed out of on the last phrase that
    /// leaves eight bars of music, not over the outro marked on its tail.
    #[test]
    fn a_song_is_left_before_it_falls_silent() {
        let level = |v: u8| BeatSound {
            low: v,
            mid: v,
            high: v,
            held: v,
        };
        let runs = [(40, 368), (1, 16), (8, 64)];
        let beats = runs.iter().flat_map(|&(v, n)| vec![level(v); n]).collect();
        let a = Profile {
            sound: Sound::from_beats(beats),
            ..song()
        };
        let b = club("b", 128.0, "8A", 0.6);
        assert_eq!(out_point(&a, 200.0, BLEND_DEFAULT), 320);
        let (lay, _) = span(&pair(&a, &b, 200.0), Style::Blend);
        assert_eq!((lay.start + lay.swap, lay.start + lay.len), (320, 368));
        assert_eq!(out_point(&song(), 200.0, BLEND_DEFAULT), 384);
    }

    /// **A long song is left before three and a half minutes**: one at 120
    /// whose first chorus to end past two minutes ends at beat 520 is left
    /// at the last phrase before beat 420 nobody sings from, or, sung over
    /// from every one, at the last of them.
    #[test]
    fn a_long_song_is_left_sooner() {
        use PhraseKind::*;
        let phrases = [
            (Intro, 0, 32),
            (Up, 32, 320),
            (Down, 320, 384),
            (Chorus, 384, 520),
            (Outro, 520, 600),
        ];
        let long = track("long", 120.0, "8A", 0.6, 600, &phrases);
        assert_eq!(early_out(&long, 0.0, 0, Stay::HEIGHT), Some(320));
        assert_eq!(
            early_out(&long, 330.0, 0, Stay::HEIGHT),
            Some(384),
            "a chorus unsung"
        );
        assert_eq!(
            early_out(&long, 390.0, 0, Stay::HEIGHT),
            Some(520),
            "no phrase left"
        );
        let sound = long
            .sound
            .clone()
            .sung(&[(16_000, 30_000), (150_000, 200_000)], &long.grid);
        let sung = Profile { sound, ..long };
        assert_eq!(early_out(&sung, 0.0, 0, Stay::HEIGHT), Some(384));
    }

    /// **One sung all the way is waited on for four minutes**: with its
    /// chorus's end past them it is left at the last phrase before three and
    /// a half, short of them at that end.
    #[test]
    fn a_song_sung_throughout_is_left_on_a_phrase() {
        use PhraseKind::*;
        let sung = |end| {
            let phrases = [(Up, 0, 320), (Chorus, 320, end), (Outro, end, 600)];
            let t = track("s", 120.0, "8A", 0.6, 600, &phrases);
            let sound = t.sound.clone().sung(&[(0, 300_000)], &t.grid);
            early_out(&Profile { sound, ..t }, 0.0, 0, Stay::HEIGHT)
        };
        assert_eq!(sung(520), Some(320));
        assert_eq!(sung(460), Some(460));
    }

    /// **Out of a track with no outro a blend lasts 16 bars**, not all the
    /// track has left; its outro is laid over whole.
    #[test]
    fn a_track_with_no_outro_is_blended_over_16_bars() {
        use PhraseKind::*;
        let ends = |kind| {
            track(
                "a",
                128.0,
                "8A",
                0.8,
                486,
                &[(Up, 0, 352), (kind, 352, 486)],
            )
        };
        assert_eq!(blend_len(&ends(Chorus), 352), 64);
        assert_eq!(blend_len(&ends(Outro), 352), 128);
    }

    /// **A voice still up at the swap is turned out past the last line it
    /// finishes before it**, or at the swap when it sings all the way there,
    /// and the mids are back once the deck has stopped; one that is quiet at
    /// the swap is turned out there only if it sings again, and a voice that
    /// is over is left alone.
    #[test]
    fn a_voice_still_up_is_turned_out() {
        let twice = |a, b| sung(&[(192, 260), (a, b)]);
        assert_eq!(hush(&twice(280, 300), 256, 32, 64), Some(23));
        assert_eq!(hush(&twice(296, 300), 256, 32, 64), Some(32));
        assert_eq!(hush(&twice(268, 280), 256, 32, 64), None);
        assert_eq!(hush(&sung(&[(192, 300)]), 256, 32, 64), Some(32));
        assert_eq!(hush(&sung(&[(192, 260)]), 256, 32, 64), None);
        assert_eq!(hush(&song(), 256, 32, 64), None);
        let (a, b) = (sung(&[(192, 448)]), club("b", 128.0, "8A", 0.6));
        let p = plan(&Pair {
            early: true,
            entered: 0,
            urban: false,
            ..pair(&a, &b, 0.0)
        });
        let knob = Knob::Eq(1, Band::Mid);
        let mids: Vec<(f64, Move)> = moves(&p)
            .into_iter()
            .filter(|(_, m)| match m {
                Move::Set { knob: k, .. } | Move::Ramp { knob: k, .. } => *k == knob,
                _ => false,
            })
            .collect();
        assert_eq!(hush(&sung(&[(200, 300)]), 192, 64, 128), Some(64));
        assert_eq!((p.start, p.end), (192.0, 320.0));
        assert_eq!(
            mids,
            [
                (
                    256.0,
                    Move::Ramp {
                        knob,
                        to: 0.0,
                        beats: 4.0
                    }
                ),
                (320.0, Move::Set { knob, to: 0.5 }),
            ]
        );
    }

    fn moves(p: &Plan) -> Vec<(f64, Move)> {
        p.steps.iter().map(|s| (s.at, s.act)).collect()
    }

    #[test]
    fn tempo_gap_allows_half_and_double_time() {
        assert!((tempo_gap(128.0, 130.0) - 0.015625).abs() < 1e-6);
        assert!(tempo_gap(128.0, 64.0) < 1e-6);
        assert!(tempo_gap(87.0, 174.0) < 1e-6);
        assert!(tempo_gap(128.0, 100.0) > 0.2);
    }

    /// **Tracks up to 8% apart are blended**: 128 into 120 BPM is a blend,
    /// the next key locked so its key holds.
    #[test]
    fn a_pair_eight_percent_apart_blends() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 120.0, "8A", 0.6);
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!(p.style, Style::Blend);
        assert!(moves(&p).contains(&(144.0, Move::KeyLock { deck: 2 })));
    }

    /// **Two tempos meet in the middle**: 128 into 120 rides the playing
    /// deck to 124 over the 32 bars before the start, a BPM every eight, and
    /// the next back to 120 over 32 bars once alone; with too few beats
    /// before the start, the first ride is as long as they allow; and a pair
    /// under a BPM apart, or at double time, is not ridden.
    #[test]
    fn two_tempos_meet_in_the_middle() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 120.0, "8A", 0.6);
        let rides = |p: &Plan| -> Vec<(f64, Move)> {
            moves(p)
                .into_iter()
                .filter(|(_, m)| matches!(m, Move::Ride { .. }))
                .collect()
        };
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!(
            rides(&p),
            vec![
                (
                    32.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 124.0,
                        seconds: seconds(128.0, 128.0, 124.0)
                    }
                ),
                (
                    256.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 120.0,
                        seconds: seconds(128.0, 124.0, 120.0)
                    }
                ),
            ]
        );
        let late = plan(&pair(&a, &b, 150.0));
        assert_eq!(
            rides(&late)[0],
            (
                152.0,
                Move::Ride {
                    deck: 1,
                    bpm: 124.0,
                    seconds: seconds(72.0, 128.0, 124.0)
                }
            ),
            "from the next bar"
        );
        let short = Profile {
            duration_ms: 50_000,
            ..club("s", 120.0, "8A", 0.6)
        };
        assert_eq!(
            rides(&plan(&pair(&a, &short, 0.0)))[1].1,
            Move::Ride {
                deck: 2,
                bpm: 120.0,
                seconds: seconds(f64::from(short.beats()) / 2.0, 124.0, 120.0)
            },
            "over half a short track"
        );
        let close = club("c", 127.5, "8A", 0.6);
        assert!(rides(&plan(&pair(&a, &close, 0.0))).is_empty());
        let double = club("d", 64.0, "8A", 0.6);
        assert!(rides(&plan(&pair(&a, &double, 0.0))).is_empty());
    }

    /// **A blend of two club tracks**: the next under the playing one for 16
    /// bars before its outro, its fader rising all the way, and the outro
    /// sliding away over its eight; the playing deck ridden a BPM toward the
    /// next before it and the next ridden back to its own tempo after, the
    /// next key locked and synced; the treble changes hands over four bars,
    /// then the mids over four, then the bass over two, done as the outro
    /// starts; the playing track's EQ back at rest once stopped, every move
    /// on a bar — the exact plan.
    #[test]
    fn two_club_tracks_blend_outro_over_intro() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 126.0, "9A", 0.65);
        let p = plan(&Pair {
            night: 0.5,
            ..pair(&a, &b, 100.0)
        });
        assert_eq!(p.style, Style::Blend);
        assert_eq!(p.why, "outro over intro (adjacent keys)");
        assert_eq!((p.start, p.end), (160.0, 256.0));
        let low = |d| Knob::Eq(d, Band::Low);
        let mid = |d| Knob::Eq(d, Band::Mid);
        let high = |d| Knob::Eq(d, Band::High);
        let over = |knob, to, beats| Move::Ramp { knob, to, beats };
        assert_eq!(
            moves(&p),
            vec![
                (
                    128.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 127.0,
                        seconds: seconds(32.0, 128.0, 127.0)
                    }
                ),
                (136.0, Move::Seek { deck: 2, beat: 0 }),
                (144.0, Move::KeyLock { deck: 2 }),
                (144.0, Move::Loop { deck: 2, beats: 16 }),
                (144.0, Move::Match { deck: 2 }),
                (
                    144.0,
                    Move::Set {
                        knob: Knob::Fader(2),
                        to: 0.0
                    }
                ),
                (
                    144.0,
                    Move::Set {
                        knob: Knob::Filter(2),
                        to: 0.5
                    }
                ),
                (
                    144.0,
                    Move::Set {
                        knob: high(2),
                        to: HIGH_OUT
                    }
                ),
                (
                    144.0,
                    Move::Set {
                        knob: mid(2),
                        to: MID_OUT
                    }
                ),
                (
                    144.0,
                    Move::Set {
                        knob: Knob::Crossfader,
                        to: 0.5
                    }
                ),
                (
                    144.0,
                    Move::Set {
                        knob: low(2),
                        to: 0.0
                    }
                ),
                (160.0, Move::Start { deck: 2 }),
                (
                    160.0,
                    Move::Ramp {
                        knob: Knob::Fader(2),
                        to: 1.0,
                        beats: 64.0
                    }
                ),
                (192.0, over(high(1), HIGH_OUT, 16.0)),
                (192.0, over(high(2), 0.5, 16.0)),
                (208.0, over(mid(2), 0.5, 16.0)),
                (216.0, over(low(1), 0.0, 8.0)),
                (216.0, over(low(2), 0.5, 8.0)),
                (224.0, over(mid(1), MID_OUT, 32.0)),
                (224.0, over(Knob::Fader(1), 0.0, 32.0)),
                (232.0, Move::ExitLoop { deck: 2 }),
                (256.0, Move::Stop { deck: 1 }),
                (
                    256.0,
                    Move::Set {
                        knob: low(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Set {
                        knob: mid(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Set {
                        knob: high(1),
                        to: 0.5
                    }
                ),
                (
                    256.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 126.0,
                        seconds: seconds(32.0, 127.0, 126.0)
                    }
                ),
            ]
        );
        assert!(
            p.steps.iter().all(|s| s.at % 4.0 == 0.0),
            "every move on a bar"
        );
    }

    /// **The start leaves time to arm**: with the outro too close, the last
    /// boundary that leaves a blend's room is taken — or, past it, the next
    /// bar, the blend as long as what is left of the track.
    #[test]
    fn the_start_is_never_inside_the_lead() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 128.0, "8A", 0.6);
        let late = plan(&pair(&a, &b, 200.0));
        assert_eq!((late.start, late.end), (200.0 + LEAD, 256.0));
        let early = plan(&pair(&a, &b, 0.0));
        assert_eq!(early.start, 160.0);
    }

    /// A song with no outro, its last phrase from 224 to 288.
    fn no_outro() -> Profile {
        use PhraseKind::*;
        let phrases = [(Up, 0, 32), (Chorus, 32, 224), (Up, 224, 288)];
        track("a", 128.0, "8A", 0.5, 288, &phrases)
    }

    /// One at `bpm` with no intro.
    fn no_intro(bpm: f32) -> Profile {
        track("c", bpm, "8A", 0.5, 256, &[(PhraseKind::Chorus, 0, 256)])
    }

    /// **An echo out meets in the middle too**: a next 8.6% slower is
    /// synced, so the playing one rides half way down before the start and
    /// the next, alone after the echo's tail, rides on to its own tempo over
    /// half its 255 beats — neither heard more than 4.3% off its own.
    #[test]
    fn an_echo_out_rides_like_a_blend() {
        let (a, b) = (no_outro(), no_intro(117.0));
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!(p.style, Style::EchoOut);
        assert_eq!((p.start, p.end), (224.0, 232.0));
        let rides: Vec<(f64, Move)> = moves(&p)
            .into_iter()
            .filter(|(_, m)| matches!(m, Move::Ride { .. }))
            .collect();
        assert_eq!(
            rides,
            vec![
                (
                    48.0,
                    Move::Ride {
                        deck: 1,
                        bpm: 122.5,
                        seconds: 176.0 * 60.0 / 125.25
                    }
                ),
                (
                    232.0,
                    Move::Ride {
                        deck: 2,
                        bpm: 117.0,
                        seconds: 127.5 * 60.0 / 119.75
                    }
                ),
            ]
        );
    }

    /// **A clash a semitone puts right is a blend**: the next's key is moved
    /// after its key lock, before it starts; two keys that mix are left as
    /// they are.
    #[test]
    fn a_clash_a_semitone_reaches_is_blended() {
        let a = club("a", 128.0, "8A", 0.5);
        let p = plan(&pair(&a, &club("c", 128.0, "3B", 0.5), 0.0));
        assert_eq!(p.style, Style::Blend);
        assert_eq!(p.why, "8A → 3B clash: brought in a semitone down, in 8B");
        let place = |m: &Move| p.steps.iter().position(|s| s.act == *m).unwrap();
        let nudge = Move::Nudge {
            deck: 2,
            semitones: -1,
        };
        assert!(place(&nudge) > place(&Move::KeyLock { deck: 2 }));
        assert_eq!(
            (p.steps[place(&nudge)].at, p.nudged()),
            (p.start - 16.0, -1)
        );
        let same = plan(&pair(&a, &club("b", 128.0, "9A", 0.5), 0.0));
        assert_eq!((same.style, same.nudged()), (Style::Blend, 0));
    }

    /// **Keys that clash are mixed on the drums**: the next comes in with its
    /// mids and its bass out, on its hats; bass and treble swap on the
    /// phrase, the playing one's melody is gone four beats later, and the
    /// next's comes in then.
    #[test]
    fn a_clash_comes_in_on_its_drums() {
        let a = club("a", 128.0, "8A", 0.5);
        let clash = club("c", 128.0, "2B", 0.5);
        let p = plan(&pair(&a, &clash, 0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Drums, 160.0, 256.0));
        assert_eq!(
            p.why,
            "8A → 2B clash: its drums first, its melody once the other is gone"
        );
        let set = |deck, band, to| Move::Set {
            knob: Knob::Eq(deck, band),
            to,
        };
        let over = |deck, band, to, beats| Move::Ramp {
            knob: Knob::Eq(deck, band),
            to,
            beats,
        };
        let m: Vec<(f64, Move)> = moves(&p)
            .into_iter()
            .filter(|(_, m)| {
                matches!(
                    m,
                    Move::Press { .. }
                        | Move::Set {
                            knob: Knob::Eq(..),
                            ..
                        }
                        | Move::Ramp {
                            knob: Knob::Eq(..),
                            ..
                        }
                        | Move::Stop { .. }
                )
            })
            .collect();
        assert_eq!(
            m,
            [
                (144.0, set(2, Band::High, 0.5)),
                (144.0, set(2, Band::Mid, 0.0)),
                (144.0, set(2, Band::Low, 0.0)),
                (192.0, over(1, Band::High, 0.2, 16.0)),
                (192.0, over(2, Band::High, 0.5, 16.0)),
                (216.0, over(1, Band::Low, 0.0, 8.0)),
                (216.0, over(2, Band::Low, 0.5, 8.0)),
                (224.0, over(1, Band::Mid, 0.0, 4.0)),
                (228.0, set(2, Band::Mid, 0.5)),
                (256.0, Move::Stop { deck: 1 }),
                (256.0, set(1, Band::Low, 0.5)),
                (256.0, set(1, Band::Mid, 0.5)),
                (256.0, set(1, Band::High, 0.5)),
            ]
        );
    }

    #[test]
    fn no_outro_echoes_out_a_lift_cuts_and_a_tempo_gap_sweeps() {
        let p = plan(&pair(&no_outro(), &no_intro(128.0), 0.0));
        assert_eq!(p.style, Style::EchoOut);
        assert_eq!(p.why, "no outro and no intro to lay together: echo out");
        assert!(moves(&p).contains(&(
            220.0,
            Move::Press {
                button: Button::Fx(1)
            }
        )));
        assert_eq!(p.end, 232.0);

        let a = club("a", 128.0, "8A", 0.5);
        let lift = club("l", 128.0, "8A", 0.8);
        let p = plan(&pair(&a, &lift, 0.0));
        assert_eq!(p.style, Style::Cut);
        assert_eq!(p.why, "a lift of 0.30: cut in on the phrase");
        assert!(moves(&p).contains(&(224.0, Move::Start { deck: 2 })));
        assert!(moves(&p).contains(&(
            224.0,
            Move::Set {
                knob: Knob::Fader(1),
                to: 0.0
            }
        )));

        let slow = club("s", 100.0, "8A", 0.5);
        let p = plan(&pair(&a, &slow, 0.0));
        assert_eq!(p.style, Style::FilterSweep);
        assert_eq!(
            p.why,
            "128 → 100 BPM is too far to blend: filter out, then in"
        );
        assert!(moves(&p).contains(&(
            208.0,
            Move::Ramp {
                knob: Knob::Filter(1),
                to: 0.1,
                beats: 16.0
            }
        )));
    }

    /// **Dance music lies together the long way**: the next comes in under the
    /// playing track up to 16 bars before it gives way, the bass changes hands
    /// there, and up to 16 bars are left after; more room than that puts the
    /// change later; no more run-in than there is time for, in whole phrases;
    /// with none, the change is half way.
    #[test]
    fn a_blend_lies_under_the_end_of_the_song() {
        let lay = |out, room, from| {
            let l = Lay::under(out, room, 64, from, LAY_IN);
            (l.start, l.swap, l.len)
        };
        assert_eq!(lay(256, 64, 0.0), (192, 64, 128));
        assert_eq!(lay(256, 16, 0.0), (192, 64, 80));
        assert_eq!(lay(384, 128, 0.0), (384, 64, 128));
        assert_eq!(lay(384, 96, 0.0), (352, 64, 128));
        assert_eq!(lay(256, 64, 214.5), (224, 32, 96));
        assert_eq!(lay(256, 64, 250.0), (256, 32, 64));
        assert_eq!(
            Lay::even(256, 64),
            Lay {
                start: 256,
                swap: 32,
                hold: 0,
                len: 64
            }
        );
    }

    /// **R&B and hip hop are not laid under the hook**: over its end alone.
    #[test]
    fn urban_blends_stay_short() {
        let (a, b) = (song(), club("b", 126.0, "8A", 0.6));
        let p = plan(&Pair {
            early: true,
            urban: true,
            ..pair(&a, &b, 0.0)
        });
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 256.0, 320.0));
    }

    /// **A long blend lasts its phrases and swaps the bass on one**: a
    /// 32-bar outro over a 32-bar intro blends 128 beats and swaps at 64;
    /// phrases unknown, 16 bars; the swap of any length on its phrase.
    #[test]
    fn a_long_blend_swaps_on_a_phrase() {
        use PhraseKind::*;
        let long = |id| {
            track(
                id,
                124.0,
                "8A",
                0.6,
                512,
                &[(Intro, 0, 128), (Chorus, 128, 384), (Outro, 384, 512)],
            )
        };
        let (a, b) = (long("a"), long("b"));
        let p = plan(&pair(&a, &b, 0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 384.0, 512.0));
        assert!(moves(&p).contains(&(
            440.0,
            Move::Ramp {
                knob: Knob::Eq(1, Band::Low),
                to: 0.0,
                beats: 8.0
            }
        )));
        assert_eq!(swap_at(16), 8);
        assert_eq!(swap_at(32), 16);
        assert_eq!(swap_at(48), 32, "the phrase nearest 24");
        assert_eq!(swap_at(64), 32);
        assert_eq!(swap_at(96), 48);
        assert_eq!(swap_at(128), 64);
    }

    fn short_intro(intro: u32) -> Profile {
        use PhraseKind::*;
        track(
            "b",
            128.0,
            "8A",
            0.6,
            200,
            &[(Intro, 0, intro), (Chorus, intro, 184), (Outro, 184, 200)],
        )
    }

    fn loops(p: &Plan) -> Vec<(f64, Move)> {
        moves(p)
            .into_iter()
            .filter(|(_, m)| matches!(m, Move::Loop { .. } | Move::ExitLoop { .. }))
            .collect()
    }

    /// **A short intro is looped to the outro's length**: a 4-bar intro
    /// under a 24-bar blend loops its 4 bars five times more, set on the
    /// cued deck before it is synced and left half way through its last
    /// pass, so the intro ends as the blend does.
    #[test]
    fn a_short_intro_is_looped_to_the_outros_length() {
        let a = club("a", 128.0, "8A", 0.6);
        let p = plan(&pair(&a, &short_intro(16), 0.0));
        assert_eq!((p.style, p.start, p.end), (Style::Blend, 160.0, 256.0));
        assert_eq!(
            loops(&p),
            vec![
                (144.0, Move::Loop { deck: 2, beats: 16 }),
                (248.0, Move::ExitLoop { deck: 2 }),
            ]
        );
        assert_eq!(
            moves(&p)[..4],
            [
                (136.0, Move::Seek { deck: 2, beat: 0 }),
                (144.0, Move::KeyLock { deck: 2 }),
                (144.0, Move::Loop { deck: 2, beats: 16 }),
                (144.0, Move::Match { deck: 2 }),
            ],
            "sought, then looped, before it is synced"
        );
    }

    /// **An entry is brought in by its moves**: sought to its beat first,
    /// looped, and left half way through its last pass, the mids back with it
    /// when the loop is not clean of itself; four bars halved to one by two
    /// presses, a beat into the pass. The plan cues such a loop with its mids
    /// and its bass out and its hats up.
    #[test]
    fn an_entry_is_sought_looped_and_left() {
        let e = Entry {
            at: 48,
            beats: 4,
            passes: 3,
            halved: None,
            mids_out: true,
        };
        let halved = Entry {
            beats: 16,
            passes: 2,
            halved: Some(3),
            mids_out: false,
            ..e
        };
        let half = Move::Press {
            button: Button::LoopHalf(2),
        };
        assert_eq!(
            entering(&Enter::Looped(halved), 2, 224.0)
                .iter()
                .map(|s| (s.at, s.act))
                .collect::<Vec<_>>()[1..],
            [
                (208.0, Move::Loop { deck: 2, beats: 16 }),
                (257.0, half),
                (257.0, half),
                (270.0, Move::ExitLoop { deck: 2 }),
            ]
        );
        let steps: Vec<(f64, Move)> = entering(&Enter::Looped(e), 2, 224.0)
            .into_iter()
            .map(|s| (s.at, s.act))
            .collect();
        let set = |band, to| Move::Set {
            knob: Knob::Eq(2, band),
            to,
        };
        assert_eq!(
            steps,
            vec![
                (199.0, Move::Seek { deck: 2, beat: 48 }),
                (208.0, Move::Loop { deck: 2, beats: 4 }),
                (238.0, Move::ExitLoop { deck: 2 }),
            ]
        );
        let (a, b) = (club("a", 128.0, "8A", 0.6), club("b", 128.0, "8A", 0.6));
        let p = build(
            &pair(&a, &b, 0.0),
            Style::Blend,
            String::new(),
            Lay::even(224, 32),
            &Enter::Looped(e),
        );
        assert!(moves(&p).contains(&(238.0, set(Band::Mid, 0.5))));
        let cued: Vec<Move> = moves(&p)
            .into_iter()
            .filter(|(at, m)| {
                *at == 208.0
                    && matches!(
                        m,
                        Move::Set {
                            knob: Knob::Eq(..),
                            ..
                        }
                    )
            })
            .map(|(_, m)| m)
            .collect();
        assert_eq!(
            cued,
            [
                set(Band::High, 0.5),
                set(Band::Mid, 0.0),
                set(Band::Low, 0.0)
            ]
        );
        let run = |beat| -> Vec<(f64, Move)> {
            entering(&Enter::Run(beat), 2, 224.0)
                .into_iter()
                .map(|s| (s.at, s.act))
                .collect()
        };
        assert_eq!(run(16), [(200.0, Move::Seek { deck: 2, beat: 16 })]);
        assert_eq!(
            run(0),
            [(200.0, Move::Seek { deck: 2, beat: 0 })],
            "its file starts before its first downbeat"
        );
        assert_eq!(
            run(896),
            [(172.0, Move::Seek { deck: 2, beat: 896 })],
            "fifty-six jumps, begun sooner"
        );
    }

    /// **A sweep brings the next in at its own tempo, filtered in**: too far
    /// to blend, its sync is let go and its tempo reset rather than matched,
    /// and it rises out of the filter the playing one went into while the
    /// playing one, unheard, keeps the plan's beat until it is in.
    #[test]
    fn a_sweep_comes_in_at_its_own_tempo_filtered_in() {
        let a = club("a", 98.0, "8A", 0.6);
        let b = club("b", 115.0, "8A", 0.6);
        let p = plan(&pair(&a, &b, 100.0));
        assert_eq!(p.style, Style::FilterSweep);
        let s = p.start;
        let m = moves(&p);
        assert!(m.contains(&(
            s - 16.0,
            Move::Own {
                deck: 2,
                bpm: 115.0
            }
        )));
        assert!(!m.iter().any(|(_, x)| matches!(x, Move::Match { .. })));
        let filter = |deck| Knob::Filter(deck);
        assert!(m.contains(&(
            s,
            Move::Set {
                knob: filter(2),
                to: SWEEP_LOW
            }
        )));
        assert!(m.contains(&(
            s,
            Move::Ramp {
                knob: filter(2),
                to: 0.5,
                beats: SWEEP_IN
            }
        )));
        assert!(m.contains(&(s + SWEEP_IN, Move::Stop { deck: 1 })));
        assert_eq!(p.end, s + SWEEP_IN);
    }

    /// **Meeting in the middle blends wider gaps**: 128 into 116 (9.4%) is a
    /// blend when the playing deck has the 192 beats to ride 6 BPM before the
    /// start, a sweep when it has not; 128 into 112 (12.5%) never is.
    #[test]
    fn a_ridden_pair_blends_up_to_twelve_percent() {
        let a = club("a", 128.0, "8A", 0.6);
        let b = club("b", 116.0, "8A", 0.6);
        assert_eq!(plan(&pair(&a, &b, 0.0)).style, Style::Blend);
        assert_eq!(plan(&pair(&a, &b, 100.0)).style, Style::FilterSweep);
        let far = club("f", 112.0, "8A", 0.6);
        assert_eq!(plan(&pair(&a, &far, 0.0)).style, Style::FilterSweep);
    }
}
