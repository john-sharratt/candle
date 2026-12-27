//! The midnight leg (§5.1): the plan that lands the midnight track's drop
//! on 00:00:00, as a DJ times a countdown. The handover starts on a phrase
//! of the playing track; the midnight track runs straight from a bar of its
//! own to its drop, with no entry loop to hold it back. When blended the
//! blend ends on the drop, or, out of a track that is over before then, ahead
//! of it, the midnight track's own build leading there: either way the drop
//! comes in alone and with its bass.
//! The beats from now to the drop rarely fill the seconds to midnight at
//! the playing tempo, so the playing track is nudged, by a ride of at most
//! [`NUDGE`], to the tempo at which they do. Of the phrases and entry bars
//! that could carry the drop, the one laying the fewest sung beats of one
//! track over the other's is taken, and of those the one needing the least
//! nudge.

use std::cmp::Reverse;

use super::method::ordinary::best;
use super::night::RUN_IN;
use super::transition::{
    build, first_bar, ride_beats, seconds, seek_lead, tempo_gap, Enter, Lay, Pair, BLEND_DEFAULT,
    BLEND_MAX, BLEND_MIN, LEAD, TEMPO_BLEND,
};
use crate::plan::{Move, Plan, Step, Style};

/// The most the playing track's tempo is nudged, as a share: under what a
/// dancefloor hears.
pub const NUDGE: f32 = 0.02;
/// A nudge smaller than this, in BPM, is not ridden.
const STILL: f32 = 0.01;
/// The beats a cut, an echo-out or a sweep plays on past its start.
const TAIL: u32 = 8;

/// The midnight leg's plan, the playing track's tempo it rides to, and
/// whether the drop lands on midnight or the nudge could not reach it.
#[derive(Debug, Clone, PartialEq)]
pub struct Landing {
    pub plan: Plan,
    pub bpm: f32,
    pub lands: bool,
}

/// The next's tempo synced to a master at `master`: the octave of it
/// nearest the next's own `own`, as beat sync takes it.
fn synced(master: f32, own: f32) -> f32 {
    [master, master * 2.0, master / 2.0]
        .into_iter()
        .min_by(|x, y| (x / own - 1.0).abs().total_cmp(&(y / own - 1.0).abs()))
        .unwrap_or(master)
}

/// One way to carry the drop: the playing track's phrase the next starts
/// on, the beats the next runs from there to its drop, and the playing
/// track's beats the two are heard together for.
#[derive(Debug, Clone, Copy)]
struct Way {
    start: u32,
    run: u32,
    together: u32,
}

impl Way {
    /// The way from `start` over `run` beats out of a track of `total`:
    /// `blended` to the drop, or, further from it than a blend lasts, for as
    /// long as the playing track has left, [`BLEND_DEFAULT`] at most; else
    /// heard together for [`TAIL`]. `None` when the playing track is over
    /// before that.
    fn new(start: u32, run: u32, total: u32, blended: bool) -> Option<Way> {
        let left = total.checked_sub(start)?;
        let together = match blended {
            true if run <= BLEND_MAX => run,
            true => (left / BLEND_MIN * BLEND_MIN).clamp(BLEND_MIN, BLEND_DEFAULT),
            false => TAIL,
        };
        (together <= left).then_some(Way {
            start,
            run,
            together,
        })
    }

    /// Whether the next runs on alone to its drop.
    fn alone(&self) -> bool {
        self.run > self.together
    }
}

/// What a way is timed by: the playing track at `bpm` on beat `now`, the
/// ride starting on beat `ride_at`, and the next's own tempo `own`, synced
/// to the playing one or at its own.
struct Clock {
    now: f64,
    bpm: f32,
    ride_at: f64,
    own: f32,
    synced: bool,
}

impl Clock {
    /// The seconds the next takes from its start to its drop on way `w`, the
    /// playing track at `to`: at the tempo it is synced to while the two
    /// play, then, left alone short of its drop, riding to its own.
    fn run_seconds(&self, w: Way, to: f32) -> f64 {
        let run = w.run;
        let next = match self.synced {
            true => synced(to, self.own),
            false => self.own,
        };
        let (per_second, own) = (next as f64 / 60.0, self.own as f64 / 60.0);
        let tail = w.together as f64 * 60.0 / to as f64;
        let alone = run as f64 - tail * per_second;
        if !w.alone() || alone <= 0.0 || (next - self.own).abs() <= STILL {
            return run as f64 / per_second;
        }
        let ridden = ride_beats(next - self.own);
        let ride = seconds(ridden, next, self.own);
        if alone >= ridden {
            return tail + ride + (alone - ridden) / own;
        }
        // The drop comes while it is still riding: `alone` beats at a tempo
        // that changes by `pull` a second.
        let pull = (own - per_second) / ride;
        tail + ((per_second * per_second + 2.0 * pull * alone).sqrt() - per_second) / pull
    }

    /// The seconds from now to the drop, the playing track nudged to
    /// `to`; `None` when the ride would not be over by the way's start.
    fn to_drop(&self, w: Way, to: f32) -> Option<f64> {
        let ride = match (to - self.bpm).abs() > STILL {
            true => seconds(ride_beats(to - self.bpm), self.bpm, to),
            false => 0.0,
        };
        let riding = (self.bpm + to) as f64 / 2.0 * ride / 60.0;
        let after = w.start as f64 - self.ride_at - riding;
        if after < 0.0 {
            return None;
        }
        Some(
            (self.ride_at - self.now) * 60.0 / self.bpm as f64
                + ride
                + after * 60.0 / to as f64
                + self.run_seconds(w, to),
        )
    }

    /// The tempo within the nudge, and within what a ride can reach by the
    /// way's start, that brings the drop `secs` from now on way `w`, and by
    /// how many seconds it misses; `None` when the start is not ahead of
    /// the ride.
    fn tempo(&self, w: Way, secs: f64) -> Option<(f32, f64)> {
        let reach = (w.start as f64 - self.ride_at) / ride_beats(1.0) * 0.99;
        let span = (self.bpm * NUDGE).min(reach.max(0.0) as f32);
        let (mut lo, mut hi) = (self.bpm - span, self.bpm + span);
        let (slow, fast) = (self.to_drop(w, lo)?, self.to_drop(w, hi)?);
        if secs > slow {
            return Some((lo, secs - slow));
        }
        if secs < fast {
            return Some((hi, fast - secs));
        }
        for _ in 0..48 {
            let mid = (lo + hi) / 2.0;
            match self.to_drop(w, mid)? > secs {
                true => lo = mid,
                false => hi = mid,
            }
        }
        Some(((lo + hi) / 2.0, 0.0))
    }
}

/// The beats the two are heard together for on way `w`, the next from its
/// beat `drop - run`, that both are sung on.
fn clash(pair: &Pair<'_>, w: Way, drop: u32) -> u32 {
    let both =
        |b: &u32| pair.from.sound.sings(w.start + b) && pair.to.sound.sings(drop - w.run + b);
    (0..w.together).filter(both).count() as u32
}

/// The plan that lands `drop`, a beat of the next, `secs` from now, the
/// playing track at `bpm` now; `None` when no phrase of the playing track is
/// left to start it on.
pub fn land(pair: &Pair<'_>, bpm: f32, secs: f64, drop: u32) -> Option<Landing> {
    let own = pair.to.grid.bpm;
    let stretched = |master: f32| tempo_gap(master, own) > TEMPO_BLEND;
    // With no loop to hold the next back, its drums alone would run through
    // its whole build: two keys that clash are echoed out. Nor is there a
    // ride to meet in the middle on: a next that would be stretched to the
    // playing tempo is swept in at its own.
    let (style, why) = match best(pair) {
        _ if stretched(bpm) => (
            Style::FilterSweep,
            format!(
                "{bpm:.0} → {own:.0} BPM is too far to lead into midnight on: filter out, then in"
            ),
        ),
        (Style::Drums, ..) => (Style::EchoOut, "their keys clash: echo out".to_string()),
        (style, _, why) => (style, why),
    };
    let clock = Clock {
        now: pair.now,
        bpm,
        ride_at: first_bar(pair.now),
        own,
        synced: style != Style::FilterSweep,
    };
    let blended = style == Style::Blend;
    let total = pair.from.beats();
    let runs: Vec<u32> = (0..=drop)
        .rev()
        .step_by(4)
        .map(|enter| drop - enter)
        .filter(|&run| !blended || run >= BLEND_MIN)
        .collect();
    // Of the ways that land, one that does not stretch the next, then a blend that ends on the drop before one ahead
    // of it, and one unblended with the build heard, and little but it,
    // before others; then the fewest voices together, then the least nudge;
    // failing that, the one that misses by least.
    let build_up = BLEND_DEFAULT.min(drop)..=RUN_IN;
    let fits = |w: &Way| match blended {
        true => !w.alone(),
        false => build_up.contains(&w.run),
    };
    let mut best: Option<(Way, f32, f64, u32)> = None;
    for start in pair.from.boundaries() {
        if (start as f64) < pair.now + LEAD {
            continue;
        }
        for &run in &runs {
            if f64::from(start) < pair.now + seek_lead(drop - run) {
                continue;
            }
            let Some(w) = Way::new(start, run, total, blended) else {
                continue;
            };
            let Some((to, miss)) = clock.tempo(w, secs) else {
                continue;
            };
            let voices = match blended {
                true => clash(pair, w, drop),
                false => 0,
            };
            let better = best.is_none_or(|(b, t, m, v)| {
                (
                    -miss,
                    !(clock.synced && stretched(to)),
                    fits(&w),
                    Reverse(voices),
                    -(to - bpm).abs(),
                    run,
                    Reverse(start),
                ) > (
                    -m,
                    !(clock.synced && stretched(t)),
                    fits(&b),
                    Reverse(v),
                    -(t - bpm).abs(),
                    b.run,
                    Reverse(b.start),
                )
            });
            if better {
                best = Some((w, to, miss, voices));
            }
        }
    }
    let (w, to, miss, _) = best?;
    let lands = miss == 0.0;
    let why = match lands {
        true => format!("{why}; timed so the drop lands on midnight"),
        false => format!("{why}; as near midnight as the nudge allows"),
    };
    let enter = Enter::Run(drop - w.run);
    let mut plan = build(pair, style, why, Lay::even(w.start, w.together), &enter);
    if (to - bpm).abs() > STILL {
        plan.steps.push(Step {
            at: clock.ride_at,
            act: Move::Ride {
                deck: pair.from_deck,
                bpm: to,
                seconds: seconds(ride_beats(to - bpm), bpm, to),
            },
        });
    }
    // Synced to the playing one, the next rides back to its own tempo once
    // it is alone.
    let next = synced(to, clock.own);
    if clock.synced && (next - clock.own).abs() > STILL {
        plan.steps.push(Step {
            at: plan.end,
            act: Move::Ride {
                deck: pair.to_deck,
                bpm: clock.own,
                seconds: seconds(ride_beats(next - clock.own), next, clock.own),
            },
        });
    }
    plan.steps.sort_by(|x, y| x.at.total_cmp(&y.at));
    Some(Landing {
        plan,
        bpm: to,
        lands,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::music::track::fixture::{club, track};
    use crate::music::{PhraseKind, Profile};

    fn pair<'a>(from: &'a Profile, to: &'a Profile, now: f64) -> Pair<'a> {
        Pair {
            from,
            from_deck: 1,
            to,
            to_deck: 2,
            now,
            night: 0.8,
            level: 1.0,
            early: false,
            entered: 0,
            urban: false,
        }
    }

    /// The seconds from beat `now` of the playing track, at `bpm` and
    /// ridden as `plan` says, until the next, `to`, reaches `drop`, synced
    /// to it from the start: what the decks would do, step by step.
    fn played(plan: &Plan, to: &Profile, now: f64, bpm: f32, drop: u32) -> f64 {
        let ride = plan.steps.iter().find_map(|s| match s.act {
            Move::Ride {
                deck: 1,
                bpm,
                seconds,
            } => Some((s.at, bpm, seconds)),
            _ => None,
        });
        let enter = plan.steps.iter().find_map(|s| match s.act {
            Move::Seek { deck: 2, beat } => Some(beat as f64),
            _ => None,
        });
        let dt = 0.001;
        let (mut t, mut beat, mut tempo) = (0.0, now, bpm as f64);
        let mut riding: Option<(f64, f64, f64)> = None;
        while beat < plan.start {
            if let Some((at, to, secs)) = ride {
                if riding.is_none() && beat >= at {
                    riding = Some((t, to as f64, secs));
                }
            }
            if let Some((t0, to, secs)) = riding {
                let f = ((t - t0) / secs).min(1.0);
                tempo = bpm as f64 + (to - bpm as f64) * f;
            }
            beat += tempo / 60.0 * dt;
            t += dt;
        }
        // The next, synced until the blend is over, then ridden to its own.
        let mut next = synced(tempo as f32, to.grid.bpm) as f64;
        let own = plan.steps.iter().find_map(|s| match s.act {
            Move::Ride {
                deck: 2,
                bpm,
                seconds,
            } => Some((bpm as f64 - next, seconds)),
            _ => None,
        });
        let over = t + (plan.end - beat) * 60.0 / tempo;
        let mut heard = enter.unwrap_or(0.0) + (beat - plan.start) * next / tempo;
        let first = next;
        while heard < drop as f64 {
            if let Some((by, secs)) = own.filter(|_| t >= over) {
                next = first + by * ((t - over) / secs).min(1.0);
            }
            heard += next / 60.0 * dt;
            t += dt;
        }
        t - (heard - drop as f64) * 60.0 / next
    }

    /// **A next too far off the playing tempo is not stretched to it**: 126
    /// into 138 is 9%, so it is swept in at its own; 130 into 138 is blended.
    #[test]
    fn a_next_too_far_off_is_led_in_at_its_own_tempo() {
        let to = club("to", 138.0, "8A", 0.85);
        let style = |bpm: f32, secs: f64| {
            let from = club("from", bpm, "8A", 0.8);
            let l = land(&pair(&from, &to, 0.0), bpm, secs, 128).unwrap();
            (l.plan.style, l.lands)
        };
        assert_eq!(style(126.0, 150.0), (Style::FilterSweep, true));
        assert_eq!(style(130.0, 110.0), (Style::Blend, true));
    }

    /// **A track that is over long before midnight still lands it**: blended
    /// out of one 115 s long, the next runs on alone through its build to a
    /// drop 448 beats in, 230 s from now, and played out step by step is on
    /// it within a tenth of a beat of midnight.
    #[test]
    fn a_track_over_before_midnight_is_blended_ahead_of_the_drop() {
        use PhraseKind::*;
        let from = club("from", 134.0, "8A", 0.8);
        let phrases = [
            (Intro, 0, 64),
            (Up, 64, 448),
            (Chorus, 448, 576),
            (Outro, 576, 640),
        ];
        let to = track("to", 136.0, "8A", 0.85, 640, &phrases);
        let l = land(&pair(&from, &to, 0.0), 134.0, 230.0, 448).unwrap();
        assert!(l.lands, "{l:?}");
        assert_eq!(l.plan.style, Style::Blend);
        assert!(l.plan.end - l.plan.start >= 16.0);
        assert!(l.plan.end <= 256.0, "over with the playing track");
        let off = played(&l.plan, &to, 0.0, 134.0, 448) - 230.0;
        assert!(off.abs() * 136.0 / 60.0 < 0.1, "{off} s off");
    }

    /// **The drop lands on the second, the handover on a phrase**: a 134
    /// BPM track on beat 100.3 blended into a 136 BPM midnight track whose
    /// drop is beat 64, 70.5 s before midnight — 157.4 beats at 134, where
    /// the playing track has 155.7 to its end. The playing track is nudged
    /// under 2%, the next starts on its outro's phrase, sought to beat 32,
    /// and runs straight to its drop as the blend ends there; played out
    /// step by step the drop falls within a tenth of a beat of midnight.
    #[test]
    fn the_drop_lands_on_midnight() {
        let from = club("from", 134.0, "8A", 0.8);
        let to = club("to", 136.0, "8A", 0.85);
        let secs = 70.5;
        let l = land(&pair(&from, &to, 100.3), 134.0, secs, 64).unwrap();
        assert!(l.lands, "{l:?}");
        assert!((l.bpm / 134.0 - 1.0).abs() <= NUDGE, "{}", l.bpm);
        assert_eq!(l.plan.style, Style::Blend);
        assert_eq!(l.plan.start, 224.0, "the outro's phrase");
        let run = l.plan.end - l.plan.start;
        let enter = l
            .plan
            .steps
            .iter()
            .find_map(|s| match s.act {
                Move::Seek { deck: 2, beat } => Some(beat as f64),
                _ => None,
            })
            .unwrap_or(0.0);
        assert_eq!((enter, run), (32.0, 32.0), "the blend ends on the drop");
        assert!(
            !l.plan
                .steps
                .iter()
                .any(|s| matches!(s.act, Move::Loop { .. })),
            "no entry loop"
        );
        let off = played(&l.plan, &to, 100.3, 134.0, 64) - secs;
        assert!(off.abs() * 136.0 / 60.0 < 0.1, "{off} s off");
        assert!(l.plan.why.ends_with("timed so the drop lands on midnight"));
    }

    /// **The next's ride to its own tempo is timed too**: echoed out of a
    /// track at 134, a next of 136 plays 8 beats at 134, 64 riding, and the
    /// rest at 136; blended, all of them at 134.
    #[test]
    fn the_ride_after_an_echo_out_is_timed() {
        let clock = Clock {
            now: 0.0,
            bpm: 134.0,
            ride_at: 4.0,
            own: 136.0,
            synced: true,
        };
        let runs = |run, together| {
            let w = Way {
                start: 0,
                run,
                together,
            };
            clock.run_seconds(w, 134.0)
        };
        let near = |a: f64, b: f64| assert!((a - b).abs() < 1e-3, "{a} for {b}");
        near(runs(208, TAIL), 92.0265);
        near(runs(40, TAIL), 17.8570);
        near(runs(67, 67), 30.0);
        near(runs(4, TAIL), 1.7910);
    }

    /// **Too little time for any nudge to reach it**: the drop as near as
    /// the nudge allows, and said so.
    #[test]
    fn too_late_is_as_near_as_the_nudge_allows() {
        let from = club("from", 134.0, "8A", 0.8);
        let to = club("to", 136.0, "8A", 0.85);
        let l = land(&pair(&from, &to, 100.3), 134.0, 60.0, 64).unwrap();
        assert!(!l.lands);
        assert!(
            ((l.bpm / 134.0 - 1.0).abs() - NUDGE).abs() < 1e-5,
            "{}",
            l.bpm
        );
        assert!(l.plan.why.ends_with("as near midnight as the nudge allows"));
    }

    /// **With no phrase left to start on, there is no landing.**
    #[test]
    fn no_phrase_left_no_landing() {
        let from = club("from", 134.0, "8A", 0.8);
        let to = club("to", 136.0, "8A", 0.85);
        let end = from.beats() as f64 - 8.0;
        assert_eq!(land(&pair(&from, &to, end), 134.0, 200.0, 64), None);
    }

    /// **Two voices are kept apart on the way to midnight**: of the ways that
    /// land, one whose beats are not sung on by both is taken over one with
    /// less of a nudge; and what is not sung changes nothing.
    #[test]
    fn voices_are_kept_apart_on_the_way_to_midnight() {
        let (mut a, mut b) = (club("a", 128.0, "8A", 0.8), club("b", 128.0, "8A", 0.8));
        let secs = 64.0 * 60.0 / 128.0 + 60.0;
        let plain = land(&pair(&a, &b, 0.0), 128.0, secs, 64).unwrap();
        let w = |l: &Landing| Way {
            start: l.plan.start as u32,
            run: (l.plan.end - l.plan.start) as u32,
            together: (l.plan.end - l.plan.start) as u32,
        };
        let sung =
            |from: u32, to: u32| [((from as f64 * 468.75) as u32, (to as f64 * 468.75) as u32)];
        let first = w(&plain);
        a.sound = a
            .sound
            .clone()
            .sung(&sung(first.start, first.start + first.run), &a.grid);
        b.sound = b.sound.clone().sung(&sung(64 - first.run, 64), &b.grid);
        let p = pair(&a, &b, 0.0);
        assert!(clash(&p, first, 64) > 0);
        let apart = land(&p, 128.0, secs, 64).unwrap();
        assert!(apart.lands && plain.lands);
        assert!(
            clash(&p, w(&apart), 64) < clash(&p, first, 64),
            "{:?}",
            w(&apart)
        );
    }
}
