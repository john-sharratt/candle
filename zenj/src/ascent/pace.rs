//! Where the next track should be in the ranking. The night has a [`Shape`]
//! — the end of the hip hop at the doors, 20:00, well into the trance at
//! midnight, the trance end held until 1:00, the middle of the R&B at the
//! end, 3:00 — and the pace counts only tracks not yet played: what is left
//! between here and the goal is spread evenly over the tracks left until it,
//! a track every [`DAY_MIN`] or [`TRACK_MIN`] minutes. So a night that has
//! used up the trance end walks down from it sooner, and says so.
//!
//! The night has no start: whenever the music begins, or begins again after
//! a long stop, the clock alone says where it is ([`due`]).

use std::collections::HashSet;

use super::shape::Shape;

/// Minutes a track is taken to play, for the tracks left until a goal: one
/// that beat-mixes with the next is left after a chorus from two minutes in,
/// one that does not plays to its outro.
pub const TRACK_MIN: i64 = 3;
/// The same before the doors, when songs play to their outros.
pub const DAY_MIN: i64 = 4;

/// The hour of the morning a new day begins at: earlier is still the night
/// before's.
const MORNING: u32 = 6;

/// `hh:mm` as minutes of the night: from midnight before it, an hour
/// before the [`MORNING`] counted on into the next day.
pub fn minutes(h: u32, m: u32) -> i64 {
    let t = i64::from(h) * 60 + i64::from(m);
    if h < MORNING {
        t + 1440
    } else {
        t
    }
}

fn ceil_div(a: i64, b: i64) -> i64 {
    a.div_euclid(b) + i64::from(a.rem_euclid(b) != 0)
}

/// Where the next track should be, and the sentence that says so.
#[derive(Debug, Clone, PartialEq)]
pub struct Pace {
    /// The rank the night walks toward; none while it holds where it is: at the
    /// trance end after midnight, or past the day's last song before the doors.
    pub goal: Option<u32>,
    /// Tracks left until the goal.
    pub left: i64,
    /// Unplayed tracks per pick on the way there.
    pub per: f64,
    /// The rank the next track should be near: here, while holding.
    pub want: u32,
    /// The lowest rank it holds to, while it holds the trance end.
    pub floor: Option<u32>,
    /// The unplayed ranks from here toward the goal, nearest first.
    pub toward: Vec<u32>,
    pub say: String,
}

impl Pace {
    pub fn holds(&self) -> bool {
        self.goal.is_none()
    }
}

/// The unplayed ranks from `here` toward `to`, nearest first, `to` included.
fn toward(here: u32, to: u32, done: &HashSet<u32>) -> Vec<u32> {
    let r: Vec<u32> = match to > here {
        true => (here + 1..=to).collect(),
        false => (to..here).rev().collect(),
    };
    r.into_iter().filter(|x| !done.contains(x)).collect()
}

/// The rank music that begins at `now` (minutes of the night) begins at:
/// where an even walk would be by then, the ranking's first song up to 14:00.
pub fn due(now: i64, shape: &Shape) -> u32 {
    let way = [
        (minutes(14, 0), 1),
        (minutes(20, 0), shape.doors),
        (minutes(0, 0), shape.midnight),
        (minutes(1, 0), shape.midnight),
        (minutes(3, 0), shape.end),
    ];
    for w in way.windows(2) {
        let ((t0, r0), (t1, r1)) = (w[0], w[1]);
        if now < t1 {
            let into = (now - t0).max(0) as f64 / (t1 - t0) as f64;
            return (f64::from(r0) + (f64::from(r1) - f64::from(r0)) * into).round() as u32;
        }
    }
    shape.end
}

/// The pace from `here` to `goal`, reached by `what`, `off` minutes away, a
/// track every `each`.
fn walk(here: u32, goal: u32, off: i64, each: i64, what: &str, done: &HashSet<u32>) -> Pace {
    let left = ceil_div(off, each).max(1);
    let u = toward(here, goal, done);
    let per = u.len() as f64 / if left == 0 { 1 } else { left } as f64;
    let i = ((per + 0.5) as usize).max(1);
    let want = match u.is_empty() {
        true => goal,
        false => u[i.min(u.len()) - 1],
    };
    let say = format!(
        "it should reach about #{goal} by {what}, {off} minutes and {left} track{} away, with {} unplayed track{} between, so the next track should be about #{want} ({:+} places).",
        if left == 1 { "" } else { "s" },
        u.len(),
        if u.len() == 1 { "" } else { "s" },
        i64::from(want) - i64::from(here)
    );
    Pace {
        goal: Some(goal),
        left,
        per,
        want,
        floor: None,
        toward: u,
        say,
    }
}

/// The pace at `now` (minutes of the night), the night at rank `here`,
/// `done` every rank played, the ranking shaped as `shape`.
pub fn pace(now: i64, here: u32, done: &HashSet<u32>, shape: &Shape) -> Pace {
    let Shape { top, peak_lo, .. } = *shape;
    let midnight = minutes(0, 0);
    let one = minutes(1, 0);
    let doors = minutes(20, 0);
    if now < doors && here > shape.doors {
        return Pace {
            goal: None,
            left: ceil_div(doors - now, DAY_MIN),
            per: 0.0,
            want: here,
            floor: None,
            toward: Vec::new(),
            say: format!(
                "the songs of the day, up to #{}, have been walked through before the doors at 20:00, so the next track should stay about #{here} until then.",
                shape.doors
            ),
        };
    }
    if now < doors {
        return walk(
            here,
            shape.doors,
            doors - now,
            DAY_MIN,
            "the doors at 20:00",
            done,
        );
    }
    if now < midnight {
        let off = midnight - now;
        return walk(here, shape.midnight, off, TRACK_MIN, "midnight", done);
    }
    if now < one {
        let left = ceil_div(one - now, TRACK_MIN);
        let peak = (peak_lo..=top).filter(|r| !done.contains(r)).count() as i64;
        if peak >= left {
            return Pace {
                goal: None,
                left,
                per: 0.0,
                want: here.clamp(peak_lo, top),
                floor: Some(peak_lo),
                toward: Vec::new(),
                say: format!(
                    "it is the hour after midnight, so the next track should stay between #{peak_lo} and #{top}: {peak} unplayed tracks there for {left} tracks until 1:00."
                ),
            };
        }
        let high: Vec<u32> = (1..=top).rev().filter(|r| !done.contains(r)).collect();
        let floor = usize::try_from(left - 1)
            .ok()
            .and_then(|i| high.get(i))
            .copied()
            .unwrap_or(1);
        let mut w = walk(here, floor, one - now, TRACK_MIN, "1:00", done);
        w.say = format!(
            "it is the hour after midnight, but only {peak} tracks at the trance end (#{peak_lo} to #{top}) are unplayed for {left} tracks until 1:00, so the hold reaches down to #{floor}. Walk there evenly: the next track should be about #{} ({:+} places).",
            w.want,
            i64::from(w.want) - i64::from(here)
        );
        return w;
    }
    let off = (minutes(3, 0) - now).max(0);
    walk(here, shape.end, off, TRACK_MIN, "the end at 3:00", done)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::shape::fixture::OF_307;

    fn done(r: impl IntoIterator<Item = u32>) -> HashSet<u32> {
        r.into_iter().collect()
    }

    /// **Before midnight the night walks to #250**, the unplayed tracks
    /// spread over the tracks left: at 23:57 one track is left.
    #[test]
    fn before_midnight_the_night_walks_to_250() {
        let p = pace(minutes(23, 57), 249, &done([249]), &OF_307);
        assert_eq!(
            p.say,
            "it should reach about #250 by midnight, 3 minutes and 1 track away, with 1 unplayed track between, so the next track should be about #250 (+1 places)."
        );
        assert_eq!((p.goal, p.want), (Some(250), 250));
        // At 20:40 from #21: 200 minutes is 67 tracks for 229 ranks.
        let p = pace(minutes(20, 40), 21, &done([21]), &OF_307);
        assert_eq!(p.want, 24);
        assert_eq!(p.left, 67);
    }

    /// **Before the doors the night walks to the end of the hip hop**, a
    /// track every four minutes, from the morning on.
    #[test]
    fn the_day_walks_to_the_end_of_the_hip_hop() {
        let p = pace(minutes(18, 0), 20, &done(1..=20), &OF_307);
        assert_eq!(
            p.say,
            "it should reach about #40 by the doors at 20:00, 120 minutes and 30 tracks away, with 20 unplayed tracks between, so the next track should be about #21 (+1 places)."
        );
        assert_eq!(pace(minutes(9, 0), 1, &done([1]), &OF_307).left, 165);
    }

    /// **A day that has walked past its last song holds there until the
    /// doors**, and is not sent back for the few it passed over.
    #[test]
    fn a_day_walked_through_holds_until_the_doors() {
        let p = pace(minutes(19, 55), 60, &done(3..=60), &OF_307);
        assert!(p.holds());
        assert_eq!((p.want, p.left), (60, 2));
        assert_eq!(
            p.say,
            "the songs of the day, up to #40, have been walked through before the doors at 20:00, so the next track should stay about #60 until then."
        );
        let p = pace(minutes(20, 0), 60, &done(3..=60), &OF_307);
        assert_eq!((p.goal, p.want), (Some(250), 62), "on from there");
        assert_eq!(pace(minutes(19, 55), 40, &done(1..=40), &OF_307).want, 40);
    }

    /// **Music that begins late begins where the clock says**: at the first
    /// song all morning, half way to the doors at 17:00 and to midnight at
    /// 22:00, at the trance until 1:00, and on the way home after it.
    #[test]
    fn music_begins_where_the_clock_says() {
        let of = |h, m| due(minutes(h, m), &OF_307);
        assert_eq!([of(8, 0), of(14, 0), of(17, 0), of(20, 0)], [1, 1, 21, 40]);
        assert_eq!([of(22, 0), of(0, 0), of(0, 59)], [145, 250, 250]);
        assert_eq!([of(2, 0), of(3, 0), of(5, 0)], [129, 8, 8]);
    }

    /// **The pace counts only the unplayed**: with everything to #216
    /// played at 23:25, 34 ranks are left for 12 tracks.
    #[test]
    fn the_pace_counts_only_the_unplayed() {
        let p = pace(minutes(23, 25), 216, &done(1..=216), &OF_307);
        assert_eq!(
            p.say,
            "it should reach about #250 by midnight, 35 minutes and 12 tracks away, with 34 unplayed tracks between, so the next track should be about #219 (+3 places)."
        );
        assert_eq!(p.toward.first(), Some(&217));
        let p = pace(
            minutes(23, 30),
            249,
            &done((150..=249).chain([237])),
            &OF_307,
        );
        assert_eq!(p.toward, [250]);
    }

    /// **The hour after midnight holds the trance end**, and when too few
    /// of its tracks are left the hold reaches lower, walking there evenly.
    #[test]
    fn the_hour_after_midnight_holds_or_reaches_lower() {
        let p = pace(minutes(0, 38), 300, &done([300]), &OF_307);
        assert!(p.holds());
        assert_eq!((p.want, p.floor), (300, Some(240)));
        let under = pace(minutes(0, 38), 236, &done([236]), &OF_307);
        assert_eq!(under.want, 240, "up into the trance end");
        assert_eq!(
            p.say,
            "it is the hour after midnight, so the next track should stay between #240 and #307: 67 unplayed tracks there for 8 tracks until 1:00."
        );
        let played = done(
            (200..=261)
                .chain(263..=291)
                .chain(293..=299)
                .chain(301..=305)
                .chain([300]),
        );
        let p = pace(minutes(0, 38), 300, &played, &OF_307);
        assert_eq!(
            p.say,
            "it is the hour after midnight, but only 4 tracks at the trance end (#240 to #307) are unplayed for 8 tracks until 1:00, so the hold reaches down to #196. Walk there evenly: the next track should be about #292 (-8 places)."
        );
    }

    /// **After 1:00 the night walks down into the R&B by 3:00.**
    #[test]
    fn after_one_the_night_walks_down_into_the_r_and_b() {
        let p = pace(minutes(1, 20), 165, &done([165]), &OF_307);
        assert_eq!(
            p.say,
            "it should reach about #8 by the end at 3:00, 100 minutes and 34 tracks away, with 157 unplayed tracks between, so the next track should be about #160 (-5 places)."
        );
    }
}
