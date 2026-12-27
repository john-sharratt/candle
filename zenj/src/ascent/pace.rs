//! Where the next track should be in the ranking. The night has a [`Shape`]
//! — well into the trance at midnight, the trance end held until 1:00, the
//! middle of the R&B at the end, 3:00 — and the pace counts only tracks
//! not yet played: what is left between here and the goal is spread evenly
//! over the tracks left until it, a track every [`TRACK_MIN`] minutes. So a
//! night that has used up the trance end walks down from it sooner, and says
//! so.

use std::collections::HashSet;

use super::shape::Shape;

/// Minutes a track is taken to play, for the tracks left until a goal: one
/// that beat-mixes with the next is left after a chorus from two minutes in,
/// one that does not plays to its outro.
pub const TRACK_MIN: i64 = 3;

/// `hh:mm` as minutes of the night: from midnight before it, an hour
/// before noon counted on into the next day.
pub fn minutes(h: u32, m: u32) -> i64 {
    let t = i64::from(h) * 60 + i64::from(m);
    if h < 12 {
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
    /// The rank the night walks toward; none while it holds the trance end.
    pub goal: Option<u32>,
    /// Tracks left until the goal.
    pub left: i64,
    /// Unplayed tracks per pick on the way there.
    pub per: f64,
    /// The rank the next track should be near: here, while holding.
    pub want: u32,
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

/// The pace from `here` to `goal`, reached by `what`, `off` minutes away.
fn walk(here: u32, goal: u32, off: i64, what: &str, done: &HashSet<u32>) -> Pace {
    let left = ceil_div(off, TRACK_MIN).max(1);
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
    if now < midnight {
        return walk(here, shape.midnight, midnight - now, "midnight", done);
    }
    if now < one {
        let left = ceil_div(one - now, TRACK_MIN);
        let peak = (peak_lo..=top).filter(|r| !done.contains(r)).count() as i64;
        if peak >= left {
            return Pace {
                goal: None,
                left,
                per: 0.0,
                want: here,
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
        let mut w = walk(here, floor, one - now, "1:00", done);
        w.say = format!(
            "it is the hour after midnight, but only {peak} tracks at the trance end (#{peak_lo} to #{top}) are unplayed for {left} tracks until 1:00, so the hold reaches down to #{floor}. Walk there evenly: the next track should be about #{} ({:+} places).",
            w.want,
            i64::from(w.want) - i64::from(here)
        );
        return w;
    }
    let off = (minutes(3, 0) - now).max(0);
    walk(here, shape.end, off, "the end at 3:00", done)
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
        assert_eq!(p.want, 300);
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
