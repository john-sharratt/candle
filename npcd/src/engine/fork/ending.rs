//! When a fork's request ends (`docs/fork_and_merge.md` §3, §7): once it calls
//! nothing more, once its turn was only its reply, once it repeats calls after
//! being told it repeated them, or at its bounds.
//!
//! **A turn that repeats the last adds nothing.** Its acts were answered, and
//! making them again is the same work twice: a fork on WhiteWorld sent the
//! same message on each of its sixteen turns, a second apart. A repeat is not
//! made; the fork is told so and what to do instead (`opening::repeated`), and
//! one that repeats again is done — `repeated` here is that second repeat.
//!
//! **A bound is a budget on resources, never a filter on what it may say.** A
//! fork is ended at its ceiling on turns and wall time with what it reached,
//! and the merge's notice says how far that was.

use std::time::Duration;

/// The most turns a fork takes before it is ended where it stands.
pub const MOST_TURNS: u32 = 16;

/// The longest a fork works before it is ended where it stands.
pub const MOST_WALL: Duration = Duration::from_secs(15 * 60);

/// How a fork's turn left its request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum After {
    /// There is more to do: the next turn reads what its acts answered.
    Goes,
    /// It called nothing, nothing but its reply, or only what it called the
    /// turn before: the request is done.
    Done,
    /// It reached its bound on turns or time.
    Bounded,
}

/// How a fork's turn left its request: `acts` the names of what it called,
/// `refused` how many of its calls could not be read or, as a reply that did
/// not reach the one who asked, did not land, `repeated` whether its
/// calls were an earlier turn's, arguments and all, made again right after the
/// fork was told it had repeated itself, `turns` how many turns it
/// has taken, this one included, and `worked` how long it has worked.
pub fn after(acts: &[&str], refused: usize, repeated: bool, turns: u32, worked: Duration) -> After {
    if acts.is_empty() && refused == 0 {
        return After::Done;
    }
    if refused == 0 && (repeated || acts.iter().all(|a| *a == "reply")) {
        return After::Done;
    }
    if turns >= MOST_TURNS || worked >= MOST_WALL {
        return After::Bounded;
    }
    After::Goes
}

#[cfg(test)]
mod tests {
    use super::*;

    const NOW: Duration = Duration::from_secs(4);

    #[test]
    fn a_turn_that_calls_nothing_or_only_replies_ends_the_request() {
        assert_eq!(after(&[], 0, false, 1, NOW), After::Done);
        assert_eq!(after(&["reply"], 0, false, 3, NOW), After::Done);
    }

    /// **A first line is not the end**: a reply beside other work goes on to
    /// read what that work answers.
    #[test]
    fn a_reply_beside_work_goes_on() {
        assert_eq!(
            after(&["reply", "terminal_connect"], 0, false, 1, NOW),
            After::Goes
        );
        assert_eq!(after(&["wiz_on"], 0, false, 2, NOW), After::Goes);
    }

    /// **A turn that makes again the calls it made the turn before ends the
    /// request**: they were answered, and nothing new is asked.
    #[test]
    fn a_turn_repeating_the_last_ends_the_request() {
        assert_eq!(after(&["wiz_on"], 0, true, 2, NOW), After::Done);
        assert_eq!(after(&["wiz_on"], 1, true, 2, NOW), After::Goes);
    }

    /// A call that could not be read is answered with why, in a turn of its
    /// own.
    #[test]
    fn a_refused_call_is_read_in_the_next_turn() {
        assert_eq!(after(&[], 1, false, 1, NOW), After::Goes);
        assert_eq!(after(&["reply"], 1, false, 1, NOW), After::Goes);
    }

    #[test]
    fn a_fork_is_ended_at_its_bounds() {
        assert_eq!(
            after(&["wiz_on"], 0, false, MOST_TURNS, NOW),
            After::Bounded
        );
        assert_eq!(after(&["wiz_on"], 0, false, 2, MOST_WALL), After::Bounded);
        assert_eq!(after(&["reply"], 0, false, MOST_TURNS, NOW), After::Done);
    }
}
