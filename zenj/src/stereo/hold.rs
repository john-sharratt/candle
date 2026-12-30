//! The decks' hold on the stereo, from a connection to the decks' terminal
//! to its letting go (§11.1) — what to do to the stereo at each step, from
//! what it says. Nothing here touches the network; [`super::run`] makes the
//! moves and reads the stereo back.
//!
//! - **Taken**, the stereo as it stood is remembered — on or in standby, its
//!   input, its volume — and it is switched on, to the decks' input, and to
//!   the plan's first level: the plan begins then.
//! - **Checked** every minute. Off the decks' input, a person chose another
//!   source: the decks are stopped, the remembered volume is put back on the
//!   source they chose, and the hold ends. Put in standby, it was put away,
//!   and the hold ends with nothing moved. While the decks play, the volume
//!   follows the plan — unless it is not where ZenJ last set it: a hand
//!   turned it, and the plan is made again from there to the same turns.
//! - **Let go**, the stereo is put back as it was remembered.

use chrono::{DateTime, Local};
use effector_bridge::profile::receiver::{input_code, parse_input, Level, Status};

use serde::{Deserialize, Serialize};

use super::plan::Plan;

/// One thing done to the stereo, or to the decks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Move {
    PowerOn,
    PowerOff,
    /// Its input switched to the one with this code.
    Input(String),
    Volume(Level),
    /// Every deck that plays, stopped.
    StopDecks,
}

/// The stereo as it stood before the decks took it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Before {
    /// Whether it was on; one whose power was not said is taken as on, so
    /// letting go never puts it in standby on a guess.
    pub on: bool,
    /// Its input's code.
    pub input: Option<String>,
    pub volume: Option<Level>,
}

impl Before {
    pub fn of(s: &Status) -> Before {
        Before {
            on: s.on != Some(false),
            input: s.input.as_deref().and_then(input_code),
            volume: s.volume,
        }
    }

    /// So, but in standby.
    pub fn in_standby(self) -> Before {
        Before { on: false, ..self }
    }

    /// The moves that put the stereo back so, it saying `s` now: turned down
    /// before its input is changed and up after, so that no input is heard
    /// louder than either. One in standby is left there.
    pub fn back(&self, s: &Status) -> Vec<Move> {
        if s.on == Some(false) {
            return Vec::new();
        }
        let now_code = s.input.as_deref().and_then(input_code);
        let input = self.input.clone().filter(|i| now_code.as_ref() != Some(i));
        let mut moves: Vec<Move> = self.volume.map(Move::Volume).into_iter().collect();
        let quieter = self.volume.is_some_and(|v| s.volume.is_none_or(|n| v < n));
        moves.extend(input.map(Move::Input));
        if !quieter {
            moves.reverse();
        }
        if !self.on {
            moves.push(Move::PowerOff);
        }
        moves
    }

    /// As said: `CD at -36.5 dB, in standby`.
    pub fn line(&self) -> String {
        let input = match &self.input {
            Some(code) => {
                parse_input(&format!("SLI{code}")).unwrap_or_else(|| format!("input {code}"))
            }
            None => "its input unknown".to_string(),
        };
        let volume = self
            .volume
            .map(|v| format!(" at {:.1} dB", v.db()))
            .unwrap_or_default();
        let standby = if self.on { "" } else { ", in standby" };
        format!("{input}{volume}{standby}")
    }
}

/// What a check comes to.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Check {
    /// The hold stands: these moves keep it.
    Keep(Vec<Move>),
    /// The hold ends, for the reason said, after these moves.
    Ended(Vec<Move>, String),
}

pub struct Hold {
    before: Before,
    plan: Plan,
    /// The decks' input as a status shows it: `CD`.
    shown: String,
    /// The level ZenJ last set, as the stereo confirmed it.
    set: Option<Level>,
    since: DateTime<Local>,
}

impl Hold {
    /// The decks take the stereo at `now`, it saying `s`, on the input whose
    /// code is `code` and shown as `shown`, `plan` beginning now: the hold,
    /// and the moves that take it.
    pub fn take(
        now: DateTime<Local>,
        s: &Status,
        plan: Plan,
        code: String,
        shown: String,
    ) -> (Hold, Vec<Move>) {
        let mut moves = Vec::new();
        if s.on != Some(true) {
            moves.push(Move::PowerOn);
        }
        if !s
            .input
            .as_deref()
            .is_some_and(|i| i.eq_ignore_ascii_case(&shown))
        {
            moves.push(Move::Input(code));
        }
        moves.push(Move::Volume(plan.level(now)));
        let hold = Hold {
            before: Before::of(s),
            plan,
            shown,
            set: None,
            since: now,
        };
        (hold, moves)
    }

    pub fn before(&self) -> &Before {
        &self.before
    }

    pub fn plan(&self) -> &Plan {
        &self.plan
    }

    /// Whether the hold still stands on a stereo that says `s`: on, and on
    /// the decks' input.
    pub fn stands(&self, s: &Status) -> bool {
        let ours = |i: &str| i.eq_ignore_ascii_case(&self.shown);
        s.on == Some(true) && s.input.as_deref().is_some_and(ours)
    }

    /// `plan` followed from here on, the stereo saying `s`; what it was before
    /// the decks took it stays remembered.
    pub fn follow(&mut self, plan: Plan, s: &Status) {
        self.plan = plan;
        self.set = s.volume;
    }

    /// The minute's check at `now`, the stereo saying `s`, the decks
    /// `playing` or not.
    pub fn check(&mut self, now: DateTime<Local>, s: &Status, playing: bool) -> Check {
        if s.on == Some(false) {
            return Check::Ended(Vec::new(), "it was put in standby".into());
        }
        if let Some(input) = s.input.as_deref() {
            if !input.eq_ignore_ascii_case(&self.shown) {
                let mut moves = vec![Move::StopDecks];
                moves.extend(self.before.volume.map(Move::Volume));
                return Check::Ended(moves, format!("its source was changed to {input}"));
            }
        }
        let Some(read) = s.volume.filter(|_| playing) else {
            return Check::Keep(Vec::new());
        };
        if self.set.is_some_and(|set| set != read) {
            if let Ok(plan) = self.plan.anchored(now, read.db()) {
                self.plan = plan;
            }
            self.set = Some(read);
            return Check::Keep(Vec::new());
        }
        let target = self.plan.level(now);
        if target == read {
            self.set = Some(read);
            return Check::Keep(Vec::new());
        }
        Check::Keep(vec![Move::Volume(target)])
    }

    /// `m` made, the stereo saying `s` after it.
    pub fn done(&mut self, m: &Move, s: &Status) {
        if let Move::Volume(_) = m {
            self.set = s.volume;
        }
    }

    /// The moves that put the stereo back as it was, it saying `s` now.
    pub fn release(&self, s: &Status) -> Vec<Move> {
        self.before.back(s)
    }

    /// The hold with what the stereo was before being `was`, when a hold
    /// before this one is known to have found it so: one taken again in the
    /// middle of a set. With none, this one is the first, and what it found
    /// stands.
    pub fn since_before(mut self, was: Option<Before>) -> Hold {
        self.before = was.unwrap_or(self.before);
        self
    }

    /// The moves that put the stereo back on the decks' input, whose code is
    /// `code`, it saying `s`: none when it is there, or in standby.
    pub fn mend(&self, s: &Status, code: &str) -> Vec<Move> {
        match s.on == Some(true) && !self.stands(s) {
            true => vec![Move::Input(code.into())],
            false => Vec::new(),
        }
    }

    /// The hold at `now`, said.
    pub fn line(&self, now: DateTime<Local>) -> String {
        format!(
            "The decks hold it since {} on {}: {}. Let go, it goes back to {}.",
            self.since.format("%H:%M"),
            self.shown,
            self.plan.line(now),
            self.before.line()
        )
    }
}

#[cfg(test)]
mod tests {
    /// **Switched off, it is in standby however it stood**, with its own input
    /// and volume back for whoever turns it on next.
    #[test]
    fn switched_off_it_is_in_standby() {
        let radio = Before {
            on: true,
            input: Some("02".into()),
            volume: Some(Level(80)),
        };
        let loud = Status {
            on: Some(true),
            volume: Some(Level(120)),
            ..Status::default()
        };
        let moves = [
            Move::Volume(Level(80)),
            Move::Input("02".into()),
            Move::PowerOff,
        ];
        assert_eq!(radio.in_standby().back(&loud), moves);
    }

    use super::*;
    use crate::stereo::plan::tests::{at, taken};

    fn stereo(on: bool, input: &str, db: f32) -> Status {
        Status {
            on: Some(on),
            volume: Some(Level::of_db(db)),
            input: Some(input.into()),
            ..Status::default()
        }
    }

    fn take(now: DateTime<Local>, s: &Status) -> (Hold, Vec<Move>) {
        Hold::take(now, s, taken(now), "23".into(), "CD".into())
    }

    /// **A set begun on a stereo held already takes its own plan**: a
    /// rehearsal's level does not hold the night down, and what the stereo
    /// goes back to is still what it was before either.
    #[test]
    fn a_hold_follows_a_new_plan() {
        let was = stereo(true, "TV", -45.0);
        let doors = at(31, 20, 0);
        let still = Plan::level_at(doors, -28.0).unwrap();
        let (mut h, _) = Hold::take(doors, &was, still, "23".into(), "CD".into());
        let s = stereo(true, "CD", -28.0);
        assert!(h.stands(&s));
        assert!(!h.stands(&stereo(true, "TV", -28.0)) && !h.stands(&stereo(false, "CD", -28.0)));
        h.follow(taken(doors).anchored(doors, -28.0).unwrap(), &s);
        assert_eq!(h.before(), &Before::of(&was));
        assert_eq!(
            h.check(at(1, 0, 0), &s, true),
            Check::Keep(vec![Move::Volume(Level::of_db(-20.0))])
        );
    }

    /// **A set's first hold remembers what it found**, and one taken again in
    /// the middle of it what the first did: let go, either puts the stereo
    /// back in standby on its own source.
    #[test]
    fn a_hold_remembers_what_the_first_found() {
        let doors = at(31, 20, 0);
        let found = stereo(false, "TV", -45.0);
        let ours = stereo(true, "CD", -30.0);
        let first = take(doors, &found).0.since_before(None);
        assert_eq!(first.before(), &Before::of(&found));
        let again = take(doors, &ours).0;
        let again = again.since_before(Some(first.before().clone()));
        for hold in [first, again] {
            assert_eq!(
                hold.release(&ours),
                vec![
                    Move::Volume(Level::of_db(-45.0)),
                    Move::Input("12".into()),
                    Move::PowerOff
                ]
            );
        }
    }

    /// **Taking the stereo remembers it and puts it on CD at −30**: on from
    /// standby, its input switched, its volume set — each only if needed
    /// but the volume.
    #[test]
    fn taking_it_remembers_it_and_sets_cd_at_minus_30() {
        let (h, moves) = take(at(31, 20, 0), &stereo(false, "TV", -45.0));
        assert_eq!(
            moves,
            vec![
                Move::PowerOn,
                Move::Input("23".into()),
                Move::Volume(Level::of_db(-30.0))
            ]
        );
        assert_eq!(
            h.before(),
            &Before {
                on: false,
                input: Some("12".into()),
                volume: Some(Level::of_db(-45.0)),
            }
        );
        let (_, moves) = take(at(31, 20, 0), &stereo(true, "CD", -36.5));
        assert_eq!(moves, vec![Move::Volume(Level::of_db(-30.0))]);
    }

    /// Held, set to −30 and confirmed at `now`.
    fn held(now: DateTime<Local>) -> Hold {
        let (mut h, moves) = take(now, &stereo(true, "TV", -40.0));
        h.done(moves.last().unwrap(), &stereo(true, "CD", -30.0));
        h
    }

    /// **While the decks play, the volume follows the plan**; while they do
    /// not, it is left.
    #[test]
    fn while_the_decks_play_the_volume_follows_the_plan() {
        let mut h = held(at(31, 20, 0));
        let s = stereo(true, "CD", -30.0);
        assert_eq!(h.check(at(31, 20, 1), &s, true), Check::Keep(vec![]));
        assert_eq!(
            h.check(at(31, 22, 0), &s, true),
            Check::Keep(vec![Move::Volume(Level::of_db(-25.0))])
        );
        assert_eq!(h.check(at(31, 22, 0), &s, false), Check::Keep(vec![]));
        h.done(
            &Move::Volume(Level::of_db(-25.0)),
            &stereo(true, "CD", -25.0),
        );
        assert_eq!(
            h.check(at(31, 23, 0), &stereo(true, "CD", -25.0), true),
            Check::Keep(vec![Move::Volume(Level::of_db(-22.5))])
        );
    }

    /// **A hand on the volume moves the plan's start to it**: the plan is
    /// made again from where the hand left it, to the same turns.
    #[test]
    fn a_hand_on_the_volume_moves_the_plans_start() {
        let mut h = held(at(31, 20, 0));
        let turned = stereo(true, "CD", -35.0);
        assert_eq!(h.check(at(31, 22, 0), &turned, true), Check::Keep(vec![]));
        assert_eq!(h.plan().level(at(31, 22, 0)), Level::of_db(-35.0));
        assert_eq!(
            h.check(at(31, 23, 0), &turned, true),
            Check::Keep(vec![Move::Volume(Level::of_db(-27.5))]),
            "from −35 at 22:00 to −20 at midnight"
        );
    }

    /// **Another source chosen stops the decks** and puts the remembered
    /// volume back on it; the hold ends.
    #[test]
    fn another_source_stops_the_decks_and_puts_the_old_volume_back() {
        let mut h = held(at(31, 20, 0));
        assert_eq!(
            h.check(at(31, 21, 0), &stereo(true, "TV", -28.0), false),
            Check::Ended(
                vec![Move::StopDecks, Move::Volume(Level::of_db(-40.0))],
                "its source was changed to TV".into()
            )
        );
    }

    /// **Put in standby, the stereo is left put away**: the hold ends with
    /// nothing moved.
    #[test]
    fn standby_ends_the_hold_with_nothing_moved() {
        let mut h = held(at(31, 20, 0));
        assert_eq!(
            h.check(at(31, 21, 0), &stereo(false, "CD", -30.0), true),
            Check::Ended(vec![], "it was put in standby".into())
        );
    }

    /// **Let go, the stereo goes back as it was**: its input, its volume,
    /// and standby if it was in standby.
    #[test]
    fn let_go_it_goes_back_as_it_was() {
        let (h, _) = take(at(31, 20, 0), &stereo(false, "TV", -45.0));
        assert_eq!(
            h.release(&stereo(true, "CD", -22.0)),
            vec![
                Move::Volume(Level::of_db(-45.0)),
                Move::Input("12".into()),
                Move::PowerOff
            ]
        );
        assert_eq!(h.release(&stereo(false, "CD", -22.0)), vec![]);
        let (loud, _) = take(at(31, 20, 0), &stereo(true, "TV", -20.0));
        assert_eq!(
            loud.release(&stereo(true, "CD", -35.0)),
            vec![Move::Input("12".into()), Move::Volume(Level::of_db(-20.0))]
        );
        let (h, _) = take(at(31, 20, 0), &stereo(true, "CD", -36.5));
        assert_eq!(
            h.release(&stereo(true, "CD", -22.0)),
            vec![Move::Volume(Level::of_db(-36.5))]
        );
    }

    /// **Through a set another input is put back to the decks'**, and one in
    /// standby is for the waking.
    #[test]
    fn another_input_is_put_back() {
        let h = held(at(31, 20, 0));
        let input = vec![Move::Input("23".into())];
        assert_eq!(h.mend(&stereo(true, "TV", -30.0), "23"), input);
        assert_eq!(h.mend(&stereo(true, "CD", -30.0), "23"), vec![]);
        assert_eq!(h.mend(&stereo(false, "TV", -30.0), "23"), vec![]);
    }

    #[test]
    fn the_hold_is_said_with_what_it_goes_back_to() {
        let (h, _) = take(at(31, 20, 0), &stereo(false, "TV", -45.0));
        assert_eq!(
            h.line(at(31, 22, 0)),
            "The decks hold it since 20:00 on CD: the plan is at -25.0 dB, heading for \
             -20.0 dB at 00:00. Let go, it goes back to TV at -45.0 dB, in standby."
        );
    }
}
