//! A rig for the judge's own tests: a simulated rekordbox played by hand,
//! stepped in virtual time, every step judged.

use chrono::{DateTime, Duration, Local, NaiveDate, TimeZone};

use super::failure::Verdict;
use super::moment::Moment;
use super::phase::Party;
use super::Judge;
use crate::brain::ambience::Ambience;
use crate::music::{Profile, TrackId};
use crate::sim::rekordbox::Rekordbox;

/// The rig's step.
pub const STEP_MS: f64 = 5.0;

/// `h:m` of New Year's Eve, or of New Year's Day for an hour before noon.
pub fn at(h: u32, m: u32) -> DateTime<Local> {
    let d = match h {
        0..12 => NaiveDate::from_ymd_opt(2027, 1, 1),
        _ => NaiveDate::from_ymd_opt(2026, 12, 31),
    };
    Local
        .from_local_datetime(&d.unwrap().and_hms_opt(h, m, 0).unwrap())
        .earliest()
        .unwrap()
}

/// The night's shape the rig judges by: doors at 20:00, the wind-down from
/// 01:30, the end at 03:00.
pub fn party() -> Party {
    Party {
        doors: at(20, 0),
        wind_down: at(1, 30),
        end: at(3, 0),
    }
}

/// The afternoon the rig judges by: R&B at 0.4 until the doors.
pub fn ambience() -> Ambience {
    Ambience {
        until: party().doors,
        tags: vec!["r&b".into()],
        level: 0.4,
    }
}

pub struct Rig {
    pub rb: Rekordbox,
    pub judge: Judge,
    pub at: DateTime<Local>,
    /// The energy the curve asks for, all the while.
    pub target: f32,
}

impl Rig {
    pub fn new(tracks: Vec<Profile>, from: DateTime<Local>) -> Rig {
        Rig {
            rb: Rekordbox::new(tracks),
            judge: Judge::new(party(), at(0, 0), ambience(), None),
            at: from,
            target: 0.5,
        }
    }

    /// `id` loaded on deck `n` and started, its fader up and in sync.
    pub fn play(&mut self, n: u8, id: &str) {
        self.rb.load(n, &TrackId(id.into()));
        let d = &mut self.rb.decks[usize::from(n) - 1];
        d.fader = 1.0;
        d.playing = true;
        if self.rb.master.is_none() {
            self.rb.master = Some(n);
        }
    }

    /// `ms` of the night, judged step by step.
    pub fn run(&mut self, ms: f64) {
        let steps = (ms / STEP_MS).round() as u64;
        for _ in 0..steps {
            self.rb.advance(STEP_MS);
            self.at += Duration::milliseconds(STEP_MS as i64);
            let phase = self.judge.phase(self.at);
            let mut m = Moment::of(&self.rb, self.at, phase, STEP_MS, self.target);
            self.judge.see(&mut m);
        }
    }

    pub fn verdict(self) -> Verdict {
        let phase = self.judge.phase(self.at);
        let m = Moment::of(&self.rb, self.at, phase, STEP_MS, self.target);
        self.judge.finish(&m)
    }
}
