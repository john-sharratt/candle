//! What a night did wrong: each failure's rule, when it began, the phase it
//! fell in and what happened; and the verdict, every failure in time order,
//! which panics with the whole list when the night was not clean.

use std::fmt;

use chrono::{DateTime, Local};

use super::phase::Phase;

/// The rule a failure broke.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum Rule {
    /// Nothing heard for more than a beat.
    Silence,
    /// The master far over one deck at full.
    TooLoud,
    /// The master turned down to a murmur in the party.
    TooQuiet,
    /// The master's level jumped in a moment.
    VolumeJump,
    /// A deck heard pitched past what a listener accepts.
    Pitched,
    /// The tempo on air lurched.
    TempoLurch,
    /// More than two decks heard at once.
    Herd,
    /// Two decks heard together out of tempo or out of phase.
    Trainwreck,
    /// Two basslines heard together.
    BassClash,
    /// Two keys that clash heard together.
    KeyClash,
    /// A deck heard alone with a band of its EQ still turned.
    LeftThin,
    /// A deck heard played to its track's end.
    RanOut,
    /// The deck on air near its end with nothing ready to follow it.
    Unready,
    /// A loop held on air too long.
    StuckLoop,
    /// A track started, or music went on, after the set's end.
    AfterEnd,
    /// A track heard twice.
    Repeat,
    /// The same song again under another id.
    SameSong,
    /// An artist again within three tracks.
    SameArtist,
    /// A track far from the energy the curve asks for.
    OffCurve,
    /// The energy swung from one track to the next.
    MoodSwing,
    /// The tempo leapt from one track to the next.
    TempoLeap,
    /// A step along the night's ranking far the wrong way.
    WrongWay,
    /// A peak-time track before the party.
    EarlyPeak,
    /// The energy rose in the wind-down.
    WindDownRise,
    /// A track brought in off its bar against the one playing.
    OffBar,
    /// A track brought in away from the playing track's phrase.
    OffPhrase,
    /// Two tracks heard together far past a blend.
    LongBlend,
    /// Midnight's beat not on the midnight track's drop.
    Midnight,
    /// A track not of the ambience's tags before the doors.
    Genre,
    /// The master over background before the doors.
    OverBackground,
    /// ZenJ said it faulted.
    Fault,
    /// Automix took the decks.
    Automix,
}

impl fmt::Display for Rule {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Rule::Silence => "silence",
            Rule::TooLoud => "too loud",
            Rule::TooQuiet => "too quiet",
            Rule::VolumeJump => "volume jump",
            Rule::Pitched => "pitched",
            Rule::TempoLurch => "tempo lurch",
            Rule::Herd => "thundering herd",
            Rule::Trainwreck => "trainwreck",
            Rule::BassClash => "bass clash",
            Rule::KeyClash => "key clash",
            Rule::LeftThin => "left thin",
            Rule::RanOut => "ran out",
            Rule::Unready => "nothing ready",
            Rule::StuckLoop => "stuck loop",
            Rule::AfterEnd => "after the end",
            Rule::Repeat => "repeat",
            Rule::SameSong => "same song",
            Rule::SameArtist => "same artist",
            Rule::OffCurve => "off the curve",
            Rule::MoodSwing => "mood swing",
            Rule::TempoLeap => "tempo leap",
            Rule::WrongWay => "wrong way",
            Rule::EarlyPeak => "early peak",
            Rule::WindDownRise => "wind-down rise",
            Rule::OffBar => "off the bar",
            Rule::OffPhrase => "off the phrase",
            Rule::LongBlend => "long blend",
            Rule::Midnight => "midnight",
            Rule::Genre => "genre",
            Rule::OverBackground => "over background",
            Rule::Fault => "fault",
            Rule::Automix => "automix",
        })
    }
}

/// One thing the night did wrong.
#[derive(Debug, Clone, PartialEq)]
pub struct Failure {
    pub at: DateTime<Local>,
    pub phase: Phase,
    pub rule: Rule,
    pub what: String,
}

impl fmt::Display for Failure {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} [{}] {}: {}",
            self.at.format("%H:%M:%S%.3f"),
            self.phase,
            self.rule,
            self.what
        )
    }
}

/// Everything a night did wrong, in time order.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct Verdict {
    pub failures: Vec<Failure>,
}

impl Verdict {
    pub fn new(mut failures: Vec<Failure>) -> Verdict {
        failures.sort_by_key(|f| f.at);
        Verdict { failures }
    }

    pub fn clean(&self) -> bool {
        self.failures.is_empty()
    }

    /// The failures of `rule`.
    pub fn of(&self, rule: Rule) -> Vec<&Failure> {
        self.failures.iter().filter(|f| f.rule == rule).collect()
    }

    pub fn broke(&self, rule: Rule) -> bool {
        self.failures.iter().any(|f| f.rule == rule)
    }

    /// Panics with every failure, in time order, when there is any.
    pub fn assert_clean(&self) {
        if !self.clean() {
            panic!("{self}");
        }
    }
}

impl fmt::Display for Verdict {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        if self.clean() {
            return f.write_str("the night was clean");
        }
        writeln!(f, "the night failed {} times:", self.failures.len())?;
        for x in &self.failures {
            writeln!(f, "  {x}")?;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use chrono::{NaiveDate, TimeZone};

    fn at(h: u32, m: u32, s: u32) -> DateTime<Local> {
        let d = NaiveDate::from_ymd_opt(2026, 12, 31).unwrap();
        Local
            .from_local_datetime(&d.and_hms_opt(h, m, s).unwrap())
            .earliest()
            .unwrap()
    }

    /// **The verdict lists every failure in time order, and panics with the
    /// list.**
    #[test]
    fn the_verdict_panics_with_the_time_series() {
        let v = Verdict::new(vec![
            Failure {
                at: at(22, 10, 5),
                phase: Phase::DuringParty,
                rule: Rule::Trainwreck,
                what: "decks 1 and 2 apart".into(),
            },
            Failure {
                at: at(19, 0, 0),
                phase: Phase::BeforeParty,
                rule: Rule::EarlyPeak,
                what: "x".into(),
            },
        ]);
        assert_eq!(
            v.to_string(),
            "the night failed 2 times:\n  \
             19:00:00.000 [before the party] early peak: x\n  \
             22:10:05.000 [the party] trainwreck: decks 1 and 2 apart\n"
        );
        assert!(v.broke(Rule::Trainwreck) && !v.broke(Rule::Silence));
        let panicked = std::panic::catch_unwind(|| v.assert_clean()).unwrap_err();
        assert_eq!(panicked.downcast_ref::<String>().unwrap(), &v.to_string());
        Verdict::default().assert_clean();
    }
}
