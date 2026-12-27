//! What was mixed how, and when: a special method used is closed for a third
//! of its rest and then comes back little by little, so that soon after only
//! an exceptional pair opens it again. No showpiece comes straight after
//! another.

use chrono::{DateTime, Duration, Local};

use crate::plan::Style;

/// The share of its rest a method is closed for.
const CLOSED: f32 = 1.0 / 3.0;

/// How long `style` takes to be whole again, in minutes; none for an ordinary
/// one, which never tires.
fn rest(style: Style) -> Option<i64> {
    match style {
        Style::DoubleDrop => Some(45),
        Style::FakeOut => Some(40),
        Style::LoopRoll => Some(25),
        Style::BassTease => Some(20),
        Style::QuickCut => Some(6),
        _ => None,
    }
}

/// Whether the room notices it as a trick: every special one but a quick cut.
fn showpiece(style: Style) -> bool {
    rest(style).is_some() && style != Style::QuickCut
}

/// How tonight's mixes were made, in order, and when.
#[derive(Debug, Clone, Default)]
pub struct Used(Vec<(Style, DateTime<Local>)>);

impl Used {
    pub fn push(&mut self, style: Style, at: DateTime<Local>) {
        self.0.push((style, at));
    }

    /// The last mix made another way instead, `style`.
    pub fn instead(&mut self, style: Style, at: DateTime<Local>) {
        self.0.pop();
        self.push(style, at);
    }

    pub fn clear(&mut self) {
        self.0.clear();
    }

    /// How rested `style` is at `now`: 0 closed, 1 whole again.
    pub fn rested(&self, style: Style, now: DateTime<Local>) -> f32 {
        let shown = self.0.last().is_some_and(|(s, _)| showpiece(*s));
        if shown && showpiece(style) {
            return 0.0;
        }
        let last = self.0.iter().rev().find(|(s, _)| *s == style);
        let (Some((_, at)), Some(minutes)) = (last, rest(style)) else {
            return 1.0;
        };
        let of = Duration::minutes(minutes).num_seconds() as f32;
        let gone = (now - at).num_seconds() as f32 / of;
        ((gone - CLOSED) / (1.0 - CLOSED)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use chrono::TimeZone;

    use super::*;

    /// **A method is closed a third of its rest and comes back over the
    /// others**, and closes the other showpieces for the mix after it; a quick
    /// cut neither closes them nor is closed by them, and an ordinary method
    /// never tires.
    #[test]
    fn a_method_rests_and_comes_back() {
        let t = Local.with_ymd_and_hms(2026, 12, 31, 23, 0, 0).unwrap();
        let after = |m| t + Duration::minutes(m);
        let mut u = Used::default();
        assert_eq!(u.rested(Style::FakeOut, t), 1.0);
        u.push(Style::FakeOut, t);
        assert_eq!(u.rested(Style::DoubleDrop, after(60)), 0.0);
        assert_eq!(u.rested(Style::QuickCut, t), 1.0);
        u.push(Style::Blend, after(3));
        assert_eq!(u.rested(Style::DoubleDrop, after(3)), 1.0);
        assert_eq!(u.rested(Style::FakeOut, after(13)), 0.0);
        assert!((u.rested(Style::FakeOut, after(20)) - 0.25).abs() < 1e-6);
        assert_eq!(u.rested(Style::FakeOut, after(40)), 1.0);
        u.push(Style::QuickCut, after(20));
        assert_eq!(u.rested(Style::QuickCut, after(22)), 0.0);
        assert_eq!(u.rested(Style::BassTease, after(20)), 1.0);
        assert_eq!(u.rested(Style::Blend, after(20)), 1.0);
    }
}
