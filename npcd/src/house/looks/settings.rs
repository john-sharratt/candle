//! The lights' settings, the world's (`docs/house_lights.md` §4.7): what a
//! mind or a person sets through the lights terminal (`lights_settings`)
//! over the defaults the mind's `house/looks.yaml` writes — every look's
//! brightness scaled but the day's, which the daylight sets, every white
//! shifted warmer or cooler, the fades, and the hour the night begins. A setting not set is the file's.

use serde::{Deserialize, Serialize};
use serde_json::{Map, Value};

use super::table::{hhmm, minute_of, Looks};
use super::target::Target;

/// A number a setting may take, from `lo` to `hi`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Range {
    pub name: &'static str,
    pub lo: f64,
    pub hi: f64,
}

impl Range {
    /// `v`, or why it is out of the range.
    pub fn check(&self, v: f64) -> Result<f64, String> {
        match v.is_finite() && (self.lo..=self.hi).contains(&v) {
            true => Ok(v),
            false => Err(format!(
                "{} {v} is out of its range: {} to {}",
                self.name, self.lo, self.hi
            )),
        }
    }
}

/// Every look's brightness but the day's, scaled.
pub const BRIGHTNESS: Range = Range {
    name: "brightness",
    lo: 0.2,
    hi: 2.0,
};
/// Kelvin taken off every white: warmer when more, cooler when less.
pub const WARMTH: Range = Range {
    name: "warmth",
    lo: -2000.0,
    hi: 2000.0,
};
/// Seconds a look fades as the day moves it.
pub const FADE_DAY: Range = Range {
    name: "fade_day",
    lo: 1.0,
    hi: 600.0,
};
/// Seconds a look fades when the mode or the schedule changes it.
pub const FADE_CHANGE: Range = Range {
    name: "fade_change",
    lo: 0.0,
    hi: 60.0,
};

/// The names `lights_settings` takes.
pub const NAMES: [&str; 5] = [
    "brightness",
    "warmth",
    "fade_day",
    "fade_change",
    "night_at",
];

/// What the world sets over the file; `None` is the file's.
#[derive(Clone, Debug, Default, PartialEq, Serialize, Deserialize)]
pub struct Settings {
    #[serde(default)]
    pub brightness: Option<f64>,
    #[serde(default)]
    pub warmth: Option<i32>,
    #[serde(default)]
    pub fade_day: Option<f64>,
    #[serde(default)]
    pub fade_change: Option<f64>,
    /// The minute of the day the night begins.
    #[serde(default)]
    pub night_at: Option<u32>,
}

/// The settings in force: the world's where it sets one, the file's where
/// it does not.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Tuned {
    pub brightness: f64,
    pub warmth: i32,
    pub fade_day: f64,
    pub fade_change: f64,
    pub night_at: u32,
}

impl Tuned {
    /// `t` as the settings have it: its brightness scaled, its white shifted
    /// — a light on stays on, a light off stays off.
    pub fn tune(&self, t: Target) -> Target {
        if t.is_off() {
            return t;
        }
        let mut out = Target::new(
            f64::from(t.kelvin) - f64::from(self.warmth),
            f64::from(t.level) * self.brightness / 100.0,
        );
        out.level = out.level.max(1);
        out
    }
}

/// A number `args` carry under `key`: a JSON number or a string holding one.
fn number(v: &Value) -> Option<f64> {
    match v {
        Value::String(s) => s.trim().parse().ok(),
        v => v.as_f64(),
    }
    .filter(|n: &f64| n.is_finite())
}

/// Whether `v` asks for the file's value back.
fn is_default(v: &Value) -> bool {
    v.as_str()
        .is_some_and(|s| s.trim().eq_ignore_ascii_case("default"))
}

impl Settings {
    /// The settings in force over `looks`.
    pub fn tuned(&self, looks: &Looks) -> Tuned {
        Tuned {
            brightness: self.brightness.unwrap_or(looks.brightness),
            warmth: self.warmth.unwrap_or(looks.warmth),
            fade_day: self.fade_day.unwrap_or(looks.fade_day),
            fade_change: self.fade_change.unwrap_or(looks.fade_change),
            night_at: self.night_at.unwrap_or(looks.night_at),
        }
    }

    /// Set every setting `args` gives — a value, or `default` for the
    /// file's — refused whole, naming the fault, when one is wrong. What
    /// changed, a line each; none when `args` gives no setting.
    pub fn set(&mut self, args: &Map<String, Value>) -> Result<Vec<String>, String> {
        let mut next = self.clone();
        let mut said = Vec::new();
        for name in NAMES {
            let Some(v) = args.get(name).filter(|v| !v.is_null()) else {
                continue;
            };
            if is_default(v) {
                match name {
                    "brightness" => next.brightness = None,
                    "warmth" => next.warmth = None,
                    "fade_day" => next.fade_day = None,
                    "fade_change" => next.fade_change = None,
                    _ => next.night_at = None,
                }
                said.push(format!("{name} back to looks.yaml's"));
                continue;
            }
            match name {
                "night_at" => {
                    let s = v.as_str().unwrap_or_default();
                    let m = minute_of(s)
                        .ok_or_else(|| format!("night_at `{s}` is no hour: `HH:MM`"))?;
                    next.night_at = Some(m);
                    said.push(format!("night_at {}", hhmm(m)));
                }
                _ => {
                    let n = number(v).ok_or_else(|| format!("{name} is given no number"))?;
                    match name {
                        "brightness" => next.brightness = Some(BRIGHTNESS.check(n)?),
                        "warmth" => next.warmth = Some(WARMTH.check(n)?.round() as i32),
                        "fade_day" => next.fade_day = Some(FADE_DAY.check(n)?),
                        _ => next.fade_change = Some(FADE_CHANGE.check(n)?),
                    }
                    said.push(format!("{name} {n}"));
                }
            }
        }
        *self = next;
        Ok(said)
    }

    /// Every setting in force over `looks`, a line each, saying which are
    /// the world's and which the file's.
    pub fn describe(&self, looks: &Looks) -> String {
        let t = self.tuned(looks);
        let whose = |set: bool| if set { "set" } else { "looks.yaml's" };
        [
            format!(
                "- brightness {} ({})",
                t.brightness,
                whose(self.brightness.is_some())
            ),
            format!("- warmth {} K ({})", t.warmth, whose(self.warmth.is_some())),
            format!(
                "- fade_day {} s ({})",
                t.fade_day,
                whose(self.fade_day.is_some())
            ),
            format!(
                "- fade_change {} s ({})",
                t.fade_change,
                whose(self.fade_change.is_some())
            ),
            format!(
                "- night_at {} ({})",
                hhmm(t.night_at),
                whose(self.night_at.is_some())
            ),
        ]
        .join("\n")
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::super::table::parse;
    use super::super::table::tests::LOOKS;
    use super::*;

    fn looks() -> Looks {
        parse("looks.yaml", LOOKS).unwrap()
    }

    fn args(v: Value) -> Map<String, Value> {
        v.as_object().unwrap().clone()
    }

    /// **A setting not set is the file's; one set is the world's.**
    #[test]
    fn a_setting_unset_is_the_files() {
        let l = looks();
        let mut s = Settings::default();
        assert_eq!(
            s.tuned(&l),
            Tuned {
                brightness: 1.0,
                warmth: 0,
                fade_day: 60.0,
                fade_change: 4.0,
                night_at: 23 * 60 + 30
            }
        );
        let said = s
            .set(&args(
                json!({"brightness": "0.8", "warmth": 300, "night_at": "22:45"}),
            ))
            .unwrap();
        assert_eq!(said, ["brightness 0.8", "warmth 300", "night_at 22:45"]);
        assert_eq!(
            s.tuned(&l),
            Tuned {
                brightness: 0.8,
                warmth: 300,
                fade_day: 60.0,
                fade_change: 4.0,
                night_at: 22 * 60 + 45
            }
        );
        let said = s.set(&args(json!({"warmth": "default"}))).unwrap();
        assert_eq!(said, ["warmth back to looks.yaml's"]);
        assert_eq!(s.warmth, None);
        assert!(s.set(&args(json!({}))).unwrap().is_empty());
    }

    /// **A wrong setting refuses them all**, naming the fault.
    #[test]
    fn a_wrong_setting_refuses_them_all() {
        let mut s = Settings::default();
        assert_eq!(
            s.set(&args(json!({"brightness": 0.5, "fade_day": 0}))),
            Err("fade_day 0 is out of its range: 1 to 600".into())
        );
        assert_eq!(s, Settings::default(), "nothing set");
        assert_eq!(
            s.set(&args(json!({"night_at": "late"}))),
            Err("night_at `late` is no hour: `HH:MM`".into())
        );
        assert_eq!(
            s.set(&args(json!({"warmth": "warm"}))),
            Err("warmth is given no number".into())
        );
    }

    /// **A look is tuned**: brightness scaled, the white shifted warmer, a
    /// light on never tuned off, a light off left off.
    #[test]
    fn a_look_is_tuned() {
        let t = Tuned {
            brightness: 0.5,
            warmth: 300,
            fade_day: 60.0,
            fade_change: 4.0,
            night_at: 0,
        };
        assert_eq!(
            t.tune(Target {
                kelvin: 3000,
                level: 40
            }),
            Target {
                kelvin: 2700,
                level: 20
            }
        );
        assert_eq!(
            t.tune(Target {
                kelvin: 3000,
                level: 1
            })
            .level,
            1
        );
        assert_eq!(t.tune(Target::OFF), Target::OFF);
    }

    /// **The settings are said a line each, the world's and the file's.**
    #[test]
    fn the_settings_are_said() {
        let l = looks();
        let s = Settings {
            brightness: Some(0.8),
            ..Settings::default()
        };
        assert_eq!(
            s.describe(&l),
            "- brightness 0.8 (set)\n- warmth 0 K (looks.yaml's)\n- fade_day 60 s \
             (looks.yaml's)\n- fade_change 4 s (looks.yaml's)\n- night_at 23:30 (looks.yaml's)"
        );
    }
}
