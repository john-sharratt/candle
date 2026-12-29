//! `zenj_lights`: the computers' own lights — the cases', a mouse's, a mat's —
//! tried with one colour for a while, on every machine ZenJ feeds (§9.3).
//! What may be said is a colour, a header and one of a few ways of telling a
//! motherboard: nothing a caller writes reaches a device as it is written.

use std::time::{Duration, Instant};

use serde_json::{json, Value};

use super::{text, Answer, Dj, Tool};
use crate::rgb::glow::{Glow, Trial, Way};

/// The longest a trial lasts.
const LONGEST: u64 = 30;
/// A motherboard's zones, as a person counts them: its four headers, and two
/// only the setup reaches.
const HEADERS: std::ops::RangeInclusive<u64> = 1..=6;

pub struct LightsTool;

impl Tool for LightsTool {
    const NAME: &'static str = "zenj_lights";

    fn definition() -> Value {
        json!({
            "name": Self::NAME,
            "description": "Try the lights inside the computers ZenJ runs on — cases, mouse, mat, never the house's bulbs — with one colour, on every machine at once, for `seconds`; they go back to how they were a few seconds after. `header` lights one header of a newer MSI motherboard alone, and `way` is how that board is told: `leds` (each header's LEDs), `setup` (one short report for all) or `setup_low`. Refused while music plays.",
            "inputSchema": {"type": "object", "properties": {
                "colour": {"type": "string", "description": "Six hex digits: ff8000."},
                "header": {"type": "integer", "minimum": 1, "maximum": 6, "description": "5 and 6 are zones only `setup` reaches."},
                "way": {"type": "string", "enum": ["leds", "setup", "setup_low"]},
                "seconds": {"type": "integer", "minimum": 1, "maximum": LONGEST}
            }, "required": ["colour"]},
        })
    }
}

/// What `args` ask to be shown, and for how long.
fn wanted(args: &Value) -> Result<(Glow, Duration), Answer> {
    let colour = text(args, "colour")?;
    let c = Some(colour)
        .filter(|c| c.len() == 6 && c.bytes().all(|b| b.is_ascii_hexdigit()))
        .and_then(|c| u32::from_str_radix(c, 16).ok())
        .ok_or_else(|| Answer::error("`colour` is six hex digits: ff8000"))?;
    let [_, r, g, b] = c.to_be_bytes();
    let header = match args.get("header") {
        None | Some(Value::Null) => None,
        Some(h) => match h.as_u64().filter(|h| HEADERS.contains(h)) {
            Some(h) => Some(h as u8 - 1),
            None => return Err(Answer::error("`header` is 1 to 6")),
        },
    };
    let way = match args.get("way") {
        None | Some(Value::Null) => Way::Leds,
        Some(w) => serde_json::from_value(w.clone())
            .map_err(|_| Answer::error("`way` is leds, setup or setup_low"))?,
    };
    let seconds = args.get("seconds").and_then(Value::as_u64).unwrap_or(5);
    let glow = Glow {
        calm: false,
        lights: vec![[r, g, b]],
        trial: Some(Trial { header, way }),
    };
    Ok((glow, Duration::from_secs(seconds.clamp(1, LONGEST))))
}

pub fn call(dj: &Dj, args: &Value) -> Answer {
    if dj.party.snapshot.load().on_air().is_some() {
        return Answer::error("Music plays: the lights are the show's.");
    }
    match wanted(args) {
        Ok((glow, long)) => {
            dj.house.try_out(glow, Instant::now() + long);
            Answer::ok(format!("Shown for {} s.", long.as_secs()))
        }
        Err(e) => e,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Only a colour, a header there is, a way there is and a short while
    /// are taken.**
    #[test]
    fn only_what_is_listed_is_taken() {
        let ask = json!({"colour": "ff8000", "header": 4, "way": "setup_low", "seconds": 900});
        let (glow, long) = wanted(&ask).unwrap();
        assert_eq!(glow.lights, [[255, 128, 0]]);
        let trial = Trial {
            header: Some(3),
            way: Way::SetupLow,
        };
        assert_eq!((glow.trial, long.as_secs()), (Some(trial), 30));
        let (glow, long) = wanted(&json!({"colour": "0000ff"})).unwrap();
        let every = Trial {
            header: None,
            way: Way::Leds,
        };
        assert_eq!((glow.trial, long.as_secs()), (Some(every), 5));
        for bad in [
            json!({}),
            json!({"colour": "+f8000"}),
            json!({"colour": "ff80001"}),
            json!({"colour": "ff8000", "header": 0}),
            json!({"colour": "ff8000", "header": 7}),
            json!({"colour": "ff8000", "header": [1, 2]}),
            json!({"colour": "ff8000", "way": "50"}),
        ] {
            assert!(wanted(&bad).unwrap_err().is_error, "{bad}");
        }
    }
}
