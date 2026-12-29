//! A scene in words (§8), for Zen to pick by: the pack's own word for its look,
//! and what is measured of it — its colour and light, how it goes with a beat
//! at the song's tempo, what it does where the beat stops, and its shape. A
//! preset's name says nothing of it.

use super::catalogue::Scene;

/// A scene less of one colour than this is of many, or none.
const COLOURED: f32 = 0.06;

/// The colour at `hue` degrees round the wheel.
pub fn colour(hue: f32) -> &'static str {
    match hue.rem_euclid(360.0) {
        h if h < 18.0 => "red",
        h if h < 42.0 => "orange",
        h if h < 70.0 => "gold",
        h if h < 165.0 => "green",
        h if h < 195.0 => "cyan",
        h if h < 255.0 => "blue",
        h if h < 290.0 => "violet",
        h if h < 340.0 => "magenta",
        _ => "red",
    }
}

fn light(x: f32) -> &'static str {
    match x {
        x if x < 0.12 => "dark",
        x if x < 0.35 => "dim",
        _ => "bright",
    }
}

fn beat(x: f32) -> &'static str {
    match x {
        x if x >= 0.5 => "locked to the beat",
        x if x >= 0.25 => "moves with the beat",
        x if x >= 0.1 => "loosely with the beat",
        _ => "drifts on its own",
    }
}

/// `s` at `bpm`, on a line.
pub fn told(s: &Scene, bpm: f64) -> String {
    let look = s.name.split('/').nth(2).unwrap_or(&s.family);
    let hue = match s.look.colour >= COLOURED {
        true => colour(s.look.hue),
        false => "many colours",
    };
    let mut out = vec![format!("{look}: {hue}, {}", light(s.look.light))];
    out.push(beat(s.dance.with_the_beat(bpm)).into());
    out.push(
        match s.lively {
            x if x < 0.33 => "calm",
            x if x < 0.66 => "lively",
            _ => "wild",
        }
        .into(),
    );
    match s.dance.still {
        x if x < 0.5 => out.push("rests when the beat stops".into()),
        x if x > 0.9 => out.push("goes on when the beat stops".into()),
        _ => {}
    }
    if s.dance.glides() > 0.75 {
        out.push("glides".into());
    }
    if s.dance.middle > 0.45 {
        out.push("all in the middle".into());
    } else if s.dance.cover > 0.8 {
        out.push("fills the screen".into());
    }
    if s.dance.mirror > 0.9 {
        out.push("symmetrical".into());
    }
    if s.figure {
        out.push("draws a figure or a thing".into());
    }
    out.join("; ")
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::screens::dance::Dance;
    use crate::screens::look::Look;

    /// **A scene is told by what is measured of it.**
    #[test]
    fn a_scene_is_told_by_what_is_measured() {
        let mut s = Scene {
            path: "a.milk".into(),
            name: "pack/Reaction/Liquid Ripples/a.milk".into(),
            family: "Reaction".into(),
            look: Look {
                light: 0.2,
                hue: 210.0,
                colour: 0.2,
                ..Look::default()
            },
            dance: Dance {
                slow: 0.1,
                quick: 0.7,
                still: 0.2,
                jumps: 0.2,
                middle: 0.3,
                cover: 0.9,
                mirror: 0.5,
                ..Dance::default()
            },
            figure: false,
            lively: 0.5,
        };
        assert_eq!(
            told(&s, 120.0),
            "Liquid Ripples: blue, dim; locked to the beat; lively; rests when the beat stops; \
             fills the screen"
        );
        s.look.colour = 0.01;
        s.figure = true;
        s.dance.still = 1.0;
        assert_eq!(
            told(&s, 90.0),
            "Liquid Ripples: many colours, dim; loosely with the beat; lively; goes on when the \
             beat stops; fills the screen; draws a figure or a thing"
        );
        assert_eq!([5.0, 30.0, 350.0].map(colour), ["red", "orange", "red"]);
    }
}
