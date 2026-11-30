//! Call and response between the tracks: one track lit at a time, in turn,
//! each in its own colour — the desk track answered by the lounge's, and with
//! the kitchen and the entrance in, four runs taking their turns.

use super::super::colour::Glow;
use super::super::light::Light;

/// The tracks the lights hang on, in the order they first appear: each once.
pub fn runs(lights: &[Light]) -> Vec<&str> {
    let mut runs: Vec<&str> = Vec::new();
    for l in lights {
        if !runs.contains(&l.run.as_str()) {
            runs.push(&l.run);
        }
    }
    runs
}

/// Every light's glow on turn `step`: the run whose turn it is lit in its
/// colour from `colours` (each run its own, round the list), the rest dark.
pub fn call(lights: &[Light], colours: &[Glow], step: usize) -> Vec<Glow> {
    let runs = runs(lights);
    if runs.is_empty() || colours.is_empty() {
        return vec![Glow::DARK; lights.len()];
    }
    let turn = step % runs.len();
    let colour = colours[turn % colours.len()];
    lights
        .iter()
        .map(|l| {
            if l.run == runs[turn] {
                colour
            } else {
                Glow::DARK
            }
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::show::light::tests::square;

    /// **The tracks take their turns, each in its own colour**, in the order
    /// the lights name them, then round again.
    #[test]
    fn the_tracks_take_their_turns() {
        let lights = square();
        assert_eq!(runs(&lights), ["lounge", "desk"]);
        let (amber, cyan) = (Glow::hue(40.0), Glow::hue(180.0));
        let d = Glow::DARK;
        assert_eq!(call(&lights, &[amber, cyan], 0), [amber, amber, d, d]);
        assert_eq!(call(&lights, &[amber, cyan], 1), [d, d, cyan, cyan]);
        assert_eq!(call(&lights, &[amber, cyan], 2), [amber, amber, d, d]);
        assert_eq!(call(&lights, &[], 0), [d, d, d, d]);
    }
}
