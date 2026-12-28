//! The patterns, each drawn on the room's own geometry and each pure: the
//! lights and the beat in, every light's glow out.
//!
//! | Pattern | |
//! |---|---|
//! | [`rotation`] | beams turning round the loop, drawn continuously |
//! | [`counter`] | two beams each way, a colour and its complement |
//! | [`tide`] | a crest from the glass to the far end and back |
//! | [`call`] | the tracks lit in turn, each its own colour |
//! | [`meet`] | two zones passing through each other, track to track |
//! | [`spectrum`] | the colour wheel laid round the room, turning |
//! | [`lap`] | comets running light to light round the house, and the lap filling |
//! | [`half`] | one half of the house lit and the other dark |
//! | [`line`] | what runs down each track light by light, and neighbours taking turns |
//! | [`wave`] | a front crossing the floor, a ripple from its middle |
//! | [`twinkle`] | lights glinting by themselves, the room breathing |

pub mod call;
pub mod counter;
pub mod half;
pub mod lap;
pub mod line;
pub mod meet;
pub mod rotation;
pub mod spectrum;
pub mod tide;
pub mod twinkle;
pub mod wave;

use super::light::Light;

/// How far along `bearing` each light stands from the middle of the room, in
/// centimetres.
fn along(lights: &[Light], bearing: f64) -> Vec<f64> {
    let (sin, cos) = bearing.to_radians().sin_cos();
    lights
        .iter()
        .map(|l| l.at[0] * sin - l.at[1] * cos)
        .collect()
}
