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

pub mod call;
pub mod counter;
pub mod meet;
pub mod rotation;
pub mod spectrum;
pub mod tide;
