//! The screens (§8): which scene each shows and when it changes
//! ([`scene`]), the pictures scenes are made with ([`pictures`]), what is done
//! ahead of a change so it lands on the phrase ([`ahead`]), where each window
//! stands ([`place`]), ZenJ's layer over it ([`overlay`]), and the windows that
//! draw both ([`window`]).

pub mod ahead;
pub mod overlay;
pub mod pictures;
pub mod place;
pub mod scene;
pub mod window;

pub use window::{Screens, Shared};
