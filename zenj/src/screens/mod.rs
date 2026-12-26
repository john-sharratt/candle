//! The screens (§8): the scenes there are ([`catalogue`]) and what each looks
//! like ([`look`]), which suits the music ([`choose`]) and when it changes
//! with it ([`scene`]), the pictures scenes are made with ([`pictures`]), what is done
//! ahead of a change so it lands on the phrase ([`ahead`]), where each window
//! stands ([`place`]), ZenJ's layer over it ([`overlay`]), and the windows that
//! draw both ([`window`]).

pub mod ahead;
pub mod catalogue;
pub mod choose;
pub mod look;
pub mod overlay;
pub mod pictures;
pub mod place;
pub mod scene;
pub mod window;

pub use window::{Screens, Shared};
