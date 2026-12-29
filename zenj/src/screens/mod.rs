//! The screens (§8): the scenes there are ([`catalogue`]) and what each looks
//! like ([`look`]) and which draw a thing ([`figure`]), which suits the music ([`choose`]) and when it changes
//! with it ([`scene`]), the pictures scenes are made with ([`pictures`]), what is done
//! ahead of a change so it lands on the phrase ([`ahead`]), the one shown while
//! nothing plays ([`idle`]), when they are opened again after a fault
//! ([`again`]), where each window stands ([`place`]), ZenJ's layer over it ([`overlay`]) with midnight's own
//! picture ([`midnight`], its words by [`glyphs`]), the black before a drop
//! ([`dark`]), how a scene moves to a beat ([`dance`]), Zen asked for a song's
//! scenes ([`asking`], [`picking`]) in words ([`told`]), and the windows that draw
//! them ([`window`]).

pub mod again;
pub mod ahead;
pub mod asking;
pub mod catalogue;
pub mod choose;
pub mod dance;
pub mod dark;
pub mod figure;
pub mod glyphs;
pub mod idle;
pub mod look;
pub mod midnight;
pub mod overlay;
pub mod picking;
pub mod pictures;
pub mod place;
pub mod scene;
pub mod told;
pub mod window;

pub use window::{Screens, Shared};
