//! The lights inside the computer ZenJ runs on, joined to the house's
//! (`docs/zenj.md` §9.3): the motherboard's with all that is plugged into it,
//! and what is on the desk. They are found, not configured, and show what the
//! house's bulbs are told while the music plays; at rest, and once ZenJ has
//! ended, they are as they were before.
//!
//! | Module | |
//! |---|---|
//! | [`glow`] | what the house's lights show now, and how a row of LEDs shows it |
//! | [`mystic`] | MSI's motherboards, told whole |
//! | [`mystic_ports`] | MSI's newer ones, told a header at a time |
//! | [`desk`] | a mat and a mouse |
//! | [`openrgb`] | everything OpenRGB drives, on a machine where it runs |
//! | [`run`] | the lights found, kept to the house's, and put back |
//! | [`keeper`] | the process of its own that does it, and what feeds it |
//! | [`rehearse`] | a made-up set, to try them with nothing playing |
//!
//! Nothing here is written to a device's permanent memory: a computer begun
//! again has the lights it had.

pub mod desk;
pub mod glow;
pub mod keeper;
pub mod mystic;
pub mod mystic_ports;
pub mod openrgb;
pub mod rehearse;
pub mod run;

use glow::Glow;

/// Lights this computer drives.
pub trait Device: Send {
    /// What they are, for the log.
    fn name(&self) -> String;

    /// Show `glow`; why not, when they are gone.
    fn show(&mut self, glow: &Glow) -> Result<(), String>;

    /// Be lit again as they were when they were found.
    fn restore(&mut self) -> Result<(), String>;
}
