//! The shared protocol libraries (`docs/zen_moon_mind.md` §15): the transports
//! a device profile is built on, so each profile is thin and no two reimplement
//! the same wire.
//!
//! - [`soap`] — UPnP SOAP over HTTP (the Sonos player, a generic media
//!   renderer).
//! - [`eiscp`] — the Integra Serial Control Protocol framed over TCP (an AV
//!   receiver).
//! - [`ssdp`] — what UPnP devices say they are: the house's survey, and a
//!   receiver found by its model.
//! - [`cast`] — CASTv2, a protobuf framed over TLS (a Google Cast device).
//! - [`webos`] — SSAP over a WebSocket (an LG webOS TV).
//! - [`udp`] — a UDP broadcast on the house's own subnets (wake-on-LAN).
//! - [`wiz`] — WiZ's JSON over UDP (a WiZ bulb), shared with ZenJ's lights;
//!   [`wiz_discover`] finds the bulbs by WiZ's broadcast question, and
//!   [`wiz_sim`] is a bulb in software, over real UDP, for tests.

pub mod androidtv;
pub mod cast;
pub mod eiscp;
pub mod soap;
pub mod ssdp;
pub mod udp;
pub mod webos;
pub mod wiz;
pub mod wiz_discover;
pub mod wiz_sim;
