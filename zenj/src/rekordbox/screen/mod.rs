//! rekordbox driven through its screen (§6.4), for what neither MIDI nor its
//! memory reaches — the Link button, the browser's sources and playlists,
//! the search field: its windows pictured as they show ([`desktop`]), the
//! words on them read with where each is ([`ocr`]), an icon found by its
//! reference picture ([`find`]), and clicks, the wheel and keys as real
//! input at a point that shows rekordbox ([`input`]), on the pictures' own
//! operations ([`pixels`]).
//!
//! | Module | Concern |
//! |---|---|
//! | [`cover`] | another program's window, or Windows' own, cleared from in front of rekordbox |
//! | [`desktop`] | every rekordbox window, pictured where it stands |
//! | [`dialogs`] | rekordbox's dialogs, from the window list, no picture read |
//! | [`drive`] | the higher commands: a source, a playlist, a refresh, a row, Link, a dialog |
//! | [`ocr`] | the words read off a picture, each with its box |
//! | [`find`] | a reference picture found in rekordbox's |
//! | [`input`] | clicks, the wheel, text and keys, as real input |
//! | [`pixels`] | crops, enlargement, brightness, PNG references |
//! | [`session`] | whether the screen is drawn and takes input: connected, unlocked |
//! | [`stand`] | where rekordbox's window stands, beside the scenes |

pub mod cover;
pub mod desktop;
pub mod dialogs;
pub mod drive;
pub mod find;
pub mod input;
pub mod ocr;
pub mod pixels;
pub mod session;
pub mod stand;

pub use desktop::{capture, Screen};
pub use pixels::Rect;
