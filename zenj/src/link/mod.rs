//! Ableton Link (§4.2): rekordbox's tempo and beat, as it publishes them to
//! a Link session — a beat clock that needs no memory offsets. Link's
//! messages ([`wire`]), the session's clock measured against ours
//! ([`clock`]), and zenj listening in the session ([`session`]).

pub mod clock;
pub mod session;
pub mod wire;

pub use session::{host_micros, listen, LinkView};
