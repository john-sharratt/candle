//! A song's words, line by line with when each is sung (`docs/zenj.md` §5.2):
//! found in LRCLIB, a free database of timed lyrics ([`lrclib`]), read from
//! the LRC text it keeps ([`lrc`]), and kept by Spotify id in ZenJ's data
//! folder ([`store`]). The words are their writers', so they stay there: the
//! knowledge base checked in beside ZenJ holds only the times
//! (`ascent::studied`). Every ranked song's are found in one slow run
//! ([`gather`]), and one edit's are carried to another ([`carry`]).

pub mod carry;
pub mod gather;
pub mod lrc;
pub mod lrclib;
pub mod store;
pub mod taken;
