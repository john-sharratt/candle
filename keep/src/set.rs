//! The set of a service's companions, brought here from the machine that built
//! them (`docs/battlecities_app.md` §3.5).
//!
//! | Route | |
//! |---|---|
//! | `POST /v1/keep/set` [`Declared`] | what the sender has; answered [`Told`] |
//! | `PUT /v1/keep/set/<service>/<commit>/<sha256>/<at>` | the bytes of one lacking file, from byte `at` on |
//!
//! The sender declares the set, sends what it is told is lacking, and declares
//! again until it is told the set is whole. keep holds no session: how far a
//! set is lies on disk, so either side may stop at any point and go on.
//!
//! - [`names`]: which files a set may hold, and where each is installed;
//! - [`digest`]: SHA-256 of large files, within the time a request may take;
//! - [`manifest`]: what a whole set says it is, and whether that still holds;
//! - [`receive`]: the answer to a declaration, and putting the set in place;
//! - [`piece`]: the bytes of a file;
//! - [`waiting`]: the deploy that was refused for want of its set;
//! - [`send`]: the other side, `keep send`.

use serde::{Deserialize, Serialize};

pub mod digest;
pub mod manifest;
pub mod names;
pub mod piece;
pub mod receive;
pub mod send;
#[cfg(test)]
mod tests;
pub mod waiting;

/// Where a set is declared.
pub const SET: &str = "/v1/keep/set";

/// The route of a file's bytes, as it is declared to the gateway.
pub const PIECE: &str = "/v1/keep/set/:service/:commit/:sha256/:at";

/// The most one request carries of a file: what a broken connection can cost
/// is less, since what arrived of it is kept.
pub const PIECE_BYTES: u64 = 64 << 20;

/// One file of a set.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
pub struct SetFile {
    /// Its path in the set, its parts separated by `/`.
    pub path: String,
    pub size: u64,
    /// 64 lower-case hex digits.
    pub sha256: String,
}

/// A set as its sender has it.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Declared {
    pub service: String,
    /// The commit its files were built from: 40 lower-case hex digits.
    pub commit: String,
    pub files: Vec<SetFile>,
    /// Ask what is lacking, and change nothing.
    #[serde(default)]
    pub plan: bool,
}

/// A file that is to be sent.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Lacking {
    pub path: String,
    pub size: u64,
    pub sha256: String,
    /// How much of it is here: the byte to go on from.
    pub held: u64,
}

/// What a declaration is answered with.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum Told {
    /// keep is still reading what it has: `read` files of `of`. Ask again.
    Reading { read: usize, of: usize },
    /// These are to be sent. `dropped` names the ones that arrived with other
    /// bytes than declared, and were let go.
    Lacks {
        files: Vec<Lacking>,
        dropped: Vec<String>,
    },
    /// The set is whole and in place. `waited` is the deploy that was refused
    /// for want of it and is taken up now.
    Whole { waited: Option<String> },
}

/// Why a request about a set is refused.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Refusal {
    pub status: u16,
    pub why: String,
}

impl Refusal {
    pub fn new(status: u16, why: impl Into<String>) -> Refusal {
        Refusal {
            status,
            why: why.into(),
        }
    }
}
