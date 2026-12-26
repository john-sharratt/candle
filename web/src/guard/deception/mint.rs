//! What a fake is made with: a token minted for its client (`honeytoken`) and
//! a clue given to it (`clues`), behind one seam, so a fake is built and
//! tested without the gateway's books.

use std::net::IpAddr;

use super::clues::{Clues, Kind};
use super::honeytoken::Tokens;
use crate::guard::bans::Key;

/// The secrets and clues a fake is made with.
pub trait Mint {
    /// A token, minted for the client — or, once its actor's budget or its
    /// network's allowance is spent partway through the page, an empty value:
    /// nothing worth taking.
    fn token(&mut self) -> String;
    /// The path a clue of `kind` names, given to the client.
    fn clue(&mut self, kind: Kind) -> String;
}

/// The gateway's books, for one client's fake at one path.
pub struct Books<'a> {
    pub tokens: &'a Tokens,
    pub clues: &'a Clues,
    pub client: IpAddr,
    /// The clients of the client's actor, its own among them: whose budget
    /// each token is taken from.
    pub actor: &'a [Key],
    /// The hosting network the client is on, if it is on one: whose allowance
    /// each token is taken from besides.
    pub network: Option<u32>,
    pub path: &'a str,
    /// What the fake set off, for its visit: the clues it gave.
    pub gave: Vec<String>,
}

impl Mint for Books<'_> {
    fn token(&mut self) -> String {
        self.tokens
            .mint(self.client, self.actor, self.network, self.path)
            .unwrap_or_default()
    }

    fn clue(&mut self, kind: Kind) -> String {
        let path = self.clues.give(self.client, kind, self.path);
        self.gave.push(path.clone());
        path
    }
}

/// A [`Mint`] of numbered tokens and fixed clue ids, for tests.
#[cfg(test)]
pub struct Counting(pub u32);

#[cfg(test)]
impl Mint for Counting {
    fn token(&mut self) -> String {
        self.0 += 1;
        format!("tkr_{:048x}", self.0)
    }

    fn clue(&mut self, kind: Kind) -> String {
        kind.path("c1c2c3")
    }
}
