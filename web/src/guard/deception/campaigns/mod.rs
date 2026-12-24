//! Campaigns (`docs/gateway_deception.md` §8b): a harvest's lineage. A token
//! used by any address but the one it was issued to is a replay of the
//! issuer's harvest, and the issuer's actor becomes a **campaign** that every
//! replaying address is linked to. A fingerprint seen on [`LEARNED_AT`]
//! distinct replaying exits of one campaign is learned as the campaign's, and
//! a client arriving with it is met by the deception at its first scanner's
//! act ([`Campaigns::known`]).
//!
//! Kept in a file ([`file`]) and written when it changed, off the request
//! path ([`Campaigns::keep`]): a harvest is replayed for weeks.
//!
//! | Module | What |
//! |---|---|
//! | [`book`] | the campaigns, and how a replay and a fingerprint are read into them |
//! | [`file`] | the file they are kept in |

pub mod book;
pub mod file;

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use time::OffsetDateTime;

use crate::guard::bans::Key;
use book::{Book, Known, Replayed, Replaying};

pub use book::LEARNED_AT;

/// Unix `secs` as the logs write a time: `2026-12-18T18:02:49Z`.
pub fn utc(secs: u64) -> String {
    match OffsetDateTime::from_unix_timestamp(secs as i64) {
        Ok(t) => format!(
            "{:04}-{:02}-{:02}T{:02}:{:02}:{:02}Z",
            t.year(),
            u8::from(t.month()),
            t.day(),
            t.hour(),
            t.minute(),
            t.second()
        ),
        Err(_) => secs.to_string(),
    }
}

/// A client met with a known fingerprint is said so again after this long.
const GREETED_FOR: Duration = Duration::from_secs(24 * 3_600);
/// The most clients remembered as met.
const MOST_GREETED: usize = 50_000;

/// A client met with a known fingerprint.
struct Met {
    /// The campaign it was learned for.
    campaign: String,
    /// When it was said so, unix seconds.
    at: u64,
}

struct State {
    book: Book,
    /// Whether a campaign changed since the file was written.
    dirty: bool,
    /// Each client met with a known fingerprint in the last day.
    greeted: HashMap<Key, Met>,
}

/// The campaigns, and where they are kept.
pub struct Campaigns {
    state: Mutex<State>,
    file: Option<PathBuf>,
}

impl Default for Campaigns {
    /// Campaigns kept nowhere: a test, a gateway without a data folder.
    fn default() -> Campaigns {
        Campaigns {
            state: Mutex::new(State {
                book: Book::default(),
                dirty: false,
                greeted: HashMap::new(),
            }),
            file: None,
        }
    }
}

impl Campaigns {
    /// The campaigns `file` holds, kept there.
    pub fn kept_in(file: PathBuf) -> Campaigns {
        let book = Book::of(file::read(&file));
        Campaigns {
            state: Mutex::new(State {
                book,
                dirty: false,
                greeted: HashMap::new(),
            }),
            file: Some(file),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Read a replay in: its campaign, and what it added, for an exit not
    /// seen before.
    pub fn replay(&self, r: &Replaying) -> (String, Option<Replayed>) {
        let mut s = self.lock();
        let replayed = s.book.replay(r);
        // Its last sight moved even for an exit seen before.
        s.dirty = true;
        replayed
    }

    /// The campaign of `issuer`'s harvest, once it has been replayed.
    pub fn of_issuer(&self, issuer: Key) -> Option<String> {
        self.lock().book.of_issuer(issuer).map(str::to_string)
    }

    /// The campaign one of `prints` was learned for, and whether `key` is
    /// met with it for the first time in a day at unix `now`.
    pub fn known(&self, key: Key, prints: &[&str], now: u64) -> Option<(Known, bool)> {
        let mut s = self.lock();
        let known = s.book.known(prints)?;
        let first = match s.greeted.get(&key) {
            Some(met) => now.saturating_sub(met.at) >= GREETED_FOR.as_secs(),
            None => true,
        };
        if first {
            if s.greeted.len() >= MOST_GREETED {
                let horizon = now.saturating_sub(GREETED_FOR.as_secs());
                s.greeted.retain(|_, met| met.at > horizon);
            }
            if s.greeted.len() < MOST_GREETED {
                let met = Met {
                    campaign: known.campaign.clone(),
                    at: now,
                };
                s.greeted.insert(key, met);
            }
        }
        Some((known, first))
    }

    /// Every client that spends `campaign`'s token budget (§8b): its issuers
    /// and exits, and each client met with its fingerprint in the last day,
    /// since an exit carries the print before it carries anyone's token.
    pub fn clients(&self, campaign: &str) -> HashSet<Key> {
        let s = self.lock();
        let mut clients = s.book.clients(campaign);
        clients.extend(
            s.greeted
                .iter()
                .filter(|(_, met)| met.campaign == campaign)
                .map(|(k, _)| *k),
        );
        clients
    }

    /// Write the campaigns to their file at unix `now` if one changed,
    /// forgetting first the ones quiet past keeping. Blocking: the gateway
    /// calls it with the ban list's.
    pub fn keep(&self, now: u64) {
        let campaigns = {
            let mut s = self.lock();
            let horizon = now.saturating_sub(GREETED_FOR.as_secs());
            s.greeted.retain(|_, met| met.at > horizon);
            let forgot = s.book.forget(now);
            if !s.dirty && !forgot {
                return;
            }
            s.dirty = false;
            match &self.file {
                Some(_) => s.book.campaigns().clone(),
                None => return,
            }
        };
        if let Some(file) = &self.file {
            file::write(file, &campaigns);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const H: &str = "ge20nr21enus_e83347991510_000000000000_000000000000";

    fn replaying(n: u32) -> Replaying<'static> {
        Replaying {
            issuer: Key::V4(0xc633_6407),
            actor: "actor-0000000a",
            exit: Key::V4(0xcb00_7100 + n),
            prints: &[H],
            teaches: true,
            now: 1_000,
        }
    }

    /// **What a campaign learned outlives a restart**: written when it
    /// changed, read back by the next start.
    #[test]
    fn a_campaign_outlives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("campaigns.json");
        let c = Campaigns::kept_in(file.clone());
        for n in 1..=LEARNED_AT {
            c.replay(&replaying(n));
        }
        c.keep(1_000);
        let again = Campaigns::kept_in(file.clone());
        let (known, first) = again.known(Key::V4(1), &[H], 2_000).unwrap();
        assert_eq!(
            (known.campaign.as_str(), known.exits, first),
            ("actor-0000000a", 5, true)
        );
        std::fs::remove_file(&file).unwrap();
        again.keep(2_000);
        assert!(!file.exists(), "nothing changed, nothing written");
    }

    /// A time is written as the logs write one.
    #[test]
    fn a_time_is_written_in_utc() {
        assert_eq!(utc(1_797_620_569), "2026-12-18T19:02:49Z");
        assert_eq!(utc(0), "1970-01-01T00:00:00Z");
    }

    /// **A campaign's budget is spent by its issuers, its exits and whoever
    /// is met with its fingerprint**; a client that carried another print is
    /// none of them, and one met a day ago is let go.
    #[test]
    fn a_client_met_by_the_print_is_the_campaigns() {
        let c = Campaigns::default();
        for n in 1..=LEARNED_AT {
            c.replay(&replaying(n));
        }
        let mut theirs: HashSet<Key> = (1..=LEARNED_AT).map(|n| replaying(n).exit).collect();
        theirs.insert(replaying(1).issuer);
        assert_eq!(c.clients("actor-0000000a"), theirs);
        let met = Key::V4(0xcb00_7163);
        c.known(met, &[H], 5_000).unwrap();
        assert!(c
            .known(Key::V4(0xcb00_7164), &["ge11nn05enus_other"], 5_000)
            .is_none());
        let mut with_met = theirs.clone();
        with_met.insert(met);
        assert_eq!(c.clients("actor-0000000a"), with_met);
        assert_eq!(c.clients("actor-0000000b"), HashSet::new());
        c.keep(5_000 + GREETED_FOR.as_secs());
        assert_eq!(c.clients("actor-0000000a"), theirs);
    }

    /// **A client met with a known fingerprint is said so once a day.**
    #[test]
    fn a_known_client_is_greeted_once_a_day() {
        let c = Campaigns::default();
        for n in 1..=LEARNED_AT {
            c.replay(&replaying(n));
        }
        let who = Key::V4(0xcb00_7163);
        assert!(c.known(who, &[H], 5_000).unwrap().1);
        assert!(!c.known(who, &[H], 5_001).unwrap().1);
        assert!(c.known(who, &[H], 5_000 + GREETED_FOR.as_secs()).unwrap().1);
        assert!(c.known(who, &["ge11nn05enus_other"], 5_000).is_none());
    }
}
