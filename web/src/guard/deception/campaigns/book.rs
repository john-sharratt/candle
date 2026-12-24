//! What the campaigns hold, and how a replay and a fingerprint are read into
//! them — no lock, no file, so each rule is tested on its own.

use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};

use serde::{Deserialize, Serialize};

use crate::guard::bans::Key;

/// Distinct replaying exits of one campaign a fingerprint must be seen on to
/// be the campaign's.
pub const LEARNED_AT: u32 = 5;
/// How long a campaign is kept after its last replay.
pub const KEPT_SECS: u64 = 400 * 24 * 3_600;
/// The most campaigns kept; past it the longest quiet goes.
pub const MOST_CAMPAIGNS: usize = 1_000;
/// The most exits a campaign remembers; past it a new exit is still caught
/// and linked, but not counted.
pub const MOST_EXITS: usize = 10_000;
/// The most fingerprints a campaign counts.
pub const MOST_PRINTS: usize = 256;

/// One harvest and everyone who carried it.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct Campaign {
    /// The clients its tokens were issued to, as bans spell them.
    pub issuers: BTreeSet<String>,
    /// Unix seconds of its first replay, and its last.
    pub first_seen: u64,
    pub last_seen: u64,
    /// The addresses that replayed it, as bans spell them.
    pub exits: BTreeSet<String>,
    /// Each fingerprint (JA4H, JA4) seen on its exits, and on how many.
    pub prints: BTreeMap<String, u32>,
}

/// A token of `issuer`'s harvest, carried by `exit`.
#[derive(Debug, Clone, Copy)]
pub struct Replaying<'a> {
    pub issuer: Key,
    /// The issuer's actor (`session::actors`): the campaign's name when it is
    /// new.
    pub actor: &'a str,
    pub exit: Key,
    /// The exit's fingerprints, empty ones left out.
    pub prints: &'a [&'a str],
    /// Whether the exit may teach the campaign its fingerprints.
    pub teaches: bool,
    /// Unix seconds.
    pub now: u64,
}

/// A newly seen exit of a campaign.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Replayed {
    pub campaign: String,
    /// Its exits, this one counted.
    pub exits: usize,
    pub first_seen: u64,
    /// The fingerprints this exit made the campaign's.
    pub learned: Vec<String>,
}

/// A fingerprint learned as a campaign's.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Known {
    pub campaign: String,
    pub print: String,
    /// The campaign's exits that carried it.
    pub exits: u32,
}

/// Every campaign, by name, and the indexes a request reads.
#[derive(Debug, Default)]
pub struct Book {
    campaigns: BTreeMap<String, Campaign>,
    by_issuer: HashMap<Key, String>,
    /// Each learned fingerprint's campaign.
    known: HashMap<String, String>,
}

impl Book {
    /// The book of `campaigns`, its indexes built.
    pub fn of(campaigns: BTreeMap<String, Campaign>) -> Book {
        let mut book = Book {
            campaigns,
            ..Book::default()
        };
        book.index();
        book
    }

    /// Every campaign, for the file.
    pub fn campaigns(&self) -> &BTreeMap<String, Campaign> {
        &self.campaigns
    }

    fn index(&mut self) {
        self.by_issuer.clear();
        self.known.clear();
        for (name, c) in &self.campaigns {
            for issuer in &c.issuers {
                if let Some(k) = Key::parse(issuer) {
                    self.by_issuer.insert(k, name.clone());
                }
            }
            for (print, n) in &c.prints {
                if *n >= LEARNED_AT {
                    let theirs = self
                        .known
                        .get(print)
                        .and_then(|other| self.campaigns.get(other))
                        .and_then(|other| other.prints.get(print))
                        .copied()
                        .unwrap_or(0);
                    if *n > theirs {
                        self.known.insert(print.clone(), name.clone());
                    }
                }
            }
        }
    }

    /// The campaign of `issuer`'s harvest, once it has been replayed.
    pub fn of_issuer(&self, issuer: Key) -> Option<&str> {
        self.by_issuer.get(&issuer).map(String::as_str)
    }

    /// Every client of `campaign`: those its tokens were issued to and the
    /// addresses that replayed them, each once.
    pub fn clients(&self, campaign: &str) -> HashSet<Key> {
        self.campaigns
            .get(campaign)
            .into_iter()
            .flat_map(|c| c.issuers.iter().chain(&c.exits))
            .filter_map(|k| Key::parse(k))
            .collect()
    }

    /// Read `r` in: the campaign of its issuer's harvest — made, named for the
    /// issuer's actor, at its first replay — and, for an exit it has not seen,
    /// what that exit added to it.
    pub fn replay(&mut self, r: &Replaying) -> (String, Option<Replayed>) {
        let name = match self.by_issuer.get(&r.issuer) {
            Some(name) => name.clone(),
            None => {
                if !self.campaigns.contains_key(r.actor) {
                    self.make_room();
                }
                self.by_issuer.insert(r.issuer, r.actor.to_string());
                r.actor.to_string()
            }
        };
        let c = self
            .campaigns
            .entry(name.clone())
            .or_insert_with(|| Campaign {
                first_seen: r.now,
                ..Campaign::default()
            });
        c.issuers.insert(r.issuer.spelled());
        c.last_seen = c.last_seen.max(r.now);
        let exit = r.exit.spelled();
        if c.exits.contains(&exit) || c.exits.len() >= MOST_EXITS {
            return (name, None);
        }
        c.exits.insert(exit);
        let mut learned = Vec::new();
        if r.teaches {
            for print in r.prints {
                if !c.prints.contains_key(*print) && c.prints.len() >= MOST_PRINTS {
                    continue;
                }
                let n = c.prints.entry(print.to_string()).or_insert(0);
                *n += 1;
                if *n == LEARNED_AT {
                    learned.push(print.to_string());
                }
            }
        }
        let replayed = Replayed {
            campaign: name.clone(),
            exits: c.exits.len(),
            first_seen: c.first_seen,
            learned,
        };
        for print in &replayed.learned {
            self.known.entry(print.clone()).or_insert(name.clone());
        }
        (name, Some(replayed))
    }

    /// The campaign one of `prints` was learned for, the first that was.
    pub fn known(&self, prints: &[&str]) -> Option<Known> {
        prints.iter().find_map(|p| {
            let campaign = self.known.get(*p)?;
            let exits = self.campaigns.get(campaign)?.prints.get(*p).copied()?;
            Some(Known {
                campaign: campaign.clone(),
                print: p.to_string(),
                exits,
            })
        })
    }

    /// Forget every campaign quiet for [`KEPT_SECS`] at `now`; whether any
    /// was.
    pub fn forget(&mut self, now: u64) -> bool {
        let before = self.campaigns.len();
        self.campaigns
            .retain(|_, c| c.last_seen.saturating_add(KEPT_SECS) > now);
        let gone = self.campaigns.len() != before;
        if gone {
            self.index();
        }
        gone
    }

    /// Room for one more campaign: at the cap, the longest quiet goes.
    fn make_room(&mut self) {
        if self.campaigns.len() < MOST_CAMPAIGNS {
            return;
        }
        let quietest = self
            .campaigns
            .iter()
            .min_by_key(|(_, c)| c.last_seen)
            .map(|(n, _)| n.clone());
        if let Some(n) = quietest {
            self.campaigns.remove(&n);
            self.index();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// 198.51.100.7.
    const ISSUER: Key = Key::V4(0xc633_6407);
    const H: &str = "ge20nr21enus_e83347991510_000000000000_000000000000";

    fn exit(n: u32) -> Key {
        Key::V4(0xcb00_7100 + n)
    }

    fn replaying<'a>(e: Key, prints: &'a [&'a str], teaches: bool, now: u64) -> Replaying<'a> {
        Replaying {
            issuer: ISSUER,
            actor: "actor-0000000a",
            exit: e,
            prints,
            teaches,
            now,
        }
    }

    /// **The issuer's actor becomes a campaign at its first replay**; each
    /// exit is counted once, the campaign keeping its first sight.
    #[test]
    fn a_harvests_replays_are_one_campaign() {
        let mut b = Book::default();
        assert_eq!(b.of_issuer(ISSUER), None);
        let first = b.replay(&replaying(exit(1), &[H], true, 100)).1.unwrap();
        assert_eq!(
            first,
            Replayed {
                campaign: "actor-0000000a".into(),
                exits: 1,
                first_seen: 100,
                learned: vec![],
            }
        );
        assert_eq!(
            b.replay(&replaying(exit(1), &[H], true, 101)),
            ("actor-0000000a".to_string(), None),
            "seen"
        );
        assert_eq!(b.of_issuer(ISSUER), Some("actor-0000000a"));
        let mut later = replaying(exit(2), &[H], true, 200);
        later.actor = "actor-0000000b";
        let second = b.replay(&later).1.unwrap();
        assert_eq!(
            (second.campaign.as_str(), second.exits, second.first_seen),
            ("actor-0000000a", 2, 100),
            "named once, for the issuer's actor then"
        );
        let c = &b.campaigns()["actor-0000000a"];
        assert_eq!(c.issuers.iter().collect::<Vec<_>>(), ["198.51.100.7"]);
        assert_eq!(c.last_seen, 200);
    }

    /// **A campaign's clients are its issuers and its exits**, each once — an
    /// exit that was issued tokens of its own is both; an unknown campaign has
    /// none.
    #[test]
    fn a_campaigns_clients_are_its_issuers_and_exits() {
        let mut b = Book::default();
        b.replay(&replaying(exit(1), &[H], true, 10));
        b.replay(&replaying(exit(2), &[H], true, 11));
        let mut passed_on = replaying(exit(1), &[H], true, 12);
        passed_on.issuer = exit(2);
        b.replay(&passed_on);
        assert_eq!(
            b.clients("actor-0000000a"),
            HashSet::from([ISSUER, exit(1), exit(2)])
        );
        assert_eq!(b.clients("actor-0000000b"), HashSet::new());
    }

    /// **A fingerprint on five distinct exits is the campaign's**, once; an
    /// exit that may not teach — a person, a Cloudflare address — counts as
    /// an exit and teaches nothing.
    #[test]
    fn a_print_on_five_exits_is_learned() {
        let mut b = Book::default();
        for n in 1..LEARNED_AT {
            let r = b.replay(&replaying(exit(n), &[H], true, 10)).1.unwrap();
            assert!(r.learned.is_empty());
            assert_eq!(b.known(&[H]), None);
        }
        let quiet = b.replay(&replaying(exit(50), &[H], false, 10)).1.unwrap();
        assert!(quiet.learned.is_empty());
        assert_eq!(quiet.exits, LEARNED_AT as usize);
        assert_eq!(b.known(&[H]), None, "the untaught exit counted for nothing");
        let fifth = b.replay(&replaying(exit(5), &[H], true, 10)).1.unwrap();
        assert_eq!(fifth.learned, [H]);
        assert_eq!(
            b.known(&["other", H]),
            Some(Known {
                campaign: "actor-0000000a".into(),
                print: H.into(),
                exits: 5
            })
        );
        let sixth = b.replay(&replaying(exit(6), &[H], true, 10)).1.unwrap();
        assert!(sixth.learned.is_empty(), "learned once");
        assert_eq!(b.known(&[H]).unwrap().exits, 6);
    }

    /// **The book reads back as it was**, its indexes rebuilt: the issuer's
    /// campaign, and the fingerprints it learned.
    #[test]
    fn a_book_reads_back_with_its_indexes() {
        let mut b = Book::default();
        for n in 1..=LEARNED_AT {
            b.replay(&replaying(exit(n), &[H], true, 10));
        }
        let mut again = Book::of(b.campaigns().clone());
        assert_eq!(again.known(&[H]).unwrap().campaign, "actor-0000000a");
        let mut other = replaying(exit(9), &[], true, 20);
        other.actor = "actor-new";
        assert_eq!(again.replay(&other).0, "actor-0000000a");
    }

    /// **Bounded**: a campaign quiet past [`KEPT_SECS`] is forgotten, its
    /// fingerprints with it.
    #[test]
    fn a_quiet_campaign_is_forgotten() {
        let mut b = Book::default();
        for n in 1..=LEARNED_AT {
            b.replay(&replaying(exit(n), &[H], true, 10));
        }
        assert!(!b.forget(10 + KEPT_SECS - 1));
        assert!(b.forget(10 + KEPT_SECS));
        assert!(b.campaigns().is_empty());
        assert_eq!(b.known(&[H]), None);
    }
}
