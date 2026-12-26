//! Each actor's token budget (`docs/gateway_deception.md` §4): how many
//! tokens each client — an IPv4 address or an IPv6 /64 — has been issued and
//! when its last was, so that one actor's clients are issued at most
//! [`PER_ACTOR`] between them in a day — and each hosting network's
//! allowance: how many its clients were issued, whatever their actors, at most
//! [`PER_NETWORK`]. A tool that rotates its fingerprint and agent opens an
//! actor for each pair; the network it rents them on stays.
//!
//! **The counts outlive a restart.** They are kept in a file
//! (`data/token_counts.json` beside the gateway's config), written whole when
//! they changed, off the request path ([`Budget::keep`]), and read back at
//! start. Every deploy restarts the gateway, and the actors are taken up again
//! from the visits' log (`session::recover`), so counts held in memory alone
//! would hand a known actor a fresh budget on every deploy.

use std::collections::{BTreeMap, HashMap};
use std::io::ErrorKind;
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};

use serde::{Deserialize, Serialize};

use crate::guard::bans::Key;

/// The most tokens one actor's clients are issued between them before its
/// budget is spent.
pub const PER_ACTOR: u32 = 64;
/// The most tokens one hosting network's clients are issued between them,
/// however many actors they are: two actors' budgets.
pub const PER_NETWORK: u32 = 2 * PER_ACTOR;
/// How long a count is kept without a token issued to it, seconds.
pub const FORGET_AFTER_SECS: u64 = 24 * 3_600;
/// The most clients counted at once; past it the quiet are dropped.
const COUNTED: usize = 100_000;

/// One client's or network's count: tokens issued, and when its last was
/// (unix seconds).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct Count {
    pub issued: u32,
    pub last: u64,
}

impl Count {
    /// Whether the count is still kept at unix `now`.
    fn kept_at(self, now: u64) -> bool {
        now.saturating_sub(self.last) < FORGET_AFTER_SECS
    }
}

/// The file's shape: each client as [`Key::spelled`] spells it, and each
/// hosting network by its number.
#[derive(Debug, Default, Serialize, Deserialize)]
struct CountFile {
    #[serde(default)]
    counts: BTreeMap<String, Count>,
    #[serde(default)]
    networks: BTreeMap<u32, Count>,
}

#[derive(Default)]
struct State {
    per: HashMap<Key, Count>,
    networks: HashMap<u32, Count>,
    /// Whether a count changed since the file was written.
    dirty: bool,
}

/// The counts, and where they are kept.
#[derive(Default)]
pub struct Budget {
    state: Mutex<State>,
    file: Option<PathBuf>,
}

impl Budget {
    /// The counts `file` holds, kept there: none when it is not yet written,
    /// and none — said so — when it cannot be read or does not parse, since a
    /// gateway that would not start over a count would serve no one.
    pub fn kept_in(file: PathBuf) -> Budget {
        let CountFile { counts, networks } = read(&file);
        let per = counts
            .into_iter()
            .filter_map(|(k, c)| Key::parse(&k).map(|k| (k, c)))
            .collect();
        Budget {
            state: Mutex::new(State {
                per,
                networks: networks.into_iter().collect(),
                dirty: false,
            }),
            file: Some(file),
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Count one token issued to `key` at unix `now`, whatever its actor has
    /// left.
    #[cfg(test)]
    pub fn count(&self, key: Key, now: u64) {
        counted(&mut self.lock(), key, now);
    }

    /// Whether the clients `keys` — one actor's — have been issued
    /// [`PER_ACTOR`] tokens between them, each count kept at unix `now`.
    pub fn spent(&self, keys: &[Key], now: u64) -> bool {
        issued(&self.lock(), keys, now) >= PER_ACTOR
    }

    /// Whether the clients of hosting network `network` have been issued
    /// [`PER_NETWORK`] tokens between them, by a count kept at unix `now`.
    pub fn network_spent(&self, network: u32, now: u64) -> bool {
        network_issued(&self.lock(), network, now) >= PER_NETWORK
    }

    /// Count one token issued to `key` at unix `now` if `actor` — the clients
    /// of `key`'s actor, `key` among them — has a token of its budget left,
    /// and `network`, the hosting network `key` is on if it is on one, has one
    /// of its allowance; and say whether they had. The check and the count are
    /// one step under the lock, so the requests of one burst, each let in
    /// while the budget was not yet spent, cannot each mint a page's worth
    /// past it.
    pub fn take(&self, actor: &[Key], network: Option<u32>, key: Key, now: u64) -> bool {
        let mut s = self.lock();
        if issued(&s, actor, now) >= PER_ACTOR
            || network.is_some_and(|n| network_issued(&s, n, now) >= PER_NETWORK)
        {
            return false;
        }
        counted(&mut s, key, now);
        if let Some(n) = network {
            let next = one_more(s.networks.get(&n), now);
            s.networks.insert(n, next);
        }
        true
    }

    /// Forget the counts of clients and networks issued nothing for a day by
    /// unix `now`.
    pub fn sweep(&self, now: u64) {
        let mut s = self.lock();
        let before = s.per.len() + s.networks.len();
        s.per.retain(|_, c| c.kept_at(now));
        s.networks.retain(|_, c| c.kept_at(now));
        if s.per.len() + s.networks.len() != before {
            s.dirty = true;
        }
    }

    /// Write the counts to their file at unix `now` if one changed,
    /// forgetting first the ones a day quiet. Blocking: the gateway calls it
    /// with the ban list's.
    pub fn keep(&self, now: u64) {
        self.sweep(now);
        let counts = {
            let mut s = self.lock();
            if !s.dirty || self.file.is_none() {
                return;
            }
            s.dirty = false;
            CountFile {
                counts: s.per.iter().map(|(k, c)| (k.spelled(), *c)).collect(),
                networks: s.networks.iter().map(|(n, c)| (*n, *c)).collect(),
            }
        };
        if let Some(file) = &self.file {
            write(file, counts);
        }
    }

    /// `key`'s count as held, kept or not.
    #[cfg(test)]
    pub fn of(&self, key: Key) -> Option<Count> {
        self.lock().per.get(&key).copied()
    }

    /// How many clients are counted.
    #[cfg(test)]
    pub fn counted(&self) -> usize {
        self.lock().per.len()
    }
}

/// The tokens the clients `keys` have been issued between them, each count
/// kept at unix `now`.
fn issued(s: &State, keys: &[Key], now: u64) -> u32 {
    keys.iter()
        .filter_map(|k| s.per.get(k))
        .filter(|c| c.kept_at(now))
        .fold(0, |sum, c| sum.saturating_add(c.issued))
}

/// The tokens hosting network `network` has been issued, by a count kept at
/// unix `now`.
fn network_issued(s: &State, network: u32, now: u64) -> u32 {
    s.networks
        .get(&network)
        .filter(|c| c.kept_at(now))
        .map_or(0, |c| c.issued)
}

/// `count` with one token more at unix `now`: from nothing if it is not kept.
fn one_more(count: Option<&Count>, now: u64) -> Count {
    Count {
        issued: count
            .filter(|c| c.kept_at(now))
            .map_or(0, |c| c.issued)
            .saturating_add(1),
        last: now,
    }
}

/// One token more counted to `key` at unix `now`.
fn counted(s: &mut State, key: Key, now: u64) {
    let next = one_more(s.per.get(&key), now);
    s.per.insert(key, next);
    if s.per.len() > COUNTED {
        s.per.retain(|_, c| c.kept_at(now));
    }
    s.dirty = true;
}

/// The counts `file` holds.
fn read(file: &Path) -> CountFile {
    match std::fs::read_to_string(file) {
        Ok(text) => match serde_json::from_str::<CountFile>(&text) {
            Ok(f) => f,
            Err(e) => {
                tracing::warn!(file = %file.display(), "guard: the token counts do not parse, starting empty: {e}");
                CountFile::default()
            }
        },
        Err(e) if e.kind() == ErrorKind::NotFound => CountFile::default(),
        Err(e) => {
            tracing::warn!(file = %file.display(), "guard: the token counts could not be read, starting empty: {e}");
            CountFile::default()
        }
    }
}

/// Write `counts` to `file` whole — beside it first, then renamed over it —
/// so an interrupted write leaves the last one rather than half a new one.
fn write(file: &Path, counts: CountFile) {
    // One writer at a time: two keeps landing together would otherwise share
    // the temporary file.
    static WRITING: Mutex<()> = Mutex::new(());
    let _one = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let text = serde_json::to_string_pretty(&counts).unwrap_or_default();
    let tmp = file.with_extension("json.tmp");
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let written = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, file));
    if let Err(e) = written {
        tracing::warn!(file = %file.display(), "guard: the token counts could not be kept: {e}");
    }
}

#[cfg(test)]
mod tests {
    use std::net::IpAddr;

    use super::*;

    fn key(s: &str) -> Key {
        Key::of(s.parse::<IpAddr>().unwrap())
    }

    /// 2026-12-19T02:46:00Z.
    const DEPLOY: u64 = 1_797_648_360;

    /// **A client's budget is spent at its 64th token**, counted per IPv6
    /// /64, kept apart from other clients, and forgotten after a quiet day.
    #[test]
    fn a_clients_budget_is_spent_at_sixty_four_and_forgotten_after_a_day() {
        let b = Budget::default();
        let a = key("2001:db8:1:2::9");
        for _ in 0..PER_ACTOR - 1 {
            b.count(a, DEPLOY);
        }
        assert!(!b.spent(&[a], DEPLOY), "63 issued: one left");
        b.count(key("2001:db8:1:2::77"), DEPLOY);
        assert!(b.spent(&[a], DEPLOY), "the 64th, from the same /64");
        assert!(!b.spent(&[key("2001:db8:1:3::9")], DEPLOY));
        let tomorrow = DEPLOY + FORGET_AFTER_SECS;
        assert!(!b.spent(&[a], tomorrow));
        b.sweep(tomorrow);
        assert_eq!(b.counted(), 0);
        b.count(a, tomorrow);
        assert_eq!(
            b.of(a),
            Some(Count {
                issued: 1,
                last: tomorrow
            })
        );
    }

    /// **An actor's clients share one budget**: on 2026-12-19 one Google
    /// Cloud pool took 42, 64 and 64 from three addresses linked as one
    /// actor. Counted together, the third address finds the budget spent; a
    /// count a day old is no longer counted.
    #[test]
    fn an_actors_clients_share_one_budget() {
        let b = Budget::default();
        let (x, y, z) = (
            key("192.0.2.72"),
            key("198.51.100.131"),
            key("203.0.113.16"),
        );
        for _ in 0..42 {
            b.count(x, DEPLOY);
        }
        for _ in 0..21 {
            b.count(y, DEPLOY);
        }
        let pool = [x, y, z];
        assert!(!b.spent(&pool, DEPLOY), "63 between them: one left");
        assert!(!b.spent(&[y], DEPLOY), "y alone took 21");
        b.count(y, DEPLOY);
        assert!(b.spent(&pool, DEPLOY), "the 64th, from the second address");
        assert!(b.spent(&[z, x, y], DEPLOY));
        assert!(!b.spent(&[z], DEPLOY), "z, of no actor, has its own");
        b.count(z, DEPLOY + 3_600);
        assert!(
            !b.spent(&pool, DEPLOY + FORGET_AFTER_SECS),
            "x and y a day quiet: z's one alone"
        );
    }

    /// **A spent budget outlives a restart**: on 2026-12-19 a Google Cloud
    /// actor had taken 170 tokens over four addresses by 02:03Z, the gateway
    /// was redeployed at 02:46Z, and a fifth address of the actor took 64 more
    /// at 03:40Z. Written to the file, the counts read back whole, byte for
    /// byte; a day on they are forgotten and the file says so.
    #[test]
    fn a_spent_budget_outlives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("data").join("token_counts.json");
        let b = Budget::kept_in(file.clone());
        let (v4, v6) = (key("192.0.2.72"), key("2001:db8:1:2::9"));
        for _ in 0..PER_ACTOR - 1 {
            b.count(v4, DEPLOY - 60);
        }
        b.count(v6, DEPLOY);
        b.keep(DEPLOY);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "{\n  \"counts\": {\n    \"192.0.2.72\": {\n      \"issued\": 63,\n      \"last\": 1797648300\n    },\n    \"2001:db8:1:2::/64\": {\n      \"issued\": 1,\n      \"last\": 1797648360\n    }\n  },\n  \"networks\": {}\n}"
        );
        let restarted = Budget::kept_in(file.clone());
        assert!(restarted.spent(&[v4, v6], DEPLOY + 3_240), "the actor's 64");
        assert!(!restarted.spent(&[v4], DEPLOY + 3_240));

        std::fs::remove_file(&file).unwrap();
        restarted.keep(DEPLOY + 3_240);
        assert!(!file.exists(), "nothing changed, nothing written");
        restarted.keep(DEPLOY + FORGET_AFTER_SECS);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "{\n  \"counts\": {},\n  \"networks\": {}\n}",
            "a day quiet, forgotten"
        );
    }

    /// **A burst takes no more than the budget left**: on 2026-12-19 at
    /// 12:41:23Z a Google Cloud address sent twenty requests within a
    /// millisecond, each let in while its actor had tokens left, and the pages
    /// they were answered with minted 69. Taken one token at a time, the
    /// actor's sixty-fourth is its last, whichever of its clients asks.
    #[test]
    fn a_burst_takes_no_more_than_the_budget_left() {
        let b = Budget::default();
        let (x, y) = (key("192.0.2.111"), key("198.51.100.29"));
        let actor = [x, y];
        for _ in 0..PER_ACTOR - 8 {
            b.count(y, DEPLOY);
        }
        let taken = (0..20 * 8)
            .filter(|_| b.take(&actor, None, x, DEPLOY + 1))
            .count();
        assert_eq!(taken, 8, "the eight left of sixty-four");
        assert_eq!(
            b.of(x),
            Some(Count {
                issued: 8,
                last: DEPLOY + 1
            })
        );
        assert!(!b.take(&actor, None, y, DEPLOY + 2), "the other client too");
        let other = key("203.0.113.5");
        assert!(b.take(&[other], None, other, DEPLOY + 2));
        assert!(
            b.take(&actor, None, x, DEPLOY + 1 + FORGET_AFTER_SECS),
            "a day on, both counts forgotten"
        );
    }

    /// Take `n` tokens for `client`, an actor of its own, on `network`, and
    /// say how many it was given.
    fn taken(b: &Budget, client: &str, network: Option<u32>, n: u32, now: u64) -> usize {
        let k = key(client);
        (0..n).filter(|_| b.take(&[k], network, k, now)).count()
    }

    /// **A hosting network's actors share one allowance**: on 2026-12-26 four
    /// Google Cloud addresses opened an actor each and took sixty-four each,
    /// each actor's own budget untouched by the others'. Two actors'
    /// worth is all the network is issued; a third is given none, a client of
    /// another network or of none is not touched, and a day on it is forgotten.
    #[test]
    fn a_hosting_network_shares_one_allowance() {
        let b = Budget::default();
        let google = Some(15_169);
        assert_eq!(taken(&b, "192.0.2.1", google, 100, DEPLOY), 64);
        assert_eq!(taken(&b, "192.0.2.2", google, 63, DEPLOY), 63);
        assert!(!b.network_spent(15_169, DEPLOY), "127 issued: one left");
        assert_eq!(taken(&b, "192.0.2.3", google, 8, DEPLOY), 1, "the 128th");
        assert!(b.network_spent(15_169, DEPLOY));
        assert_eq!(taken(&b, "192.0.2.4", google, 8, DEPLOY), 0);
        assert_eq!(b.of(key("192.0.2.4")), None, "nothing counted to it");
        assert!(!b.network_spent(8_075, DEPLOY));
        assert_eq!(taken(&b, "198.51.100.4", Some(8_075), 8, DEPLOY), 8);
        assert_eq!(taken(&b, "203.0.113.4", None, 8, DEPLOY), 8);
        let tomorrow = DEPLOY + FORGET_AFTER_SECS;
        assert!(!b.network_spent(15_169, tomorrow));
        assert_eq!(taken(&b, "192.0.2.4", google, 8, tomorrow), 8);
    }

    /// **A network's count outlives a restart**, and a file that holds clients
    /// alone reads with no network counted.
    #[test]
    fn a_networks_count_outlives_a_restart() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("token_counts.json");
        let b = Budget::kept_in(file.clone());
        for client in ["192.0.2.1", "192.0.2.2"] {
            assert_eq!(taken(&b, client, Some(15_169), 64, DEPLOY), 64);
        }
        b.keep(DEPLOY);
        assert_eq!(
            std::fs::read_to_string(&file).unwrap(),
            "{\n  \"counts\": {\n    \"192.0.2.1\": {\n      \"issued\": 64,\n      \"last\": 1797648360\n    },\n    \"192.0.2.2\": {\n      \"issued\": 64,\n      \"last\": 1797648360\n    }\n  },\n  \"networks\": {\n    \"15169\": {\n      \"issued\": 128,\n      \"last\": 1797648360\n    }\n  }\n}"
        );
        assert!(Budget::kept_in(file.clone()).network_spent(15_169, DEPLOY + 60));

        std::fs::write(
            &file,
            "{\"counts\":{\"192.0.2.1\":{\"issued\":64,\"last\":1797648360}}}",
        )
        .unwrap();
        let clients_alone = Budget::kept_in(file);
        assert!(clients_alone.spent(&[key("192.0.2.1")], DEPLOY + 60));
        assert!(!clients_alone.network_spent(15_169, DEPLOY + 60));
    }

    /// A file that does not parse starts the counts empty, and one kept
    /// nowhere is never written.
    #[test]
    fn an_unreadable_file_starts_empty_and_none_is_kept_nowhere() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("token_counts.json");
        std::fs::write(&file, "not json").unwrap();
        assert_eq!(Budget::kept_in(file).counted(), 0);
        let nowhere = Budget::default();
        nowhere.count(key("192.0.2.1"), DEPLOY);
        nowhere.keep(DEPLOY);
        assert_eq!(nowhere.counted(), 1);
    }
}
