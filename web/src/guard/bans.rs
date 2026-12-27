//! Who is refused at the door: IPv4 and IPv6 addresses banned for a while,
//! blocks banned by hand, and client fingerprints banned by hand.
//!
//! **An IPv6 client is banned by its /64.** One subscriber holds a whole /64
//! and can pick a fresh address from it for every request; banning the
//! address would ban nothing. An IPv4 client is banned by its address, and an
//! IPv4-mapped IPv6 address is read as the IPv4 it carries.
//!
//! **Bans escalate**: each one a client earns lasts longer than its last —
//! an hour, six hours, a day, then a week — and the count is remembered for
//! thirty days past the last ban's end.
//!
//! **A client is two at the door** ([`Side`]): the visitor, and what other
//! sites' pages make its browser ask for. Each earns its own bans. The visitor's
//! ban holds for both; one its cross-site requests earned holds for those alone,
//! so a page that embeds a trap cannot get its readers banned.
//!
//! The list is kept in a file the operator may also edit
//! (`secrets/bans.json` beside the gateway's config): `blocks` are CIDR blocks
//! banned until removed, `fingerprints` JA4 or JA4H fingerprints banned until
//! removed, and `bans` what the gateway banned on its own.

use std::collections::HashMap;
use std::net::{IpAddr, Ipv4Addr, Ipv6Addr};
use std::path::{Path, PathBuf};
use std::sync::{Mutex, MutexGuard};
use std::time::Duration;

use serde::{Deserialize, Serialize};

use super::cidr::Cidr;
use super::deception::DECEIVED_FOR;

/// Each ban a client earns, in turn; past the last, the last again.
const LADDER_SECS: [u64; 4] = [3_600, 6 * 3_600, 24 * 3_600, 7 * 24 * 3_600];
/// How long a client's ban count is remembered past its last ban's end.
const REMEMBER_SECS: u64 = 30 * 24 * 3_600;

/// What a ban is held against: an IPv4 address, or an IPv6 /64.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Key {
    V4(u32),
    V6(u64),
}

impl Key {
    pub fn of(ip: IpAddr) -> Key {
        match ip {
            IpAddr::V4(a) => Key::V4(u32::from(a)),
            IpAddr::V6(a) => match a.to_ipv4_mapped() {
                Some(v4) => Key::V4(u32::from(v4)),
                None => Key::V6((u128::from(a) >> 64) as u64),
            },
        }
    }

    /// The key as the file spells it: an address, or a /64 block.
    pub fn spelled(self) -> String {
        match self {
            Key::V4(a) => Ipv4Addr::from(a).to_string(),
            Key::V6(p) => format!("{}/64", Ipv6Addr::from((p as u128) << 64)),
        }
    }

    /// An address the key holds: the IPv4 address, or the first of the /64.
    pub fn ip(self) -> IpAddr {
        match self {
            Key::V4(a) => IpAddr::V4(Ipv4Addr::from(a)),
            Key::V6(p) => IpAddr::V6(Ipv6Addr::from((p as u128) << 64)),
        }
    }

    /// The key [`Key::spelled`] spells.
    pub fn parse(s: &str) -> Option<Key> {
        match s.strip_suffix("/64") {
            Some(block) => block.parse::<IpAddr>().ok().map(Key::of),
            None => s.parse::<IpAddr>().ok().map(Key::of),
        }
    }
}

/// Which of a client's requests: the ones it made, or the ones its browser says
/// another site's page did (`Sec-Fetch-Site: cross-site`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Side {
    Direct,
    CrossSite,
}

/// One automatic ban: until when (Unix seconds), why, and the how-many-th it is.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Ban {
    pub key: String,
    pub until: u64,
    pub reason: String,
    pub strikes: u32,
    /// Whether it holds for the client's cross-site requests alone.
    #[serde(default, skip_serializing_if = "std::ops::Not::not")]
    pub cross_site: bool,
}

/// A client refused at the door: why, and whether it is deceived rather than
/// refused (`docs/gateway_deception.md` §2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Barred {
    pub why: String,
    pub deceive: bool,
}

/// A block or a fingerprint banned by hand, and why.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Manual {
    pub value: String,
    #[serde(default)]
    pub reason: String,
}

/// The file's shape.
#[derive(Debug, Default, Clone, Serialize, Deserialize)]
pub struct BanFile {
    #[serde(default)]
    pub blocks: Vec<Manual>,
    #[serde(default)]
    pub fingerprints: Vec<Manual>,
    #[serde(default)]
    pub bans: Vec<Ban>,
}

#[derive(Default)]
struct State {
    bans: HashMap<(Key, Side), (u64, String, u32)>,
    blocks: Vec<(Cidr, String)>,
    fingerprints: HashMap<String, String>,
    /// Whether a ban was added since the file was last written.
    dirty: bool,
}

/// The ban list, and where it is kept.
pub struct Bans {
    state: Mutex<State>,
    file: Option<PathBuf>,
}

impl Bans {
    /// An empty list kept nowhere: a daemon's own listener, a test.
    pub fn in_memory() -> Bans {
        Bans {
            state: Mutex::new(State::default()),
            file: None,
        }
    }

    /// The list `file` holds, kept there; a file not yet written is an empty
    /// list, and one that does not parse is reported and read as empty, since a
    /// gateway that would not start over its ban list is a ban on everyone.
    pub fn kept_in(file: PathBuf) -> Bans {
        let read = match std::fs::read_to_string(&file) {
            Ok(text) => match serde_json::from_str::<BanFile>(&text) {
                Ok(f) => f,
                Err(e) => {
                    tracing::warn!(file = %file.display(), "guard: the ban list does not parse, starting empty: {e}");
                    BanFile::default()
                }
            },
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => BanFile::default(),
            Err(e) => {
                tracing::warn!(file = %file.display(), "guard: the ban list could not be read, starting empty: {e}");
                BanFile::default()
            }
        };
        let bans = Bans {
            state: Mutex::new(State::default()),
            file: Some(file),
        };
        bans.load(read);
        bans
    }

    fn load(&self, f: BanFile) {
        let mut s = self.lock();
        for m in f.blocks {
            match Cidr::parse(&m.value).or_else(|| Cidr::parse(&single(&m.value))) {
                Some(c) => s.blocks.push((c, m.reason)),
                None => tracing::warn!(block = %m.value, "guard: a banned block does not parse"),
            }
        }
        for m in f.fingerprints {
            s.fingerprints.insert(m.value, m.reason);
        }
        for b in f.bans {
            if let Some(k) = Key::parse(&b.key) {
                let side = if b.cross_site {
                    Side::CrossSite
                } else {
                    Side::Direct
                };
                s.bans.insert((k, side), (b.until, b.reason, b.strikes));
            }
        }
    }

    fn lock(&self) -> MutexGuard<'_, State> {
        self.state.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Why a request of `ip`'s `side`, or one with any of `fingerprints`, is
    /// refused at `now`, if it is: a direct ban holds for both sides. And
    /// whether that is a ban the deception answers (`deception::DECEIVED_FOR`;
    /// a block or fingerprint banned by hand always is).
    pub fn refused(
        &self,
        ip: IpAddr,
        side: Side,
        fingerprints: &[&str],
        now: u64,
    ) -> Option<Barred> {
        let s = self.lock();
        let key = Key::of(ip);
        let held = |side| {
            s.bans
                .get(&(key, side))
                .filter(|(until, _, _)| *until > now)
        };
        let own = match side {
            Side::Direct => None,
            Side::CrossSite => held(side).map(|b| (b, "cross-site banned")),
        };
        if let Some(((until, reason, _), banned)) =
            held(Side::Direct).map(|b| (b, "banned")).or(own)
        {
            return Some(Barred {
                why: format!("{banned} until {until}: {reason}"),
                deceive: DECEIVED_FOR.contains(&reason.as_str()),
            });
        }
        if let Some((_, reason)) = s.blocks.iter().find(|(c, _)| c.contains(ip)) {
            return Some(Barred {
                why: format!("blocked: {reason}"),
                deceive: true,
            });
        }
        fingerprints
            .iter()
            .find_map(|f| s.fingerprints.get(*f))
            .map(|reason| Barred {
                why: format!("fingerprint banned: {reason}"),
                deceive: true,
            })
    }

    /// Ban `ip`'s `side` at `now` for `reason`, for the next rung of that side's
    /// ladder; the ban's length in seconds, or `None` when it is banned already.
    ///
    /// **A ban in force is one offense, not a strike more.** A banned client
    /// is stopped at the door, so an offense earned while its ban is in force
    /// comes from a request that was let in before the ban: one of the same
    /// burst, or a held answer finishing. The ban stands as it is. Climbing a
    /// rung for each would send a first offense straight to a week: on 12-18
    /// and 12-19, 112 of 568 bans landed on a ban in force, 109 of them within
    /// a second of it.
    ///
    /// The file is written by [`Bans::keep`], off the request path: a flood
    /// of bans renders the list once a tick, not once each under the lock
    /// every request takes.
    pub fn ban(&self, ip: IpAddr, side: Side, reason: &str, now: u64) -> Option<u64> {
        let key = (Key::of(ip), side);
        let mut s = self.lock();
        let held = s.bans.get(&key);
        if held.is_some_and(|(until, _, _)| *until > now) {
            return None;
        }
        let strikes = held
            .filter(|(until, _, _)| until.saturating_add(REMEMBER_SECS) > now)
            .map_or(0, |(_, _, n)| *n);
        let secs = LADDER_SECS[(strikes as usize).min(LADDER_SECS.len() - 1)];
        s.bans
            .insert(key, (now + secs, reason.to_string(), strikes + 1));
        s.dirty = true;
        Some(secs)
    }

    /// Write the list to its file at `now` if a ban was added since it was
    /// last written, forgetting first the bans past remembering. Blocking: the
    /// gateway calls it every [`KEEP_EVERY`] on the blocking pool.
    pub fn keep(&self, now: u64) {
        let Some(file) = &self.file else {
            return;
        };
        let text = {
            let mut s = self.lock();
            if !s.dirty {
                return;
            }
            s.dirty = false;
            s.bans
                .retain(|_, (until, _, _)| until.saturating_add(REMEMBER_SECS) > now);
            render(&s)
        };
        write_kept(file, &text);
    }
}

/// How often the ban list is written when it has changed.
pub const KEEP_EVERY: Duration = Duration::from_secs(5);

/// An address on its own, as the one-address block it is.
fn single(s: &str) -> String {
    match s.parse::<IpAddr>() {
        Ok(IpAddr::V4(_)) => format!("{s}/32"),
        Ok(IpAddr::V6(_)) => format!("{s}/128"),
        Err(_) => s.to_string(),
    }
}

/// The list as the file holds it.
fn render(s: &State) -> String {
    let mut bans: Vec<Ban> = s
        .bans
        .iter()
        .map(|((k, side), (until, reason, strikes))| Ban {
            key: k.spelled(),
            until: *until,
            reason: reason.clone(),
            strikes: *strikes,
            cross_site: *side == Side::CrossSite,
        })
        .collect();
    bans.sort_by(|a, b| (&a.key, a.cross_site).cmp(&(&b.key, b.cross_site)));
    // The hand-written blocks and fingerprints are written back as they were
    // read, so a ban the gateway adds never loses one the operator wrote.
    let blocks = s
        .blocks
        .iter()
        .map(|(c, reason)| Manual {
            value: c.spelled(),
            reason: reason.clone(),
        })
        .collect();
    let mut fingerprints: Vec<Manual> = s
        .fingerprints
        .iter()
        .map(|(f, r)| Manual {
            value: f.clone(),
            reason: r.clone(),
        })
        .collect();
    fingerprints.sort_by(|a, b| a.value.cmp(&b.value));
    let file = BanFile {
        blocks,
        fingerprints,
        bans,
    };
    serde_json::to_string_pretty(&file).unwrap_or_default()
}

/// Write `text` to `file` whole: beside it first, then renamed over it, so an
/// interrupted write leaves the old list rather than half a new one.
fn write_kept(file: &Path, text: &str) {
    // One writer at a time: two bans landing together would otherwise share
    // the temporary file.
    static WRITING: Mutex<()> = Mutex::new(());
    let _one = WRITING.lock().unwrap_or_else(|e| e.into_inner());
    let tmp = file.with_extension("json.tmp");
    if let Some(dir) = file.parent() {
        let _ = std::fs::create_dir_all(dir);
    }
    let written = std::fs::write(&tmp, text).and_then(|()| std::fs::rename(&tmp, file));
    if let Err(e) = written {
        tracing::warn!(file = %file.display(), "guard: the ban list could not be kept: {e}");
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    #[test]
    fn an_ipv6_client_is_banned_by_its_64() {
        let bans = Bans::in_memory();
        bans.ban(ip("2001:db8:1:2::5"), Side::Direct, "scan", 1_000);
        assert!(bans
            .refused(ip("2001:db8:1:2:ffff::9"), Side::Direct, &[], 1_001)
            .is_some());
        assert!(bans
            .refused(ip("2001:db8:1:3::5"), Side::Direct, &[], 1_001)
            .is_none());
    }

    #[test]
    fn an_ipv4_client_is_banned_by_its_address_mapped_or_not() {
        let bans = Bans::in_memory();
        bans.ban(ip("203.0.113.9"), Side::Direct, "scan", 1_000);
        assert!(bans
            .refused(ip("203.0.113.9"), Side::Direct, &[], 1_001)
            .is_some());
        assert!(bans
            .refused(ip("::ffff:203.0.113.9"), Side::Direct, &[], 1_001)
            .is_some());
        assert!(bans
            .refused(ip("203.0.113.10"), Side::Direct, &[], 1_001)
            .is_none());
    }

    /// An hour, then six, then a day, then a week; a ban ends when it says.
    #[test]
    fn bans_escalate_and_end() {
        let bans = Bans::in_memory();
        let who = ip("198.51.100.7");
        assert_eq!(bans.ban(who, Side::Direct, "a", 0), Some(3_600));
        assert!(bans.refused(who, Side::Direct, &[], 3_599).is_some());
        assert!(bans.refused(who, Side::Direct, &[], 3_600).is_none());
        assert_eq!(bans.ban(who, Side::Direct, "b", 4_000), Some(6 * 3_600));
        assert_eq!(bans.ban(who, Side::Direct, "c", 30_000), Some(24 * 3_600));
        assert_eq!(
            bans.ban(who, Side::Direct, "d", 200_000),
            Some(7 * 24 * 3_600)
        );
        assert_eq!(
            bans.ban(who, Side::Direct, "e", 900_000),
            Some(7 * 24 * 3_600)
        );
    }

    /// **One burst is one ban.** On 2026-12-19 at 10:59:31Z a WordPress
    /// spammer on a Serbian ISP posted to `/xmlrpc.php` on three hosts at
    /// once and was banned an hour, then six, then a day, within 212 ms: each
    /// request had been let in before the first ban. An offense while the ban
    /// is in force leaves it as it is — its length, its reason and its count
    /// — and the file unchanged; the next ban, once it has ended, is the
    /// ladder's second rung.
    #[test]
    fn an_offense_while_banned_is_not_another_strike() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bans.json");
        let bans = Bans::kept_in(file.clone());
        let who = ip("198.51.100.114");
        let first = 1_797_677_971;
        assert_eq!(bans.ban(who, Side::Direct, "honeypot", first), Some(3_600));
        bans.keep(first);
        let kept = std::fs::read_to_string(&file).unwrap();
        assert_eq!(
            kept,
            "{\n  \"blocks\": [],\n  \"fingerprints\": [],\n  \"bans\": [\n    {\n      \"key\": \"198.51.100.114\",\n      \"until\": 1797681571,\n      \"reason\": \"honeypot\",\n      \"strikes\": 1\n    }\n  ]\n}"
        );
        assert_eq!(
            bans.ban(who, Side::Direct, "honeypot", first),
            None,
            "same instant"
        );
        assert_eq!(
            bans.ban(who, Side::Direct, "rule", first + 3_599),
            None,
            "last second"
        );
        std::fs::remove_file(&file).unwrap();
        bans.keep(first + 3_599);
        assert!(!file.exists(), "nothing changed, nothing written");
        assert_eq!(
            bans.refused(who, Side::Direct, &[], first + 3_599)
                .map(|b| b.why),
            Some("banned until 1797681571: honeypot".to_string())
        );
        assert_eq!(
            bans.ban(who, Side::Direct, "honeypot", first + 3_600),
            Some(6 * 3_600)
        );
    }

    /// **A cross-site ban holds for cross-site requests alone, and a direct ban
    /// for both**; each side climbs its own ladder, and the file keeps them
    /// apart.
    #[test]
    fn a_cross_site_ban_leaves_the_visitor_alone() {
        let dir = tempfile::tempdir().unwrap();
        let file = dir.path().join("bans.json");
        let bans = Bans::kept_in(file.clone());
        let who = ip("198.51.100.8");
        assert_eq!(bans.ban(who, Side::CrossSite, "honeypot", 0), Some(3_600));
        bans.keep(1);
        for bans in [&bans, &Bans::kept_in(file)] {
            assert_eq!(bans.refused(who, Side::Direct, &[], 1), None);
            assert_eq!(
                bans.refused(who, Side::CrossSite, &[], 1),
                Some(Barred {
                    why: "cross-site banned until 3600: honeypot".to_string(),
                    deceive: true,
                })
            );
        }
        assert_eq!(bans.ban(who, Side::Direct, "rule", 10), Some(3_600));
        for side in [Side::Direct, Side::CrossSite] {
            assert_eq!(
                bans.refused(who, side, &[], 11).map(|b| b.why),
                Some("banned until 3610: rule".to_string())
            );
        }
        assert_eq!(
            bans.ban(who, Side::CrossSite, "honeypot", 4_000),
            Some(6 * 3_600)
        );
        assert_eq!(bans.refused(who, Side::Direct, &[], 4_001), None);
    }

    /// Thirty days past its last ban's end, a client starts again at an hour.
    #[test]
    fn a_long_quiet_client_starts_again() {
        let bans = Bans::in_memory();
        let who = ip("198.51.100.7");
        bans.ban(who, Side::Direct, "a", 0);
        assert_eq!(
            bans.ban(who, Side::Direct, "b", 3_600 + REMEMBER_SECS),
            Some(3_600)
        );
    }

    /// Hand-written blocks of either family and fingerprints are refused; the
    /// file round-trips, keeping them beside what the gateway banned.
    #[test]
    fn the_file_holds_blocks_fingerprints_and_bans() {
        let dir = std::env::temp_dir().join(format!("guard-bans-{}", std::process::id()));
        let file = dir.join("bans.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(
            &file,
            r#"{"blocks":[{"value":"192.0.2.0/24","reason":"x"},{"value":"2001:db8:ff::/48"},{"value":"203.0.113.77"}],
                "fingerprints":[{"value":"t13d1516h2_8daaf6152771_e5627efa2ab1","reason":"bot"}]}"#,
        )
        .unwrap();
        let bans = Bans::kept_in(file.clone());
        assert!(bans
            .refused(ip("192.0.2.200"), Side::Direct, &[], 0)
            .is_some());
        assert!(bans
            .refused(ip("2001:db8:ff:1::1"), Side::Direct, &[], 0)
            .is_some());
        assert!(bans
            .refused(ip("203.0.113.77"), Side::Direct, &[], 0)
            .is_some());
        assert!(bans
            .refused(ip("203.0.113.78"), Side::Direct, &[], 0)
            .is_none());
        assert!(bans
            .refused(
                ip("198.51.100.1"),
                Side::Direct,
                &["t13d1516h2_8daaf6152771_e5627efa2ab1"],
                0
            )
            .is_some());
        bans.ban(ip("198.51.100.1"), Side::Direct, "honeypot", 10);
        bans.keep(10);
        let again = Bans::kept_in(file.clone());
        assert!(again
            .refused(ip("198.51.100.1"), Side::Direct, &[], 11)
            .is_some());
        assert!(again
            .refused(ip("192.0.2.1"), Side::Direct, &[], 11)
            .is_some());
        assert!(again
            .refused(
                ip("1.1.1.1"),
                Side::Direct,
                &["t13d1516h2_8daaf6152771_e5627efa2ab1"],
                11
            )
            .is_some());
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **Only a scanner's offenses are deceived**: a honeypot, going around
    /// Cloudflare, a rule, an unfit request, and anything banned by hand; a
    /// client banned for its rate or its 404s is refused plainly.
    #[test]
    fn only_a_scanners_ban_is_deceived() {
        let bans = Bans::in_memory();
        for (n, (reason, deceived)) in [
            ("honeypot", true),
            ("around cloudflare", true),
            ("rule", true),
            ("unfit request", true),
            ("rate", false),
            ("forbidden", false),
            ("missing", false),
        ]
        .into_iter()
        .enumerate()
        {
            let who = ip(&format!("198.51.100.{n}"));
            bans.ban(who, Side::Direct, reason, 0);
            assert_eq!(
                bans.refused(who, Side::Direct, &[], 1).map(|b| b.deceive),
                Some(deceived),
                "{reason}"
            );
        }
        let dir = std::env::temp_dir().join(format!("guard-deceive-{}", std::process::id()));
        let file = dir.join("bans.json");
        std::fs::create_dir_all(&dir).unwrap();
        std::fs::write(&file, r#"{"blocks":[{"value":"192.0.2.0/24"}]}"#).unwrap();
        let by_hand = Bans::kept_in(file);
        assert_eq!(
            by_hand
                .refused(ip("192.0.2.5"), Side::Direct, &[], 0)
                .map(|b| b.deceive),
            Some(true)
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    /// **The file is written only when a ban was added since**, and bans past
    /// remembering are left out of it.
    #[test]
    fn the_file_is_written_only_when_changed() {
        let dir = std::env::temp_dir().join(format!("guard-keep-{}", std::process::id()));
        let file = dir.join("bans.json");
        let _ = std::fs::remove_dir_all(&dir);
        let bans = Bans::kept_in(file.clone());
        bans.keep(0);
        assert!(!file.exists(), "nothing changed, nothing written");
        bans.ban(ip("198.51.100.2"), Side::Direct, "honeypot", 0);
        bans.ban(
            ip("198.51.100.3"),
            Side::Direct,
            "honeypot",
            3_600 + REMEMBER_SECS,
        );
        bans.keep(3_600 + REMEMBER_SECS);
        let kept: BanFile = serde_json::from_str(&std::fs::read_to_string(&file).unwrap()).unwrap();
        let keys: Vec<&str> = kept.bans.iter().map(|b| b.key.as_str()).collect();
        assert_eq!(keys, ["198.51.100.3"]);
        std::fs::remove_file(&file).unwrap();
        bans.keep(3_600 + REMEMBER_SECS);
        assert!(!file.exists(), "written once per change");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn a_key_spells_and_reads_back() {
        for s in ["203.0.113.9", "2001:db8:1:2::/64"] {
            assert_eq!(Key::parse(s).unwrap().spelled(), s);
        }
    }

    /// A key's address is the IPv4 address, or the /64's first, and is the
    /// key again.
    #[test]
    fn a_keys_address_is_its_own() {
        assert_eq!(Key::V4(0xcb00_7109).ip(), ip("203.0.113.9"));
        let six = Key::of(ip("2001:db8:1:2::77"));
        assert_eq!(six.ip(), ip("2001:db8:1:2::"));
        assert_eq!(Key::of(six.ip()), six);
    }
}
