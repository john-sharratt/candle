//! The true time (`docs/zenj.md` §5.6): asked of public NTP servers every few
//! minutes, so the countdown and the midnight drop land on the new year
//! whatever this machine's clock says. Three servers are asked, and the
//! middle answer is taken when two agree. What it said is carried on by the
//! machine's steady counter, which nothing sets, so the system correcting its
//! own clock between two answers moves nothing. With no answer, or none for
//! [`STALE`], the system's clock stands.

use std::net::UdpSocket;
use std::sync::{Mutex, MutexGuard};
use std::thread;
use std::time::{Duration, Instant};

use chrono::{DateTime, Local, TimeDelta, Utc};

const SERVERS: [&str; 3] = [
    "time.cloudflare.com:123",
    "time.google.com:123",
    "au.pool.ntp.org:123",
];
/// How often they are asked.
const EVERY: Duration = Duration::from_secs(300);
/// How long an answer is waited for.
const PATIENCE: Duration = Duration::from_secs(2);
/// How old what they said may be and still be kept to.
const STALE: Duration = Duration::from_secs(3600);
/// How near two servers must be to agree.
const AGREE: TimeDelta = TimeDelta::milliseconds(100);
/// The furthest off the system's clock is believed to be: past it, it is the
/// answers that are doubted.
const FURTHEST: TimeDelta = TimeDelta::minutes(10);

/// Seconds from NTP's epoch, 1900, to Unix's.
const EPOCH: i64 = 2_208_988_800;
/// A question's length, and the least an answer has.
const PACKET: usize = 48;

/// The time as it was told.
#[derive(Debug, Clone, Copy)]
struct Told {
    at: Instant,
    time: DateTime<Utc>,
}

impl Told {
    /// The time at `now`; none once it is too old to go by.
    fn at(&self, now: Instant) -> Option<DateTime<Utc>> {
        let since = now.saturating_duration_since(self.at);
        (since < STALE).then(|| self.time + TimeDelta::from_std(since).unwrap_or_default())
    }
}

static TOLD: Mutex<Option<Told>> = Mutex::new(None);

fn told() -> MutexGuard<'static, Option<Told>> {
    TOLD.lock().unwrap_or_else(|e| e.into_inner())
}

/// The time now: as the servers have it, else the system's.
pub fn now() -> DateTime<Local> {
    let told = *told();
    told.and_then(|t| t.at(Instant::now()))
        .map_or_else(Local::now, |t| t.with_timezone(&Local))
}

/// Ask now and every [`EVERY`] from now on.
pub fn keep() {
    let spawned = thread::Builder::new().name("ntp".into()).spawn(|| loop {
        ask_all();
        thread::sleep(EVERY);
    });
    if let Err(e) = spawned {
        tracing::warn!("the system's clock is kept: no thread to ask the time on: {e}");
    }
}

/// Ask every server, and keep to what they agree on.
fn ask_all() {
    let offs: Vec<TimeDelta> = SERVERS
        .iter()
        .filter_map(|s| {
            ask(s)
                .inspect_err(|e| tracing::debug!("{s} did not tell the time: {e}"))
                .ok()
        })
        .collect();
    match agreed(offs) {
        Some(off) => {
            let (at, system) = (Instant::now(), Utc::now());
            *told() = Some(Told {
                at,
                time: system + off,
            });
            tracing::info!(
                "the time is the servers': this machine's clock is {:+} ms off it",
                -off.num_milliseconds()
            );
        }
        None => tracing::warn!(
            "no two time servers agree: the time is as it was last told, or the system's"
        ),
    }
}

/// How far the true time is ahead of the system's, `offs` being what each
/// server says: the middle of those another agrees with.
fn agreed(offs: Vec<TimeDelta>) -> Option<TimeDelta> {
    let near = |i: usize| (0..offs.len()).any(|j| j != i && (offs[i] - offs[j]).abs() <= AGREE);
    let mut good: Vec<TimeDelta> = (0..offs.len())
        .filter(|&i| near(i) && offs[i].abs() <= FURTHEST)
        .map(|i| offs[i])
        .collect();
    good.sort();
    good.get(good.len() / 2).copied()
}

/// How far `server` says the true time is ahead of the system's.
fn ask(server: &str) -> Result<TimeDelta, String> {
    let said = |e: std::io::Error| e.to_string();
    let socket = UdpSocket::bind("0.0.0.0:0").map_err(said)?;
    socket.set_read_timeout(Some(PATIENCE)).map_err(said)?;
    socket.connect(server).map_err(said)?;
    let sent = Utc::now();
    let began = Instant::now();
    socket.send(&question(sent)).map_err(said)?;
    let mut buf = [0u8; PACKET];
    let n = socket.recv(&mut buf).map_err(said)?;
    // Timed by the counter: the system's clock may be set in between.
    let back = sent + TimeDelta::from_std(began.elapsed()).unwrap_or_default();
    offset(&buf[..n], sent, back)
}

/// A client's question, sent at `sent`: version 4, the time in its last field.
fn question(sent: DateTime<Utc>) -> [u8; PACKET] {
    let mut p = [0u8; PACKET];
    p[0] = 0b00_100_011;
    p[40..].copy_from_slice(&stamp(sent));
    p
}

/// `t` as NTP writes it: seconds from 1900, and the fraction in 2⁻³² s.
fn stamp(t: DateTime<Utc>) -> [u8; 8] {
    let seconds = (t.timestamp() + EPOCH) as u32;
    let fraction = (u64::from(t.timestamp_subsec_nanos()) << 32) / 1_000_000_000;
    let mut out = [0u8; 8];
    out[..4].copy_from_slice(&seconds.to_be_bytes());
    out[4..].copy_from_slice(&(fraction as u32).to_be_bytes());
    out
}

/// The time written at `at` of `p`.
fn read(p: &[u8], at: usize) -> Option<DateTime<Utc>> {
    let word = |i: usize| Some(u32::from_be_bytes(p.get(i..i + 4)?.try_into().ok()?));
    let (seconds, fraction) = (word(at)?, word(at + 4)?);
    let nanos = (u64::from(fraction) * 1_000_000_000) >> 32;
    DateTime::from_timestamp(i64::from(seconds) - EPOCH, nanos as u32)
}

/// How far `answer`, to a question sent at `sent` and here at `back`, says the
/// true time is ahead of the system's: the way there taken to be as long as
/// the way back. An answer to another question, or of a server that is not
/// itself told the time, is refused.
fn offset(answer: &[u8], sent: DateTime<Utc>, back: DateTime<Utc>) -> Result<TimeDelta, String> {
    if answer.len() < PACKET {
        return Err("a short answer".into());
    }
    let (leap, mode, stratum) = (answer[0] >> 6, answer[0] & 7, answer[1]);
    if mode != 4 || leap == 3 || !(1..=15).contains(&stratum) {
        return Err("it does not know the time itself".into());
    }
    if answer[24..32] != stamp(sent) {
        return Err("an answer to another question".into());
    }
    let (Some(came), Some(left)) = (read(answer, 32), read(answer, 40)) else {
        return Err("no time in it".into());
    };
    Ok(((came - sent) + (left - back)) / 2)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn utc(s: i64, nanos: u32) -> DateTime<Utc> {
        DateTime::from_timestamp(s, nanos).unwrap()
    }

    /// The new year at +11:00: 2026-12-31 13:00 UTC.
    const NEW_YEAR: i64 = 1_798_722_000;

    /// **A question is the forty-eight bytes a server reads**: version 4, a
    /// client's, the half second written as the top bit.
    #[test]
    fn a_question_is_its_bytes() {
        let p = question(utc(NEW_YEAR, 500_000_000));
        assert_eq!(p[0], 0x23);
        assert!(p[1..40].iter().all(|b| *b == 0));
        assert_eq!(p[40..], [0xEE, 0xE0, 0xD0, 0x50, 0x80, 0, 0, 0]);
        assert_eq!(read(&p, 40), Some(utc(NEW_YEAR, 500_000_000)));
    }

    /// An answer to one sent at `sent`, come in and gone out at those times.
    fn answer(sent: DateTime<Utc>, came: DateTime<Utc>, left: DateTime<Utc>) -> [u8; PACKET] {
        let mut p = [0u8; PACKET];
        (p[0], p[1]) = (0x24, 2);
        p[24..32].copy_from_slice(&stamp(sent));
        p[32..40].copy_from_slice(&stamp(came));
        p[40..].copy_from_slice(&stamp(left));
        p
    }

    /// **The way there and back is not counted**: a clock two seconds slow,
    /// asked over 250 ms each way, is told two seconds.
    #[test]
    fn the_way_there_and_back_is_not_counted() {
        let sent = utc(NEW_YEAR, 0);
        let server = utc(NEW_YEAR + 2, 250_000_000);
        let back = utc(NEW_YEAR, 500_000_000);
        let good = answer(sent, server, server);
        assert_eq!(offset(&good, sent, back), Ok(TimeDelta::seconds(2)));
        let mut lost = good;
        lost[0] |= 0xC0;
        assert!(offset(&lost, sent, back).is_err(), "not told itself");
        assert!(
            offset(&good, utc(NEW_YEAR, 1_000), back).is_err(),
            "another's"
        );
        assert!(offset(&good[..40], sent, back).is_err());
    }

    /// **Two that agree outvote one that does not**, and one alone, or an
    /// answer minutes off, is not believed.
    #[test]
    fn two_that_agree_are_believed() {
        let of = |ms: &[i64]| {
            agreed(ms.iter().map(|m| TimeDelta::milliseconds(*m)).collect())
                .map(|d| d.num_milliseconds())
        };
        assert_eq!(of(&[40, 9_000, 44]), Some(44));
        assert_eq!(of(&[3, 4, 5]), Some(4));
        assert_eq!(of(&[40]), None);
        assert_eq!(of(&[40, 900]), None);
        assert_eq!(of(&[3_600_000, 3_600_001]), None);
        assert_eq!(of(&[]), None);
    }

    /// **What was told runs on by the counter, for an hour.**
    #[test]
    fn what_was_told_runs_on() {
        let at = Instant::now();
        let t = Told {
            at,
            time: utc(NEW_YEAR, 0),
        };
        let after = |s: u64| t.at(at + Duration::from_secs(s));
        assert_eq!(after(90), Some(utc(NEW_YEAR + 90, 0)));
        assert_eq!(after(3_600), None);
    }

    /// **The real servers agree**, and this machine is somewhere near them.
    #[test]
    #[ignore = "asks the public time servers"]
    fn the_real_servers_agree() {
        let offs: Vec<TimeDelta> = SERVERS.iter().map(|s| ask(s).unwrap()).collect();
        println!("{offs:?}");
        assert!(agreed(offs).is_some());
    }
}
