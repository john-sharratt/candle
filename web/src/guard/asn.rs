//! Where a client comes from (`docs/gateway_deception.md` §7): its autonomous
//! system, that system's name and country, and whether it is a hosting
//! network or an ISP's — a scanner on an ISP's network is a residential or
//! mobile address, the mark of a residential proxy.
//!
//! **The table is iptoasn.com's `ip2asn-combined.tsv.gz`** (public domain),
//! kept beside the gateway's config, fetched when missing or a week old and
//! reloaded in place. A lookup is a binary search in memory; nothing about a
//! client is ever sent anywhere.

use std::collections::HashMap;
use std::io::Read;
use std::net::IpAddr;
use std::path::{Path, PathBuf};
use std::sync::{Arc, RwLock};
use std::time::{Duration, SystemTime};

use flate2::read::GzDecoder;

/// Where the table is fetched from.
pub const SOURCE: &str = "https://iptoasn.com/data/ip2asn-combined.tsv.gz";
/// How old the kept table may grow before it is fetched again.
pub const FRESH_FOR: Duration = Duration::from_secs(7 * 24 * 3_600);

/// What kind of network an autonomous system is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Network {
    /// A cloud, hosting, VPS or CDN provider.
    Hosting,
    /// Anything else: an ISP's, a mobile carrier's, an enterprise's.
    Isp,
}

impl Network {
    pub fn name(self) -> &'static str {
        match self {
            Network::Hosting => "hosting",
            Network::Isp => "isp",
        }
    }
}

/// Words only a hosting provider's AS name carries, upper case.
const HOSTING: &[&str] = &[
    "AMAZON",
    "AWS",
    "GOOGLE",
    "MICROSOFT",
    "AZURE",
    "ORACLE",
    "ALIBABA",
    "TENCENT",
    "HUAWEI CLOUD",
    "DIGITALOCEAN",
    "LINODE",
    "AKAMAI",
    "VULTR",
    "CHOOPA",
    "OVH",
    "HETZNER",
    "SCALEWAY",
    "CONTABO",
    "LEASEWEB",
    "M247",
    "IONOS",
    "HOSTINGER",
    "G-CORE",
    "GCORE",
    "CHERRY SERVERS",
    "PSYCHZ",
    "QUADRANET",
    "FRANTECH",
    "PONYNET",
    "BUYVM",
    "DATACAMP",
    "CLOUD",
    "HOSTING",
    "DATACENTER",
    "DATA CENTER",
    "VPS",
    "SERVER",
    "COLOCATION",
];

/// The network an AS of `name` is.
pub fn network_of(name: &str) -> Network {
    let upper = name.to_ascii_uppercase();
    if HOSTING.iter().any(|w| upper.contains(w)) {
        Network::Hosting
    } else {
        Network::Isp
    }
}

/// What the table says of one address.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Origin {
    pub asn: u32,
    pub name: String,
    pub country: String,
    pub network: Network,
}

/// One range of addresses and the system that announces it.
struct Range {
    start: u128,
    end: u128,
    asn: u32,
}

/// The table, in memory.
#[derive(Default)]
pub struct Table {
    ranges: Vec<Range>,
    systems: HashMap<u32, (String, String)>,
}

/// `ip` on one line of numbers: an IPv4 address as the IPv4-mapped IPv6 it is.
fn number(ip: IpAddr) -> u128 {
    match ip {
        IpAddr::V4(a) => u128::from(a.to_ipv6_mapped()),
        IpAddr::V6(a) => match a.to_ipv4_mapped() {
            Some(v4) => u128::from(v4.to_ipv6_mapped()),
            None => u128::from(a),
        },
    }
}

impl Table {
    /// The table `text` holds: tab-separated `start end asn country name`
    /// lines. A line that does not read, or an unrouted range (AS 0), is
    /// skipped.
    pub fn parse(text: &str) -> Table {
        let mut t = Table::default();
        for line in text.lines() {
            let mut f = line.split('\t');
            let (Some(start), Some(end), Some(asn), Some(country), Some(name)) =
                (f.next(), f.next(), f.next(), f.next(), f.next())
            else {
                continue;
            };
            let (Ok(start), Ok(end), Ok(asn)) = (
                start.parse::<IpAddr>(),
                end.parse::<IpAddr>(),
                asn.parse::<u32>(),
            ) else {
                continue;
            };
            if asn == 0 {
                continue;
            }
            t.ranges.push(Range {
                start: number(start),
                end: number(end),
                asn,
            });
            t.systems
                .entry(asn)
                .or_insert_with(|| (country.to_string(), name.to_string()));
        }
        t.ranges.sort_by_key(|r| r.start);
        t
    }

    /// The table a gzipped file holds.
    pub fn read_gz(file: &Path) -> std::io::Result<Table> {
        let mut text = String::new();
        GzDecoder::new(std::fs::File::open(file)?).read_to_string(&mut text)?;
        Ok(Table::parse(&text))
    }

    /// Ranges in the table.
    pub fn len(&self) -> usize {
        self.ranges.len()
    }

    pub fn is_empty(&self) -> bool {
        self.ranges.is_empty()
    }

    /// Where `ip` comes from, when the table has a range holding it.
    pub fn lookup(&self, ip: IpAddr) -> Option<Origin> {
        let n = number(ip);
        let at = self
            .ranges
            .partition_point(|r| r.start <= n)
            .checked_sub(1)?;
        let r = &self.ranges[at];
        if n > r.end {
            return None;
        }
        let (country, name) = self.systems.get(&r.asn)?;
        Some(Origin {
            asn: r.asn,
            name: name.clone(),
            country: country.clone(),
            network: network_of(name),
        })
    }
}

/// The table the guard reads, replaced whole when a fresh one is loaded.
#[derive(Default)]
pub struct Asns {
    table: RwLock<Arc<Table>>,
}

impl Asns {
    /// Where `ip` comes from, by the table loaded now.
    pub fn lookup(&self, ip: IpAddr) -> Option<Origin> {
        self.table
            .read()
            .unwrap_or_else(|e| e.into_inner())
            .lookup(ip)
    }

    fn replace(&self, table: Table) {
        *self.table.write().unwrap_or_else(|e| e.into_inner()) = Arc::new(table);
    }
}

/// Whether `file` is missing or older than [`FRESH_FOR`].
fn stale(file: &Path) -> bool {
    std::fs::metadata(file)
        .and_then(|m| m.modified())
        .ok()
        .and_then(|t| SystemTime::now().duration_since(t).ok())
        .is_none_or(|age| age > FRESH_FOR)
}

/// Fetch [`SOURCE`] into `file`, written beside it and renamed over it.
async fn fetch(file: &Path) -> Result<(), String> {
    let bytes = reqwest::get(SOURCE)
        .await
        .and_then(|r| r.error_for_status())
        .map_err(|e| e.to_string())?
        .bytes()
        .await
        .map_err(|e| e.to_string())?;
    if let Some(dir) = file.parent() {
        std::fs::create_dir_all(dir).map_err(|e| e.to_string())?;
    }
    let tmp = file.with_extension("gz.tmp");
    std::fs::write(&tmp, &bytes).map_err(|e| e.to_string())?;
    std::fs::rename(&tmp, file).map_err(|e| e.to_string())
}

/// Load the kept table into `asns`, and keep it fresh: fetched when missing or
/// stale, at start and each week after, and loaded in place.
pub async fn keep_fresh(file: PathBuf, asns: Arc<Asns>) {
    loop {
        if stale(&file) {
            match fetch(&file).await {
                Ok(()) => {
                    tracing::info!(file = %file.display(), "guard: the IP-to-ASN table was fetched")
                }
                Err(e) => {
                    tracing::warn!(file = %file.display(), "guard: the IP-to-ASN table could not be fetched: {e}")
                }
            }
        }
        let read = file.clone();
        match tokio::task::spawn_blocking(move || Table::read_gz(&read)).await {
            Ok(Ok(table)) => {
                tracing::info!(ranges = table.len(), "guard: the IP-to-ASN table is loaded");
                asns.replace(table);
            }
            Ok(Err(e)) => {
                tracing::warn!(file = %file.display(), "guard: the IP-to-ASN table could not be read: {e}")
            }
            Err(e) => tracing::warn!("guard: the IP-to-ASN table's reader failed: {e}"),
        }
        tokio::time::sleep(FRESH_FOR).await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const SAMPLE: &str = "1.0.0.0\t1.0.0.255\t13335\tUS\tCLOUDFLARENET\n\
        1.0.1.0\t1.0.3.255\t0\tNone\tNot routed\n\
        34.0.0.0\t34.191.255.255\t396982\tUS\tGOOGLE-CLOUD-PLATFORM\n\
        60.224.0.0\t60.231.255.255\t1221\tAU\tASN-TELSTRA Telstra Limited\n\
        185.177.72.0\t185.177.72.255\t211590\tFR\tBUCKLOG\n\
        2a06:98c0::\t2a06:98c7:ffff:ffff:ffff:ffff:ffff:ffff\t13335\tUS\tCLOUDFLARENET\n\
        not a line\n";

    fn ip(s: &str) -> IpAddr {
        s.parse().unwrap()
    }

    /// **An address is found in its range**, of either family, and an
    /// IPv4-mapped IPv6 address as the IPv4 it carries.
    #[test]
    fn an_address_is_found_in_its_range() {
        let t = Table::parse(SAMPLE);
        assert_eq!(t.len(), 5);
        let g = t.lookup(ip("34.158.81.25")).unwrap();
        assert_eq!(
            (g.asn, g.name.as_str(), g.country.as_str(), g.network),
            (396982, "GOOGLE-CLOUD-PLATFORM", "US", Network::Hosting)
        );
        assert_eq!(t.lookup(ip("::ffff:34.158.81.25")).unwrap().asn, 396982);
        assert_eq!(t.lookup(ip("2a06:98c0:3600::103")).unwrap().asn, 13335);
        let home = t.lookup(ip("60.227.72.169")).unwrap();
        assert_eq!((home.asn, home.network), (1221, Network::Isp));
    }

    /// Between ranges, past the last, and in an unrouted one: nothing.
    #[test]
    fn an_address_in_no_range_has_no_origin() {
        let t = Table::parse(SAMPLE);
        assert_eq!(t.lookup(ip("1.0.2.1")), None, "AS 0 is skipped");
        assert_eq!(t.lookup(ip("9.9.9.9")), None);
        assert_eq!(t.lookup(ip("255.255.255.255")), None);
        assert_eq!(t.lookup(ip("0.0.0.1")), None);
        assert_eq!(Asns::default().lookup(ip("34.158.81.25")), None);
    }

    /// A cloud's, a host's or a VPS provider's name is hosting; a carrier's
    /// is an ISP's.
    #[test]
    fn hosting_networks_are_told_from_isps() {
        for name in [
            "AMAZON-02",
            "DIGITALOCEAN-ASN",
            "OVH",
            "Hetzner Online GmbH",
            "M247 Europe SRL",
            "Contabo GmbH",
            "GOOGLE-CLOUD-PLATFORM",
            "Some Hosting Ltd",
        ] {
            assert_eq!(network_of(name), Network::Hosting, "{name}");
        }
        for name in [
            "ASN-TELSTRA Telstra Limited",
            "COMCAST-7922",
            "TPG-INTERNET-AP",
            "Vodafone Libertel B.V.",
        ] {
            assert_eq!(network_of(name), Network::Isp, "{name}");
        }
    }

    /// A gzipped table reads, and replaces the one in use.
    #[test]
    fn a_gzipped_table_loads_in_place() {
        use flate2::write::GzEncoder;
        use flate2::Compression;
        use std::io::Write;
        let dir = std::env::temp_dir().join(format!("guard-asn-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let file = dir.join("ip2asn-combined.tsv.gz");
        let mut gz = GzEncoder::new(Vec::new(), Compression::default());
        gz.write_all(SAMPLE.as_bytes()).unwrap();
        std::fs::write(&file, gz.finish().unwrap()).unwrap();
        let asns = Asns::default();
        asns.replace(Table::read_gz(&file).unwrap());
        assert_eq!(asns.lookup(ip("185.177.72.29")).unwrap().asn, 211590);
        assert!(!stale(&file), "just written");
        assert!(stale(&dir.join("absent.gz")));
        let _ = std::fs::remove_dir_all(&dir);
    }
}
