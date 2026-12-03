//! SSDP: what UPnP devices on the house network say they are — shared by the
//! house's survey (npcd) and ZenJ, which finds the stereo by its model this
//! way.
//!
//! One `M-SEARCH` to the link-local multicast group, which no router forwards,
//! answered by each UPnP device with where its own description is; the
//! description — an XML file the device serves for exactly this — names its
//! maker, model and services. The search goes out from the member's own
//! address on each subnet: a multicast leaves by one interface only, and a
//! machine with virtual adapters picks the wrong one.

use std::io::{self, ErrorKind};
use std::net::{Ipv4Addr, SocketAddr, SocketAddrV4, UdpSocket};
use std::time::{Duration, Instant};

use anyhow::{bail, Result};
use futures_util::future::join_all;
use reqwest::redirect::Policy;
use reqwest::Client;
use tokio::task::spawn_blocking;

use crate::scope::{in_house, nets};

/// The SSDP multicast group and port.
const GROUP: SocketAddrV4 = SocketAddrV4::new(Ipv4Addr::new(239, 255, 255, 250), 1900);

/// The search: every device, answering within two seconds.
pub fn request() -> String {
    "M-SEARCH * HTTP/1.1\r\nHOST: 239.255.255.250:1900\r\nMAN: \"ssdp:discover\"\r\nMX: 2\r\nST: ssdp:all\r\n\r\n".to_string()
}

/// One device's answer to the search.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Announce {
    /// Where its description is.
    pub location: String,
    /// What it says it runs on — `Linux UPnP/1.0 Sonos/80.1`.
    pub server: String,
    /// What this answer is for — a device or service type.
    pub st: String,
}

/// A header's value, matched case-blind.
fn header<'a>(text: &'a str, name: &str) -> Option<&'a str> {
    text.lines().find_map(|line| {
        let (key, value) = line.split_once(':')?;
        key.trim().eq_ignore_ascii_case(name).then(|| value.trim())
    })
}

/// A search answer, if `text` is one: an `HTTP/1.1 200` with a `LOCATION`.
pub fn parse_response(text: &str) -> Option<Announce> {
    if !text.starts_with("HTTP/1.1 200") {
        return None;
    }
    Some(Announce {
        location: header(text, "location")?.to_string(),
        server: header(text, "server").unwrap_or_default().to_string(),
        st: header(text, "st").unwrap_or_default().to_string(),
    })
}

/// What a device's description says it is.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Description {
    pub friendly: String,
    pub maker: String,
    pub model: String,
    pub device_type: String,
    pub services: Vec<String>,
}

/// The text of the first `<tag>` in `xml`.
fn tag<'a>(xml: &'a str, tag: &str) -> Option<&'a str> {
    let open = format!("<{tag}>");
    let start = xml.find(&open)? + open.len();
    let end = xml[start..].find(&format!("</{tag}>"))?;
    Some(xml[start..start + end].trim())
}

/// Every `<tag>` text in `xml`, in order.
fn tags<'a>(xml: &'a str, tag: &str) -> Vec<&'a str> {
    let open = format!("<{tag}>");
    let close = format!("</{tag}>");
    let mut out = Vec::new();
    let mut rest = xml;
    while let Some(at) = rest.find(&open) {
        let after = &rest[at + open.len()..];
        let Some(end) = after.find(&close) else { break };
        out.push(after[..end].trim());
        rest = &after[end + close.len()..];
    }
    out
}

/// What a UPnP description says the device is — its first `<device>`.
pub fn parse_description(xml: &str) -> Description {
    let get = |t: &str| tag(xml, t).unwrap_or_default().to_string();
    let mut services: Vec<String> = tags(xml, "serviceType")
        .into_iter()
        .map(str::to_string)
        .collect();
    services.dedup();
    Description {
        friendly: get("friendlyName"),
        maker: get("manufacturer"),
        model: get("modelName"),
        device_type: get("deviceType"),
        services,
    }
}

/// The address and port a `LOCATION` URL names, if it is `http://a.b.c.d:port/`.
pub fn location_host(location: &str) -> Option<Ipv4Addr> {
    let rest = location.strip_prefix("http://")?;
    let host = rest.split(['/', ':']).next()?;
    host.parse().ok()
}

/// Search from `own`, the member's address on the house network, and gather
/// every answer that arrives within `wait`: each with the address it came from.
pub fn search(own: Ipv4Addr, wait: Duration) -> io::Result<Vec<(Ipv4Addr, Announce)>> {
    let socket = UdpSocket::bind(SocketAddrV4::new(own, 0))?;
    socket.set_multicast_ttl_v4(1)?;
    socket.send_to(request().as_bytes(), GROUP)?;
    let deadline = Instant::now() + wait;
    let mut answers = Vec::new();
    let mut buf = [0u8; 4096];
    loop {
        let left = deadline.saturating_duration_since(Instant::now());
        if left.is_zero() {
            break;
        }
        socket.set_read_timeout(Some(left))?;
        match socket.recv_from(&mut buf) {
            Ok((n, SocketAddr::V4(from))) => {
                if let Some(a) = parse_response(&String::from_utf8_lossy(&buf[..n])) {
                    answers.push((*from.ip(), a));
                }
            }
            Ok(_) => {}
            Err(e) if matches!(e.kind(), ErrorKind::WouldBlock | ErrorKind::TimedOut) => break,
            // Windows reports a host's refusal of a port on the next
            // receive; the others may still answer.
            Err(e) if e.kind() == ErrorKind::ConnectionReset => {}
            Err(e) => return Err(e),
        }
    }
    Ok(answers)
}

/// A client for descriptions: **a redirect is never followed**, so a
/// description is read from the device's own address or not at all.
pub fn client(answer: Duration) -> Result<Client> {
    Ok(Client::builder()
        .timeout(answer)
        .redirect(Policy::none())
        .build()?)
}

/// The description `announce` points to, read only from the device that
/// answered, `from`; none when it is elsewhere or not served.
pub async fn describe(client: &Client, from: Ipv4Addr, announce: &Announce) -> Option<Description> {
    if location_host(&announce.location) != Some(from) {
        return None;
    }
    let reply = client.get(&announce.location).send().await.ok()?;
    if !reply.status().is_success() {
        return None;
    }
    reply.text().await.ok().map(|x| parse_description(&x))
}

/// Every UPnP device on the house's subnets answering within `wait`, each
/// with the description it serves — one per address and description.
pub async fn devices(wait: Duration, answer: Duration) -> Result<Vec<(Ipv4Addr, Description)>> {
    let nets = nets();
    if nets.is_empty() {
        bail!("this member stands on no house network to search");
    }
    let searches: Vec<_> = nets
        .iter()
        .map(|net| {
            let own = net.own;
            spawn_blocking(move || search(own, wait).unwrap_or_default())
        })
        .collect();
    let mut asked: Vec<(Ipv4Addr, Announce)> = Vec::new();
    for s in searches {
        for (from, a) in s.await? {
            let first = asked
                .iter()
                .all(|(f, b)| *f != from || b.location != a.location);
            if in_house(&nets, from) && first {
                asked.push((from, a));
            }
        }
    }
    let client = client(answer)?;
    let described = join_all(asked.iter().map(|(from, a)| describe(&client, *from, a))).await;
    let mut out: Vec<(Ipv4Addr, Description)> = Vec::new();
    for ((from, _), d) in asked.into_iter().zip(described) {
        if let Some(d) = d.filter(|d| !out.iter().any(|(f, e)| *f == from && e == d)) {
            out.push((from, d));
        }
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A search answer names where the description is**; anything else is
    /// not an answer.
    #[test]
    fn an_answer_names_its_description() {
        let text = "HTTP/1.1 200 OK\r\nCACHE-CONTROL: max-age = 1800\r\nLOCATION: http://192.168.0.89:1400/xml/device_description.xml\r\nSERVER: Linux UPnP/1.0 Sonos/80.1-55014 (ZPS27)\r\nST: urn:schemas-upnp-org:device:ZonePlayer:1\r\n\r\n";
        assert_eq!(
            parse_response(text),
            Some(Announce {
                location: "http://192.168.0.89:1400/xml/device_description.xml".into(),
                server: "Linux UPnP/1.0 Sonos/80.1-55014 (ZPS27)".into(),
                st: "urn:schemas-upnp-org:device:ZonePlayer:1".into(),
            })
        );
        assert_eq!(
            parse_response(&request()),
            None,
            "a search is not an answer"
        );
        assert_eq!(
            location_host("http://192.168.0.89:1400/xml/device_description.xml"),
            Some(Ipv4Addr::new(192, 168, 0, 89))
        );
        assert_eq!(location_host("https://example.com/x.xml"), None);
    }

    /// **The stereo's answer reads with its header in its own case**: the
    /// VSX-935 writes `Location:`, not `LOCATION:` (2026-12-03).
    #[test]
    fn a_header_is_read_in_any_case() {
        let text =
            "HTTP/1.1 200 OK\r\nLocation: http://192.168.1.122:8888/upnp_descriptor_0\r\n\r\n";
        assert_eq!(
            parse_response(text).map(|a| a.location),
            Some("http://192.168.1.122:8888/upnp_descriptor_0".into())
        );
    }

    /// **A description says the device's name, maker, model and services.**
    #[test]
    fn a_description_says_what_the_device_is() {
        let xml = r#"<?xml version="1.0"?><root><device><deviceType>urn:schemas-upnp-org:device:ZonePlayer:1</deviceType><friendlyName>192.168.0.89 - Sonos Arc</friendlyName><manufacturer>Sonos, Inc.</manufacturer><modelName>Sonos Arc</modelName><serviceList><service><serviceType>urn:schemas-upnp-org:service:AlarmClock:1</serviceType></service><service><serviceType>urn:schemas-upnp-org:service:AVTransport:1</serviceType></service></serviceList></device></root>"#;
        assert_eq!(
            parse_description(xml),
            Description {
                friendly: "192.168.0.89 - Sonos Arc".into(),
                maker: "Sonos, Inc.".into(),
                model: "Sonos Arc".into(),
                device_type: "urn:schemas-upnp-org:device:ZonePlayer:1".into(),
                services: vec![
                    "urn:schemas-upnp-org:service:AlarmClock:1".into(),
                    "urn:schemas-upnp-org:service:AVTransport:1".into()
                ],
            }
        );
        assert_eq!(parse_description("<root/>"), Description::default());
    }
}
