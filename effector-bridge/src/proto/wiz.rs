//! WiZ's local control (`docs/zenj.md` §9): JSON over UDP on port 38899, to
//! one bulb by its address. `setPilot` sets what the bulb shows and
//! `getPilot` reads it back. The answer to a `setPilot` is a courtesy, not a
//! timing a sender can lean on: a lighting renderer sends and goes on.
//!
//! **A change is signed with the home's key** ([`SigningKey`], [`signed`]).
//! Newer firmware (1.38) answers a read from anyone on the network but refuses
//! an unsigned change with `-32602 Invalid params`: the command's params carry
//! `sigTs`, the Unix second it was signed, and the message an `hmac`, the
//! HMAC-SHA256 of those params under the key. One key serves every bulb of a
//! WiZ home; the WiZ app's local-integration export gives it as
//! `udp_signing_key`. A bulb on firmware that does not ask for it takes the
//! signed command as it takes an unsigned one.
//!
//! The messages are written by hand rather than through a serializer, so each
//! one — and so each signature — is exactly the bytes its tests name.

use std::net::{Ipv4Addr, SocketAddrV4};
use std::time::Duration;

use anyhow::{anyhow, bail, Result};
use base64::engine::general_purpose::STANDARD;
use base64::Engine;
use hmac::{Hmac, Mac};
use serde::{Deserialize, Serialize};
use serde_json::Value;
use sha2::Sha256;
use tokio::net::UdpSocket;
use tokio::time::timeout;

/// The argument a bulb's signing key is handed to its profile under: what
/// the world keeps for a WiZ home.
pub const SIGNING_KEY: &str = "signing_key";

/// A WiZ home's signing key: sixteen bytes, written as 32 hex digits.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SigningKey([u8; 16]);

impl SigningKey {
    /// The key `hex` writes — the export's `udp_signing_key`, in either case,
    /// the spaces around it ignored.
    pub fn parse(hex: &str) -> Result<Self> {
        let hex = hex.trim();
        if hex.len() != 32 || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
            bail!("a WiZ signing key is 32 hex digits, as the WiZ app's export gives it");
        }
        let mut key = [0u8; 16];
        for (i, byte) in key.iter_mut().enumerate() {
            *byte = u8::from_str_radix(&hex[2 * i..2 * i + 2], 16)?;
        }
        Ok(Self(key))
    }

    /// The key's sixteen bytes.
    pub fn bytes(&self) -> &[u8; 16] {
        &self.0
    }
}

/// The command `method` with `params` — the inside of its params object, or
/// nothing — signed with `key` at `ts`, in Unix seconds: `sigTs` last in the
/// params, and the `hmac` of those params, exactly as sent, beside them.
pub fn signed(method: &str, params: &str, key: &SigningKey, ts: u64) -> String {
    let params = match params.is_empty() {
        true => format!(r#"{{"sigTs":{ts}}}"#),
        false => format!(r#"{{{params},"sigTs":{ts}}}"#),
    };
    let mut mac = Hmac::<Sha256>::new_from_slice(&key.0).expect("HMAC takes a key of any length");
    mac.update(params.as_bytes());
    let hmac = STANDARD.encode(mac.finalize().into_bytes());
    format!(r#"{{"method":"{method}","env":"pro","params":{params},"hmac":"{hmac}"}}"#)
}

/// The argument that says a bulb's own white LEDs are not used: a white it is
/// told is made of red, green and blue.
pub const RGB_ONLY: &str = "rgb_only";

/// The port a bulb listens on.
pub const PORT: u16 = 38899;

/// The dimmest a bulb goes while on: below it, it is off.
pub const DIM_FLOOR: u8 = 10;

/// The white a bulb can make, in kelvin.
pub const KELVIN: std::ops::RangeInclusive<u16> = 2200..=6500;

/// The speeds a bulb's own scenes run at.
pub const SPEED: std::ops::RangeInclusive<u8> = 10..=200;

/// What a bulb is told to show.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(tag = "pilot", rename_all = "snake_case")]
pub enum Pilot {
    Off,
    /// A colour at a dimming.
    Colour {
        r: u8,
        g: u8,
        b: u8,
        dimming: u8,
    },
    /// White at a temperature, at a dimming.
    White {
        kelvin: u16,
        dimming: u8,
    },
    /// One of the bulb's own scenes, by its id, at a speed and a dimming.
    Scene {
        id: u8,
        speed: u8,
        dimming: u8,
    },
}

/// `dimming` as a bulb takes it: [`DIM_FLOOR`] to 100.
pub fn dimming(level: u8) -> u8 {
    level.clamp(DIM_FLOOR, 100)
}

impl Pilot {
    /// The `setPilot` that shows it, as the bytes sent.
    pub fn message(&self) -> String {
        format!(r#"{{"method":"setPilot","params":{{{}}}}}"#, self.params())
    }

    /// The `setPilot` that shows it, signed with `key` at `ts` ([`signed`]).
    pub fn signed(&self, key: &SigningKey, ts: u64) -> String {
        signed("setPilot", &self.params(), key, ts)
    }

    /// Whether a bulb reading `r` shows it — what tells a sender that a change
    /// it sent was lost on the way.
    pub fn shows(&self, r: &Reading) -> bool {
        match *self {
            Pilot::Off => !r.on,
            Pilot::Colour {
                r: red,
                g,
                b,
                dimming: d,
            } => r.on && r.colour == Some((red, g, b)) && r.dimming == Some(dimming(d)),
            Pilot::White { kelvin, dimming: d } => {
                r.on && r.kelvin == Some(kelvin.clamp(*KELVIN.start(), *KELVIN.end()))
                    && r.dimming == Some(dimming(d))
            }
            Pilot::Scene { id, .. } => r.on && r.scene == Some(id),
        }
    }

    /// The inside of its params object.
    fn params(&self) -> String {
        match *self {
            Pilot::Off => r#""state":false"#.to_string(),
            Pilot::Colour {
                r,
                g,
                b,
                dimming: d,
            } => {
                format!(r#""r":{r},"g":{g},"b":{b},"dimming":{}"#, dimming(d))
            }
            Pilot::White { kelvin, dimming: d } => format!(
                r#""temp":{},"dimming":{}"#,
                kelvin.clamp(*KELVIN.start(), *KELVIN.end()),
                dimming(d)
            ),
            Pilot::Scene {
                id,
                speed,
                dimming: d,
            } => format!(
                r#""sceneId":{id},"speed":{},"dimming":{}"#,
                speed.clamp(*SPEED.start(), *SPEED.end()),
                dimming(d)
            ),
        }
    }
}

/// The message that asks a bulb what it shows.
pub const GET_PILOT: &str = r#"{"method":"getPilot","params":{}}"#;

/// What a bulb said it shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Reading {
    pub mac: String,
    pub on: bool,
    pub dimming: Option<u8>,
    pub colour: Option<(u8, u8, u8)>,
    pub kelvin: Option<u16>,
    pub scene: Option<u8>,
    /// Its signal, in dBm.
    pub rssi: Option<i32>,
    /// Whether it has taken no signed change since it was powered: what it
    /// shows is its own power-on look.
    pub fresh: bool,
}

impl Reading {
    /// It, in a line: `The bulb is on, warm white at 2700 K, 60%.`
    pub fn line(&self, name: &str) -> String {
        if !self.on {
            return format!("The {name} is off.");
        }
        let what = match (self.scene, self.kelvin, self.colour) {
            (Some(id), _, _) if id != 0 => format!("showing its scene {id}"),
            (_, Some(k), _) => format!("white at {k} K"),
            (_, _, Some((r, g, b))) => format!("coloured {r},{g},{b}"),
            _ => "lit".to_string(),
        };
        match self.dimming {
            Some(d) => format!("The {name} is on, {what}, at {d}%."),
            None => format!("The {name} is on, {what}."),
        }
    }
}

fn small<T: TryFrom<u64>>(v: &Value) -> Option<T> {
    v.as_u64().and_then(|n| T::try_from(n).ok())
}

/// A bulb's answer to [`GET_PILOT`].
pub fn read(answer: &[u8]) -> Result<Reading> {
    let v: Value = serde_json::from_slice(answer)
        .map_err(|e| anyhow!("the bulb's answer is not JSON: {e}"))?;
    if let Some(e) = v.get("error") {
        bail!("the bulb refused: {e}");
    }
    let r = v
        .get("result")
        .ok_or_else(|| anyhow!("the bulb's answer has no result"))?;
    let rgb = match (small(&r["r"]), small(&r["g"]), small(&r["b"])) {
        (Some(r), Some(g), Some(b)) => Some((r, g, b)),
        _ => None,
    };
    Ok(Reading {
        mac: r["mac"].as_str().unwrap_or_default().to_string(),
        on: r["state"].as_bool().unwrap_or(false),
        dimming: small(&r["dimming"]),
        colour: rgb,
        kelvin: small(&r["temp"]),
        scene: small(&r["sceneId"]),
        rssi: r["rssi"].as_i64().and_then(|n| i32::try_from(n).ok()),
        fresh: r["sigTs"].as_u64() == Some(0),
    })
}

/// Whether a bulb's answer to a `setPilot` says it took it.
pub fn took(answer: &[u8]) -> bool {
    serde_json::from_slice::<Value>(answer)
        .ok()
        .and_then(|v| v["result"]["success"].as_bool())
        .unwrap_or(false)
}

/// What [`ask`] says of a bulb that says nothing.
pub const SILENT: &str = "did not answer";

/// Send `message` to the bulb at `address` and wait at most `wait` for its
/// answer.
pub async fn ask(address: Ipv4Addr, message: &str, wait: Duration) -> Result<Vec<u8>> {
    let socket = UdpSocket::bind((Ipv4Addr::UNSPECIFIED, 0)).await?;
    socket
        .send_to(message.as_bytes(), SocketAddrV4::new(address, PORT))
        .await?;
    let mut buf = vec![0u8; 2048];
    // Nothing listening at the address is a bulb that did not answer too:
    // Windows reports the port's refusal on the next receive.
    let n = timeout(wait, socket.recv(&mut buf))
        .await
        .ok()
        .and_then(Result::ok)
        .ok_or_else(|| anyhow!("the bulb at {address} {SILENT}"))?;
    buf.truncate(n);
    Ok(buf)
}

/// A named colour's red, green and blue.
pub fn named(colour: &str) -> Option<(u8, u8, u8)> {
    Some(match colour.trim().to_ascii_lowercase().as_str() {
        "red" => (255, 0, 0),
        "orange" => (255, 96, 0),
        "amber" => (255, 150, 0),
        "yellow" => (255, 220, 0),
        "green" => (0, 255, 0),
        "cyan" => (0, 255, 255),
        "blue" => (0, 0, 255),
        "purple" => (128, 0, 255),
        "magenta" => (255, 0, 255),
        "pink" => (255, 40, 120),
        "white" => (255, 255, 255),
        _ => return None,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each pilot is its own `setPilot`, byte for byte**, its dimming held
    /// to what a bulb takes and its temperature to the white it can make.
    #[test]
    fn each_pilot_is_its_message_to_the_byte() {
        assert_eq!(
            Pilot::Off.message(),
            r#"{"method":"setPilot","params":{"state":false}}"#
        );
        assert_eq!(
            Pilot::Colour {
                r: 255,
                g: 0,
                b: 64,
                dimming: 100
            }
            .message(),
            r#"{"method":"setPilot","params":{"r":255,"g":0,"b":64,"dimming":100}}"#
        );
        assert_eq!(
            Pilot::White {
                kelvin: 9000,
                dimming: 3
            }
            .message(),
            r#"{"method":"setPilot","params":{"temp":6500,"dimming":10}}"#
        );
        assert_eq!(
            Pilot::Scene {
                id: 4,
                speed: 255,
                dimming: 60
            }
            .message(),
            r#"{"method":"setPilot","params":{"sceneId":4,"speed":200,"dimming":60}}"#
        );
        assert_eq!(GET_PILOT, r#"{"method":"getPilot","params":{}}"#);
    }

    /// **A bulb's reading is what it says**: on or off, its colour or white,
    /// its dimming, and the line Zen reads.
    #[test]
    fn a_reading_is_what_the_bulb_says() {
        let answer = br#"{"method":"getPilot","env":"pro","result":{"mac":"a8bb50112233","rssi":-58,"state":true,"sceneId":0,"temp":2700,"dimming":60}}"#;
        let r = read(answer).unwrap();
        assert_eq!(
            r,
            Reading {
                mac: "a8bb50112233".into(),
                on: true,
                dimming: Some(60),
                colour: None,
                kelvin: Some(2700),
                scene: Some(0),
                rssi: Some(-58),
                fresh: false,
            }
        );
        for (ts, fresh) in [(0, true), (1_798_502_044, false)] {
            let said = format!(r#"{{"result":{{"state":true,"sigTs":{ts}}}}}"#);
            assert_eq!(read(said.as_bytes()).unwrap().fresh, fresh);
        }
        assert_eq!(r.line("bulb"), "The bulb is on, white at 2700 K, at 60%.");
        let red = read(br#"{"result":{"state":true,"r":255,"g":0,"b":0,"dimming":100}}"#).unwrap();
        assert_eq!(
            red.line("bulb"),
            "The bulb is on, coloured 255,0,0, at 100%."
        );
        let off = read(br#"{"result":{"state":false}}"#).unwrap();
        assert_eq!(off.line("bulb"), "The bulb is off.");
        assert!(read(br#"{"error":{"code":-32600}}"#).is_err());
        assert!(read(b"not json").is_err());
    }

    /// pywizlight's own test key.
    const KEY: &str = "00112233445566778899aabbccddeeff";

    /// **A signed command is its params with `sigTs` last, and their HMAC**,
    /// byte for byte: the known answer pywizlight publishes, and a pilot
    /// signed the same way.
    #[test]
    fn a_signed_command_is_its_params_and_their_hmac_to_the_byte() {
        let key = SigningKey::parse(KEY).unwrap();
        assert_eq!(
            signed("setPilot", r#""state":true"#, &key, 1790441723),
            r#"{"method":"setPilot","env":"pro","params":{"state":true,"sigTs":1790441723},"hmac":"vARMv4JpVsxYabcBovABd25ISBzYT8+71v0CUtpU1sg="}"#
        );
        let red = Pilot::Colour {
            r: 255,
            g: 0,
            b: 0,
            dimming: 100,
        };
        assert_eq!(
            red.signed(&key, 1796016010),
            r#"{"method":"setPilot","env":"pro","params":{"r":255,"g":0,"b":0,"dimming":100,"sigTs":1796016010},"hmac":"r70SmnbF4k3rUzFmzROpN54IoE3mqXKdSPX9BTFhNyc="}"#
        );
        assert_eq!(
            Pilot::Off.signed(&key, 1796016010),
            r#"{"method":"setPilot","env":"pro","params":{"state":false,"sigTs":1796016010},"hmac":"K2bcqaGDB9F3QN98t2t0YfEh8hZo0w87GuUDQV0DDgw="}"#
        );
        assert!(signed("getPilot", "", &key, 7)
            .starts_with(r#"{"method":"getPilot","env":"pro","params":{"sigTs":7},"hmac":""#));
    }

    #[test]
    fn a_signing_key_is_32_hex_digits() {
        assert_eq!(
            SigningKey::parse(" 00112233445566778899AABBCCDDEEFF ").unwrap(),
            SigningKey::parse(KEY).unwrap()
        );
        assert!(SigningKey::parse("0011").is_err());
        assert!(SigningKey::parse("00112233445566778899aabbccddeefg").is_err());
    }

    /// **A reading shows a pilot only when it matches it**, the pilot's
    /// dimming and white held to what a bulb takes.
    #[test]
    fn a_reading_shows_a_pilot_only_when_it_matches() {
        let red = read(br#"{"result":{"state":true,"r":255,"g":0,"b":0,"dimming":10}}"#).unwrap();
        let colour = |d| Pilot::Colour {
            r: 255,
            g: 0,
            b: 0,
            dimming: d,
        };
        assert!(
            colour(3).shows(&red),
            "a dimming below the floor is the floor"
        );
        assert!(!colour(50).shows(&red));
        assert!(!Pilot::Off.shows(&red));
        let off = read(br#"{"result":{"state":false}}"#).unwrap();
        assert!(Pilot::Off.shows(&off));
        assert!(!colour(10).shows(&off));
        let warm = read(br#"{"result":{"state":true,"temp":2700,"dimming":70}}"#).unwrap();
        assert!(Pilot::White {
            kelvin: 2700,
            dimming: 70
        }
        .shows(&warm));
        assert!(!Pilot::White {
            kelvin: 4000,
            dimming: 70
        }
        .shows(&warm));
        let scene = read(br#"{"result":{"state":true,"sceneId":4,"dimming":100}}"#).unwrap();
        assert!(Pilot::Scene {
            id: 4,
            speed: 100,
            dimming: 100
        }
        .shows(&scene));
    }

    #[test]
    fn a_set_is_taken_only_when_the_bulb_says_so() {
        assert!(took(
            br#"{"method":"setPilot","env":"pro","result":{"success":true}}"#
        ));
        assert!(!took(br#"{"result":{"success":false}}"#));
        assert!(!took(b""));
    }

    #[test]
    fn colours_are_named() {
        assert_eq!(named(" Red "), Some((255, 0, 0)));
        assert_eq!(named("chartreuse"), None);
    }

    /// **A bulb that is not there is said not to answer**, inside the wait.
    #[tokio::test]
    async fn a_bulb_that_is_not_there_does_not_answer() {
        let err = ask(
            "127.0.0.1".parse().unwrap(),
            GET_PILOT,
            Duration::from_millis(50),
        )
        .await
        .unwrap_err();
        assert_eq!(err.to_string(), "the bulb at 127.0.0.1 did not answer");
    }
}
