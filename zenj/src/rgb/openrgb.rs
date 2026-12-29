//! Everything OpenRGB drives — other makers' boards, fans, memory, graphics
//! cards, keyboards — on a machine where it runs with its SDK server on. The
//! first version of its protocol is spoken, which every server answers.

use std::io::{Read, Write};
use std::net::{Ipv4Addr, SocketAddr, TcpStream};
use std::time::Duration;

use super::glow::Glow;
use super::Device;

/// OpenRGB's own port.
pub const PORT: u16 = 6742;
/// How long this machine is given to answer.
const WAIT: Duration = Duration::from_millis(300);
/// How long the server is given: it asks its devices.
const ANSWER: Duration = Duration::from_secs(5);

const MAGIC: &[u8; 4] = b"ORGB";
const COUNT: u32 = 0;
const DATA: u32 = 1;
const CLIENT_NAME: u32 = 50;
const LEDS: u32 = 1050;
/// The device's mode in which each LED is told.
const CUSTOM: u32 = 1100;
const MODE: u32 = 1101;
/// A mode whose colours are its LEDs'.
const PER_LED: u32 = 1;

/// The largest answer read: a keyboard's is some tens of thousands.
const LONGEST: usize = 4 << 20;

fn packet(device: u32, id: u32, data: &[u8]) -> Vec<u8> {
    let mut p = MAGIC.to_vec();
    for n in [device, id, data.len() as u32] {
        p.extend(n.to_le_bytes());
    }
    p.extend(data);
    p
}

/// `glow` on a device's `n` LEDs.
fn leds(device: u32, n: usize, glow: &Glow) -> Vec<u8> {
    let mut data = ((4 + 2 + 4 * n) as u32).to_le_bytes().to_vec();
    data.extend((n as u16).to_le_bytes());
    for [r, g, b] in glow.row(n) {
        data.extend([r, g, b, 0]);
    }
    packet(device, LEDS, &data)
}

/// A device's description, read along.
struct Reader<'a>(&'a [u8]);

impl<'a> Reader<'a> {
    fn take(&mut self, n: usize) -> Option<&'a [u8]> {
        let (head, rest) = self.0.split_at_checked(n)?;
        self.0 = rest;
        Some(head)
    }

    fn short(&mut self) -> Option<usize> {
        let b = self.take(2)?;
        Some(usize::from(u16::from_le_bytes([b[0], b[1]])))
    }

    /// A block that says its length first, `each` bytes an entry.
    fn block(&mut self, each: usize) -> Option<&'a [u8]> {
        let n = self.short()?;
        self.take(n * each)
    }
}

/// A device as its server describes it.
#[derive(Debug, PartialEq)]
struct Described {
    name: String,
    leds: usize,
    /// The mode it is in: its number, and all of it as described.
    mode: Option<(u32, Vec<u8>)>,
    /// Its LEDs' colours, when the mode has them told.
    colours: Option<Vec<u8>>,
}

impl Described {
    /// What puts the `d`th device back as it was described.
    fn back(&self, d: u32) -> Vec<u8> {
        let mut out = Vec::new();
        if let Some((number, mode)) = &self.mode {
            let mut data = ((4 + 4 + mode.len()) as u32).to_le_bytes().to_vec();
            data.extend(number.to_le_bytes());
            data.extend(mode);
            out.extend(packet(d, MODE, &data));
        }
        if let Some(colours) = &self.colours {
            let mut data = ((4 + 2 + colours.len()) as u32).to_le_bytes().to_vec();
            data.extend(((colours.len() / 4) as u16).to_le_bytes());
            data.extend(colours);
            out.extend(packet(d, LEDS, &data));
        }
        out
    }
}

fn described(data: &[u8]) -> Option<Described> {
    let mut r = Reader(data);
    r.take(4 + 4)?;
    let name = String::from_utf8_lossy(r.block(1)?);
    let name = name.trim_end_matches('\0').to_string();
    // Its description, version, serial and location.
    for _ in 0..4 {
        r.block(1)?;
    }
    let modes = r.short()?;
    let active = u32::from_le_bytes(r.take(4)?.try_into().ok()?);
    let (mut mode, mut per_led) = (None, false);
    for i in 0..modes as u32 {
        let whole = r.0;
        r.block(1)?;
        let about = r.take(9 * 4)?;
        r.block(4)?;
        if i == active {
            mode = Some((i, whole[..whole.len() - r.0.len()].to_vec()));
            per_led = about[8 * 4..] == PER_LED.to_le_bytes();
        }
    }
    for _ in 0..r.short()? {
        r.block(1)?;
        r.take(4 * 4)?;
        r.block(1)?;
    }
    for _ in 0..r.short()? {
        r.block(1)?;
        r.take(4)?;
    }
    let colours = r.block(4)?.to_vec();
    Some(Described {
        name,
        leds: colours.len() / 4,
        mode,
        colours: per_led.then_some(colours),
    })
}

/// All that one server drives.
struct Server {
    stream: TcpStream,
    /// Each device as it was, by its place in the server's list.
    devices: Vec<Described>,
}

impl Server {
    fn send(&mut self, p: &[u8]) -> Result<(), String> {
        self.stream.write_all(p).map_err(|e| e.to_string())
    }

    /// The answer to `id`, asked of `device`.
    fn ask(&mut self, device: u32, id: u32) -> Result<Vec<u8>, String> {
        self.send(&packet(device, id, &[]))?;
        loop {
            let mut head = [0; 16];
            self.stream
                .read_exact(&mut head)
                .map_err(|e| e.to_string())?;
            let word = |i: usize| u32::from_le_bytes([0, 1, 2, 3].map(|b| head[i + b]));
            let len = word(12) as usize;
            if head[..4] != *MAGIC || len > LONGEST {
                return Err("it does not speak as OpenRGB does".into());
            }
            let mut data = vec![0; len];
            self.stream
                .read_exact(&mut data)
                .map_err(|e| e.to_string())?;
            if word(8) == id {
                return Ok(data);
            }
        }
    }

    fn open(at: SocketAddr) -> Result<Server, String> {
        let stream = TcpStream::connect_timeout(&at, WAIT).map_err(|e| e.to_string())?;
        let set = stream
            .set_read_timeout(Some(ANSWER))
            .and_then(|()| stream.set_write_timeout(Some(ANSWER)))
            .and_then(|()| stream.set_nodelay(true));
        set.map_err(|e| e.to_string())?;
        let mut s = Server {
            stream,
            devices: Vec::new(),
        };
        s.send(&packet(0, CLIENT_NAME, b"ZenJ\0"))?;
        let count = s.ask(0, COUNT)?;
        let count = count.first_chunk().map(|b| u32::from_le_bytes(*b));
        for d in 0..count.unwrap_or(0) {
            let data = s.ask(d, DATA)?;
            let read = described(&data).ok_or("a device's description does not read")?;
            s.devices.push(read);
            s.send(&packet(d, CUSTOM, &[]))?;
        }
        Ok(s)
    }
}

impl Device for Server {
    fn name(&self) -> String {
        let names: Vec<&str> = self.devices.iter().map(|d| d.name.as_str()).collect();
        format!("OpenRGB: {}", names.join(", "))
    }

    fn show(&mut self, glow: &Glow) -> Result<(), String> {
        let all: Vec<u8> = (0..)
            .zip(&self.devices)
            .flat_map(|(d, about)| leds(d, about.leds, glow))
            .collect();
        self.send(&all)
    }

    fn restore(&mut self) -> Result<(), String> {
        let all: Vec<u8> = (0..)
            .zip(&self.devices)
            .flat_map(|(d, about)| about.back(d))
            .collect();
        self.send(&all)
    }
}

/// What the OpenRGB at `at` drives; none where none runs.
pub fn find(at: SocketAddr) -> Vec<Box<dyn Device>> {
    match Server::open(at) {
        Ok(s) if !s.devices.is_empty() => vec![Box::new(s)],
        _ => Vec::new(),
    }
}

/// This machine's own.
pub fn here() -> SocketAddr {
    (Ipv4Addr::LOCALHOST, PORT).into()
}

#[cfg(test)]
mod tests {
    use std::net::TcpListener;
    use std::thread;

    use super::*;

    fn text(s: &str) -> Vec<u8> {
        let mut b = ((s.len() + 1) as u16).to_le_bytes().to_vec();
        b.extend(s.as_bytes());
        b.push(0);
        b
    }

    /// A mode whose LEDs are told, with a colour of its own.
    fn mode() -> Vec<u8> {
        let mut m = text("Direct");
        m.extend([0; 32]);
        m.extend([1, 0, 0, 0]);
        m.extend(1u16.to_le_bytes());
        m.extend([9; 4]);
        m
    }

    /// A device of two LEDs, a mode and a zone, as the server describes it.
    fn device() -> Vec<u8> {
        let mut d = vec![0; 8];
        for s in ["Fan", "a fan", "1", "", "HID"] {
            d.extend(text(s));
        }
        d.extend(1u16.to_le_bytes());
        d.extend([0; 4]);
        d.extend(mode());
        d.extend(1u16.to_le_bytes());
        d.extend(text("Ring"));
        d.extend([0; 16]);
        d.extend(4u16.to_le_bytes());
        d.extend([7; 4]);
        d.extend(2u16.to_le_bytes());
        for l in ["one", "two"] {
            d.extend(text(l));
            d.extend([0; 4]);
        }
        d.extend(2u16.to_le_bytes());
        d.extend([5; 8]);
        d
    }

    /// **A device is read as it is**, and what puts it back is its own mode
    /// and its LEDs' colours.
    #[test]
    fn a_device_is_read_and_put_back() {
        let d = described(&device()).unwrap();
        assert_eq!((d.name.as_str(), d.leds), ("Fan", 2));
        assert_eq!(described(&device()[..40]), None);
        let mut data = ((8 + mode().len()) as u32).to_le_bytes().to_vec();
        data.extend([0; 4]);
        data.extend(mode());
        let mut want = packet(2, MODE, &data);
        want.extend(packet(
            2,
            LEDS,
            &[14, 0, 0, 0, 2, 0, 5, 5, 5, 5, 5, 5, 5, 5],
        ));
        assert_eq!(d.back(2), want);
    }

    #[test]
    fn its_leds_are_told() {
        let g = Glow {
            calm: false,
            lights: vec![[1, 2, 3], [4, 5, 6]],
            header: None,
        };
        let mut want = b"ORGB".to_vec();
        want.extend([3, 0, 0, 0, 0x1A, 4, 0, 0, 14, 0, 0, 0]);
        want.extend([14, 0, 0, 0, 2, 0, 1, 2, 3, 0, 4, 5, 6, 0]);
        assert_eq!(leds(3, 2, &g), want);
    }

    /// **What an OpenRGB drives is found and lit**, and is gone when the
    /// server is.
    #[test]
    fn a_server_is_found_and_lit() {
        let listener = TcpListener::bind("127.0.0.1:0").unwrap();
        let at = listener.local_addr().unwrap();
        let server = thread::spawn(move || {
            let (mut s, _) = listener.accept().unwrap();
            let mut read = |n: usize| {
                let mut b = vec![0; n];
                s.read_exact(&mut b).unwrap();
                b
            };
            assert_eq!(read(21), packet(0, CLIENT_NAME, b"ZenJ\0"));
            assert_eq!(read(16), packet(0, COUNT, &[]));
            s.write_all(&packet(0, COUNT, &[1, 0, 0, 0])).unwrap();
            let mut b = [0; 16];
            s.read_exact(&mut b).unwrap();
            assert_eq!(b[..], packet(0, DATA, &[]));
            s.write_all(&packet(0, DATA, &device())).unwrap();
            let mut b = [0; 16 + 30];
            s.read_exact(&mut b).unwrap();
            assert_eq!(b[..16], packet(0, CUSTOM, &[]));
            b[16..].to_vec()
        });
        let mut found = find(at);
        assert_eq!(found[0].name(), "OpenRGB: Fan");
        let g = Glow {
            calm: true,
            lights: vec![[9, 9, 9]],
            header: None,
        };
        found[0].show(&g).unwrap();
        assert_eq!(server.join().unwrap(), leds(0, 2, &g));
    }
}
