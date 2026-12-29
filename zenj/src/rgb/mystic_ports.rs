//! MSI's newer motherboards, where each fan and strip header is told by
//! itself. One report, [`setup`], has every header light each LED as told;
//! [`colours`] tells one header's.
//!
//! **Only boards known to take these reports are sent any**, as with the
//! older ones ([`super::mystic`]), and the byte that would save to the
//! controller's memory is never set.

use hidapi::{DeviceInfo, HidApi, HidDevice};

use super::glow::{Glow, Rgb, Trial, Way};
use super::Device;

/// What the USB device calls itself on every one of them.
pub const ID: (u16, u16) = (0x0DB0, 0x0076);

/// The boards, by the number at the head of the controller's serial, as the
/// older boards that go by [`ID`] have theirs.
const BOARDS: &[&str] = &[
    "7E20", "7E32", "7E34", "7E41", "7E47", "7E49", "7E50", "7E51", "7E53", "7E56", "7E57", "7E59",
    "7E61", "7E62", "7E66", "7E70", "7E71", "7E75", "7E76", "7E78", "7E79", "7E80", "7E81", "7E82",
    "7E84", "7E86", "7E87", "7E89", "7E97",
];

const SETUP: u8 = 0x50;
const SETUP_LEN: usize = 290;
/// A row of the setup: how a header is lit.
const ROW: usize = 16;
const ROWS: usize = 18;
/// The rows of headers this board may have beyond [`PORTS`], all left dark.
const OTHERS: std::ops::Range<usize> = 4..17;

const COLOURS: u8 = 0x51;
const COLOURS_HEAD: usize = 7;
const COLOURS_LEN: usize = COLOURS_HEAD + 3 * 240;
/// How many LEDs a header is told of: what it is given unless a person says
/// how many there are.
const LEDS: u8 = 120;

/// The headers — the fans' own, and three for strips — each by the two bytes
/// it is named with.
const PORTS: [[u8; 2]; 4] = [[8, 0], [4, 0], [4, 1], [4, 2]];

/// The controller's own reports, for how a header is driven.
const COMMAND_LEN: usize = 64;
const COMMAND_WAIT_MS: i32 = 50;

/// Every header lit LED by LED.
pub fn setup() -> [u8; SETUP_LEN] {
    let lit = |options, leds| {
        [
            0x09, 0xFF, 0, 0, 0, 0xFF, 0, 0, 0, 0xFF, 0xFF, 0xFF, 0xFF, 3, options, leds,
        ]
    };
    let mut r = [0; SETUP_LEN];
    r[0] = SETUP;
    for (i, row) in r[1..]
        .as_chunks_mut::<ROW>()
        .0
        .iter_mut()
        .take(ROWS)
        .enumerate()
    {
        if OTHERS.contains(&i) {
            row[ROW - 1] = 30;
        } else if i < PORTS.len() {
            row.copy_from_slice(&lit(0x15, LEDS));
        } else {
            row.copy_from_slice(&lit(0x95, 30));
        }
    }
    r
}

/// How bright a header lit by its setup is.
const BRIGHT: u8 = 0x29;
const LOW: u8 = 0x03;

/// The setup's rows a board of these answers for: the headers', in the order
/// of [`PORTS`], and two that no report of LEDs reaches.
const ZONES: [usize; 6] = [0, 1, 2, 3, 10, 17];

/// Each zone lit one colour, by the setup alone.
fn whole(each: [Rgb; ZONES.len()], brightness: u8) -> [u8; SETUP_LEN] {
    let mut r = setup();
    let rows = r[1..].as_chunks_mut::<ROW>().0;
    for (zone, c) in ZONES.into_iter().zip(each) {
        let row = &mut rows[zone];
        row[0] = 1;
        row[1..13].as_chunks_mut::<3>().0.fill(c);
        row[13] = brightness;
        row[14] = 0x95;
    }
    r
}

/// The LEDs on header `port`.
fn colours(port: [u8; 2], glow: &Glow) -> [u8; COLOURS_LEN] {
    let mut r = [0; COLOURS_LEN];
    r[..COLOURS_HEAD].copy_from_slice(&[COLOURS, 0x09, port[0], port[1], 0, 0, LEDS]);
    for (led, colour) in r[COLOURS_HEAD..]
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(glow.row(usize::from(LEDS)))
    {
        led.copy_from_slice(&colour);
    }
    r
}

/// A command to the controller, `args` from its sixth byte.
fn command(id: u8, args: [u8; 2]) -> [u8; COMMAND_LEN] {
    let mut r = [0; COMMAND_LEN];
    (r[0], r[1], r[6], r[7]) = (0x01, id, args[0], args[1]);
    r
}

/// Whether the controller's `answer` says its lights are switched off.
fn is_off(answer: &[u8]) -> bool {
    answer[1] == 0x5A && answer[6] == 0
}

struct Board {
    device: HidDevice,
    name: String,
    /// How it was lit, for it to be again.
    before: [u8; SETUP_LEN],
    /// Whether the last it was told was by its setup alone.
    whole: bool,
}

/// How `device` is lit.
fn now(device: &HidDevice) -> Result<[u8; SETUP_LEN], String> {
    let mut answer = [0; 1024];
    answer[0] = SETUP;
    let len = device
        .get_feature_report(&mut answer)
        .map_err(|e| e.to_string())?;
    // Some count the report's number and some do not.
    if len != SETUP_LEN && len != SETUP_LEN + 1 {
        return Err(format!("its report is {len} bytes, not {SETUP_LEN}"));
    }
    let mut r = [0; SETUP_LEN];
    r.copy_from_slice(&answer[..SETUP_LEN]);
    // Told again it is not to be saved.
    r[SETUP_LEN - 1] = 0;
    Ok(r)
}

impl Board {
    /// `r` sent, and what comes back in time.
    fn ask(&self, r: [u8; COMMAND_LEN]) -> Result<Option<[u8; COMMAND_LEN]>, String> {
        self.device.write(&r).map_err(|e| e.to_string())?;
        let mut answer = [0; COMMAND_LEN];
        let len = self
            .device
            .read_timeout(&mut answer, COMMAND_WAIT_MS)
            .map_err(|e| e.to_string())?;
        Ok((len > 0).then_some(answer))
    }

    /// Every header driven the way [`colours`] tells it; refused where the
    /// lights are switched off, before anything is changed: a person did that,
    /// and it could not be put back.
    fn begin(&self) -> Result<(), String> {
        if self.ask(command(0xBA, [0, 0]))?.is_some_and(|a| is_off(&a)) {
            tracing::info!("rgb: {}'s lights are switched off, and left so", self.name);
            return Err("its lights are switched off".into());
        }
        for port in 0..PORTS.len() as u8 {
            self.ask(command(0x84, [port, 0]))?;
        }
        self.device
            .send_feature_report(&setup())
            .map_err(|e| e.to_string())
    }
}

impl Device for Board {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn show(&mut self, glow: &Glow) -> Result<(), String> {
        let tell = |r: &[u8]| self.device.send_feature_report(r).map_err(|e| e.to_string());
        let Trial { header, way } = glow.trial.unwrap_or(Trial {
            header: None,
            way: Way::Leds,
        });
        let lit = |i: usize| header.is_none_or(|h| usize::from(h) == i);
        let brightness = match way {
            Way::Leds => {
                if self.whole {
                    tell(&setup())?;
                    self.whole = false;
                }
                let dark = Glow::default();
                return PORTS.iter().enumerate().try_for_each(|(i, p)| {
                    tell(&colours(*p, if lit(i) { glow } else { &dark }))
                });
            }
            Way::Setup => BRIGHT,
            Way::SetupLow => LOW,
        };
        let each = std::array::from_fn(|i| if lit(i) { glow.led(i) } else { [0; 3] });
        tell(&whole(each, brightness))?;
        self.whole = true;
        Ok(())
    }

    fn restore(&mut self) -> Result<(), String> {
        self.device
            .send_feature_report(&self.before)
            .map_err(|e| e.to_string())
    }
}

/// The number of the board whose controller has `serial`, when it is one of
/// [`BOARDS`].
fn board(serial: &str) -> Option<&str> {
    serial.get(..4).filter(|n| BOARDS.contains(n))
}

/// This computer's board, when it is one of them. It is there more than once,
/// each with some of its reports: the first that takes them all is it.
pub fn find(api: &HidApi) -> Vec<Box<dyn Device>> {
    let found = boards(api).next();
    found.map(|b| Box::new(b) as Box<dyn Device>).into_iter().collect()
}

fn boards(api: &HidApi) -> impl Iterator<Item = Board> + '_ {
    api.device_list().filter_map(|d| open(api, d))
}

/// `d` taken hold of, when it is one of [`BOARDS`] and takes its reports.
fn open(api: &HidApi, d: &DeviceInfo) -> Option<Board> {
    if (d.vendor_id(), d.product_id()) != ID {
        return None;
    }
    let number = d.serial_number().and_then(board)?;
    let opened = d.open_device(api).map_err(|e| e.to_string());
    let begun = opened.and_then(|device| {
        let b = Board {
            before: now(&device)?,
            device,
            whole: false,
            name: format!("MSI motherboard {number}"),
        };
        b.begin().map(|()| b)
    });
    begun
        .inspect_err(|e| {
            let page = d.usage_page();
            tracing::warn!("rgb: MSI motherboard {number}, {page:04X}: {e}");
        })
        .ok()
}

#[cfg(test)]
mod tests {
    use std::thread::sleep;
    use std::time::{Duration, Instant};

    use super::*;

    /// **The four headers are lit LED by LED, the rest dark, and nothing is
    /// saved.**
    #[test]
    fn the_headers_are_lit_led_by_led() {
        let r = setup();
        let port = [9, 255, 0, 0, 0, 255, 0, 0, 0, 255, 255, 255, 255, 3];
        for at in [1, 17, 33, 49] {
            assert_eq!(r[at..at + 14], port);
            assert_eq!(r[at + 14..at + 16], [0x15, 120]);
        }
        let mut dark = [0; 16];
        dark[15] = 30;
        assert_eq!(r[65..81], dark);
        assert_eq!(r[257..273], dark);
        assert_eq!(r[273..287], port);
        assert_eq!(r[287..], [0x95, 30, 0]);
    }

    /// How long this computer's board takes over each report, and whether what
    /// it was told is still how it is lit while it is being told: another
    /// program that lights it shows as its setup changed.
    #[test]
    #[ignore = "drives this computer's own lights"]
    fn this_board_is_timed() {
        let ms = |t: Instant| t.elapsed().as_secs_f64() * 1e3;
        let api = HidApi::new().unwrap();
        let mut b = boards(&api).next().expect("a board of BOARDS");
        println!("before {:02X?}", b.before);
        let differs = |b: &Board, when: &str| {
            let t = Instant::now();
            let is = now(&b.device).unwrap();
            let read = ms(t);
            let at: Vec<_> = (0..SETUP_LEN)
                .filter(|i| is[*i] != setup()[*i])
                .map(|i| format!("{i}:{:02X}/{:02X}", is[i], setup()[i]))
                .collect();
            println!("{when}: read in {read:.1} ms, not as told {at:?}");
        };
        differs(&b, "once begun");
        for k in 0..5 {
            let t = Instant::now();
            b.device.send_feature_report(&setup()).unwrap();
            println!("setup {k}: {:.1} ms", ms(t));
        }
        let of = |c| Glow {
            calm: true,
            lights: vec![c],
            trial: None,
        };
        for port in PORTS {
            for c in [[255, 0, 0], [0, 255, 0], [0, 0, 255]] {
                let t = Instant::now();
                b.device
                    .send_feature_report(&colours(port, &of(c)))
                    .unwrap();
                println!("port {port:?} {c:?}: {:.1} ms", ms(t));
                sleep(Duration::from_millis(400));
            }
        }
        differs(&b, "after each port alone");
        for k in 0..20u8 {
            let t = Instant::now();
            b.show(&of([if k % 2 == 0 { 255 } else { 0 }, 0, 255])).unwrap();
            println!("change {k}: {:.1} ms", ms(t));
            if k % 5 == 4 {
                differs(&b, "as it changes");
            }
        }
        sleep(Duration::from_secs(3));
        differs(&b, "left alone for 3 s");
        b.restore().unwrap();
    }

    /// **Lights switched off are known by the controller's own answer**, and
    /// no other answer is taken for it.
    #[test]
    fn lights_switched_off_are_known() {
        let mut a = [0; COMMAND_LEN];
        assert!(!is_off(&a), "another answer");
        a[1] = 0x5A;
        assert!(is_off(&a));
        a[6] = 1;
        assert!(!is_off(&a));
    }

    /// **The setup alone carries a colour for each zone**, the rows for
    /// headers it does not have as they are, and nothing saved.
    #[test]
    fn the_setup_carries_a_colour_for_each_header() {
        let each = [[1, 2, 3], [4, 5, 6], [0; 3], [7, 8, 9], [10; 3], [11; 3]];
        let r = whole(each, BRIGHT);
        assert_eq!(
            r[1..17],
            [1, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0x29, 0x95, 120]
        );
        assert_eq!(r[17..21], [1, 4, 5, 6]);
        assert_eq!(r[33..37], [1, 0, 0, 0]);
        assert_eq!(r[49..53], [1, 7, 8, 9]);
        assert_eq!(r[65..161], setup()[65..161]);
        assert_eq!(r[161..165], [1, 10, 10, 10]);
        assert_eq!(r[177..273], setup()[177..273]);
        assert_eq!(r[273..277], [1, 11, 11, 11]);
        assert_eq!(r[SETUP_LEN - 1], 0);
    }

    #[test]
    fn a_header_is_told_its_leds() {
        let g = Glow {
            calm: false,
            lights: vec![[1, 2, 3], [4, 5, 6]],
            trial: None,
        };
        let r = colours([4, 1], &g);
        assert_eq!(r.len(), 727);
        assert_eq!(r[..14], [0x51, 9, 4, 1, 0, 0, 120, 1, 2, 3, 4, 5, 6, 1]);
        assert_eq!(r[364..370], [4, 5, 6, 0, 0, 0]);
    }

    #[test]
    fn only_a_known_board_is_driven() {
        assert_eq!(board("7E8425040201"), Some("7E84"));
        assert_eq!(board("7E8525040201"), None);
        assert_eq!(board("7E"), None);
    }
}
