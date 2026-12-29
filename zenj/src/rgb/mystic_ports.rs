//! MSI's newer motherboards. One report ([`told`]) has a colour for each fan
//! and strip header. Their controller takes eight bytes a millisecond, so that
//! is 39 ms; a report of every LED of one header is 92, and four of those too
//! slow for a beat.
//!
//! **Only boards known to take this report are sent any**, as with the older
//! ones ([`super::mystic`]), and the byte that would save to the controller's
//! memory is never set.

use hidapi::{DeviceInfo, HidApi, HidDevice};

use super::glow::{Glow, Rgb};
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
/// A row of the setup: how a zone is lit.
const ROW: usize = 16;
const ROWS: usize = 18;

/// The rows a board of these answers for, each with the LEDs it is told of:
/// the fans' header, three for strips, and two the board has besides.
const ZONES: [(usize, u8); 6] = [(0, 120), (1, 120), (2, 120), (3, 120), (10, 30), (17, 30)];
/// The headers among them.
const HEADERS: u8 = 4;
/// The LEDs a row for none of them is told of, dark.
const NO_ZONE: u8 = 30;

/// A zone lit one colour, and at full brightness.
const ONE_COLOUR: u8 = 1;
const BRIGHT: u8 = 0x29;
const OPTIONS: u8 = 0x95;

/// The controller's own reports, for how a header is driven.
const COMMAND_LEN: usize = 64;
const COMMAND_WAIT_MS: i32 = 50;

/// Each of [`ZONES`] lit its own of `each`.
fn told(each: [Rgb; ZONES.len()]) -> [u8; SETUP_LEN] {
    let mut r = [0; SETUP_LEN];
    r[0] = SETUP;
    let rows = r[1..].as_chunks_mut::<ROW>().0;
    for row in &mut rows[..ROWS] {
        row[ROW - 1] = NO_ZONE;
    }
    for ((zone, leds), c) in ZONES.into_iter().zip(each) {
        let row = &mut rows[zone];
        row[0] = ONE_COLOUR;
        row[1..13].as_chunks_mut::<3>().0.fill(c);
        row[13..].copy_from_slice(&[BRIGHT, OPTIONS, leds]);
    }
    r
}

/// What each zone shows of `glow`: the lights a sixth of the house apart, or
/// the one zone a person tries.
fn each(glow: &Glow) -> [Rgb; ZONES.len()] {
    std::array::from_fn(|i| match glow.header {
        Some(h) if usize::from(h) != i => [0; 3],
        _ => glow.led(i * glow.lights.len() / ZONES.len()),
    })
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

    /// Every header driven by what it is told; refused where the lights are
    /// switched off, before anything is changed: a person did that, and it
    /// could not be put back.
    fn begin(&self) -> Result<(), String> {
        if self.ask(command(0xBA, [0, 0]))?.is_some_and(|a| is_off(&a)) {
            tracing::info!("rgb: {}'s lights are switched off, and left so", self.name);
            return Err("its lights are switched off".into());
        }
        for header in 0..HEADERS {
            self.ask(command(0x84, [header, 0]))?;
        }
        Ok(())
    }
}

impl Device for Board {
    fn name(&self) -> String {
        self.name.clone()
    }

    fn show(&mut self, glow: &Glow) -> Result<(), String> {
        self.device
            .send_feature_report(&told(each(glow)))
            .map_err(|e| e.to_string())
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

/// This computer's board, when it is one of them. It is there more than once,
/// each with some of its reports: the first that takes them all is it.
pub fn find(api: &HidApi) -> Vec<Box<dyn Device>> {
    match api.device_list().find_map(|d| open(api, d)) {
        Some(b) => vec![Box::new(b)],
        None => Vec::new(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each zone is told its own colour**, the rows for headers the board
    /// does not have dark, and nothing is saved.
    #[test]
    fn each_zone_is_told_its_colour() {
        let r = told([[1, 2, 3], [4, 5, 6], [0; 3], [7, 8, 9], [10; 3], [11; 3]]);
        assert_eq!(r[0], 0x50);
        assert_eq!(
            r[1..17],
            [1, 1, 2, 3, 1, 2, 3, 1, 2, 3, 1, 2, 3, 0x29, 0x95, 120]
        );
        assert_eq!(r[17..21], [1, 4, 5, 6]);
        assert_eq!(r[33..37], [1, 0, 0, 0]);
        assert_eq!(r[49..53], [1, 7, 8, 9]);
        let mut dark = [0; 16];
        dark[15] = 30;
        for row in (4..10).chain(11..17) {
            assert_eq!(r[1 + row * 16..][..16], dark);
        }
        assert_eq!(r[161..165], [1, 10, 10, 10]);
        assert_eq!(r[273..277], [1, 11, 11, 11]);
        assert_eq!(r[286..], [0x29, 0x95, 30, 0]);
    }

    /// **The zones are spread round the house's lights**, and one tried alone
    /// has the others dark.
    #[test]
    fn the_zones_are_spread_round_the_house() {
        let mut g = Glow {
            calm: false,
            lights: (0..12).map(|i| [i, 0, 0]).collect(),
            header: None,
        };
        assert_eq!(each(&g).map(|c| c[0]), [0, 2, 4, 6, 8, 10]);
        g.header = Some(3);
        assert_eq!(each(&g).map(|c| c[0]), [0, 0, 0, 6, 0, 0]);
        assert_eq!(each(&Glow::default()), [[0; 3]; 6]);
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

    #[test]
    fn only_a_known_board_is_driven() {
        assert_eq!(board("7E8425040201"), Some("7E84"));
        assert_eq!(board("7E8525040201"), None);
        assert_eq!(board("7E"), None);
    }
}
