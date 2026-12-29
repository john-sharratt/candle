//! MSI's motherboards, whose light controller (Mystic Light) is a USB device
//! in the board. Two feature reports work it: [`by_led`], sent once, gives
//! every LED its own colour; [`colours`], a frame, says all of them at once —
//! the board's own LEDs, its RGB headers and its addressable ones.
//!
//! **Only boards known to take these reports are sent any.** A wrong write has
//! ruined such controllers, so the boards are listed, the controller must
//! first answer with a report of the size these are for, and the byte that
//! would save to its memory is never set. That first answer is how it was lit
//! before, and is what it is given back.

use hidapi::{DeviceInfo, HidApi, HidDevice};

use super::glow::Glow;
use super::{mystic_ports, Device};

const MSI: u16 = 0x1462;

/// The boards that take a colour for each LED, by their USB product; one that
/// goes by the newer boards' has its own number at the head of its serial.
const BOARDS: &[u16] = &[
    0x7C02, 0x7C60, 0x7C67, 0x7C71, 0x7C73, 0x7C75, 0x7C77, 0x7C79, 0x7C80, 0x7C81, 0x7C82, 0x7C87,
    0x7C90, 0x7C91, 0x7C92, 0x7C94, 0x7C95, 0x7C98, 0x7D03, 0x7D06, 0x7D07, 0x7D08, 0x7D09, 0x7D13,
    0x7D14, 0x7D15, 0x7D17, 0x7D18, 0x7D19, 0x7D20, 0x7D25, 0x7D27, 0x7D28, 0x7D29, 0x7D30, 0x7D31,
    0x7D32, 0x7D33, 0x7D36, 0x7D37, 0x7D38, 0x7D40, 0x7D41, 0x7D42, 0x7D43, 0x7D46, 0x7D50, 0x7D51,
    0x7D52, 0x7D53, 0x7D54, 0x7D59, 0x7D67, 0x7D69, 0x7D70, 0x7D73, 0x7D74, 0x7D75, 0x7D76, 0x7D77,
    0x7D78, 0x7D86, 0x7D88, 0x7D89, 0x7D90, 0x7D91, 0x7D93, 0x7D96, 0x7D97, 0x7D98, 0x7D99, 0x7E01,
    0x7E03, 0x7E06, 0x7E07, 0x7E09, 0x7E10, 0x7E12, 0x7E16, 0x7E24, 0x7E25, 0x7E26, 0x7E27, 0x7E30,
];

/// The report that says how each zone is lit.
const ZONES: u8 = 0x52;
const ZONES_LEN: usize = 185;
/// The report that says each LED's colour.
const LEDS: u8 = 0x53;
const LEDS_HEAD: [u8; 5] = [LEDS, 0x25, 0x06, 0, 0];
const LED_COUNT: usize = 240;
const LEDS_LEN: usize = LEDS_HEAD.len() + 3 * LED_COUNT;

/// A zone lit as its LEDs are told, and one that waits on that zone.
const DIRECT: u8 = 0x25;
const STATIC: u8 = 1;
/// A zone's own colours are used, not a rainbow's.
const OWN_COLOURS: u8 = 0x80;
/// Every zone goes with the board's own LEDs.
const ALL_TOGETHER: u8 = 0xBF;

/// Every LED given its own colour, by one report for all of them.
pub fn by_led() -> [u8; ZONES_LEN] {
    let mut r = [0; ZONES_LEN];
    r[0] = ZONES;
    // Each zone: where it is in the report, its effect, and its speed and
    // brightness.
    let zones = [
        (1, STATIC, 0x08),
        (11, STATIC, 0x2A),
        (21, STATIC, 0x2A),
        (31, STATIC, 0x29),
        (42, STATIC, 0x29),
        (64, STATIC, 0x28),
        (74, DIRECT, 0xA9),
        (84, STATIC, 0x28),
        (94, STATIC, 0x28),
        (104, STATIC, 0x28),
        (114, STATIC, 0x28),
        (124, STATIC, 0x28),
        (134, STATIC, 0x28),
        (144, STATIC, 0x28),
        (154, STATIC, 0x28),
        (164, STATIC, 0x28),
        (174, STATIC, 0x2A),
    ];
    for (at, effect, speed) in zones {
        r[at] = effect;
        r[at + 4] = speed;
        r[at + 8] = OWN_COLOURS;
    }
    r[74 + 8] = ALL_TOGETHER;
    // How many LEDs each addressable header has in the report of colours.
    r[31 + 10] = 40;
    r[42 + 10] = 40;
    // The third addressable header, which has a layout of its own.
    r[53] = STATIC;
    r[53 + 4] = 0x29;
    r[53 + 8] = 0x82;
    r[53 + 10] = 120;
    r
}

/// Every LED's colour.
pub fn colours(glow: &Glow) -> [u8; LEDS_LEN] {
    let mut r = [0; LEDS_LEN];
    let (head, leds) = r.split_at_mut(LEDS_HEAD.len());
    head.copy_from_slice(&LEDS_HEAD);
    for (led, colour) in leds
        .as_chunks_mut::<3>()
        .0
        .iter_mut()
        .zip(glow.row(LED_COUNT))
    {
        led.copy_from_slice(&colour);
    }
    r
}

/// A board's lights.
struct Board {
    device: HidDevice,
    product: u16,
    before: [u8; ZONES_LEN],
}

impl Device for Board {
    fn name(&self) -> String {
        format!("MSI motherboard {:04X}", self.product)
    }

    fn show(&mut self, glow: &Glow) -> Result<(), String> {
        self.device
            .send_feature_report(&colours(glow))
            .map_err(|e| e.to_string())
    }

    fn restore(&mut self) -> Result<(), String> {
        self.device
            .send_feature_report(&self.before)
            .map_err(|e| e.to_string())
    }
}

/// How a board was lit, as it answered: what lights it so again, saving
/// nothing.
fn before(answer: &[u8; 1024]) -> [u8; ZONES_LEN] {
    let mut r = [0; ZONES_LEN];
    r.copy_from_slice(&answer[..ZONES_LEN]);
    r[ZONES_LEN - 1] = 0;
    r
}

/// Which board a USB device is, when it is one of [`BOARDS`].
fn board(vendor: u16, product: u16, serial: &str) -> Option<u16> {
    let number = match (vendor, product) {
        (MSI, p) => p,
        mystic_ports::ID => u16::from_str_radix(serial.get(..4)?, 16).ok()?,
        _ => return None,
    };
    BOARDS.contains(&number).then_some(number)
}

fn open(api: &HidApi, d: &DeviceInfo, product: u16) -> Result<Board, String> {
    let device = d.open_device(api).map_err(|e| e.to_string())?;
    let mut zones = [0; 1024];
    zones[0] = ZONES;
    let len = device
        .get_feature_report(&mut zones)
        .map_err(|e| e.to_string())?;
    // Some count the report's number and some do not.
    if len != ZONES_LEN && len != ZONES_LEN + 1 {
        return Err(format!("its report is {len} bytes, not {ZONES_LEN}"));
    }
    device
        .send_feature_report(&by_led())
        .map_err(|e| e.to_string())?;
    Ok(Board {
        device,
        product,
        before: before(&zones),
    })
}

/// This computer's board, when it is one of [`BOARDS`].
pub fn find(api: &HidApi) -> Vec<Box<dyn Device>> {
    for d in api.device_list() {
        let serial = d.serial_number().unwrap_or_default();
        let Some(number) = board(d.vendor_id(), d.product_id(), serial) else {
            continue;
        };
        match open(api, d, number) {
            Ok(b) => return vec![Box::new(b)],
            Err(e) => tracing::warn!("rgb: MSI motherboard {number:04X}: {e}"),
        }
    }
    Vec::new()
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The board is told to light each LED by itself, and to save
    /// nothing.**
    #[test]
    fn each_led_is_given_its_own_colour() {
        let r = by_led();
        assert_eq!(r[..11], [0x52, 1, 0, 0, 0, 0x08, 0, 0, 0, 0x80, 0]);
        assert_eq!(r[31..42], [1, 0, 0, 0, 0x29, 0, 0, 0, 0x80, 0, 40]);
        assert_eq!(r[42..53], [1, 0, 0, 0, 0x29, 0, 0, 0, 0x80, 0, 40]);
        assert_eq!(r[53..64], [1, 0, 0, 0, 0x29, 0, 0, 0, 0x82, 0, 120]);
        assert_eq!(r[74..84], [0x25, 0, 0, 0, 0xA9, 0, 0, 0, 0xBF, 0]);
        assert_eq!(r[174..], [1, 0, 0, 0, 0x2A, 0, 0, 0, 0x80, 0, 0]);
    }

    /// **A board not known to take the reports is no board**, whichever way it
    /// says what it is.
    #[test]
    fn only_a_known_board_is_driven() {
        assert_eq!(board(0x1462, 0x7C75, ""), Some(0x7C75));
        assert_eq!(board(0x1462, 0x7C84, ""), None);
        assert_eq!(board(0x0DB0, 0x0076, "7E12022033"), Some(0x7E12));
        assert_eq!(board(0x0DB0, 0x0076, "7E84022033"), None);
        assert_eq!(board(0x1038, 0x7C75, ""), None);
    }

    /// **A board is lit again as it answered it was**, and that is not saved.
    #[test]
    fn a_board_is_given_back_what_it_showed() {
        let mut answer = [7; 1024];
        answer[0] = ZONES;
        let r = before(&answer);
        assert_eq!((r[0], &r[1..184], r[184]), (0x52, &[7; 183][..], 0));
    }

    /// This computer's own board, shown a colour and put back: it answers
    /// then as it did before.
    #[test]
    #[ignore = "drives this computer's own lights"]
    fn this_board_is_put_back() {
        let api = HidApi::new().unwrap();
        let ours = |d: &&DeviceInfo| {
            let serial = d.serial_number().unwrap_or_default();
            board(d.vendor_id(), d.product_id(), serial).is_some()
        };
        let d = api.device_list().find(ours).expect("a board of BOARDS");
        let mut b = open(&api, d, 0).unwrap();
        let mut was = b.before;
        was[62] = 0;
        assert_ne!(was[74], DIRECT, "something else lights it");
        let red = Glow {
            calm: true,
            lights: vec![[255, 0, 0]],
            header: None,
        };
        b.show(&red).unwrap();
        let asked = |b: &Board| {
            let mut answer = [0; 1024];
            answer[0] = ZONES;
            b.device.get_feature_report(&mut answer).unwrap();
            let mut said = before(&answer);
            // A byte of the third addressable header the board changes by
            // itself.
            said[62] = 0;
            said
        };
        assert_eq!(asked(&b)[74], DIRECT);
        std::thread::sleep(std::time::Duration::from_secs(4));
        b.restore().unwrap();
        std::thread::sleep(std::time::Duration::from_millis(200));
        assert_eq!(asked(&b), was);
    }

    #[test]
    fn the_colours_are_the_houses() {
        let r = colours(&Glow {
            calm: false,
            lights: vec![[1, 2, 3], [4, 5, 6]],
            header: None,
        });
        assert_eq!(r.len(), 725);
        assert_eq!(r[..14], [0x53, 0x25, 6, 0, 0, 1, 2, 3, 4, 5, 6, 1, 2, 3]);
        assert_eq!(r[722..], [4, 5, 6]);
    }
}
