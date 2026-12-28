//! What stands on the desk: SteelSeries' lit mats and Razer's DeathAdder
//! Elite, two lights each, one report a frame and another that shows it.
//!
//! The mouse says what each of its lights is set to, and is set to that again.
//! A mat does not say: it is left dark.

use std::thread;
use std::time::Duration;

use hidapi::{HidApi, HidDevice};

use super::glow::{Glow, Rgb};
use super::Device;

const STEELSERIES: u16 = 0x1038;
/// The QcK Prism Cloth mats.
const MATS: &[u16] = &[
    0x150A, 0x150D, 0x1514, 0x1516, 0x1518, 0x151A, 0x151C, 0x151E, 0x1520,
];

const RAZER: u16 = 0x1532;
const DEATHADDER_ELITE: u16 = 0x005C;
/// Its lights, as it names them: the wheel's and the logo's.
const MOUSE_LIGHTS: [u8; 2] = [0x01, 0x04];
/// How long it takes to have an answer ready.
const MOUSE_THINKS: Duration = Duration::from_millis(20);
/// Its colours running through, what one is set to until a person says
/// otherwise.
const SPECTRUM: [u8; 4] = [3, 0, 0, 0];

/// What a mat is told: a colour for each half of its edge.
fn mat([one, two]: [Rgb; 2]) -> [u8; 525] {
    let mut r = [0; 525];
    (r[0x01], r[0x03]) = (0x0E, 0x02);
    r[0x05..0x08].copy_from_slice(&one);
    r[0x08..0x0B].copy_from_slice(&[0xFF, 0x32, 0xC8]);
    r[0x0E] = 0x01;
    r[0x11..0x14].copy_from_slice(&two);
    r[0x14..0x17].copy_from_slice(&[0xFF, 0x32, 0xC8]);
    (r[0x19], r[0x1A], r[0x1C]) = (0x01, 0x01, 0x01);
    r
}

/// The mat shows what it was told.
fn mat_shows() -> [u8; 65] {
    let mut r = [0; 65];
    r[1] = 0x0D;
    r
}

/// A report to a Razer mouse: its command, how many bytes go with it, and
/// those.
fn razer(command: u8, len: u8, args: &[u8]) -> [u8; 91] {
    let mut r = [0; 91];
    (r[2], r[6], r[7], r[8]) = (0x3F, len, 0x0F, command);
    r[9..9 + args.len()].copy_from_slice(args);
    r[89] = r[3..89].iter().fold(0, |sum, b| sum ^ b);
    r
}

/// The mouse's wheel and logo.
fn mouse([one, two]: [Rgb; 2]) -> [u8; 91] {
    let mut args = [0; 11];
    args[4] = 1;
    args[5..8].copy_from_slice(&one);
    args[8..].copy_from_slice(&two);
    razer(0x03, 11, &args)
}

/// The mouse shows what it was told.
fn mouse_shows() -> [u8; 91] {
    razer(0x02, 12, &[0, 0, 8])
}

/// `light` set to `effect`, its number and what goes with it, for now.
fn effect(light: u8, effect: &[u8]) -> [u8; 91] {
    let args = [&[0, light], effect].concat();
    razer(0x02, args.len() as u8, &args)
}

/// What `light` is set to, asked.
fn effect_asked(light: u8) -> [u8; 91] {
    razer(0x82, 12, &[1, light])
}

/// The effect in the mouse's `answer` for `light`; none when it is no such
/// answer.
fn effect_said(answer: &[u8; 91], light: u8) -> Option<Vec<u8>> {
    let told = (answer[1], answer[7], answer[8]) == (2, 0x0F, 0x82) && answer[10] == light;
    let colours = usize::from(answer[14]);
    let known = told && answer[11] != 0 && colours <= 2;
    known.then(|| answer[11..15 + 3 * colours].to_vec())
}

/// What each light of the mouse is set to.
fn effects(device: &HidDevice) -> [Vec<u8>; 2] {
    MOUSE_LIGHTS.map(|light| {
        let asked = device.send_feature_report(&effect_asked(light));
        thread::sleep(MOUSE_THINKS);
        let mut answer = [0; 91];
        let came = asked.and_then(|()| device.get_feature_report(&mut answer));
        let said = came.ok().and_then(|_| effect_said(&answer, light));
        said.unwrap_or_else(|| SPECTRUM.to_vec())
    })
}

enum Kind {
    Mat,
    /// With what its lights were set to.
    Mouse([Vec<u8>; 2]),
}

struct OnDesk {
    device: HidDevice,
    kind: Kind,
}

impl Device for OnDesk {
    fn name(&self) -> String {
        match self.kind {
            Kind::Mat => "SteelSeries QcK Prism mat".into(),
            Kind::Mouse(_) => "Razer DeathAdder Elite".into(),
        }
    }

    fn show(&mut self, glow: &Glow) -> Result<(), String> {
        let two = [glow.led(0), glow.led(glow.lights.len() / 2)];
        let d = &self.device;
        let shown = match self.kind {
            Kind::Mat => d
                .send_feature_report(&mat(two))
                .and_then(|()| d.write(&mat_shows()).map(|_| ())),
            Kind::Mouse(_) => d
                .send_feature_report(&mouse(two))
                .and_then(|()| d.send_feature_report(&mouse_shows())),
        };
        shown.map_err(|e| e.to_string())
    }

    fn restore(&mut self) -> Result<(), String> {
        let Kind::Mouse(before) = &self.kind else {
            return self.show(&Glow::default());
        };
        for (light, was) in MOUSE_LIGHTS.into_iter().zip(before) {
            let set = self.device.send_feature_report(&effect(light, was));
            set.map_err(|e| e.to_string())?;
            thread::sleep(MOUSE_THINKS);
        }
        Ok(())
    }
}

/// Those plugged in. Each is several devices to USB, and one of them is its
/// lights.
pub fn find(api: &HidApi) -> Vec<Box<dyn Device>> {
    let mut found: Vec<Box<dyn Device>> = Vec::new();
    for d in api.device_list() {
        let is_mouse = match (d.vendor_id(), d.product_id()) {
            (STEELSERIES, p) if MATS.contains(&p) && d.interface_number() == 0 => false,
            (RAZER, DEATHADDER_ELITE)
                if d.interface_number() == 0 && (d.usage_page(), d.usage()) == (1, 2) =>
            {
                true
            }
            _ => continue,
        };
        match d.open_device(api) {
            Ok(device) => {
                let kind = match is_mouse {
                    true => Kind::Mouse(effects(&device)),
                    false => Kind::Mat,
                };
                found.push(Box::new(OnDesk { device, kind }));
            }
            Err(e) => tracing::warn!("rgb: {:04X}:{:04X}: {e}", d.vendor_id(), d.product_id()),
        }
    }
    found
}

#[cfg(test)]
mod tests {
    use super::*;

    const TWO: [Rgb; 2] = [[1, 2, 3], [4, 5, 6]];

    #[test]
    fn a_mat_is_told_its_two_halves() {
        let r = mat(TWO);
        assert_eq!(
            r[..30],
            [
                0, 0x0E, 0, 2, 0, 1, 2, 3, 0xFF, 0x32, 0xC8, 0, 0, 0, 1, 0, 0, 4, 5, 6, 0xFF, 0x32,
                0xC8, 0, 0, 1, 1, 0, 1, 0
            ]
        );
        assert_eq!(mat_shows()[..3], [0, 0x0D, 0]);
    }

    #[test]
    fn a_mouse_is_told_its_two_lights() {
        let r = mouse(TWO);
        assert_eq!(r[..9], [0, 0, 0x3F, 0, 0, 0, 11, 0x0F, 3]);
        assert_eq!(r[9..21], [0, 0, 0, 0, 1, 1, 2, 3, 4, 5, 6, 0]);
        // 0B ^ 0F ^ 03 ^ 01 ^ 01 ^ 02 ^ 03 ^ 04 ^ 05 ^ 06
        assert_eq!(r[89..], [0x01, 0]);
        let s = mouse_shows();
        assert_eq!(s[6..12], [12, 0x0F, 2, 0, 0, 8]);
        assert_eq!(s[89], 12 ^ 0x0F ^ 2 ^ 8);
    }

    /// **What a light of the mouse was set to is what it is set to again**,
    /// for now and not for good.
    #[test]
    fn a_mouse_is_given_back_what_it_showed() {
        assert_eq!(effect_asked(4)[6..11], [12, 0x0F, 0x82, 1, 4]);
        let mut answer = [0; 91];
        answer[1] = 2;
        // Static, one colour.
        answer[6..18].copy_from_slice(&[12, 0x0F, 0x82, 1, 4, 1, 0, 0, 1, 9, 8, 7]);
        let was = effect_said(&answer, 4).unwrap();
        assert_eq!(was, [1, 0, 0, 1, 9, 8, 7]);
        assert_eq!(
            effect(4, &was)[6..18],
            [9, 0x0F, 2, 0, 4, 1, 0, 0, 1, 9, 8, 7]
        );
        assert_eq!(effect_said(&answer, 1), None);
        answer[1] = 5;
        assert_eq!(effect_said(&answer, 4), None);
    }
}
