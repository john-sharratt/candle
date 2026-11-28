//! One value that shapes how the engine paces its work, read on every use and
//! set while it runs — one value for a card that holds its experts, another
//! for one that streams them.
//!
//! A tunable holds each value as an `f64`'s bits in an atomic, so a read is a
//! relaxed load — free on the wave thread — and a set needs no lock. Which of
//! its two values a read sees is the card's [`Mode`], which the scheduler
//! notes each time it judges it ([`note_streaming`]): the pace that suits a
//! card holding every expert is not the one that suits a card copying them
//! across the bus, so the two are tuned apart. A tunable that is itself part
//! of that judgement is [`Tunable::single`], one value whatever the mode.
//!
//! The default is what the engine runs at when nobody has set it, and the range
//! is what a set is held to: a value outside it is refused, never clamped, so a
//! sweep that asks for one learns that it was not run. A set lasts for the
//! process; a restart is back at the default.

use std::fmt;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

/// Whether the card streams its experts — what every tunable reads its value
/// by.
static STREAMING: AtomicBool = AtomicBool::new(false);

/// The card's mode, as the scheduler last judged it.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    /// The weight zone holds the expert set (or the model has none).
    Resident,
    /// The weight zone cannot hold it, and decodes copy experts every step.
    Streaming,
}

impl Mode {
    pub fn as_str(self) -> &'static str {
        match self {
            Mode::Resident => "resident",
            Mode::Streaming => "streaming",
        }
    }

    pub fn parse(s: &str) -> Option<Mode> {
        match s {
            "resident" => Some(Mode::Resident),
            "streaming" => Some(Mode::Streaming),
            _ => None,
        }
    }
}

/// Note whether the card streams its experts; every tunable reads by it from
/// now on.
pub fn note_streaming(streams: bool) {
    STREAMING.store(streams, Ordering::Relaxed);
}

/// The card's mode now.
pub fn mode() -> Mode {
    if STREAMING.load(Ordering::Relaxed) {
        Mode::Streaming
    } else {
        Mode::Resident
    }
}

/// A runtime value with a default and a range, one per [`Mode`].
pub struct Tunable {
    /// What it is called in the tuning API.
    pub name: &'static str,
    /// What it shapes, in a sentence.
    pub doc: &'static str,
    default: f64,
    min: f64,
    max: f64,
    /// Whether it holds a value per mode; one that does not reads `resident`.
    per_mode: bool,
    resident: AtomicU64,
    streaming: AtomicU64,
}

impl fmt::Debug for Tunable {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Tunable")
            .field("name", &self.name)
            .field("value", &self.get())
            .field("default", &self.default)
            .finish()
    }
}

/// Why a set was refused.
#[derive(Debug, Clone, PartialEq)]
pub enum Refused {
    /// Not a finite number.
    NotFinite,
    /// Outside `[min, max]`.
    OutOfRange { min: f64, max: f64 },
    /// A single-valued tunable set for one mode.
    NoModes,
}

impl fmt::Display for Refused {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Refused::NotFinite => write!(f, "not a finite number"),
            Refused::OutOfRange { min, max } => write!(f, "outside [{min}, {max}]"),
            Refused::NoModes => write!(f, "one value whatever the mode: set it without one"),
        }
    }
}

impl Tunable {
    /// A tunable at `default` in both modes, settable within `[min, max]`.
    pub const fn new(
        name: &'static str,
        doc: &'static str,
        default: f64,
        min: f64,
        max: f64,
    ) -> Self {
        Tunable {
            name,
            doc,
            default,
            min,
            max,
            per_mode: true,
            resident: AtomicU64::new(default.to_bits()),
            streaming: AtomicU64::new(default.to_bits()),
        }
    }

    /// A tunable with one value whatever the mode — one the mode is judged by.
    pub const fn single(
        name: &'static str,
        doc: &'static str,
        default: f64,
        min: f64,
        max: f64,
    ) -> Self {
        Tunable {
            per_mode: false,
            ..Tunable::new(name, doc, default, min, max)
        }
    }

    fn cell(&self, mode: Mode) -> &AtomicU64 {
        match mode {
            Mode::Streaming if self.per_mode => &self.streaming,
            _ => &self.resident,
        }
    }

    /// The value now, for the card's mode now.
    pub fn get(&self) -> f64 {
        self.get_in(mode())
    }

    /// The value `mode` reads.
    pub fn get_in(&self, mode: Mode) -> f64 {
        f64::from_bits(self.cell(mode).load(Ordering::Relaxed))
    }

    /// The value now, as a count: rounded down, at least zero.
    pub fn count(&self) -> usize {
        self.get().max(0.0) as usize
    }

    /// The value now, as a count of bytes from mebibytes.
    pub fn mib_bytes(&self) -> u64 {
        (self.get().max(0.0) * (1u64 << 20) as f64) as u64
    }

    pub const fn default_value(&self) -> f64 {
        self.default
    }

    pub fn min(&self) -> f64 {
        self.min
    }

    pub fn max(&self) -> f64 {
        self.max
    }

    /// Whether it holds a value per mode.
    pub fn per_mode(&self) -> bool {
        self.per_mode
    }

    /// Set the value `mode` reads — both, for `None` — within the range;
    /// returns it.
    pub fn set(&self, mode: Option<Mode>, value: f64) -> Result<f64, Refused> {
        if !value.is_finite() {
            return Err(Refused::NotFinite);
        }
        if value < self.min || value > self.max {
            return Err(Refused::OutOfRange {
                min: self.min,
                max: self.max,
            });
        }
        if mode.is_some() && !self.per_mode {
            return Err(Refused::NoModes);
        }
        let bits = value.to_bits();
        match mode {
            Some(m) => self.cell(m).store(bits, Ordering::Relaxed),
            None => {
                self.resident.store(bits, Ordering::Relaxed);
                self.streaming.store(bits, Ordering::Relaxed);
            }
        }
        Ok(value)
    }

    /// Back to the default, for `mode` — both, for `None`.
    pub fn reset(&self, mode: Option<Mode>) {
        let bits = self.default.to_bits();
        match mode {
            Some(m) => self.cell(m).store(bits, Ordering::Relaxed),
            None => {
                self.resident.store(bits, Ordering::Relaxed);
                self.streaming.store(bits, Ordering::Relaxed);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A tunable reads its default until set, and its default again once
    /// reset.**
    #[test]
    fn a_tunable_reads_its_default_until_set() {
        let t = Tunable::new("t", "", 24.0, 1.0, 256.0);
        assert_eq!(t.get_in(Mode::Resident), 24.0);
        assert_eq!(t.set(None, 40.0), Ok(40.0));
        assert_eq!(
            (t.get_in(Mode::Resident), t.get_in(Mode::Streaming)),
            (40.0, 40.0)
        );
        t.reset(None);
        assert_eq!(t.get_in(Mode::Resident), 24.0);
    }

    /// **Each mode keeps its own value**: tuned for a resident card, a
    /// streaming card still reads the default.
    #[test]
    fn each_mode_keeps_its_own_value() {
        let t = Tunable::new("t", "", 64.0, 1.0, 128.0);
        t.set(Some(Mode::Resident), 48.0).unwrap();
        assert_eq!(t.get_in(Mode::Resident), 48.0);
        assert_eq!(t.get_in(Mode::Streaming), 64.0);
        t.reset(Some(Mode::Resident));
        assert_eq!(t.get_in(Mode::Resident), 64.0);
    }

    /// **A single-valued tunable reads one value in either mode**, and is not
    /// set for one mode alone.
    #[test]
    fn a_single_valued_tunable_reads_one_value() {
        let t = Tunable::single("t", "", 0.3, 0.0, 1.0);
        assert_eq!(t.set(Some(Mode::Streaming), 0.2), Err(Refused::NoModes));
        t.set(None, 0.2).unwrap();
        assert_eq!(t.get_in(Mode::Streaming), 0.2);
        assert_eq!(t.get_in(Mode::Resident), 0.2);
    }

    /// **A value outside the range, or not a number, is refused and changes
    /// nothing.**
    #[test]
    fn a_value_outside_the_range_is_refused() {
        let t = Tunable::new("t", "", 0.15, 0.01, 1.0);
        assert_eq!(
            t.set(None, 1.5),
            Err(Refused::OutOfRange {
                min: 0.01,
                max: 1.0
            })
        );
        assert_eq!(t.set(None, f64::NAN), Err(Refused::NotFinite));
        assert_eq!(t.get_in(Mode::Resident), 0.15);
    }

    /// **Mebibytes read back as bytes.**
    #[test]
    fn mebibytes_read_as_bytes() {
        let t = Tunable::new("t", "", 512.0, 0.0, 8192.0);
        assert_eq!((t.get_in(Mode::Resident) as u64) << 20, 512 << 20);
        assert_eq!(t.mib_bytes() >> 20, 512);
    }
}
