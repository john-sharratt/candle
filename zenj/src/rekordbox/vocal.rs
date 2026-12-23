//! Where a track is sung, as rekordbox's vocal detection writes it: the
//! `PVDI` section of `ANLZ0000.2EX`, there when the track was analysed with
//! that detection on (`super::settings`). Big-endian, after the tag's code and
//! lengths:
//!
//! | At | What |
//! |---|---|
//! | 12 | `u32`: the samples each value covers, 1024 |
//! | 16 | `u16`: the samples a second, 22050 |
//! | 18 | `u16`: 1 |
//! | 20 | `u32`: how many values |
//! | 24 | the values, a byte each: how surely a voice is heard, 0 to 4 |
//!
//! Read off *True Colors* (BlackWorld, rekordbox 7.2.20, 2026-12-24): 4,901
//! values are its 227.6 s, and its voice goes and comes back with its timed
//! words, at 67 s and 74 s.

/// A voice's levels through a track.
#[derive(Debug, Clone, PartialEq)]
pub struct Voice {
    /// How long each level lasts, in milliseconds.
    step_ms: f64,
    levels: Vec<u8>,
}

/// The least level taken for a voice in front: backing voices and what only
/// sounds like one stay under it.
const FRONT: u8 = 3;
/// A shorter silence is a breath, and what is around it one stretch.
const BREATH_MS: u32 = 1_500;
/// A shorter stretch is a shout or a mistake.
const SHORTEST_MS: u32 = 1_000;

fn number(tag: &[u8], at: usize, len: usize) -> Option<u32> {
    let bytes = tag.get(at..at + len)?;
    Some(bytes.iter().fold(0, |n, b| n << 8 | u32::from(*b)))
}

impl Voice {
    /// The voice of a whole `PVDI` tag; none when it is not laid out so.
    pub fn read(tag: &[u8]) -> Option<Voice> {
        let header = number(tag, 4, 4)? as usize;
        let (hop, rate) = (number(tag, 12, 4)?, number(tag, 16, 2)?);
        let count = number(tag, 20, 4)? as usize;
        if hop == 0 || rate == 0 {
            return None;
        }
        Some(Voice {
            step_ms: f64::from(hop) * 1000.0 / f64::from(rate),
            levels: tag.get(header..header.checked_add(count)?)?.to_vec(),
        })
    }

    /// The stretches a voice is in front, from and to, in milliseconds.
    pub fn sung(&self) -> Vec<(u32, u32)> {
        let ms = |i: usize| (i as f64 * self.step_ms).round() as u32;
        let mut out: Vec<(u32, u32)> = Vec::new();
        for (i, _) in self.levels.iter().enumerate().filter(|(_, l)| **l >= FRONT) {
            let (from, to) = (ms(i), ms(i + 1));
            match out.last_mut() {
                Some(last) if from - last.1 < BREATH_MS => last.1 = to,
                _ => out.push((from, to)),
            }
        }
        out.retain(|(from, to)| to - from >= SHORTEST_MS);
        out
    }
}

#[cfg(test)]
pub mod build {
    use crate::rekordbox::anlz::build::tag;

    /// A `PVDI` tag of `runs`, each so many values of one level.
    pub fn voice(runs: &[(usize, u8)]) -> Vec<u8> {
        let levels: Vec<u8> = runs.iter().flat_map(|&(n, level)| vec![level; n]).collect();
        let mut header = vec![0, 0, 4, 0, 0x56, 0x22, 0, 1];
        header.extend((levels.len() as u32).to_be_bytes());
        tag(b"PVDI", &header, &levels)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The section reads as rekordbox writes it**, from *True Colors*'
    /// header.
    #[test]
    fn a_section_reads_as_it_is_written() {
        let t = build::voice(&[(2, 0), (1, 4)]);
        assert_eq!(
            t,
            [
                b'P', b'V', b'D', b'I', 0, 0, 0, 0x18, 0, 0, 0, 27, 0, 0, 4, 0, 0x56, 0x22, 0, 1,
                0, 0, 0, 3, 0, 0, 4
            ]
        );
        let v = Voice::read(&t).unwrap();
        assert_eq!(v.levels, [0, 0, 4]);
        assert_eq!(Voice::read(&t[..26]), None, "values short of their count");
    }

    /// **A stretch is a voice in front**: a breath does not end it, a
    /// backing voice is none, and a shout is left out.
    #[test]
    fn a_voice_in_front_makes_a_stretch() {
        let v = Voice::read(&build::voice(&[
            (100, 0),
            (100, 4),
            (20, 0),
            (100, 3),
            (200, 2),
            (10, 4),
            (100, 0),
            (50, 4),
        ]))
        .unwrap();
        assert_eq!(v.sung(), [(4_644, 14_861), (29_257, 31_579)]);
    }
}
