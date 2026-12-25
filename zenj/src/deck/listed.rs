//! The tempos and lengths of the list open in rekordbox's browser, as its BPM
//! and Time columns show them. A streaming service's list has them for a song
//! rekordbox has never loaded, so every song of a playlist has its own without
//! any being streamed.

use std::ops::RangeInclusive;

use super::browser::{objects, row, Found, Row};
use super::memory::Memory;

/// A `RowDataTrack`'s tempo, in hundredths of a beat a minute (BlackWorld,
/// 7.2.20: 7500 in the row the list shows at 75.00).
const ROW_TEMPO: usize = 0x3A8;
/// Its length in seconds, as its Time column shows it (BlackWorld, 7.2.20,
/// 2026-12-25: 498 in a row shown as 08:18), in 16 bits: the two bytes after
/// them are whatever was there before (65824 in a row 288 s long).
const ROW_LENGTH: usize = 0x3D8;
/// The lengths that are one, in seconds: up to a whole evening's mix.
const LENGTHS: RangeInclusive<u16> = 1..=36_000;
/// The tempos that are one, in hundredths: a song without one has 0.
const TEMPOS: RangeInclusive<i32> = 4_000..=22_000;

/// A row and the tempo it shows; none when it shows none.
#[derive(Debug, Clone, PartialEq)]
pub struct Listed {
    pub row: Row,
    /// How long it is, in milliseconds to the second; 0 when it shows none.
    pub length_ms: u64,
    pub bpm: Option<f32>,
}

/// Each row of the list with its tempo; none when the rows cannot be vouched
/// for.
pub fn listed(mem: &dyn Memory, f: &Found) -> Option<Vec<Listed>> {
    objects(mem, f)?
        .into_iter()
        .map(|r| {
            let field = |at: usize| {
                let mut b = [0u8; 4];
                mem.read_into(r + at, &mut b).ok()?;
                Some(i32::from_le_bytes(b))
            };
            let (tempo, length) = (field(ROW_TEMPO)?, field(ROW_LENGTH)? as u16);
            Some(Listed {
                row: row(mem, r)?,
                length_ms: match LENGTHS.contains(&length) {
                    true => u64::from(length) * 1000,
                    false => 0,
                },
                bpm: TEMPOS.contains(&tempo).then_some(tempo as f32 / 100.0),
            })
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::browser::tests::{found, image, ROWS_AT};

    /// **A row's tempo is what the list shows**; a row without one has none.
    #[test]
    fn the_tempos_listed_are_read() {
        let mut m = image();
        for (i, tempo) in [7_500i32, 0, 12_650].into_iter().enumerate() {
            m.write(ROWS_AT + i * 0x10_000 + ROW_TEMPO, &tempo.to_le_bytes());
        }
        let all = listed(&m, &found(&m)).unwrap();
        let said: Vec<_> = all.iter().map(|l| (l.row.title.as_str(), l.bpm)).collect();
        assert_eq!(
            said,
            [
                ("Love Without Tragedy", Some(75.0)),
                ("Odyssey", None),
                ("Poison", Some(126.5))
            ]
        );
    }

    /// **A row's length is what the list shows**, in whole seconds; one that
    /// has none is 0, and what lies after it is no part of it.
    #[test]
    fn the_lengths_listed_are_read() {
        let mut m = image();
        for (i, s) in [498i32, 0, 65_824].into_iter().enumerate() {
            m.write(ROWS_AT + i * 0x10_000 + ROW_LENGTH, &s.to_le_bytes());
        }
        let all = listed(&m, &found(&m)).unwrap();
        let said: Vec<u64> = all.iter().map(|l| l.length_ms).collect();
        assert_eq!(said, [498_000, 0, 288_000]);
    }
}
