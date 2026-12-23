//! The tempos of the playlist open in rekordbox's browser, as its BPM column
//! shows them. A streaming service's list has one for a song rekordbox has
//! never loaded, so every song of a playlist has a tempo without streaming
//! any of them.

use std::ops::RangeInclusive;

use super::browser::{objects, row, Found, Row};
use super::memory::Memory;

/// A `RowDataTrack`'s tempo, in hundredths of a beat a minute (BlackWorld,
/// 7.2.20: 7500 in the row the list shows at 75.00).
const ROW_TEMPO: usize = 0x3A8;
/// The tempos that are one, in hundredths: a song without one has 0.
const TEMPOS: RangeInclusive<i32> = 4_000..=22_000;

/// A row and the tempo it shows; none when it shows none.
#[derive(Debug, Clone, PartialEq)]
pub struct Listed {
    pub row: Row,
    pub bpm: Option<f32>,
}

/// Each row of the list with its tempo; none when the rows cannot be vouched
/// for.
pub fn listed(mem: &dyn Memory, f: &Found) -> Option<Vec<Listed>> {
    objects(mem, f)?
        .into_iter()
        .map(|r| {
            let mut b = [0u8; 4];
            mem.read_into(r + ROW_TEMPO, &mut b).ok()?;
            let tempo = i32::from_le_bytes(b);
            Some(Listed {
                row: row(mem, r)?,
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
}
