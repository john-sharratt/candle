//! The tempos of the playlist open in rekordbox's browser, as its BPM column
//! shows them. A streaming service's list has one for a song rekordbox has
//! never loaded, so every song of a playlist has a tempo without streaming
//! any of them.

use std::ops::RangeInclusive;

use super::browser::{objects, Found, ROW_PATH};
use super::memory::Memory;
use super::texts::text;

/// A `RowDataTrack`'s tempo, in hundredths of a beat a minute (BlackWorld,
/// 7.2.20: 7500 in the row the list shows at 75.00).
const ROW_TEMPO: usize = 0x3A8;
/// The tempos that are one, in hundredths: a song without one has 0.
const TEMPOS: RangeInclusive<i32> = 4_000..=22_000;

/// Each row's path and tempo, those that show one; none when the rows cannot
/// be vouched for.
pub fn tempos(mem: &dyn Memory, f: &Found) -> Option<Vec<(String, f32)>> {
    let mut out = Vec::new();
    for r in objects(mem, f)? {
        let mut b = [0u8; 4];
        mem.read_into(r + ROW_TEMPO, &mut b).ok()?;
        let tempo = i32::from_le_bytes(b);
        if TEMPOS.contains(&tempo) {
            out.push((text(mem, r + ROW_PATH)?, tempo as f32 / 100.0));
        }
    }
    Some(out)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::deck::browser::tests::{found, image, ROWS_AT};

    /// **A row's tempo is what the list shows**; a row without one is left
    /// out.
    #[test]
    fn the_tempos_listed_are_read() {
        let mut m = image();
        for (i, tempo) in [7_500i32, 0, 12_650].into_iter().enumerate() {
            m.write(ROWS_AT + i * 0x10_000 + ROW_TEMPO, &tempo.to_le_bytes());
        }
        assert_eq!(
            tempos(&m, &found(&m)),
            Some(vec![
                ("spotify:track:a".into(), 75.0),
                ("spotify:track:c".into(), 126.5)
            ])
        );
    }
}
