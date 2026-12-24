//! One track's analysis, from its files under rekordbox's `share` folder:
//! the grid and hot cues from `ANLZ0000.DAT`, the phrases from
//! `ANLZ0000.EXT` beside it, and its sound from the three-band waveform of
//! `ANLZ0000.2EX`.

use std::fs;
use std::path::{Path, PathBuf};

use super::anlz::{parse, Anlz};
use crate::music::{Grid, HotCue, Phrase, Sound};

/// What the analysis gives a profile.
#[derive(Debug, Clone, PartialEq)]
pub struct Analysis {
    pub grid: Grid,
    /// The slowest and the fastest tempo of the grid's beats.
    pub bpm_range: (f32, f32),
    pub phrases: Vec<Phrase>,
    pub cues: Vec<HotCue>,
    /// The phrase analysis's mood: 1 high, 2 mid, 3 low.
    pub mood: Option<u16>,
    /// The audio file it analyses, as rekordbox wrote it.
    pub path: Option<String>,
    /// Where its last beat falls, in milliseconds: how long the track runs.
    pub last_beat_ms: u32,
    /// What it sounds like beat by beat, from the `.2EX`'s waveform.
    pub sound: Sound,
    /// The stretches a voice is in front, in milliseconds, from the `.2EX`;
    /// none when it was analysed without vocal detection.
    pub sung: Option<Vec<(u32, u32)>>,
}

/// The file `anlz` — as the library writes it, `/PIONEER/USBANLZ/…` — names
/// under `share`.
pub fn file(share: &Path, anlz: &str) -> PathBuf {
    share.join(anlz.trim_start_matches(['/', '\\']))
}

fn read(path: &Path) -> Result<Anlz, String> {
    let bytes = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    parse(&bytes).map_err(|e| format!("{}: {e}", path.display()))
}

/// The analysis of the track whose `.DAT` file is `dat`; its `.EXT` is read
/// when it is there. A track with no grid has no analysis to plan with.
pub fn analyse(dat: &Path) -> Result<Analysis, String> {
    let main = read(dat)?;
    let (first_ms, bpm) = main
        .grid()
        .ok_or_else(|| format!("{}: no beat grid", dat.display()))?;
    let grid = Grid {
        bpm,
        first_beat_ms: first_ms,
    };
    let ext = dat.with_extension("EXT");
    let phrases = if ext.is_file() {
        read(&ext)?.phrases
    } else {
        None
    };
    // A track plans without its sound: the waveform only sharpens the entry.
    let (sound, sung) = read(&dat.with_extension("2EX"))
        .map(|a| {
            let sung = a.voice.map(|v| v.sung());
            let voice = sung.as_deref().unwrap_or_default();
            (Sound::of(&a.bands, &grid).sung(voice, &grid), sung)
        })
        .unwrap_or_default();
    let bpm_range = main
        .beats
        .iter()
        .fold((bpm, bpm), |(lo, hi), b| (lo.min(b.bpm), hi.max(b.bpm)));
    Ok(Analysis {
        bpm_range,
        sound,
        sung,
        grid,
        cues: main.hot_cues(first_ms, grid.ms_per_beat()),
        mood: phrases.as_ref().map(|p| p.mood),
        phrases: phrases.map(|p| p.folded(main.pickup())).unwrap_or_default(),
        last_beat_ms: main.beats.last().map_or(0, |b| b.ms),
        path: main.path,
    })
}

#[cfg(test)]
mod tests {
    use super::super::anlz::build;
    use super::super::vocal::build::voice;
    use super::*;
    use crate::music::sound::BeatSound;

    #[test]
    fn a_tracks_two_files_make_its_analysis() {
        let dir = tempfile::tempdir().unwrap();
        let share = dir.path();
        let rel = "/PIONEER/USBANLZ/a1b/2c3d/ANLZ0000.DAT";
        let dat = file(share, rel);
        fs::create_dir_all(dat.parent().unwrap()).unwrap();
        fs::write(
            &dat,
            build::file(&[
                build::grid(&[(4, 12000, 0), (1, 12000, 500), (2, 12000, 1000)]),
                build::cues(&[(2, 4500)]),
            ]),
        )
        .unwrap();
        let only_dat = analyse(&dat).unwrap();
        assert_eq!(
            only_dat.grid,
            Grid {
                bpm: 120.0,
                first_beat_ms: 500.0
            }
        );
        assert_eq!(only_dat.cues, vec![HotCue { pad: 2, beat: 8.0 }]);
        assert!(only_dat.phrases.is_empty() && only_dat.mood.is_none());
        assert_eq!(only_dat.last_beat_ms, 1000);
        assert_eq!(only_dat.bpm_range, (120.0, 120.0));
        assert_eq!(only_dat.path, None);

        fs::write(
            dat.with_extension("EXT"),
            build::file(&[build::phrases(1, 66, &[(1, 1), (34, 5)], true)]),
        )
        .unwrap();
        let both = analyse(&dat).unwrap();
        assert_eq!(both.mood, Some(1));
        let spans: Vec<(u32, u32)> = both.phrases.iter().map(|p| (p.start, p.end)).collect();
        assert_eq!(
            spans,
            [(0, 32), (32, 64)],
            "counted from the downbeat, one beat of pickup before it"
        );
        assert!(both.sound.is_empty(), "no 2EX, no sound");

        // Two beats at 120 BPM from 500 ms: columns 75 to 150 and 150 to 225.
        let mut cols = vec![(0, 0, 0); 75];
        cols.extend(vec![(100, 20, 60); 75]);
        cols.extend(vec![(10, 150, 30); 75]);
        fs::write(
            dat.with_extension("2EX"),
            build::file(&[build::bands(&cols), voice(&[(100, 0), (100, 4)])]),
        )
        .unwrap();
        assert_eq!(both.sung, None, "no vocal detection");
        let whole = analyse(&dat).unwrap();
        assert_eq!(whole.sung, Some(vec![(4_644, 9_288)]));
        let sound = whole.sound;
        assert_eq!(
            sound.beats,
            vec![
                BeatSound {
                    low: 100,
                    mid: 20,
                    high: 60,
                    held: 20
                },
                BeatSound {
                    low: 10,
                    mid: 150,
                    high: 30,
                    held: 150
                }
            ]
        );

        fs::write(&dat, build::file(&[build::path("x")])).unwrap();
        assert!(analyse(&dat).unwrap_err().ends_with("no beat grid"));
    }
}
