//! The person's words into lines (`docs/npcd_discord_voice.md` §7.1).
//!
//! The transcriber's word pieces accumulate into the **current line**. The
//! transcriber writes a word about 500 ms behind its speech, and reads each
//! frame one step late, so a line can close only once the person has been
//! quiet for [`TRANSCRIBER_LAG`] frames: by then every word they said is
//! written. From then on the line ends on the first of:
//! - the transcriber's end-of-turn signal reaching [`END_OF_TURN`];
//! - [`QUIET_FALLBACK`] frames, 2 s, with neither speech nor a new word,
//!   whatever the signal says. A word counts as well as loudness, so a person
//!   speaking under the floor still arrives as whole lines, not a line a word.
//!
//! The signal, not the quiet, decides an ordinary line: read speech pauses
//! 640 ms mid-sentence with the signal at 0.18, and the signal crosses the
//! threshold two frames before the transcriber writes the turn's last word.
//! Nor does the front end decide it: it speaks into that same pause.
//!
//! The same loudness says whether the person is speaking, which the front
//! end's forcing reads as Listening (§7.3): a frame above the floor starts
//! it, and [`TRANSCRIBER_LAG`] frames of quiet end it.

use candle_conversation::guest::realtime::VoiceFrame;

/// The end-of-turn probability a line ends at.
pub const END_OF_TURN: f32 = 0.5;
/// Frames of quiet after which the transcriber has written every word: its
/// 500 ms delay, in whole 80 ms frames, and the step it reads each frame late.
pub const TRANSCRIBER_LAG: usize = 8;
/// Frames with neither speech nor a new word a line ends after, whatever the
/// signal says: 2 s.
pub const QUIET_FALLBACK: usize = 25;
/// The speech floor: a frame's root mean square, −40 dBFS. Read speech sits
/// at a few hundredths and a quiet channel's mix well under a thousandth.
pub const SPEECH_FLOOR: f32 = 0.01;

/// Why a line ended.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LineEnd {
    /// The transcriber's end-of-turn signal.
    EndOfTurn,
    /// The mix stayed below the speech floor.
    Quiet,
}

/// A line that ended: its word pieces, and why it ended.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Line {
    pub pieces: Vec<u32>,
    pub end: LineEnd,
}

/// What a frame changed.
#[derive(Debug, Default, Clone, PartialEq)]
pub struct Heard {
    /// The person started (`true`) or stopped speaking at this frame.
    pub listening: Option<bool>,
    /// A line ended at this frame.
    pub line: Option<Line>,
}

/// The current line and the quiet after it.
#[derive(Debug, Default)]
pub struct Lines {
    pieces: Vec<u32>,
    /// Frames since the mix was last above the floor.
    quiet: usize,
    /// Frames since the mix was last above the floor or a word was written.
    still: usize,
    speaking: bool,
}

impl Lines {
    /// Take one step's frame: the person's loudness `rms` over the frame, and
    /// what the parasite gave.
    pub fn hear(&mut self, rms: f32, frame: &VoiceFrame) -> Heard {
        let mut heard = Heard::default();
        if rms >= SPEECH_FLOOR {
            self.quiet = 0;
            if !self.speaking {
                self.speaking = true;
                heard.listening = Some(true);
            }
        } else {
            self.quiet += 1;
        }
        self.still = if self.quiet == 0 || frame.heard.is_some() {
            0
        } else {
            self.still + 1
        };
        self.pieces.extend(frame.heard);
        if self.quiet < TRANSCRIBER_LAG {
            return heard;
        }
        if self.speaking {
            self.speaking = false;
            heard.listening = Some(false);
        }
        let end = if frame.end_of_turn >= END_OF_TURN {
            Some(LineEnd::EndOfTurn)
        } else if self.still >= QUIET_FALLBACK {
            Some(LineEnd::Quiet)
        } else {
            None
        };
        if let Some(end) = end.filter(|_| !self.pieces.is_empty()) {
            heard.line = Some(Line {
                pieces: std::mem::take(&mut self.pieces),
                end,
            });
        }
        heard
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PAD: u32 = 3;
    const LOUD: f32 = 0.05;
    const QUIET: f32 = 0.001;

    fn frame(heard: Option<u32>, said: u32, end_of_turn: f32) -> VoiceFrame {
        VoiceFrame {
            audio: None,
            said,
            heard,
            end_of_turn,
        }
    }

    /// **A line ends on the end of the turn once its words are written**:
    /// the signal rises while the transcriber still owes the last word; the
    /// line closes on the frame the transcriber has caught up, with that word.
    #[test]
    fn a_line_ends_on_the_end_of_turn_with_its_last_word() {
        let mut l = Lines::default();
        assert_eq!(
            l.hear(LOUD, &frame(Some(10), PAD, 0.0)).listening,
            Some(true)
        );
        for i in 1..TRANSCRIBER_LAG {
            let piece = (i == TRANSCRIBER_LAG - 1).then_some(11);
            let eot = if i >= 5 { 0.6 } else { 0.1 };
            assert_eq!(l.hear(QUIET, &frame(piece, PAD, eot)), Heard::default());
        }
        assert_eq!(
            l.hear(QUIET, &frame(Some(12), PAD, 0.9)),
            Heard {
                listening: Some(false),
                line: Some(Line {
                    pieces: vec![10, 11, 12],
                    end: LineEnd::EndOfTurn
                }),
            }
        );
        assert_eq!(
            l.hear(QUIET, &frame(None, PAD, 0.9)).line,
            None,
            "no empty line"
        );
    }

    /// **A pause mid-sentence does not end the line**: the transcriber's
    /// lag of quiet with the signal low leaves the line open, and the
    /// person's next words join it.
    #[test]
    fn a_pause_with_the_signal_low_keeps_the_line() {
        let mut l = Lines::default();
        l.hear(LOUD, &frame(Some(7), PAD, 0.0));
        for _ in 0..TRANSCRIBER_LAG {
            assert_eq!(l.hear(QUIET, &frame(None, PAD, 0.18)).line, None);
        }
        assert_eq!(
            l.hear(LOUD, &frame(Some(8), PAD, 0.0)).listening,
            Some(true)
        );
        for _ in 0..TRANSCRIBER_LAG - 1 {
            l.hear(QUIET, &frame(None, PAD, 0.1));
        }
        assert_eq!(
            l.hear(QUIET, &frame(None, PAD, 0.7)).line,
            Some(Line {
                pieces: vec![7, 8],
                end: LineEnd::EndOfTurn
            })
        );
    }

    /// **A line ends after 2 s of quiet whatever the signal says**.
    #[test]
    fn a_line_ends_after_the_quiet_fallback() {
        let mut l = Lines::default();
        l.hear(LOUD, &frame(Some(7), PAD, 0.0));
        for _ in 0..QUIET_FALLBACK - 1 {
            assert_eq!(l.hear(QUIET, &frame(None, PAD, 0.1)).line, None);
        }
        assert_eq!(
            l.hear(QUIET, &frame(None, PAD, 0.1)).line,
            Some(Line {
                pieces: vec![7],
                end: LineEnd::Quiet
            })
        );
    }

    /// **Words under the floor after a quiet ending gather into one line**:
    /// the transcriber writes a word with the mix still quiet; the line does
    /// not close on that word but 2 s after the last one, with all of them.
    #[test]
    fn words_under_the_floor_after_the_fallback_gather_into_one_line() {
        let mut l = Lines::default();
        l.hear(LOUD, &frame(Some(7), PAD, 0.0));
        for _ in 0..QUIET_FALLBACK {
            l.hear(QUIET, &frame(None, PAD, 0.1));
        }
        assert_eq!(l.hear(QUIET, &frame(Some(8), PAD, 0.1)).line, None);
        assert_eq!(l.hear(QUIET, &frame(Some(9), PAD, 0.1)).line, None);
        for _ in 0..QUIET_FALLBACK - 1 {
            assert_eq!(l.hear(QUIET, &frame(None, PAD, 0.1)).line, None);
        }
        assert_eq!(
            l.hear(QUIET, &frame(None, PAD, 0.1)).line,
            Some(Line {
                pieces: vec![8, 9],
                end: LineEnd::Quiet
            })
        );
    }

    /// **The front end speaking into a pause does not end the line**: its
    /// words over the quiet, with the signal low, leave the line open.
    #[test]
    fn the_front_end_speaking_does_not_end_the_line() {
        let mut l = Lines::default();
        l.hear(LOUD, &frame(Some(7), PAD, 0.0));
        for _ in 0..TRANSCRIBER_LAG + 2 {
            assert_eq!(l.hear(QUIET, &frame(None, 99, 0.1)).line, None);
        }
    }
}
