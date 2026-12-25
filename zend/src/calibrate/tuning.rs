//! The calibration sweep's tunables: how many questions think at once, how
//! many drafts run, and how many files are in flight. Each is read on use, and
//! set while a sweep runs through the daemon's tuning API.

use candle_conversation::tuning::{Tunable, DECODE_WIDTH_DEFAULT};

use crate::layers::run::LAYER_PARALLELISM;

/// The places every file's questions share while they think: enough to keep
/// the card full, and few enough that no thinking turn stands queued for
/// admission long enough to be given up.
///
/// **The scheduler's decode width, because a thinking turn spends most of its
/// life decoding.** Its prefill is the shared system prompt and one question;
/// its decode is the thinking budget. Gated at the prefill width alone (24),
/// the places were held by turns decoding while the prefill sat half empty —
/// 11.8 prefill and 13.3 decode rows in flight on BlackWorld (2026-11-15), and
/// a unit's thinking took up to 337 s. Past the decode width they are not
/// decoded any sooner, and each one stands on the card with its K/V: at 128,
/// with the drafts and seals beside them, the waves held 60–106 slots, the KV
/// side took ground from the expert zone until it had conceded a quarter of it
/// (21,609 slots to 15,692), the expert hit rate fell from 99.5% to 94.7% and a
/// decode step went from 76 ms to 212 ms (2026-11-28). At the decode width the
/// decode is kept full and the prefill is fed by the drafts. Never wider than
/// the scheduler admits by its own room, so a smaller card is paced by its
/// admission whatever this says.
pub static THINKING_WIDTH: Tunable = Tunable::new(
    "calibrate.thinking_width",
    "calibration questions thinking at once",
    DECODE_WIDTH_DEFAULT,
    1.0,
    256.0,
);

/// Drafts written at once. A draft holds its file up to its section, so
/// drafts are held to a width near the one the layers read at: 24 lifted decode from ~125 to
/// ~155 tok/s under calibration on BlackWorld (2026-11-29), where 32 widened
/// the gap between a stream's tokens to 109 ms.
pub static DRAFT_WIDTH: Tunable = Tunable::new(
    "calibrate.draft_width",
    "calibration drafts written at once",
    24.0,
    1.0,
    64.0,
);

/// Files calibrated at once: three times the drafts, since a file's thinking
/// and seal carry at most its file and a question, and one thinking does not
/// hold a draft's place. Read as each worker takes its next file, so it is set
/// while a pass runs.
pub static FILES_IN_FLIGHT: Tunable = Tunable::new(
    "calibrate.files_in_flight",
    "files a calibration pass works on at once",
    (3 * LAYER_PARALLELISM) as f64,
    1.0,
    256.0,
);

/// Calibration runs in flight at once (`docs/calibration_experience.md` §2):
/// each is a live conversation of up to its round cap of turns, decoding its
/// reasoning and placing what it reads, so they are paced as the questions'
/// thinking is — at the scheduler's decode width.
pub static RUN_WIDTH: Tunable = Tunable::new(
    "calibrate.run_width",
    "calibration runs in flight at once",
    DECODE_WIDTH_DEFAULT,
    1.0,
    256.0,
);

/// Every calibration tunable, in the order the API lists them.
pub static CALIBRATE: [&Tunable; 4] = [&THINKING_WIDTH, &DRAFT_WIDTH, &FILES_IN_FLIGHT, &RUN_WIDTH];
