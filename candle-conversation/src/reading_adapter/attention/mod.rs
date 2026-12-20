//! The reading pair measured in attention space
//! (`docs/kv_reading_adapter.md` §5.4): the reader's own queries scored
//! against the corrected sections' sealed K and V and against their fresh
//! ones, so the displacement is seen as the reader sees it — as score moves
//! and attention mass, by RoPE band and by place in a section — rather than as
//! distance between rows.
//!
//! - `rope`: the rotation on the host, and the fast, slow and flat bands.
//! - `rows`: a slot's layer as rotated rows at their positions.
//! - `query`: one query against one head, fresh and sealed.
//! - `class_offset`: a class's mean displacement, fitted on some draws and
//!   scored as an arm on others.
//! - `geometry`: the corrected rows' own displacement, un-rotated.
//! - `arms`: candidate corrections of placed K — oracles that bound a fix,
//!   and re-centrings a reader can apply — scored by the needle's mass.
//! - `rank`: how many directions a section's displacement spans, and how
//!   much of its later rows its first rows' directions hold.
//! - `tally`: named means over heads, queries and draws.
//! - `measure`: one pair, every KV layer.

pub mod arms;
pub mod class_offset;
pub mod geometry;
pub mod measure;
pub mod query;
pub mod rank;
pub mod rope;
pub mod rows;
pub mod tally;

pub use class_offset::ClassOffsets;
pub use measure::{measure_pair, Offsets, PairMeasure};
pub use tally::Tally;
