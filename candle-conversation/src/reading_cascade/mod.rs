//! The reading cascade (`docs/kv_placed_unmask.md` §11.4, §12): the
//! correction a projection gives its placed sections' first KV layer in
//! place of a pass of the model over the prompt, and the calibration that
//! fits it.
//!
//! A section's stored first-KV-layer K was written behind what it was sealed
//! behind, not behind the sections a projection places before it. The
//! cascade reads what the slot already holds — a row, the sections before
//! it as corrected, its stored V and next-layer K — and predicts the
//! difference a pass would make in the dims that never rotate, the sections
//! corrected in prompt order. A calibration fits it once per trunk against
//! the pass itself.
//!
//! - `placed`: which pieces are placed and corrected, the flat dims, a
//!   section's rows off its chunks.
//! - `draw_rows`: a draw's corrected sections, stored and referenced, with
//!   their place in the prompt.
//! - `splice`: the reference pass's flat dims laid over stored rows.
//! - `collect`: a calibration draw read off its sealed slot and the
//!   engine, the pass of the whole prompt its reference.
//! - `gram`, `linalg`: the ridge statistics and the solves, in `f64`.
//! - `cascade`: the cascaded matmul — its features, fit and prediction.
//! - `train`: a cascade trained draw by draw, its ridge chosen on draws held
//!   apart.
//! - `store`: a fitted cascade as the bytes a calibration stores.
//! - `draw`: the seeded generator a calibration draws with.

pub mod cascade;
pub mod collect;
pub mod draw;
pub mod draw_rows;
pub mod gram;
pub mod linalg;
pub mod placed;
pub mod splice;
pub mod store;
pub mod train;

pub use cascade::{CascadeConfig, CascadeMap, CorrectedRows};
pub use collect::{sealed_rows, SealedRows, SectionAux};
pub use draw::Draw;
pub use draw_rows::{DrawRows, PlacedRows, SectionRows};
pub use train::{CascadeTrainer, Trained, RIDGES};
