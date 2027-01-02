//! The `qwen4exp` architecture — Qwen3.8-Flash-Next, Qwen's preview of the
//! Qwen4 generation, and Qwen4-35B-A3B, its first open-weight release at a
//! smaller geometry (`docs/qwen4_35b_a3b.md`; [`release`] tells them apart).
//!
//! A hybrid 3:1 Gated-DeltaNet / sparse-attention stack over a 4-stream gated
//! residual (hyper-connections in place of layer norms), with a 512-expert
//! MoE on every layer, an n-gram hash embedding injected at layer 1 (PLE),
//! and block-sparse attention (QSA) on the 12 full-attention layers. Design
//! doc: `docs/qwen38_flash_next.md`; the frozen schema and reference algebra
//! are its §12, taken from the actual GGUF and llama.cpp's `qwen4exp.cpp`.
//!
//! This module is the **reference implementation** — the `forward_batched`
//! oracle every later path (paged, int8, wave-batched) is diffed against. It
//! reuses the lineage's shared subsystems rather than restating them: the
//! GDN mixer from `delta_net` (with the sigmoid z-gate this generation
//! switched to), the gated-attention core and rope tables from `qwen35`, the
//! MoE routing reference from `qwen35::moe`, and the split-GGUF reader from
//! `latent_moe`. What is genuinely new — the hyper-connection algebra, PLE,
//! and QSA selection — lives in its own file each.
//!
//! The model file (checkpoint pins, the gates) is
//! `models/quantized_qwen38_moe.rs`, named beside its `_moe` siblings —
//! `quantized_qwen38.rs` is the *other* Qwen3.8, the 27B dense.

/// The attention output's capture: the stored K/V audited and the launch
/// rerun, in the pass that went non-finite.
pub mod append_grids;
#[cfg(feature = "tensor-assert")]
mod attn_capture;
#[cfg(feature = "cuda")]
pub mod batched_attention;
pub mod capture_rows;
pub mod column_split;
pub mod config;
pub mod convert;
pub mod convert_bench;
pub mod coverage;
/// The tensor names a DeltaNet layer's input projection is stacked from.
pub mod deltanet_names;
/// What the dense block holds, by kind of weight, off the pack's tensor table.
pub mod dense_inventory;
#[cfg(feature = "cuda")]
pub mod device_operand;
pub mod draft;
#[cfg(feature = "cuda")]
pub mod engine;
pub mod hit_block;
#[cfg(feature = "cuda")]
pub mod hit_summary;
pub mod hits;
/// Many device buffers read back to the host behind one wait.
#[cfg(feature = "cuda")]
mod host_reads;
pub mod hyper;
#[cfg(feature = "cuda")]
mod index_keys;
#[cfg(feature = "cuda")]
pub mod indexer;
pub mod key_q8;
/// The KV threshold row by release and expert format.
pub mod kv_row;
pub mod loader;
pub mod model;
/// The NextN / MTP draft head — the block past the trunk, and the input
/// assembly that feeds it.
pub mod mtp;
pub mod paged_index;
#[cfg(feature = "cuda")]
pub mod place;
pub mod ple;
/// Microbench + `ncu` target for the fused PLE launches, with its own
/// correctness gate.
#[cfg(feature = "cuda")]
pub mod ple_bench;
pub mod ple_cache;
/// How much host RAM the PLE row cache takes on this machine.
pub mod ple_cache_size;
#[cfg(feature = "cuda")]
pub mod ple_fused;
mod ple_lock;
/// A gather's missing PLE rows, read in one batch.
mod ple_misses;
/// The whole PLE table held in RAM, where the machine's share holds it.
pub mod ple_resident;
/// A prompt's PLE rows read into the row cache before its forward.
mod ple_warm;
mod prefill_groups;
/// The prepared engine artifact — recipe, sources, requant, build.
pub mod prepare;
pub mod qsa;
pub mod qsa_select;
pub mod record_windows;
/// Which release a checkpoint is — the key its per-model measurements are
/// looked up by.
pub mod release;
#[cfg(feature = "cuda")]
pub mod resident_page;
pub mod rope;
#[cfg(feature = "cuda")]
pub mod rows_matmul;
pub mod seal_memo;
/// What a seal reads of an index, named before it lands.
#[cfg(feature = "cuda")]
mod seal_read;
#[cfg(feature = "cuda")]
pub mod select_bytes;
/// Each sequence's pool of index pages with no K/V behind them in its slot.
#[cfg(feature = "cuda")]
pub mod sequence_pools;
/// The shadow scan's host side: the pooled rows a declaration names and the
/// launch that scores the stride's kept queries against them.
#[cfg(feature = "cuda")]
pub mod shadow;
pub mod spec;
pub mod state_slots;
/// How the model's int8 activations store their block sums.
pub mod sum_scale;
/// An indexer query turned back from its position.
pub mod unrotate;
#[cfg(feature = "cuda")]
pub mod wave;

/// Batched-forward gates over the released Qwen4-35B-A3B checkpoint.
#[cfg(all(test, feature = "cuda"))]
mod tests_gate;
/// Where a Qwen4-35B speculative step spends its host time, by draft budget.
#[cfg(all(test, feature = "cuda"))]
mod tests_profile;
#[cfg(test)]
mod tests_shared_sweep;
/// Qwen4-35B-A3B's speculation sweep, one width per process.
#[cfg(all(test, feature = "cuda"))]
mod tests_sweep;

pub use config::Qwen4ExpConfig;
#[cfg(feature = "cuda")]
pub use engine::Qwen4ExpGpu;
pub use loader::load_oracle_model;
pub use model::{Qwen4ExpModel, SessionState};
#[cfg(feature = "cuda")]
pub use wave::Qwen4ExpBatched;
