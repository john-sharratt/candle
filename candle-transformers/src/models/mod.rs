//! Candle implementations for various deep learning models
//!
//! This crate provides implementations of popular machine learning models and architectures for different modalities.
//!
//!  - Large language models: [`llama`], [`phi3`], [`mamba`], [`mixtral`], [`bert`], ...
//!  - Text to text models: [`t5`], ...
//!  - Image to text models: [`blip`], ...
//!  - Text to image models: [`stable_diffusion`] and [`wuerstchen`], ...
//!  - Audio models: [`whisper`], [`encodec`], [`metavoice`], [`parler_tts`], ...
//!  - Computer vision models: [`dinov2`], [`convmixer`], [`efficientnet`], ...
//!  
//! Some of the models also have quantized variants, e.g.  [`quantized_blip`], [`quantized_llama`] and  [`quantized_qwen2`].
//!
//! The implementations aim to be readable while maintaining good performance. For more information
//! on each model see the model's module docs in the links below.

// `profile::ProfileMark` is `Instant` under the `profile` feature and `()`
// without it, so every `let t = profile_now();` on a hot path — 67 of them
// across this tree — binds a unit value in the default build. That is the
// point: the timestamp variable stays spelled the same in both configurations
// and the no-op build compiles it away. Only `models::*` uses `profile_now`,
// so the allow stops here rather than at the crate root. `unit_arg` is the same
// mark reaching `ProfileAccumulator::record`, which takes it as the span start.
#![allow(clippy::let_unit_value, clippy::unit_arg)]

pub mod based;
#[cfg(feature = "cuda")]
pub mod batched_inference;
#[cfg(feature = "cuda")]
pub mod batched_layer;
#[cfg(feature = "cuda")]
pub mod batched_model;
pub mod beit;
pub mod bert;
pub mod bigcode;
pub mod blip;
pub mod blip_text;
pub mod causal_mask_cache;
pub mod chatglm;
pub mod chinese_clip;
pub mod claim_split;
pub mod clip;
pub mod codegeex4_9b;
pub mod colpali;
pub mod convmixer;
pub mod convnext;
pub mod csm;
pub mod dac;
pub mod debertav2;
pub mod decode_diag;
pub mod decode_utils;
pub mod deepseek2;
pub mod delta_net;
pub mod draft_blend;
pub mod draft_depth;
pub mod draft_ladder;
/// The cohort draft walk drives a `BatchedInferenceSession`, so it shares
/// `batched_inference`'s gate.
#[cfg(feature = "cuda")]
pub mod draft_walk;
#[cfg(all(test, feature = "cuda"))]
mod draft_walk_tests;
// The DeepSeek-V4 arch descriptor names `latent_moe`'s geometry and weights, so
// it shares that engine's gating.
#[cfg(feature = "cuda")]
pub mod deepseek4;
pub mod dense_span;
pub mod depth_anything_v2;
#[cfg(feature = "cuda")]
pub mod device_embedding;
pub mod dialect;
pub mod dinov2;
pub mod dinov2reg4;
pub mod distilbert;
pub mod efficientnet;
pub mod efficientvit;
pub mod encodec;
pub mod eva2;
// Streams MoE expert weights pinned-host → VRAM on a copy stream; every layer
// of it is CUDA.
#[cfg(feature = "cuda")]
pub mod expert_lre;
pub mod falcon;
pub mod fastvit;
pub mod flux;
pub mod gemma;
pub mod gemma2;
pub mod gemma3;
pub mod glm4;
pub mod glm4_new;
pub mod gpu_backed;
#[cfg(all(test, feature = "cuda"))]
mod gpu_test_lock;
pub mod granite;
pub mod granitemoehybrid;
pub mod head_rows;
pub mod helium;
pub mod hiera;
#[cfg(feature = "cuda")]
pub mod host_embedding;
pub mod jina_bert;
pub mod kv_cache_utils;
pub mod kv_collect_utils;
pub mod kyutai_stt;
// The sparse-latent MoE engine: paged latent attention, the provenance gallery
// and the wave scheduler are all kernel wrappers.
#[cfg(any(test, feature = "hub"))]
pub mod hub_download;
#[cfg(feature = "cuda")]
pub mod latent_moe;
pub mod layer_parallel;
pub mod layer_stream;
pub mod lazy_rope;
pub mod llama;
pub mod llama2_c;
pub mod llama2_c_weights;
pub mod llava;
/// What a model load reports while it runs: its phase, and how far through.
pub mod load_phase;
pub mod lora;
pub mod mamba;
pub mod marian;
pub mod metavoice;
pub mod mimi;
pub mod mistral;
pub mod mixformer;
pub mod mixtral;
pub mod mmdit;
pub mod mobileclip;
pub mod mobilenetv4;
pub mod mobileone;
pub mod model_pack;
pub mod modernbert;
pub mod moondream;
/// The voice parasite's front end, PersonaPlex-7B (Moshi).
pub mod moshi;
pub mod mpt;
/// Same-pass checkpoints that capture and panic at the first corruption —
/// `tensor-assert` only.
#[cfg(all(feature = "cuda", feature = "tensor-assert"))]
pub mod nan_capture;
pub mod nvembed_v2;
pub mod olmo;
pub mod olmo2;
pub mod openclip;
pub mod operand_guard;
pub mod paligemma;
pub mod parler_tts;
pub mod persimmon;
pub mod phi;
pub mod phi3;
pub mod pixtral;
pub mod prefill_capture;
// Wraps the paged-prefill kernels and the wave buffers they read.
#[cfg(feature = "cuda")]
pub mod prefill_utils;
pub mod profile;
// The carrier for a block-sparse attention selection (QSA). Model-independent
// on purpose: the semantics live with the architecture that has them
// (`qwen4exp::qsa_select`), the tensors the kernels read live here.
pub mod piece_key;
pub mod positional_piece;
#[cfg(all(test, feature = "cuda"))]
mod positions_tests;
pub mod qsa_selection;
/// Choosing an expert weight format from the card the model lands on.
pub mod quant_ladder;
pub mod quantized_blip;
pub mod quantized_blip_text;
pub mod quantized_gemma3;
// Batched/paged model implementations — they build on `batched_layer` and
// `wave_buffers`, which are CUDA-only.
#[cfg(feature = "cuda")]
pub mod quantized_llama;
pub mod quantized_llama2_c;
pub mod quantized_matmul;
pub mod quantized_metavoice;
pub mod quantized_mistral;
pub mod quantized_mixformer;
// Reads `DynamicActs` from the CUDA int8 path.
#[cfg(feature = "cuda")]
pub mod quantized_mlp;
pub mod quantized_moondream;
pub mod quantized_mpt;
pub mod quantized_phi;
pub mod quantized_phi3;
#[cfg(feature = "cuda")]
pub mod quantized_qwen2;
#[cfg(feature = "cuda")]
pub mod quantized_qwen3;
#[cfg(feature = "cuda")]
pub mod quantized_qwen35;
#[cfg(feature = "cuda")]
pub mod quantized_qwen35_moe;
#[cfg(feature = "cuda")]
pub mod quantized_qwen36_moe;
#[cfg(feature = "cuda")]
pub mod quantized_qwen38;
#[cfg(feature = "cuda")]
pub mod quantized_qwen38_moe;
#[cfg(feature = "cuda")]
pub mod quantized_qwen3_moe;
pub mod quantized_recurrent_gemma;
pub mod quantized_rwkv_v5;
pub mod quantized_rwkv_v6;
pub mod quantized_stable_lm;
pub mod quantized_t5;
pub mod qwen2;
pub mod qwen2_moe;
pub mod qwen3;
pub mod qwen38_flash_next_sweep;
pub mod qwen4_35b_sweep;
// The hybrid DeltaNet/attention lineage: it drives the batched wave engine and
// the streaming expert cache, both CUDA-only. `delta_net` itself stays
// unconditional — its reference recurrence runs anywhere.
#[cfg(feature = "cuda")]
pub mod qwen35;
// The qwen4exp generation (Qwen3.8-Flash-Next). Its oracle runs on the CPU
// but leans on `qwen35`'s reference pieces and `latent_moe`'s split reader,
// both behind the same gate.
pub mod qwen3_moe;
#[cfg(feature = "cuda")]
pub mod qwen4exp;
/// The Qwen3-VL vision tower and its image geometry, model-agnostic: the
/// tower runs on any device, so its CPU forward is its own test reference.
pub mod qwen_vision;
/// The reading adapter as a model holds it: its weights on the device, each
/// sequence's class table, a wave group's launch arguments
/// (`docs/kv_reading_adapter.md` §3.3).
pub mod reading_adapter;
/// The per-pair repack fingerprint both model-pack sections record. Producing
/// one needs the device; the hashing and the check are compiled everywhere so
/// the section formats' tests run without a GPU.
#[cfg_attr(not(feature = "cuda"), allow(dead_code))]
pub(crate) mod repack_fingerprint;
/// Which of a wave's rows the expert cache scores as decode. Its consumers,
/// the wave forwards, are CUDA-only.
#[cfg(feature = "cuda")]
pub(crate) mod residency_rows;
/// Where a residual lives between forwards: the step's buffers and the creep's
/// arena (`docs/wave_step.md`).
pub mod residual_rows;
pub mod rope_schedule;
pub mod rope_tables;
pub mod rotary_layout;
pub mod routing_capture;

// The batched-test harness drives the cuda-only batched/paged inference path (batched_inference,
// DynamicActs, paged attention), so it is gated on cuda like those modules.
#[cfg(all(feature = "cuda", any(test, feature = "ruler-bench")))]
pub mod batch_test;
pub mod hit_layers;
pub mod recurrent_gemma;
pub mod repvgg;
pub mod resnet;
pub mod rwkv_v5;
pub mod rwkv_v6;
pub mod sampled_chooser;
pub mod sealed_injection;
pub mod segformer;
pub mod segment_anything;
pub mod selection_strata;
pub mod siglip;
pub mod slot_header;
pub mod slot_state;
pub mod snac;
pub mod speculative_choice;
#[cfg(all(test, feature = "cuda"))]
mod splice_sealed_tests;
pub mod stable_diffusion;
pub mod stable_lm;
/// Running a group of input projections that share one operand, splitting the
/// result with one ragged scatter rather than a copy per part.
#[cfg(feature = "cuda")]
pub mod stacked_proj;
pub mod starcoder2;
pub mod stella_en_v5;
pub mod t5;
pub mod tensor_cat;
pub mod trocr;
// Names `ManagedBatchedModel` and `BatchedInferenceSession`, so it follows
// `batched_inference` behind the same gate.
#[cfg(feature = "cuda")]
pub mod verify_wave;
pub mod vgg;
pub mod vit;
pub mod voice;
pub mod voxtral;
// Admits/rolls back a wave's KV across the batched forward — both callers are
// the CUDA batched path.
#[cfg(feature = "cuda")]
pub mod held_tensor;
#[cfg(feature = "cuda")]
mod wave_admit;
#[cfg(feature = "cuda")]
pub mod wave_buffers;
// Drives the batched wave loop over `batched_inference` / `batched_layer`.
#[cfg(feature = "cuda")]
pub mod wave_driver;
// A wave's token ids on the host in one readback — read by the CUDA batched
// forwards that need their ids on the CPU.
#[cfg(feature = "cuda")]
pub mod wave_token_ids;
pub mod whisper;
pub mod with_tracing;
pub mod wuerstchen;
pub mod xlm_roberta;
pub mod yi;
pub mod z_image;
