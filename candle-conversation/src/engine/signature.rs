//! The signature parameters the engine's model signs under, from its identity
//! and its geometry (`docs/provenance_selection_v2.md` §2).

use crate::models::identity::ModelKey;
use crate::provenance::sig_v2::derive::kernel_rotary_pairs;
use crate::provenance::sig_v2::models::params_for;
use crate::provenance::SigParams;

use candle_transformers::models::batched_inference::ModelCoreProperties;

/// The parameters for the model `key` names, with the capture layers and
/// rotary pairs `core` describes. `None` for a model no signature fits.
pub(super) fn signature_params(key: &ModelKey, core: &ModelCoreProperties) -> Option<SigParams> {
    let name = key.file.strip_suffix(".gguf").unwrap_or(&key.file);
    let capture: Vec<usize> = (0..core.provenance_capture_layers)
        .map(|i| core.capture_first + i * core.capture_step)
        .collect();
    let rotary = kernel_rotary_pairs(core.rotary_pairs, core.head_dim / 2);
    params_for(name, &capture, core.n_kv_heads, core.head_dim, &rotary)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::provenance::sig_v2::models::qwen4exp;
    use candle_transformers::models::batched_inference::ProvenanceLayerIndices;

    fn key(file: &str) -> ModelKey {
        ModelKey {
            arch: "Qwen4Exp".into(),
            repo: String::new(),
            file: file.into(),
            weights: [0; 32],
            trunk: [0; 32],
            tokenizer: [0; 32],
            rope: String::new(),
        }
    }

    fn core(capture_layers: usize, first: usize, step: usize) -> ModelCoreProperties {
        ModelCoreProperties {
            num_layers: first + capture_layers * step,
            n_kv_heads: 2,
            head_dim: 256,
            provenance_layer_indices: ProvenanceLayerIndices {
                syn_l0: 0,
                syn_l4: 0,
                sem_l0: 0,
                sem_l4: 0,
                prag_l0: 0,
                prag_l4: 0,
            },
            k_hi_error_threshold_factor: 1.0,
            k_low_error_threshold_factor: 1.0,
            v_hi_error_threshold_factor: 1.0,
            v_low_error_threshold_factor: 1.0,
            provenance_capture_layers: capture_layers,
            reading_adapter_layers: 0,
            capture_first: first,
            capture_step: step,
            rotary_pairs: 32,
            rope_theta: None,
            can_gap_fill: true,
            carries_recurrent_state: false,
        }
    }

    /// **The checkpoint's name, its `.gguf` cut off, picks a listed model.**
    #[test]
    fn the_checkpoint_name_picks_a_listed_model() {
        let got = signature_params(&key("Qwen3.8 Flash Next.gguf"), &core(12, 3, 4));
        assert_eq!(got, Some(qwen4exp::params()));
    }

    /// **An unlisted model signs the layers its capture spacing names.**
    #[test]
    fn an_unlisted_model_signs_by_its_capture_spacing() {
        let got = signature_params(&key("another.gguf"), &core(12, 3, 4)).unwrap();
        assert_eq!(got.layers, [15, 43, 47]);
        assert_eq!(got.capture, [3, 10, 11]);
    }
}
