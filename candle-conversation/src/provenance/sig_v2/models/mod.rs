//! Each model's signature parameters, by its identity, and the approximation
//! for a model with none (`docs/provenance_selection_v2.md` §2).

pub mod qwen4exp;

use super::params::{GroupLayout, SigParams, SIG_LAYERS};

/// The parameters for the model named `general_name`, its capture layers
/// (model layer indices, ascending, the draft head left out), its geometry and
/// its rotary pairs in the kernels' dim order. A listed model's own; otherwise
/// the approximation:
/// - the signed layers are the capture layer at 0.3 of the stack and the top
///   two;
/// - the order is the rotary pairs, then the other dims as they stand;
/// - no dim is massive.
///
/// `None` when the geometry has no level layout, or fewer than three capture
/// layers.
pub fn params_for(
    general_name: &str,
    capture: &[usize],
    n_kv_head: usize,
    head_dim: usize,
    rotary: &[(u16, u16)],
) -> Option<SigParams> {
    if general_name == qwen4exp::GENERAL_NAME {
        return Some(qwen4exp::params());
    }
    let n = capture.len();
    if n < SIG_LAYERS {
        return None;
    }
    let picks = [
        ((0.3 * (n - 1) as f64).round() as usize).min(n - 3),
        n - 2,
        n - 1,
    ];
    let layout = GroupLayout::of(head_dim, rotary.len())?;
    let mut order: Vec<u16> = rotary.iter().map(|&(a, _)| a).collect();
    order.extend(rotary.iter().map(|&(_, b)| b));
    order.extend((0..head_dim as u16).filter(|d| !rotary.iter().any(|&(a, b)| a == *d || b == *d)));
    let params = SigParams {
        layers: picks.map(|i| capture[i] as u16),
        capture: picks.map(|i| i as u16),
        n_kv_head,
        head_dim,
        layout,
        order: [order.clone(), order.clone(), order],
        massive: Default::default(),
        tau: 1.5,
    };
    params.invalid().is_none().then_some(params)
}

#[cfg(test)]
mod tests {
    use super::super::derive::kernel_rotary_pairs;
    use super::*;

    /// **A listed model takes its own parameters.**
    #[test]
    fn a_listed_model_takes_its_own() {
        let capture: Vec<usize> = (0..12).map(|i| 3 + 4 * i).collect();
        let got = params_for(
            "Qwen3.8 Flash Next",
            &capture,
            2,
            256,
            &kernel_rotary_pairs(32, 128),
        )
        .unwrap();
        assert_eq!(got, qwen4exp::params());
    }

    /// **The approximation picks 0.3 of the stack and the top two**, and on
    /// Qwen4Exp's own stack lands on L15, L43 and L47.
    #[test]
    fn the_approximation_lands_on_the_measured_layers() {
        let capture: Vec<usize> = (0..12).map(|i| 3 + 4 * i).collect();
        let got = params_for("another", &capture, 2, 256, &kernel_rotary_pairs(32, 128)).unwrap();
        assert_eq!(got.layers, [15, 43, 47]);
        assert_eq!(got.capture, [3, 10, 11]);
        assert_eq!(&got.order[0][..3], &[0, 1, 2]);
        assert_eq!(&got.order[0][32..35], &[128, 129, 130]);
        assert_eq!(&got.order[0][64..67], &[32, 33, 34]);
        assert!(got.massive.iter().all(Vec::is_empty));
    }

    /// **A stack too short, or a head no layout fits, has no parameters.**
    #[test]
    fn a_stack_too_short_or_an_unfit_head_has_none() {
        assert_eq!(
            params_for("x", &[3, 7], 2, 256, &kernel_rotary_pairs(32, 128)),
            None
        );
        assert_eq!(
            params_for("x", &[3, 7, 11], 2, 128, &kernel_rotary_pairs(32, 64)),
            None
        );
    }
}
