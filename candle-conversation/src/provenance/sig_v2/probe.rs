//! A probe token's int8 rows, the scan's query side
//! (`docs/provenance_selection_v2.md` §3.2).
//!
//! Per signed layer and head, the head's dims at their places in the model's
//! order, as int8, with one scale: `x ≈ scale · x₈`.
//! - **Live**, from captured Q or K: the scale is the head's largest |x| over
//!   its ordinary dims ÷ 127, so a massive dim saturates at ±127 rather than
//!   taking the range from every other dim.
//! - **Stored**, from a version-2 record: the values are `s · (1 + L)`, and the
//!   scale is the record's own `G · r_{l,h}`.

use super::params::{SigParams, SIG_LAYERS};
use super::record::SigRecord;

/// One probe token's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct ProbeRows {
    /// `[layer][head × head_dim + place]`.
    pub values: [Vec<i8>; SIG_LAYERS],
    /// `[layer][head]`.
    pub scales: [Vec<f32>; SIG_LAYERS],
}

/// The rows of a live probe token whose Q (or K) at the signed layers is `x`,
/// each `[head][dim]` in the kernels' order.
pub fn live_rows(params: &SigParams, x: [&[f32]; SIG_LAYERS]) -> ProbeRows {
    let (hd, nh) = (params.head_dim, params.n_kv_head);
    let mut values: [Vec<i8>; SIG_LAYERS] = Default::default();
    let mut scales: [Vec<f32>; SIG_LAYERS] = Default::default();
    for l in 0..SIG_LAYERS {
        let massive = &params.massive[l];
        values[l] = vec![0; nh * hd];
        scales[l] = vec![0.0; nh];
        for h in 0..nh {
            let head = &x[l][h * hd..(h + 1) * hd];
            let top = head
                .iter()
                .enumerate()
                .filter(|(d, _)| !massive.contains(&(*d as u16)))
                .map(|(_, v)| v.abs())
                .fold(0.0f32, f32::max);
            if top == 0.0 {
                continue;
            }
            let step = top / 127.0;
            scales[l][h] = step;
            for (p, &d) in params.order[l].iter().enumerate() {
                values[l][h * hd + p] =
                    (head[d as usize] / step).round().clamp(-127.0, 127.0) as i8;
            }
        }
    }
    ProbeRows { values, scales }
}

/// The rows of stored signatures used as a probe, under this process's
/// parameters ([`super::active_params`]). A process with no parameters signs
/// nothing, so it holds no record to expand: being asked to is a fault.
pub fn stored_probe(recs: &[SigRecord]) -> Vec<ProbeRows> {
    let params = super::active_params()
        .expect("a stored probe needs this process's signature parameters, published first");
    recs.iter().map(|r| stored_rows(params, r)).collect()
}

/// The rows of a stored signature used as a probe.
pub fn stored_rows(params: &SigParams, rec: &SigRecord) -> ProbeRows {
    let (hd, nh) = (params.head_dim, params.n_kv_head);
    let mut values: [Vec<i8>; SIG_LAYERS] = Default::default();
    let mut scales: [Vec<f32>; SIG_LAYERS] = Default::default();
    for l in 0..SIG_LAYERS {
        values[l] = (0..nh)
            .flat_map(|h| (0..hd).map(move |p| (h, p)))
            .map(|(h, p)| rec.value(params, l, h, p))
            .collect();
        scales[l] = (0..nh).map(|h| rec.head_scale(l, h)).collect();
    }
    ProbeRows { values, scales }
}

#[cfg(test)]
mod tests {
    use super::super::capture::sign_token;
    use super::super::params::GroupLayout;
    use super::*;

    fn params(massive: Vec<u16>) -> SigParams {
        let mut order: Vec<u16> = (0..256).collect();
        order.swap(0, 255);
        SigParams {
            layers: [15, 43, 47],
            capture: [3, 10, 11],
            n_kv_head: 2,
            head_dim: 256,
            layout: GroupLayout::of(256, 32).unwrap(),
            order: [order.clone(), order.clone(), order],
            massive: [massive.clone(), massive.clone(), massive],
            tau: 1.5,
        }
    }

    /// **A live row scales by the head's largest ordinary |x|**, rounds to
    /// int8, and lays each dim at its place; a massive dim saturates.
    #[test]
    fn a_live_row_scales_by_its_ordinary_dims() {
        let mut x = vec![0.0f32; 512];
        x[255] = 127.0; // place 0 (the order swaps 0 and 255)
        x[1] = -63.5;
        x[2] = 1000.0; // massive
        x[256 + 5] = 0.5; // head 1
        let p = params(vec![2]);
        let r = live_rows(&p, [&x, &x, &x]);
        assert_eq!(r.scales[0], vec![1.0, 0.5 / 127.0]);
        assert_eq!(&r.values[0][..4], &[127, -64, 127, 0]);
        assert_eq!(r.values[0][256 + 5], 127);
        // Without the massive dim in the list, it takes the range: a step of
        // 1000/127, so 127 → 16.1 → 16 and −63.5 → −8.06 → −8.
        let r = live_rows(&params(vec![]), [&x, &x, &x]);
        assert_eq!(r.scales[0][0], 1000.0 / 127.0);
        assert_eq!(&r.values[0][..4], &[16, -8, 127, 0]);
    }

    /// **A stored row is the record's values with its own head scales.**
    #[test]
    fn a_stored_row_is_its_records_values() {
        let p = params(vec![]);
        let mut x = vec![1.0f32; 512];
        // Place 0, head 0: a rotary half. Its pair group's mean |q| over both
        // heads is (4 + 1 + 1 + 1) / 4 = 1.75, past 1.5 × the layer's 515/512,
        // so the group is large and the place stores −2.
        x[255] = -4.0;
        let ones = vec![1.0f32; 512];
        let rec = sign_token(&p, [&x, &ones, &ones], 7);
        let r = stored_rows(&p, &rec);
        assert_eq!(r.values[0][0], -2);
        assert_eq!(r.values[0][32], 2);
        assert_eq!(r.values[0][1], 1);
        assert_eq!(
            r.scales[1],
            vec![rec.head_scale(1, 0), rec.head_scale(1, 1)]
        );
    }
}
