//! The readings the scan kernel's epilogues compute, on the CPU — the oracle
//! each kernel is checked against, exactly on the integers
//! (`docs/provenance_selection_v2.md` §4.2, §6.2, §9.3).

use super::params::SigParams;
use super::probe::ProbeRows;
use super::record::SigRecord;

/// Each head's integer dot product at layer `l`: `Σ_p q₈ · s · (1 + L)` over
/// the head's places.
pub fn head_dots(params: &SigParams, row: &ProbeRows, rec: &SigRecord, l: usize) -> Vec<i32> {
    let hd = params.head_dim;
    (0..params.n_kv_head)
        .map(|h| {
            (0..hd)
                .map(|p| row.values[l][h * hd + p] as i32 * rec.value(params, l, h, p) as i32)
                .sum()
        })
        .collect()
}

/// Phase 1's shape reading at layer `l`: both heads' dots summed, no scales.
pub fn shape(params: &SigParams, row: &ProbeRows, rec: &SigRecord, l: usize) -> i32 {
    head_dots(params, row, rec, l).iter().sum()
}

/// Phase 1's scaled reading at layer `l`: each head's dot times the probe's
/// and the record's scales for that head.
pub fn scaled(params: &SigParams, row: &ProbeRows, rec: &SigRecord, l: usize) -> f32 {
    head_dots(params, row, rec, l)
        .iter()
        .enumerate()
        .map(|(h, &acc)| row.scales[l][h] * rec.head_scale(l, h) * acc as f32)
        .sum()
}

/// Reverse attention's logit at layer `l`, head `h`: the stored token `rec`
/// as the query, the probe's key `key` as the key, `q̂ · k / √head_dim`.
pub fn reverse_logit(
    params: &SigParams,
    rec: &SigRecord,
    key: &ProbeRows,
    l: usize,
    h: usize,
) -> f32 {
    let acc = head_dots(params, key, rec, l)[h];
    rec.head_scale(l, h) * key.scales[l][h] * acc as f32 / (params.head_dim as f32).sqrt()
}

#[cfg(test)]
mod tests {
    use super::super::capture::sign_token;
    use super::super::params::GroupLayout;
    use super::super::probe::live_rows;
    use super::*;

    fn params() -> SigParams {
        let ident: Vec<u16> = (0..256).collect();
        SigParams {
            layers: [15, 43, 47],
            capture: [3, 10, 11],
            n_kv_head: 2,
            head_dim: 256,
            layout: GroupLayout::of(256, 32).unwrap(),
            order: [ident.clone(), ident.clone(), ident],
            massive: [vec![], vec![], vec![]],
            tau: 1.5,
        }
    }

    /// **The readings**, on a record of all +1 but one large single (place
    /// 64, ±2) and a probe of all 127 but one −127.
    #[test]
    fn the_readings() {
        let p = params();
        let mut q = vec![1.0f32; 512];
        q[64] = 4.0;
        q[256 + 64] = 4.0;
        let ones = vec![1.0f32; 512];
        let rec = sign_token(&p, [&q, &ones, &ones], 0);
        let mut k = vec![1.0f32; 512];
        k[10] = -1.0;
        let row = live_rows(&p, [&k, &k, &k]);
        // Head 0: 254 places of +1·127, place 10 of +1·(−127), place 64 of
        // +2·127 → 127·(254 − 1 + 2) = 32,385. Head 1 has no −1: 127·257.
        assert_eq!(head_dots(&p, &row, &rec, 0), vec![32_385, 32_639]);
        assert_eq!(shape(&p, &row, &rec, 0), 65_024);
        // Layer 1 has no large group: 127·(255 − 1) and 127·256.
        assert_eq!(head_dots(&p, &row, &rec, 1), vec![32_258, 32_512]);
        // Scales: the probe's step is 1/127, so a head's reading is its dot
        // ÷ 127 times the record's head scale.
        let want: f32 = [32_258.0f32, 32_512.0]
            .iter()
            .enumerate()
            .map(|(h, a)| (1.0 / 127.0) * rec.head_scale(1, h) * a)
            .sum();
        assert_eq!(scaled(&p, &row, &rec, 1), want);
        assert_eq!(
            reverse_logit(&p, &rec, &row, 1, 1),
            rec.head_scale(1, 1) * (1.0 / 127.0) * 32_512.0 / 16.0
        );
    }
}
