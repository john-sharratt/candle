//! the CPU selector's smoke test.
//!
//! The CPU selector runs over a synthetic block and picks a format.

use super::*;

#[test]
pub(super) fn cpu_smoke() {
    let n_batch = 2;
    let n_head = 2;
    let head_dim = 8;
    let values = make_synthetic_batch(n_batch, n_head, head_dim);
    let candidates = candidate_formats();

    let surface = sample_error_surface_cpu(
        &values,
        n_batch,
        n_head,
        CHUNK_SIZE,
        head_dim,
        7,
        &candidates,
        SampleSide::Value,
    )
    .expect("cpu sampling");

    assert_eq!(surface.n_batch, n_batch);
    assert_eq!(surface.n_head, n_head);
    assert_eq!(surface.n_dim, head_dim);
    assert_eq!(surface.n_quant, candidates.len());

    let q0_err = surface.get(0, 0, 0, 0);
    let q8_idx = candidates
        .iter()
        .position(|f| *f == SampleFormat::Q8_0)
        .expect("q8 index");
    let q8_err = surface.get(0, 0, q8_idx, 0);
    assert!(
        q8_err <= q0_err,
        "higher-fidelity quant should not be worse"
    );

    let winners = select_smallest_passing(&surface, 0.02);
    let summary = model_compression_from_surface(&surface, &winners, &candidates).expect("model");

    assert!(summary.ideal_cr >= summary.palette4_cr);
    assert!(summary.palette4_cr >= summary.head_cr);
    assert!(summary.palette4_cr > 1.0);
}
