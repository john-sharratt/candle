//! The settings the three phases are computed under
//! (`docs/provenance_selection_v2.md` §9.10): every number the host chooses
//! after phase 1's and phase 2's launches, so a request, a sweep or the
//! production path differ in this value alone. Phase 3 reads only the files
//! the cut under these dials keeps (`place::phase3_files`), so one probe's
//! data serves any setting of the dials past the cut, and a sweep of the
//! shortlist, the cut or the reserve probes again under each.

use super::exact::EXACT_WEIGHT;
use super::formulas::{
    BUDGET, CUT_PRIOR, CUT_SPARES, CUT_TAU, LOCK_RESERVE, ORDER_PRIOR, ORDER_SIZE, ORDER_TAU,
    REVERSE_LAYERS, REVERSE_TEMP, SHORTLIST,
};

/// One setting of the three phases' host-side choices.
#[derive(Debug, Clone, PartialEq)]
pub struct Dials {
    /// Files phase 1 keeps a question.
    pub shortlist: usize,
    /// Phase 2's temperature, an index into the summaries' temperatures.
    pub reverse_temp: usize,
    /// The signed layers phase 2 averages over.
    pub reverse_layers: Vec<usize>,
    /// Phase 2's cut, in standard deviations across the shortlist.
    pub cut_tau: f32,
    /// Phase 1's joined score's weight beside the reverse score in the cut.
    pub cut_prior: f32,
    /// Phase 1's best this many files are kept whatever phase 2 reads of them.
    pub cut_spares: usize,
    /// Phase 2's cut score's weight beside the index score in phase 3.
    pub order_prior: f32,
    /// The weight of a file's size taken from phase 3's score.
    pub order_size: f32,
    /// Phase 3's cut, in standard deviations across the files phase 2 kept.
    pub order_tau: f32,
    /// Tokens the files range places.
    pub budget: usize,
    /// Phase 1's best this many files, placed before phase 3's order.
    pub lock_reserve: usize,
    /// Phase 1's exact value's weight beside the lock (`super::exact`).
    pub exact_weight: f64,
}

impl Dials {
    /// The settings production selection runs under.
    pub fn production() -> Self {
        Dials {
            shortlist: SHORTLIST,
            reverse_temp: REVERSE_TEMP,
            reverse_layers: REVERSE_LAYERS.to_vec(),
            cut_tau: CUT_TAU,
            cut_prior: CUT_PRIOR,
            cut_spares: CUT_SPARES,
            order_prior: ORDER_PRIOR,
            order_size: ORDER_SIZE,
            order_tau: ORDER_TAU,
            budget: BUDGET,
            lock_reserve: LOCK_RESERVE,
            exact_weight: EXACT_WEIGHT,
        }
    }
}

impl Default for Dials {
    fn default() -> Self {
        Self::production()
    }
}
