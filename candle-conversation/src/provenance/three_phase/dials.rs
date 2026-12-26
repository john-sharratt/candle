//! The settings the three phases are computed under
//! (`docs/provenance_selection_v2.md` §9.10): every number the host chooses
//! after phase 1's and phase 2's launches, so a request, a sweep or the
//! production path differ in this value alone. Phase 3 reads only the files
//! the cut under these dials keeps (`place::phase3_files`), so one probe's
//! data serves any setting of the dials past the cut, and a sweep of the
//! shortlist, the cut or the reserve probes again under each.

use super::exact::EXACT_WEIGHT;
use super::formulas::{
    BUDGET, CUT_PRIOR, CUT_SPARES, CUT_TAU, FORWARD_LAYERS, FORWARD_TEMP, FORWARD_TOP,
    LOCK_RESERVE, ORDER_PRIOR, ORDER_SIZE, REVERSE_LAYERS, REVERSE_TEMP, SHORTLIST,
};
use super::readings::Agg;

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
    /// Phase 3's temperature, an index into the summaries' temperatures.
    pub forward_temp: usize,
    /// The signed layers phase 3 reads; only those the card holds K pages of
    /// carry data.
    pub forward_layers: Vec<usize>,
    /// How phase 3 makes a file's per-query-token values one.
    pub forward_agg: Agg,
    /// Phase 2's cut score's weight beside the forward score in phase 3's
    /// order.
    pub order_prior: f32,
    /// The weight of a file's size taken from phase 3's order.
    pub order_size: f32,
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
            forward_temp: FORWARD_TEMP,
            forward_layers: FORWARD_LAYERS.to_vec(),
            forward_agg: match FORWARD_TOP {
                0 => Agg::Mean,
                k => Agg::Top(k),
            },
            order_prior: ORDER_PRIOR,
            order_size: ORDER_SIZE,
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
