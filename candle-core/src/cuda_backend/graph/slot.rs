//! The executables kept for one segment topology (`library`).
//!
//! Every recapture offered here has the same node kinds in the same order; they
//! differ in kernel variants, grids, addresses and scalars. **A topology keeps
//! one executable, and every shape folds into it**: a decode step, a verify
//! block of each length an adaptive draft depth produces, a prefill at the
//! prompt's own row count. The driver rewrites what moved — arguments alone
//! when the shape is the one the executable last held, grids and functions
//! too when it is not — and the two cost the same: in a Qwen4-35B decode
//! profile on the RTX 3090, ~200-launch segments folded in 132 µs at their
//! executable's shape and 122 µs at another, against 3.8–74 ms to instantiate
//! one. So a new shape is never a reason for a new executable; executables
//! kept per shape were what the library's budget filled with.
//!
//! A second executable is instantiated beside the first only when the driver
//! refuses every one the slot holds — something it will not rewrite differs
//! (a dependency edge, a node attribute, a function's context), or the
//! topology key collided ([`Refusal`]).

use super::exec::{divergence, explaining, Audited, GraphExec, Template};
use super::ComputeStream;
use crate::Result;

/// How a recapture reached its executable.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Folded {
    /// Into an executable last at its shape: arguments rewritten.
    InPlace,
    /// Into an executable last at another shape: grids and functions
    /// rewritten too.
    Reshaped,
    /// Instantiated afresh and kept.
    Instantiated,
    /// Instantiated for this launch alone: the driver refused every
    /// executable the slot holds, and the library does not admit another.
    Transient,
}

/// Whether a fold may keep what it instantiates.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) enum Admit {
    /// The learn: a recapture no executable takes is instantiated and kept.
    Keep,
    /// Nothing new is kept: a recapture no executable takes runs once.
    Never,
}

#[derive(Default)]
pub(super) struct ExecSlot {
    /// Most recently used first.
    execs: Vec<GraphExec>,
}

impl ExecSlot {
    /// Fold `template` into an executable of the slot, whatever its shape:
    /// the one last at this shape first, then the rest most recently used
    /// first. Only when the driver refuses every one is it instantiated — and
    /// kept beside them under [`Admit::Keep`], run once under [`Admit::Never`].
    ///
    /// Returns the executable to launch when it is not kept (`Some`, the
    /// [`Folded::Transient`] case) — otherwise it is [`Self::front`] — how it
    /// got there, and, for an instantiation beside executables the slot
    /// already holds, why none of them would take it ([`Refusal`]) — named only
    /// while the graph's debug log is on, since naming it costs driver calls.
    pub(super) fn fold(
        &mut self,
        template: Template,
        audited: Audited,
        on: &ComputeStream,
        nodes: usize,
        admit: Admit,
    ) -> Result<(Option<GraphExec>, Folded, Option<Refusal>)> {
        let Audited {
            shape, topology, ..
        } = audited;
        let same = self.execs.iter().position(|e| e.shape() == shape);
        let offered = same
            .into_iter()
            .chain((0..self.execs.len()).filter(|&i| Some(i) != same));
        let mut outcome = None;
        for i in offered {
            let how = if self.execs[i].shape() == shape {
                Folded::InPlace
            } else {
                Folded::Reshaped
            };
            if self.execs[i].try_fold(&template, on, nodes, shape)? {
                outcome = Some((i, how));
                break;
            }
        }
        let mut refusal = None;
        let folded = match outcome {
            Some((i, how)) => {
                let exec = self.execs.remove(i);
                self.execs.insert(0, exec);
                how
            }
            None => {
                if explaining() {
                    refusal = self.execs.first().map(|last| Refusal {
                        kept_nodes: self.execs.iter().map(GraphExec::node_count).collect(),
                        divergence: divergence(&topology, last.topology()),
                    });
                }
                let exec = GraphExec::instantiate_audited(template, on, nodes, shape, topology)?;
                if admit != Admit::Keep {
                    return Ok((Some(exec), Folded::Transient, refusal));
                }
                self.execs.insert(0, exec);
                Folded::Instantiated
            }
        };
        Ok((None, folded, refusal))
    }

    /// The executable the last kept fold put first.
    pub(super) fn front(&self) -> Option<&GraphExec> {
        self.execs.first()
    }

    /// Its executables, most recently used first.
    pub(super) fn execs(&self) -> &[GraphExec] {
        &self.execs
    }

    /// Remove the executable at the front — the one the last kept fold put
    /// there.
    pub(super) fn remove_front(&mut self) -> Option<GraphExec> {
        (!self.execs.is_empty()).then(|| self.execs.remove(0))
    }

    /// Executables kept, and their nodes.
    pub(super) fn held(&self) -> (usize, usize) {
        (
            self.execs.len(),
            self.execs.iter().map(GraphExec::node_count).sum(),
        )
    }
}

/// Why a recapture was instantiated beside the executables its topology held.
///
/// Every executable here has the recapture's node kinds in its order, so the
/// driver refusing all of them says something it will not rewrite differs — a
/// dependency edge, a node attribute, a function's context — or that the
/// topology key collided.
pub(super) struct Refusal {
    /// The node counts of the executables offered the fold, most recent first.
    pub(super) kept_nodes: Vec<usize>,
    /// Where the recapture first departs from the most recently used of them,
    /// or `None` when every node agrees — the driver refused the dependency
    /// edges or a node's attributes rather than the kernels.
    pub(super) divergence: Option<String>,
}
