//! A grammar a turn begins inside, with the values its calls are held to
//! (`docs/stencil_tree.md` §9.2.2).
//!
//! A turn armed by a trigger takes its registry's held values as the walk
//! starts. A turn that begins inside a grammar is armed before anything is
//! sampled, with no trigger to hand it any, so it carries its own.

use std::sync::Arc;

use super::driver::StencilDriver;
use super::first_call::FirstCall;
use super::held_values::HeldValues;
use super::tree::StencilTree;

/// A grammar a turn begins inside, and what its calls are held to.
#[derive(Debug, Clone)]
pub struct TurnGrammar {
    pub tree: Arc<StencilTree>,
    /// `None` holds nothing: every value span keeps its own rule.
    pub held: Option<Arc<HeldValues>>,
    /// The tool the first call has to be once the turn has thought for long;
    /// `None` leaves it free.
    pub first_call: Option<FirstCall>,
}

impl TurnGrammar {
    /// `tree`, holding nothing.
    pub fn of(tree: Arc<StencilTree>) -> TurnGrammar {
        TurnGrammar {
            tree,
            held: None,
            first_call: None,
        }
    }

    /// The same grammar, its first call held by `first_call`.
    pub fn opening_on(self, first_call: FirstCall) -> TurnGrammar {
        TurnGrammar {
            first_call: Some(first_call),
            ..self
        }
    }

    /// The same grammar, its calls held to `held`.
    pub fn holding(self, held: Arc<HeldValues>) -> TurnGrammar {
        TurnGrammar {
            held: Some(held),
            ..self
        }
    }

    /// A driver at the grammar's start, holding its values: the one every
    /// walk of it begins with.
    pub fn driver(&self) -> StencilDriver {
        let mut driver = StencilDriver::new(Arc::clone(&self.tree));
        if let Some(held) = &self.held {
            driver.hold_values(Arc::clone(held));
        }
        if let Some(first_call) = &self.first_call {
            driver.first_call(first_call.clone());
        }
        driver
    }
}
