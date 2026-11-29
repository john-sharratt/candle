//! Which GDN state a move hands from one sequence to another (the models'
//! `move_recurrent`): the store the source holds, or the snapshot staged back
//! for it when its store was parked.
//!
//! A sequence whose store was parked and then staged back holds its state as a
//! snapshot, not as a store — the shape a checkpointed turn's parent is in when
//! the turn resumes onto a new view. Read only as "no store", a move took it for
//! a sequence that never ran a wave and handed over nothing: not the
//! recurrence, and, on a model that moves the rest of the carried state beside
//! it, not the QSA index, PLE history or seeds either, so the view decoded with
//! no index over the context it borrowed whole.

use std::collections::HashMap;

/// What moved to the destination, and what the move took out of its way.
#[derive(Debug, PartialEq)]
pub(crate) enum Moved<S, T> {
    /// The source's store; the destination's previous store, displaced.
    Store { displaced: Option<S> },
    /// The source's staged snapshot; the destination's previous store,
    /// displaced, and its previous snapshot, stale.
    Staged {
        displaced: Option<S>,
        stale: Option<T>,
    },
}

/// Move `from`'s GDN state to `to` in `stores` and `staged`: its store if it
/// holds one, otherwise the snapshot staged for it. `None` — nothing changed —
/// when it holds neither.
pub(crate) fn move_gdn<S, T>(
    stores: &mut HashMap<usize, S>,
    staged: &mut HashMap<usize, T>,
    from: usize,
    to: usize,
) -> Option<Moved<S, T>> {
    if let Some(store) = stores.remove(&from) {
        return Some(Moved::Store {
            displaced: stores.insert(to, store),
        });
    }
    let snapshot = staged.remove(&from)?;
    Some(Moved::Staged {
        displaced: stores.remove(&to),
        stale: staged.insert(to, snapshot),
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    type Maps = (HashMap<usize, &'static str>, HashMap<usize, &'static str>);

    fn maps(stores: &[(usize, &'static str)], staged: &[(usize, &'static str)]) -> Maps {
        (
            stores.iter().copied().collect(),
            staged.iter().copied().collect(),
        )
    }

    /// **A store moves**, displacing the destination's.
    #[test]
    fn a_store_moves() {
        let (mut stores, mut staged) = maps(&[(1, "view"), (2, "old")], &[]);
        assert_eq!(
            move_gdn(&mut stores, &mut staged, 1, 2),
            Some(Moved::Store {
                displaced: Some("old")
            })
        );
        assert_eq!(stores, HashMap::from([(2, "view")]));
    }

    /// **A staged snapshot moves when the source holds no store** — a
    /// checkpointed turn's parent resuming onto its view — taking the
    /// destination's store and snapshot out of its way.
    #[test]
    fn a_staged_snapshot_moves_when_there_is_no_store() {
        let (mut stores, mut staged) = maps(&[(2, "pristine")], &[(1, "parked"), (2, "stale")]);
        assert_eq!(
            move_gdn(&mut stores, &mut staged, 1, 2),
            Some(Moved::Staged {
                displaced: Some("pristine"),
                stale: Some("stale"),
            })
        );
        assert!(stores.is_empty());
        assert_eq!(staged, HashMap::from([(2, "parked")]));
    }

    /// **Nothing moves from a sequence that holds neither**, and the
    /// destination keeps what it had.
    #[test]
    fn nothing_moves_from_a_sequence_with_neither() {
        let (mut stores, mut staged) = maps(&[(2, "kept")], &[(2, "kept too")]);
        assert_eq!(move_gdn(&mut stores, &mut staged, 1, 2), None);
        assert_eq!(stores, HashMap::from([(2, "kept")]));
        assert_eq!(staged, HashMap::from([(2, "kept too")]));
    }
}
