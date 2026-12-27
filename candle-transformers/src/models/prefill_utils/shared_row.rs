//! Where a row stands inside a slot that others share.

/// One row: its tokens stand at `[token, token + len)` of the slot, the first
/// read at `position`, which is `token` and the holes before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SharedRow {
    pub token: usize,
    pub position: usize,
    pub len: usize,
}

/// The most tokens one row of a launch has. A row of
/// `PREFILL_KV_STAGE_MIN_Q_LEN` and more has the whole of what it reads staged for it
/// alone, which over one slot is the same context staged again for each such row; and
/// a launch's grid is as deep as its longest row. On the 35B, 8,384 tokens of knots
/// and fences 308,000 deep attend in 626 ms cut at 128 against 729 ms whole.
const ROW_TOKENS: usize = 128;

impl SharedRow {
    /// `rows` as a launch takes them: each cut into rows of at most [`ROW_TOKENS`]
    /// that meet. A row reads every row ahead of it, so the cuts change nothing.
    pub fn cut(rows: &[SharedRow]) -> Vec<SharedRow> {
        rows.iter()
            .flat_map(|r| {
                (0..r.len).step_by(ROW_TOKENS).map(|at| SharedRow {
                    token: r.token + at,
                    position: r.position + at,
                    len: ROW_TOKENS.min(r.len - at),
                })
            })
            .collect()
    }

    pub fn end(&self) -> usize {
        self.token + self.len
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A long row is rows that meet, each at its own position**, and one that fits
    /// is itself.
    #[test]
    fn a_long_row_is_cut_into_rows_that_meet() {
        let row = |token, position, len| SharedRow {
            token,
            position,
            len,
        };
        assert_eq!(
            SharedRow::cut(&[row(5, 105, 128), row(200, 300, 300)]),
            [
                row(5, 105, 128),
                row(200, 300, 128),
                row(328, 428, 128),
                row(456, 556, 44),
            ]
        );
        assert!(SharedRow::cut(&[]).is_empty());
    }
}
