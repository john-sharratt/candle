//! One draw's first-KV-layer K, as the run-off compares it: each corrected
//! section's stored rows — as its residence holds them, what every slot that
//! places it is given — beside the reference rows a pass over the whole
//! prompt writes ([`DrawRows::rebase`]; the fresh slot's until then), with
//! where the section starts in the prompt's tokens and the stored context a
//! learned map may read.

/// Rows of a placed section's end whose mean is the context the next
/// section's learned map reads.
pub const TAIL_ROWS: usize = 64;

/// A placed section of the prompt, as the run-off is handed it.
#[derive(Debug, Clone, PartialEq)]
pub struct PlacedRows {
    /// Its first token's index in the prompt's tokens.
    pub start: usize,
    /// Its rows in the prompt.
    pub rows: usize,
    /// Whether it is corrected: every placed section but the first.
    pub corrected: bool,
    /// Its stored K, per head `[row·d]`, at least `rows` rows.
    pub stored: Vec<Vec<f32>>,
}

/// One corrected section's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct SectionRows {
    pub start: usize,
    pub rows: usize,
    /// Per head, `rows × d`: as stored.
    pub stored: Vec<Vec<f32>>,
    /// Per head, `rows × d`: the reference — as the prompt's whole pass writes
    /// them once rebased, as the fresh slot holds them before.
    pub fresh: Vec<Vec<f32>>,
    /// Per head: the mean of the last [`TAIL_ROWS`] stored rows of the placed
    /// section before this one.
    pub prev_tail: Vec<Vec<f32>>,
    /// Per head: the mean of this section's own stored rows.
    pub own: Vec<Vec<f32>>,
}

/// A draw's corrected sections, in prompt order.
#[derive(Debug, Clone, PartialEq)]
pub struct DrawRows {
    pub n_kv_head: usize,
    pub head_dim: usize,
    /// Whether each of a head's dims never rotates.
    pub flat: Vec<bool>,
    /// The prompt's tokens, holes taking none.
    pub prompt: Vec<u32>,
    pub sections: Vec<SectionRows>,
}

/// The mean of the last `tail` rows of `rows` (`[row·d]`), or of all of them
/// when there are fewer.
pub fn tail_mean(rows: &[f32], d: usize, tail: usize) -> Vec<f32> {
    let n = rows.len() / d.max(1);
    let from = n.saturating_sub(tail);
    let mut mean = vec![0.0f64; d];
    for row in rows[from * d..n * d].chunks_exact(d) {
        for (m, x) in mean.iter_mut().zip(row) {
            *m += f64::from(*x);
        }
    }
    let k = (n - from).max(1) as f64;
    mean.into_iter().map(|m| (m / k) as f32).collect()
}

impl DrawRows {
    /// The run-off's rows of a draw: `placed` every placed section in prompt
    /// order, `fresh` the corrected ones' fresh rows per head, concatenated
    /// in the same order.
    pub fn new(
        n_kv_head: usize,
        head_dim: usize,
        flat: Vec<bool>,
        prompt: Vec<u32>,
        placed: Vec<PlacedRows>,
        fresh: &[Vec<f32>],
    ) -> anyhow::Result<Self> {
        let d = head_dim;
        anyhow::ensure!(fresh.len() == n_kv_head, "{} fresh heads", fresh.len());
        let mut sections = Vec::new();
        let mut at = 0usize;
        for (i, p) in placed.iter().enumerate() {
            anyhow::ensure!(
                p.stored.len() == n_kv_head && p.stored.iter().all(|h| h.len() >= p.rows * d),
                "placed section {i} stores fewer than its {} rows",
                p.rows
            );
            anyhow::ensure!(
                p.start + p.rows <= prompt.len(),
                "placed section {i} ends past the prompt's {} tokens",
                prompt.len()
            );
            if !p.corrected {
                continue;
            }
            let prev = i
                .checked_sub(1)
                .map(|j| &placed[j])
                .ok_or_else(|| anyhow::anyhow!("a corrected section opens the prompt"))?;
            let take = |rows: &[f32], from: usize| rows[from * d..(from + p.rows) * d].to_vec();
            let stored: Vec<Vec<f32>> = p.stored.iter().map(|h| take(h, 0)).collect();
            let fresh_rows: Vec<Vec<f32>> = fresh
                .iter()
                .map(|h| {
                    h.get(at * d..(at + p.rows) * d)
                        .map(<[f32]>::to_vec)
                        .ok_or_else(|| anyhow::anyhow!("the fresh rows end before section {i}'s"))
                })
                .collect::<anyhow::Result<_>>()?;
            at += p.rows;
            sections.push(SectionRows {
                start: p.start,
                rows: p.rows,
                prev_tail: prev
                    .stored
                    .iter()
                    .map(|h| tail_mean(&h[..prev.rows * d], d, TAIL_ROWS))
                    .collect(),
                own: stored.iter().map(|h| tail_mean(h, d, usize::MAX)).collect(),
                stored,
                fresh: fresh_rows,
            });
        }
        anyhow::ensure!(
            fresh.iter().all(|h| h.len() == at * d),
            "{} fresh rows for {at} corrected rows",
            fresh.first().map_or(0, |h| h.len() / d.max(1))
        );
        Ok(Self {
            n_kv_head,
            head_dim,
            flat,
            prompt,
            sections,
        })
    }

    /// Take `reference` (per section, per head `[row·d]`) as the rows every
    /// arm is scored against and the learned map is fitted to, in place of
    /// the ones held: those, per section, per head.
    pub fn rebase(&mut self, reference: Vec<Vec<Vec<f32>>>) -> anyhow::Result<Vec<Vec<Vec<f32>>>> {
        anyhow::ensure!(
            reference.len() == self.sections.len()
                && reference.iter().zip(&self.sections).all(|(r, s)| {
                    r.len() == self.n_kv_head && r.iter().all(|h| h.len() == s.rows * self.head_dim)
                }),
            "a reference that does not cover the draw's corrected rows"
        );
        Ok(self
            .sections
            .iter_mut()
            .zip(reference)
            .map(|(s, r)| std::mem::replace(&mut s.fresh, r))
            .collect())
    }

    /// Corrected rows over every section.
    pub fn rows(&self) -> usize {
        self.sections.iter().map(|s| s.rows).sum()
    }

    /// Rows per head over every corrected section, concatenated in order
    /// (`[row·d]`), cut into the sections: per section, per head.
    pub fn split(&self, rows: &[Vec<f32>]) -> anyhow::Result<Vec<Vec<Vec<f32>>>> {
        let d = self.head_dim;
        anyhow::ensure!(
            rows.len() == self.n_kv_head && rows.iter().all(|h| h.len() == self.rows() * d),
            "rows of {} heads do not cover {} corrected rows",
            rows.len(),
            self.rows()
        );
        let mut at = 0;
        Ok(self
            .sections
            .iter()
            .map(|s| {
                let out = rows
                    .iter()
                    .map(|h| h[at * d..(at + s.rows) * d].to_vec())
                    .collect();
                at += s.rows;
                out
            })
            .collect())
    }
}

/// How far `a` is from `b` in the dims `flat` marks, over every section and
/// head (per section, per head `[row·d]`): `√(Σ|a − b|² / Σ|b|²)`.
pub fn relative_gap(a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>], flat: &[bool], d: usize) -> f64 {
    let (mut gap, mut norm) = (0.0f64, 0.0f64);
    for (sa, sb) in a.iter().zip(b) {
        for (ha, hb) in sa.iter().zip(sb) {
            for (i, (x, y)) in ha.iter().zip(hb).enumerate() {
                if flat[i % d] {
                    let (x, y) = (f64::from(*x), f64::from(*y));
                    gap += (x - y) * (x - y);
                    norm += y * y;
                }
            }
        }
    }
    if norm > 0.0 {
        (gap / norm).sqrt()
    } else {
        0.0
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The tail mean is over the last rows, or all when fewer**: rows
    /// (1, 2), (3, 4), (5, 6); the last two average (4, 5), all three (3, 4).
    #[test]
    fn the_tail_mean_is_over_the_last_rows() {
        let rows = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        assert_eq!(tail_mean(&rows, 2, 2), vec![4.0, 5.0]);
        assert_eq!(tail_mean(&rows, 2, 10), vec![3.0, 4.0]);
    }

    fn placed(start: usize, rows: usize, corrected: bool, base: f32) -> PlacedRows {
        // One head of dim 1, stored row r = base + r, one row more than placed.
        PlacedRows {
            start,
            rows,
            corrected,
            stored: vec![(0..=rows).map(|r| base + r as f32).collect()],
        }
    }

    /// **Each corrected section takes its rows, its fresh rows in order, and
    /// the stored tail of the placed section before it**; the first section
    /// is context alone, a stored row past the placed ones is dropped.
    #[test]
    fn each_corrected_section_takes_its_rows_and_context() {
        let draw = DrawRows::new(
            1,
            1,
            vec![true],
            (0..9).collect(),
            vec![
                placed(0, 2, false, 10.0),
                placed(3, 3, true, 20.0),
                placed(7, 2, true, 30.0),
            ],
            &[vec![1.0, 2.0, 3.0, 4.0, 5.0]],
        )
        .unwrap();
        assert_eq!(draw.rows(), 5);
        let a = &draw.sections[0];
        assert_eq!((a.start, a.rows), (3, 3));
        assert_eq!(a.stored, vec![vec![20.0, 21.0, 22.0]]);
        assert_eq!(a.fresh, vec![vec![1.0, 2.0, 3.0]]);
        assert_eq!(a.prev_tail, vec![vec![10.5]]);
        assert_eq!(a.own, vec![vec![21.0]]);
        let b = &draw.sections[1];
        assert_eq!(b.fresh, vec![vec![4.0, 5.0]]);
        assert_eq!(b.prev_tail, vec![vec![21.0]]);
    }

    /// **Concatenated rows are cut into the sections**, and a gap is measured
    /// in the flat dims alone: a is (3, 0) against b's (0, 4) in dims (rotary,
    /// flat) → √(16 / 16) = 1; the rotary dim is not counted.
    #[test]
    fn rows_are_cut_into_sections_and_gaps_measured_flat() {
        let draw = DrawRows::new(
            1,
            1,
            vec![true],
            (0..9).collect(),
            vec![
                placed(0, 2, false, 10.0),
                placed(3, 3, true, 20.0),
                placed(7, 2, true, 30.0),
            ],
            &[vec![1.0, 2.0, 3.0, 4.0, 5.0]],
        )
        .unwrap();
        let cut = draw.split(&[vec![1.0, 2.0, 3.0, 4.0, 5.0]]).unwrap();
        assert_eq!(cut, vec![vec![vec![1.0, 2.0, 3.0]], vec![vec![4.0, 5.0]]]);
        assert!(draw.split(&[vec![1.0; 4]]).is_err());
        // A reference rebases the fresh rows and hands the old ones back.
        let mut draw = draw;
        let old = draw
            .rebase(vec![vec![vec![7.0, 8.0, 9.0]], vec![vec![6.0, 5.0]]])
            .unwrap();
        assert_eq!(old, cut);
        assert_eq!(draw.sections[1].fresh, vec![vec![6.0, 5.0]]);
        assert!(draw.rebase(vec![vec![vec![0.0]]]).is_err());
        let a = vec![vec![vec![3.0, 0.0]]];
        let b = vec![vec![vec![0.0, 4.0]]];
        assert_eq!(relative_gap(&a, &b, &[false, true], 2), 1.0);
        assert_eq!(relative_gap(&b, &b, &[false, true], 2), 0.0);
    }

    /// **Fresh rows that do not match the corrected rows are refused**, as is
    /// a section past the prompt or one that opens it corrected.
    #[test]
    fn mismatched_rows_are_refused() {
        let two = || vec![placed(0, 2, false, 0.0), placed(2, 2, true, 0.0)];
        let prompt: Vec<u32> = (0..4).collect();
        assert!(DrawRows::new(1, 1, vec![true], prompt.clone(), two(), &[vec![0.0; 3]]).is_err());
        assert!(DrawRows::new(
            1,
            1,
            vec![true],
            prompt[..3].to_vec(),
            two(),
            &[vec![0.0; 2]]
        )
        .is_err());
        assert!(DrawRows::new(
            1,
            1,
            vec![true],
            prompt,
            vec![placed(0, 2, true, 0.0)],
            &[vec![0.0; 2]]
        )
        .is_err());
    }
}
