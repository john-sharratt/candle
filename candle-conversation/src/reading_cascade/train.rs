//! Training a cascaded matmul draw by draw (`docs/kv_placed_unmask.md` §11,
//! §12): what the run-off, its offline sweep and zend's reading calibration
//! all fit with.
//!
//! Draws arrive one at a time, each fitted on or held apart to choose the
//! ridge. The first [`BASIS_DRAWS`] fitted-on draws are kept until the
//! context basis is fitted on their sections; every draw is summed into the
//! sums of its set; [`CascadeTrainer::finish`] chooses the ridge on the held
//! set, solves on both, and says how much of the held set's error the map
//! removes.

use candle::Device;

use super::cascade::{
    choose_cascade_lambda, reference_contexts, CascadeBasis, CascadeConfig, CascadeFit, CascadeMap,
    StageRows,
};
use super::collect::SealedRows;

/// Fitted-on draws the context basis is fitted on before any is summed.
pub const BASIS_DRAWS: usize = 6;

/// The ridges the held draws choose among.
pub const RIDGES: [f64; 3] = [3e-3, 1e-2, 3e-2];

/// A trained map: the share of the held draws' error it removed, read with
/// the reference's rows, and the rows it was fitted on.
#[derive(Debug, Clone, PartialEq)]
pub struct Trained {
    pub map: CascadeMap,
    pub held_share: f64,
    pub rows: u64,
}

/// A draw kept for the basis: whether it is fitted on, its rows, and a
/// first stage's rows of it.
type Kept = (bool, SealedRows, Option<StageRows>);

/// A cascade being trained, draw by draw.
pub struct CascadeTrainer {
    cfg: CascadeConfig,
    stride: usize,
    /// The first stage a second stage reads.
    first: Option<CascadeMap>,
    kept: Vec<Kept>,
    sums: Option<(CascadeFit, CascadeFit)>,
}

impl CascadeTrainer {
    /// A trainer of `cfg`, summing every `stride`-th row of a fitted-on draw
    /// (a held draw whole: it scores the ridges). With
    /// [`CascadeConfig::own_corrected`], `first` is the stage it is stacked
    /// on.
    pub fn new(
        cfg: CascadeConfig,
        stride: usize,
        first: Option<CascadeMap>,
    ) -> anyhow::Result<Self> {
        anyhow::ensure!(
            cfg.own_corrected == first.is_some(),
            "a second stage needs its first, and only a second stage reads one"
        );
        Ok(Self {
            cfg,
            stride,
            first,
            kept: Vec::new(),
            sums: None,
        })
    }

    /// The first stage's rows of `rows`, when this is a second stage.
    fn first_rows(&self, rows: &SealedRows) -> anyhow::Result<Option<StageRows>> {
        self.first
            .as_ref()
            .map(|m| m.predict(&rows.draw, Some(&rows.aux), None, &Device::Cpu))
            .transpose()
    }

    /// Fit the basis on the kept draws and sum them.
    fn open(&mut self) -> anyhow::Result<()> {
        let kept = std::mem::take(&mut self.kept);
        let shape = &kept
            .first()
            .ok_or_else(|| anyhow::anyhow!("no fitted-on draw for the basis"))?
            .1
            .draw;
        let (h, d, flat) = (shape.n_kv_head, shape.head_dim, shape.flat.clone());
        let mut vectors = Vec::new();
        for (fitted_on, rows, own) in &kept {
            if *fitted_on {
                vectors.extend(reference_contexts(&self.cfg, &rows.draw, own.as_ref())?);
            }
        }
        let basis = CascadeBasis::fit(&vectors, h, self.cfg.rank)?;
        let mut on = CascadeFit::new(self.cfg.clone(), basis.clone(), h, d, &flat);
        let mut held = CascadeFit::new(self.cfg.clone(), basis, h, d, &flat);
        for (fitted_on, rows, own) in &kept {
            let (into, stride) = if *fitted_on {
                (&mut on, self.stride)
            } else {
                (&mut held, 1)
            };
            into.add(&rows.draw, Some(&rows.aux), own.as_ref(), stride)?;
        }
        self.sums = Some((on, held));
        Ok(())
    }

    /// Add a draw, fitted on or held to choose the ridge.
    pub fn add(&mut self, fitted_on: bool, rows: SealedRows) -> anyhow::Result<()> {
        let own = self.first_rows(&rows)?;
        match self.sums.as_mut() {
            Some((on, held)) => {
                let (into, stride) = if fitted_on {
                    (on, self.stride)
                } else {
                    (held, 1)
                };
                into.add(&rows.draw, Some(&rows.aux), own.as_ref(), stride)
            }
            None => {
                self.kept.push((fitted_on, rows, own));
                if self.kept.iter().filter(|(f, ..)| *f).count() >= BASIS_DRAWS {
                    self.open()?;
                }
                Ok(())
            }
        }
    }

    /// The map: the ridge of `ridges` the held draws favour, solved on every
    /// draw added.
    pub fn finish(mut self, ridges: &[f64]) -> anyhow::Result<Trained> {
        if self.sums.is_none() {
            self.open()?;
        }
        let (mut on, held) = self
            .sums
            .take()
            .ok_or_else(|| anyhow::anyhow!("no draw was added"))?;
        anyhow::ensure!(held.rows() > 0, "no held draw to choose the ridge");
        let (lambda, held_share) = choose_cascade_lambda(&on, &held, ridges)?;
        let rows = on.rows();
        on.merge(&held)?;
        Ok(Trained {
            map: on.solve(lambda)?,
            held_share,
            rows,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::reading_adapter::runoff::collect::SectionAux;
    use crate::reading_adapter::runoff::draw_rows::{DrawRows, SectionRows};

    /// A draw of one head of dim 1, flat: `n` sections of 20 rows whose
    /// reference is the stored row `x` plus `0.1·x·P`, `P` the mean reference
    /// row of the section before (`t0` for the first).
    fn rows(t0: f32, n: usize) -> SealedRows {
        let mut sections = Vec::new();
        let mut prev = t0;
        for i in 0..n {
            let stored: Vec<f32> = (0..20).map(|r| 1.0 + ((r * 7 + i) % 5) as f32).collect();
            let fresh: Vec<f32> = stored.iter().map(|x| x + 0.1 * x * prev).collect();
            prev = fresh.iter().sum::<f32>() / 20.0;
            sections.push(SectionRows {
                start: i * 20,
                rows: 20,
                stored: vec![stored],
                fresh: vec![fresh],
                prev_tail: vec![vec![t0]],
                own: vec![vec![0.0]],
            });
        }
        let aux = sections
            .iter()
            .map(|s| SectionAux {
                v0: s.stored.clone(),
                k1: s.stored.clone(),
            })
            .collect();
        SealedRows {
            draw: DrawRows {
                n_kv_head: 1,
                head_dim: 1,
                flat: vec![true],
                prompt: Vec::new(),
                sections,
            },
            aux,
            ranges: Vec::new(),
            pass_tokens: 0,
            pass_ms: 0,
        }
    }

    /// **A trainer fits on the draws it is given and chooses on the held
    /// ones**: six fitted-on draws open the basis, a seventh joins after it,
    /// two held draws choose the ridge, and the map reads a draw it never saw.
    #[test]
    fn a_trainer_fits_and_chooses_on_its_draws() {
        let cfg = CascadeConfig {
            rank: 4,
            ..CascadeConfig::v1()
        };
        let mut t = CascadeTrainer::new(cfg, 1, None).unwrap();
        for (i, t0) in [0.5, -1.0, 2.0, 1.0, -0.3, 1.7, 0.9].iter().enumerate() {
            t.add(true, rows(*t0, 4)).unwrap();
            // The basis waits for the sixth fitted-on draw.
            assert_eq!(t.sums.is_some(), i >= 5);
        }
        t.add(false, rows(1.1, 4)).unwrap();
        t.add(false, rows(-0.6, 4)).unwrap();
        let trained = t.finish(&[1e-6]).unwrap();
        assert_eq!(trained.rows, 7 * 4 * 20);
        assert!(trained.held_share > 0.999, "{}", trained.held_share);
        let held = rows(1.3, 3);
        let got = trained
            .map
            .predict(&held.draw, None, None, &Device::Cpu)
            .unwrap();
        for (g, s) in got.iter().zip(&held.draw.sections) {
            for (a, b) in g[0].iter().zip(&s.fresh[0]) {
                assert!((a - b).abs() < 1e-2, "{a} {b}");
            }
        }
    }

    /// **A trainer with no held draw, or a second stage with no first, is
    /// refused.**
    #[test]
    fn a_trainer_without_what_it_needs_is_refused() {
        let mut t = CascadeTrainer::new(CascadeConfig::v1(), 1, None).unwrap();
        t.add(true, rows(0.5, 2)).unwrap();
        assert!(t.finish(&RIDGES).is_err());
        let second = CascadeConfig {
            own_corrected: true,
            ..CascadeConfig::v1()
        };
        assert!(CascadeTrainer::new(second, 1, None).is_err());
    }
}
