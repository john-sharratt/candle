//! The inputs a form of the adapter may read, as blocks of one feature row
//! per placed token (`docs/kv_reading_adapter.md` §5.3).
//!
//! Every form the lab compares is a set of these blocks, regressed onto the
//! token's displacement `y = v_fresh − v_sealed`:
//!
//! - `V`: the token's sealed V — the linear map.
//! - `One`: a constant — the shared shift.
//! - `Class`: a one-hot of the token's class — a shift per class.
//! - `Core`: the class one-hot times `A·v`, `A` the linear fit's rank-`r`
//!   input projection — one matrix whose argument is the class, `B·D_c·A`.
//! - `CtxAll`, `CtxLocal`: what precedes the token's section in the reading
//!   slot ([`SectionContext`](super::super::context::SectionContext)).
//! - `Rf`: random ReLU features of `v` — a nonlinear map's capacity, which no
//!   per-row epilogue can apply; a measure, not a candidate.
//!
//! A token's class is read by a [`Scheme`] from its section's ordinal band
//! among the corrected sections, its offset band in the section, and whether
//! the section is a knowledge-base member — all three, or some of them, so
//! the lab can see which carry the gain.

use candle::{Device, Tensor};

use super::super::breakdown::RowPlace;

/// Ordinal bands: the 2nd placed section, the 3rd, the 4th–5th, the 6th–9th,
/// and later (ordinals count the corrected sections from 0).
const ORDINAL_EDGES: [usize; 5] = [0, 1, 2, 4, 8];
/// Offset bands: a section's first rows, its next, its body.
const OFFSET_EDGES: [usize; 3] = [0, 8, 32];
/// The kind a knowledge-base member carries.
const MEMBER: &str = "section";

/// The classes of the full scheme.
pub const CLASSES: usize = ORDINAL_EDGES.len() * OFFSET_EDGES.len() * 2;

fn band(n: usize, edges: &[usize]) -> usize {
    edges.iter().rposition(|&e| e <= n).unwrap_or(0)
}

/// Which of a token's places its class reads.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Ordinal band × offset band × membership.
    Full,
    Offset,
    Ordinal,
    OffsetMember,
    OffsetOrdinal,
}

impl Scheme {
    pub const ALL: [Scheme; 5] = [
        Scheme::Full,
        Scheme::Offset,
        Scheme::Ordinal,
        Scheme::OffsetMember,
        Scheme::OffsetOrdinal,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Scheme::Full => "full",
            Scheme::Offset => "offset",
            Scheme::Ordinal => "ordinal",
            Scheme::OffsetMember => "offset_member",
            Scheme::OffsetOrdinal => "offset_ordinal",
        }
    }

    pub fn parse(name: &str) -> anyhow::Result<Self> {
        Self::ALL
            .into_iter()
            .find(|s| s.name() == name)
            .ok_or_else(|| anyhow::anyhow!("no class scheme {name:?}"))
    }

    /// How many classes it has.
    pub fn count(self) -> usize {
        let (ord, off) = (ORDINAL_EDGES.len(), OFFSET_EDGES.len());
        match self {
            Scheme::Full => CLASSES,
            Scheme::Offset => off,
            Scheme::Ordinal => ord,
            Scheme::OffsetMember => off * 2,
            Scheme::OffsetOrdinal => off * ord,
        }
    }

    /// `place`'s class, in `0..self.count()`.
    pub fn class_of(self, place: &RowPlace) -> usize {
        let ordinal = band(place.ordinal, &ORDINAL_EDGES);
        let offset = band(place.offset, &OFFSET_EDGES);
        let member = usize::from(place.kind == MEMBER);
        match self {
            Scheme::Full => (ordinal * OFFSET_EDGES.len() + offset) * 2 + member,
            Scheme::Offset => offset,
            Scheme::Ordinal => ordinal,
            Scheme::OffsetMember => offset * 2 + member,
            Scheme::OffsetOrdinal => ordinal * OFFSET_EDGES.len() + offset,
        }
    }
}

/// A block of the feature row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Block {
    V,
    One,
    Class,
    Core,
    CtxAll,
    CtxLocal,
    Rf,
}

pub const BLOCKS: [Block; 7] = [
    Block::V,
    Block::One,
    Block::Class,
    Block::Core,
    Block::CtxAll,
    Block::CtxLocal,
    Block::Rf,
];

/// The widths the blocks take, for heads of `d`, a core of rank `r`, `rf`
/// random features and `classes` classes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Widths {
    pub d: usize,
    pub r: usize,
    pub rf: usize,
    pub classes: usize,
}

impl Widths {
    pub fn of(&self, block: Block) -> usize {
        match block {
            Block::V | Block::CtxAll | Block::CtxLocal => self.d,
            Block::One => 1,
            Block::Class => self.classes,
            Block::Core => self.classes * self.r,
            Block::Rf => self.rf,
        }
    }

    /// Where `block` starts in the full row.
    pub fn start(&self, block: Block) -> usize {
        BLOCKS
            .iter()
            .take_while(|&&b| b != block)
            .map(|&b| self.of(b))
            .sum()
    }

    /// The full row's width.
    pub fn total(&self) -> usize {
        BLOCKS.iter().map(|&b| self.of(b)).sum()
    }

    /// The columns of the full row `blocks` take, in order.
    pub fn columns(&self, blocks: &[Block]) -> Vec<usize> {
        blocks
            .iter()
            .flat_map(|&b| {
                let s = self.start(b);
                s..s + self.of(b)
            })
            .collect()
    }
}

/// The fixed parts of the row: the core's projection and the random
/// features' weights.
#[derive(Debug, Clone)]
pub struct Basis {
    pub widths: Widths,
    /// `r × d`, row-major.
    pub a: Vec<f32>,
    /// `rf × d`, row-major.
    pub rf_w: Vec<f32>,
    /// `rf`.
    pub rf_b: Vec<f32>,
}

/// `v` (`n × d`) times `wᵀ` (`w` `k × d`): `n × k`, on the host's GEMM.
fn project(v: &[f32], n: usize, d: usize, w: &[f32], k: usize) -> anyhow::Result<Vec<f32>> {
    if n == 0 || k == 0 {
        return Ok(vec![0.0; n * k]);
    }
    let vt = Tensor::from_slice(v, (n, d), &Device::Cpu)?;
    let wt = Tensor::from_slice(w, (k, d), &Device::Cpu)?;
    Ok(vt.matmul(&wt.t()?)?.flatten_all()?.to_vec1::<f32>()?)
}

/// The full feature rows of `n` tokens: `v` (`n × d`), each token's class,
/// and each token's section context (`ctx_all`, `ctx_local`, `n × d`).
/// `n × total`, row-major.
pub fn rows(
    basis: &Basis,
    v: &[f32],
    classes: &[usize],
    ctx_all: &[f32],
    ctx_local: &[f32],
) -> anyhow::Result<Vec<f32>> {
    let Widths {
        d,
        r,
        rf,
        classes: n_classes,
    } = basis.widths;
    let n = classes.len();
    anyhow::ensure!(
        v.len() == n * d && ctx_all.len() == n * d && ctx_local.len() == n * d,
        "rows of {d} for {n} tokens"
    );
    let av = project(v, n, d, &basis.a, r)?;
    let pre = project(v, n, d, &basis.rf_w, rf)?;
    let p = basis.widths.total();
    let mut out = Vec::with_capacity(n * p);
    for (t, &class) in classes.iter().enumerate() {
        out.extend_from_slice(&v[t * d..(t + 1) * d]);
        out.push(1.0);
        out.extend((0..n_classes).map(|c| if c == class { 1.0 } else { 0.0 }));
        for c in 0..n_classes {
            if c == class {
                out.extend_from_slice(&av[t * r..(t + 1) * r]);
            } else {
                out.extend(std::iter::repeat_n(0.0, r));
            }
        }
        out.extend_from_slice(&ctx_all[t * d..(t + 1) * d]);
        out.extend_from_slice(&ctx_local[t * d..(t + 1) * d]);
        out.extend((0..rf).map(|k| (pre[t * rf + k] + basis.rf_b[k]).max(0.0)));
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn at(offset: usize, ordinal: usize, kind: &str) -> RowPlace {
        RowPlace {
            offset,
            ordinal,
            kind: kind.to_string(),
        }
    }

    /// **The full class is ordinal band, offset band and membership**, each
    /// place its own index.
    #[test]
    fn a_class_is_ordinal_offset_and_membership() {
        let class_of = |p: RowPlace| Scheme::Full.class_of(&p);
        assert_eq!(class_of(at(0, 0, "tools")), 0);
        assert_eq!(class_of(at(0, 0, "section")), 1);
        assert_eq!(class_of(at(8, 0, "tools")), 2);
        assert_eq!(class_of(at(500, 0, "section")), 5);
        assert_eq!(class_of(at(0, 1, "tools")), 6);
        assert_eq!(class_of(at(40, 3, "section")), 2 * 6 + 5);
        assert_eq!(class_of(at(40, 99, "section")), CLASSES - 1);
    }

    /// **A narrower scheme reads only its axes**, within its own count.
    #[test]
    fn a_narrower_scheme_reads_its_axes() {
        let p = at(40, 3, "section");
        assert_eq!(Scheme::Offset.class_of(&p), 2);
        assert_eq!(Scheme::Ordinal.class_of(&p), 2);
        assert_eq!(Scheme::OffsetMember.class_of(&p), 5);
        assert_eq!(Scheme::OffsetOrdinal.class_of(&p), 8);
        for s in Scheme::ALL {
            assert!(
                s.class_of(&at(9000, 99, "section")) < s.count(),
                "{}",
                s.name()
            );
            assert_eq!(Scheme::parse(s.name()).unwrap(), s);
        }
        assert!(Scheme::parse("nothing").is_err());
    }

    /// **Blocks lie end to end**, and a variant's columns are its blocks'.
    #[test]
    fn blocks_lie_end_to_end() {
        let w = Widths {
            d: 2,
            r: 1,
            rf: 3,
            classes: CLASSES,
        };
        assert_eq!(w.start(Block::V), 0);
        assert_eq!(w.start(Block::One), 2);
        assert_eq!(w.start(Block::Class), 3);
        assert_eq!(w.start(Block::Core), 3 + CLASSES);
        assert_eq!(w.start(Block::CtxAll), 3 + 2 * CLASSES);
        assert_eq!(w.total(), 2 + 1 + CLASSES + CLASSES + 2 + 2 + 3);
        assert_eq!(
            w.columns(&[Block::One, Block::CtxLocal]),
            vec![2, 5 + 2 * CLASSES, 6 + 2 * CLASSES]
        );
    }

    /// **Rows follow their tokens**: two tokens, each its own class and
    /// context.
    #[test]
    fn rows_follow_their_tokens() {
        let w = Widths {
            d: 1,
            r: 1,
            rf: 1,
            classes: CLASSES,
        };
        let basis = Basis {
            widths: w,
            a: vec![2.0],
            rf_w: vec![1.0],
            rf_b: vec![0.0],
        };
        let out = rows(&basis, &[1.0, -1.0], &[0, 2], &[5.0, 6.0], &[7.0, 8.0]).unwrap();
        let p = w.total();
        assert_eq!(out.len(), 2 * p);
        let (a, b) = (&out[..p], &out[p..]);
        assert_eq!((a[0], a[1], a[2], a[2 + CLASSES]), (1.0, 1.0, 1.0, 2.0));
        assert_eq!((b[0], b[2 + 2], b[2 + CLASSES + 2]), (-1.0, 1.0, -2.0));
        assert_eq!(&a[p - 3..], &[5.0, 7.0, 1.0]);
        assert_eq!(&b[p - 3..], &[6.0, 8.0, 0.0]);
    }

    /// **A row is its blocks' values**: `A·v` under the token's class alone,
    /// the random features rectified.
    #[test]
    fn a_row_is_its_blocks() {
        let w = Widths {
            d: 2,
            r: 1,
            rf: 2,
            classes: CLASSES,
        };
        let basis = Basis {
            widths: w,
            a: vec![1.0, 1.0],
            rf_w: vec![1.0, 0.0, -1.0, 0.0],
            rf_b: vec![0.0, 0.5],
        };
        let out = rows(&basis, &[2.0, 3.0], &[1], &[7.0, 8.0], &[9.0, 10.0]).unwrap();
        assert_eq!(out.len(), w.total());
        assert_eq!(&out[..3], &[2.0, 3.0, 1.0]);
        let class = &out[3..3 + CLASSES];
        assert_eq!(class.iter().sum::<f32>(), 1.0);
        assert_eq!(class[1], 1.0);
        let core = &out[3 + CLASSES..3 + 2 * CLASSES];
        assert_eq!(core[1], 5.0);
        assert_eq!(core.iter().sum::<f32>(), 5.0);
        let rest = &out[3 + 2 * CLASSES..];
        // ctx_all, ctx_local, relu(2) and relu(-2 + 0.5).
        assert_eq!(rest, &[7.0, 8.0, 9.0, 10.0, 2.0, 0.0]);
    }
}
