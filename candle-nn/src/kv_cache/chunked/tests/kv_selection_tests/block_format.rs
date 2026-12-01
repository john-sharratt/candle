//! the block formats the tests choose among, in the kernel's scan order.
//!
//! `BlockFormat` names each block format with its bits per element, its
//! quantization round trip (`apply_quant`) and its column in the report
//! tables; `CANDIDATES` orders them most aggressive first, as the CUDA kernel
//! scans them.

use super::*;

/// Format name for display.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[allow(non_camel_case_types)]
pub(super) enum BlockFormat {
    F16,
    BF16,
    Q8_KS,
    Q8_1,
    Q8_0,
    Q4_KS,
    Q4_1,
    Q4_0,
    Q3_1,
    Q3_0,
    Q2_1,
    Q2_A,
    Q2_S,
    Q2_0,
    Q0_M4,
    Q1_S,
    Q0_M2,
    Q0_V,
    Q1_A,
    Q0_X,
    Q0,
}

impl std::fmt::Display for BlockFormat {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::F16 => write!(f, "F16"),
            Self::BF16 => write!(f, "BF16"),
            Self::Q8_KS => write!(f, "Q8_KS"),
            Self::Q8_1 => write!(f, "Q8_1"),
            Self::Q8_0 => write!(f, "Q8_0"),
            Self::Q4_KS => write!(f, "Q4_KS"),
            Self::Q4_1 => write!(f, "Q4_1"),
            Self::Q4_0 => write!(f, "Q4_0"),
            Self::Q3_1 => write!(f, "Q3_1"),
            Self::Q3_0 => write!(f, "Q3_0"),
            Self::Q2_1 => write!(f, "Q2_1"),
            Self::Q2_A => write!(f, "Q2_A"),
            Self::Q2_S => write!(f, "Q2_S"),
            Self::Q2_0 => write!(f, "Q2_0"),
            Self::Q0_M4 => write!(f, "Q0_M4"),
            Self::Q1_S => write!(f, "Q1_S"),
            Self::Q0_M2 => write!(f, "Q0_M2"),
            Self::Q0_V => write!(f, "Q0_V"),
            Self::Q1_A => write!(f, "Q1_A"),
            Self::Q0_X => write!(f, "Q0_X"),
            Self::Q0 => write!(f, "Q0"),
        }
    }
}

impl BlockFormat {
    /// Effective bits per element.
    /// Formats with block scaling carry overhead per 32-element block.
    /// BF16 and F16 encode each element independently — no scale header.
    pub(super) fn bits_per_elem(self) -> f32 {
        match self {
            Self::F16 => 16.0,
            Self::BF16 => 16.0,
            Self::Q8_KS => 8.0 + 32.0 / 32.0, // 9.0 (36 bytes / 32 elem)
            Self::Q8_1 => 8.0 + 32.0 / 32.0,  // 9.0 (36 bytes / 32 elem)
            Self::Q8_0 => 8.0 + 16.0 / 32.0,  // 8.5 (34 bytes / 32 elem)
            Self::Q4_KS => 4.0 + 32.0 / 32.0, // 5.0 (20 bytes / 32 elem)
            Self::Q4_1 => 4.0 + 32.0 / 32.0,  // 5.0 (20 bytes / 32 elem)
            Self::Q4_0 => 4.0 + 16.0 / 32.0,  // 4.5 (18 bytes / 32 elem)
            Self::Q3_1 => 3.0 + 32.0 / 32.0,  // 4.0 (16 bytes / 32 elem)
            Self::Q3_0 => 3.0 + 16.0 / 32.0,  // 3.5 (14 bytes / 32 elem)
            Self::Q2_1 => 2.0 + 32.0 / 32.0,  // 3.0 (12 bytes / 32 elem)
            Self::Q2_A => 2.0 + 16.0 / 32.0,  // 2.5 (10 bytes / 32 elem)
            Self::Q2_S => 2.0 + 8.0 / 32.0,   // 2.25 (9 bytes / 32 elem)
            Self::Q2_0 => 2.0 + 16.0 / 32.0,  // 2.5 (10 bytes / 32 elem)
            Self::Q1_S => 1.0 + 8.0 / 32.0,   // 1.25 (5 bytes / 32 elem)
            Self::Q0 => 8.0 / 32.0,           // 0.25 (1 byte / 32 elem)
        }
    }

    /// Apply quantisation round-trip for this format.
    pub(super) fn apply_quant(self, block: &[f32; SELECT_BLOCK]) -> [f32; SELECT_BLOCK] {
        match self {
            Self::F16 => *block,
            Self::BF16 => round_trip_bf16(block),
            Self::Q8_KS => round_trip_q8_ks(block),
            Self::Q8_1 => round_trip_q8_1(block),
            Self::Q8_0 => round_trip_q8_0(block),
            Self::Q4_KS => round_trip_q4_ks(block),
            Self::Q4_1 => round_trip_q4_1(block),
            Self::Q4_0 => round_trip_q4_0(block),
            Self::Q3_1 => round_trip_q3_1(block),
            Self::Q3_0 => round_trip_q3_0(block),
            Self::Q2_1 => round_trip_q2_1(block),
            Self::Q2_A => round_trip_q2_a(block),
            Self::Q2_S => round_trip_q2_s(block),
            Self::Q2_0 => round_trip_q2_0(block),
            Self::Q1_S => round_trip_q1_s(block),
            Self::Q0 => round_trip_q0(block),
        }
    }

    /// Column index in the table ordering (most aggressive first).
    pub(super) fn table_index(self) -> usize {
        match self {
            Self::F32 => 0,
            Self::F16 => 1,
            Self::BF16 => 2,
            Self::R16 => 3,
            Self::P2 => 4,
            Self::Q8_0 => 7,
            Self::Q8_1 => 8,
            Self::Q8_K => 9,
            Self::Q8_KS => 10,
            Self::Q6_K => 11,
            Self::Q5_0 => 12,
            Self::Q5_1 => 13,
            Self::Q5_K => 14,
            Self::Q4_0 => 15,
            Self::Q4_1 => 16,
            Self::Q4_K => 17,
            Self::Q4_KS => 18,
            Self::Q3_0 => 19,
            Self::Q3_1 => 20,
            Self::Q3_K => 21,
            Self::Q2_0 => 22,
            Self::Q2_1 => 23,
            Self::Q2_K => 24,
            Self::Q2_S => 25,
            Self::Q2_A => 26,
            Self::Q1_S => 27,
            Self::Q0_V => 28,
            Self::Q1_A => 29,
            Self::Q0_X => 30,
            Self::Q0_M2 => 31,
            Self::Q0_M4 => 32,
            Self::Q0 => 33,
            Self::F8E4M3 => 34,
            Self::F8E5M2 => 35,
        }
    }

    #[allow(dead_code)]
    pub(super) fn from_table_index(idx: usize) -> Self {
        match idx {
            0 => Self::F32,
            1 => Self::F16,
            3 => Self::R16,
            4 => Self::P2,
            7 => Self::Q8_0,
            8 => Self::Q8_1,
            9 => Self::Q8_K,
            10 => Self::Q8_KS,
            11 => Self::Q6_K,
            12 => Self::Q5_0,
            13 => Self::Q5_1,
            14 => Self::Q5_K,
            15 => Self::Q4_0,
            16 => Self::Q4_1,
            17 => Self::Q4_K,
            18 => Self::Q4_KS,
            19 => Self::Q3_0,
            20 => Self::Q3_1,
            21 => Self::Q3_K,
            22 => Self::Q2_0,
            23 => Self::Q2_1,
            24 => Self::Q2_K,
            25 => Self::Q2_S,
            26 => Self::Q2_A,
            27 => Self::Q1_S,
            28 => Self::Q0_V,
            29 => Self::Q1_A,
            30 => Self::Q0_X,
            31 => Self::Q0_M2,
            32 => Self::Q0_M4,
            33 => Self::Q0,
            34 => Self::F8E4M3,
            35 => Self::F8E5M2,
            _ => Self::F16,
        }
    }

    #[allow(dead_code)]
    pub(super) fn grid_label(self) -> &'static str {
        match self {
            Self::Q0 => "Q0",
            Self::Q1_S => "Q1S",
            Self::Q2_S => "Q2S",
            Self::Q2_0 => "Q20",
            Self::Q2_A => "Q2A",
            Self::Q2_1 => "Q21",
            Self::Q3_0 => "Q30",
            Self::Q3_1 => "Q31",
            Self::Q4_0 => "Q40",
            Self::Q4_1 => "Q41",
            Self::Q4_KS => "Q4K",
            Self::Q8_0 => "Q80",
            Self::Q8_1 => "Q81",
            Self::Q8_KS => "Q8K",
            Self::BF16 => "BFL",
            Self::F16 => "F16",
            Self::Q0_V => "Q0V",
            Self::Q0_M => "Q0M",
            Self::Q0_X => "Q0X",
            Self::Q0_M2 => "QM2",
            Self::Q0_M4 => "QM4",
        }
    }
}

#[allow(dead_code)]
pub(super) fn summarize_top_formats(counts: &[usize; 16], total: usize, top_n: usize) -> String {
    if total == 0 {
        return "-".to_string();
    }
    let mut items: Vec<(usize, usize)> = counts
        .iter()
        .enumerate()
        .filter_map(|(idx, &count)| if count > 0 { Some((idx, count)) } else { None })
        .collect();
    items.sort_by(|a, b| b.1.cmp(&a.1).then_with(|| a.0.cmp(&b.0)));
    items
        .into_iter()
        .take(top_n)
        .map(|(idx, count)| {
            format!(
                "{} {:>4.1}%",
                BlockFormat::from_table_index(idx).grid_label(),
                count as f64 / total as f64 * 100.0
            )
        })
        .collect::<Vec<_>>()
        .join(", ")
}

/// Candidates ordered from most aggressive to least, matching the CUDA kernel scan order.
/// BF16 and F16 are the high-fidelity tail: BF16 is tried before falling back to full F16.
pub(super) const CANDIDATES: &[(BlockFormat, fn(&[f32; 32]) -> [f32; 32])] = &[
    (BlockFormat::Q0, round_trip_q0),
    (BlockFormat::Q0_V, round_trip_q0_v),
    (BlockFormat::Q0_M, round_trip_q1_a),
    (BlockFormat::Q0_X, round_trip_q0_x),
    (BlockFormat::Q0_M2, round_trip_q0_m2),
    (BlockFormat::Q1_S, round_trip_q1_s),
    (BlockFormat::Q0_M4, round_trip_q0_m4),
    (BlockFormat::Q2_S, round_trip_q2_s),
    (BlockFormat::Q2_0, round_trip_q2_0),
    (BlockFormat::Q2_A, round_trip_q2_a),
    (BlockFormat::Q2_1, round_trip_q2_1),
    (BlockFormat::Q3_0, round_trip_q3_0),
    (BlockFormat::Q3_1, round_trip_q3_1),
    (BlockFormat::Q4_0, round_trip_q4_0),
    (BlockFormat::Q4_1, round_trip_q4_1),
    (BlockFormat::Q4_KS, round_trip_q4_ks),
    (BlockFormat::Q8_0, round_trip_q8_0),
    (BlockFormat::Q8_1, round_trip_q8_1),
    (BlockFormat::Q8_KS, round_trip_q8_ks),
    (BlockFormat::BF16, round_trip_bf16),
];
