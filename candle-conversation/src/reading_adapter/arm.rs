//! What a reading slot's placed sections are given at read, chosen at run
//! time (`docs/kv_placed_unmask.md` §12.3): how the first KV layer's pass
//! carries its recurrent state, and which layers, sides and dims take a
//! prefill of each section alone.

/// Where the first KV layer's pass starts its recurrent state over.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Restart {
    /// No pass: the first KV layer as stored.
    Stored,
    /// Nowhere: the state carried across the whole prompt, as a fresh
    /// prefill carries it.
    Never,
    /// At every placed section's first row.
    Section,
    /// At the first row of each run of placed sections of one file.
    File,
}

/// The rows a section's head takes from the other pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stitch {
    /// Rows into a section, from its first, the head holds.
    pub rows: usize,
    /// `true`: the head takes the arm's restart and the rest the carried
    /// pass; `false`: the head takes the carried pass and the rest the
    /// restart.
    pub restarted_head: bool,
}

/// The block quantization a pass's rows are put through before they are
/// written: each run of 32 flat dims of a row to its format's grid and back.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Quant {
    Q8_0,
    Q4_0,
}

/// One KV layer's parts taken from a prefill of each placed section alone.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LayerTake {
    pub layer: usize,
    pub k_flat: bool,
    pub k_rotary: bool,
    pub v: bool,
}

/// One arm: what the slot's placed sections are given.
#[derive(Debug, Clone, PartialEq)]
pub struct ReadingArm {
    pub name: String,
    pub restart: Restart,
    /// The pass starts each restart from the state the prompt ahead of the
    /// first section leaves, not from an empty one.
    pub from_prompt: bool,
    pub stitch: Option<Stitch>,
    /// The block format the pass's rows, and the standalone rows laid over
    /// the slot, go through before they are written.
    pub quant: Option<Quant>,
    /// Layers whose parts take a prefill of each section alone, over what
    /// the pass gave the first.
    pub standalone: Vec<LayerTake>,
}

impl Default for ReadingArm {
    /// Every placed section's first KV layer from an empty state.
    fn default() -> Self {
        ReadingArm {
            name: "reset".to_string(),
            restart: Restart::Section,
            from_prompt: false,
            stitch: None,
            quant: None,
            standalone: Vec::new(),
        }
    }
}

impl ReadingArm {
    /// The parts `layer` takes from the standalone prefill, if any.
    pub fn take(&self, layer: usize) -> Option<LayerTake> {
        self.standalone.iter().copied().find(|t| t.layer == layer)
    }

    /// Whether any layer takes a standalone prefill's parts.
    pub fn needs_standalone(&self) -> bool {
        self.standalone
            .iter()
            .any(|t| t.k_flat || t.k_rotary || t.v)
    }
}

/// `values` through `quant`'s grid and back, in runs of 32: Q8_0 a scale of
/// the run's largest magnitude over 127 and each value rounded to it; Q4_0 a
/// scale of the run's largest-magnitude value over −8 and each value rounded
/// into −8…7. A last run shorter than 32 is its own block.
pub fn quantize_roundtrip(values: &mut [f32], quant: Quant) {
    for block in values.chunks_mut(32) {
        match quant {
            Quant::Q8_0 => {
                let amax = block.iter().fold(0f32, |m, v| m.max(v.abs()));
                if amax == 0.0 {
                    continue;
                }
                let d = amax / 127.0;
                for v in block.iter_mut() {
                    *v = (*v / d).round().clamp(-127.0, 127.0) * d;
                }
            }
            Quant::Q4_0 => {
                let max = block
                    .iter()
                    .copied()
                    .fold(0f32, |m, v| if v.abs() > m.abs() { v } else { m });
                if max == 0.0 {
                    continue;
                }
                let d = max / -8.0;
                for v in block.iter_mut() {
                    *v = (*v / d).round().clamp(-8.0, 7.0) * d;
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Q8_0 rounds each run to its largest magnitude over 127**: a run of
    /// [127, 63.6, −1] (scale 1) back as [127, 64, −1]; a zero run unchanged.
    #[test]
    fn q8_rounds_to_the_runs_scale() {
        let mut v = vec![127.0, 63.6, -1.0];
        quantize_roundtrip(&mut v, Quant::Q8_0);
        assert_eq!(v, vec![127.0, 64.0, -1.0]);
        let mut z = vec![0.0; 4];
        quantize_roundtrip(&mut z, Quant::Q8_0);
        assert_eq!(z, vec![0.0; 4]);
    }

    /// **Q4_0 takes the largest-magnitude value as −8 steps**: [−16, 3, 15]
    /// has scale 2 — −16 to −8 steps, 3 to 1.5 → 2 steps, 15 to −7.5 → 7
    /// steps clamped — back as [−16, 4, 14].
    #[test]
    fn q4_rounds_into_minus_8_to_7() {
        let mut v = vec![-16.0, 3.0, 15.0];
        quantize_roundtrip(&mut v, Quant::Q4_0);
        assert_eq!(v, vec![-16.0, 4.0, 14.0]);
    }

    /// **Each run of 32 is its own block**: 33 values, the first run's scale
    /// 1 (its 127) keeping its 1s, the last value alone at scale 2; read as
    /// one block, scale 2 would take the 1s to 2.
    #[test]
    fn each_run_of_32_is_a_block() {
        let mut v = vec![1.0; 33];
        v[0] = 127.0;
        v[32] = 254.0;
        quantize_roundtrip(&mut v, Quant::Q8_0);
        assert_eq!(v[1], 1.0);
        assert_eq!(v[32], 254.0);
    }

    /// **An arm names the layers it takes from the standalone prefill**: layer
    /// 2's parts found, layer 3's not; the default arm takes none.
    #[test]
    fn an_arm_names_its_standalone_layers() {
        let take = LayerTake {
            layer: 2,
            k_flat: true,
            k_rotary: false,
            v: false,
        };
        let arm = ReadingArm {
            standalone: vec![take],
            ..ReadingArm::default()
        };
        assert_eq!(arm.take(2), Some(take));
        assert_eq!(arm.take(3), None);
        assert!(arm.needs_standalone());
        assert!(!ReadingArm::default().needs_standalone());
    }
}
