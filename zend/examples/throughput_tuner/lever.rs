//! A lever the tuner moves: one tunable, the steps it takes, and how a value
//! is rounded to one the daemon runs.

/// How a lever's values are spelled.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Grain {
    /// Any number in range.
    Real,
    /// A whole multiple of this, at least one of it.
    Multiple(f64),
}

/// One lever: the tunable it moves and the grain of its values.
#[derive(Clone, Debug, PartialEq)]
pub struct Lever {
    pub name: &'static str,
    pub grain: Grain,
}

/// The levers a resident card's throughput is tuned by, in the order a
/// rotation visits them. Left out: `rate.seed_fraction`, read once when the
/// rate model is built; `admit.streaming_share`, which decides the mode itself;
/// `calibrate.files_in_flight`, read once when a pass starts its workers; and
/// the forward's band ratios, stream gap, `low_rides_every` and streaming floor,
/// which set how a live dialogue shares the card with background work — a
/// latency the throughput of a background sweep says nothing about.
pub fn levers() -> Vec<Lever> {
    use Grain::*;
    vec![
        Lever {
            name: "scheduler.prefill_width",
            grain: Multiple(1.0),
        },
        Lever {
            name: "handoff.backlog_turns",
            grain: Multiple(16.0),
        },
        Lever {
            name: "handoff.max_phase_ms",
            grain: Multiple(5_000.0),
        },
        Lever {
            name: "handoff.drain_decodes",
            grain: Multiple(1.0),
        },
        Lever {
            name: "handoff.park_chance",
            grain: Real,
        },
        Lever {
            name: "calibrate.thinking_width",
            grain: Multiple(1.0),
        },
        Lever {
            name: "scheduler.decode_width",
            grain: Multiple(1.0),
        },
        Lever {
            name: "calibrate.draft_width",
            grain: Multiple(1.0),
        },
        Lever {
            name: "admit.eviction_margin_mib",
            grain: Multiple(64.0),
        },
        Lever {
            name: "admit.quantum_mib",
            grain: Multiple(16.0),
        },
        Lever {
            name: "admit.prefill_min_advance",
            grain: Multiple(32.0),
        },
        Lever {
            name: "rate.min_gain",
            grain: Real,
        },
        Lever {
            name: "rate.alpha",
            grain: Real,
        },
        Lever {
            name: "admit.evidence_grow_ticks",
            grain: Multiple(1.0),
        },
        Lever {
            name: "admit.level_cut_cooldown_ms",
            grain: Multiple(100.0),
        },
        Lever {
            name: "forward.wave_slice_ms",
            grain: Multiple(100.0),
        },
        Lever {
            name: "forward.max_decode_steps",
            grain: Multiple(1.0),
        },
        Lever {
            name: "forward.decode_less_slice_ms",
            grain: Multiple(10.0),
        },
        Lever {
            name: "forward.creep_cost_weight",
            grain: Real,
        },
        Lever {
            name: "forward.decode_only_weight",
            grain: Real,
        },
        Lever {
            name: "handoff.large_tokens",
            grain: Multiple(512.0),
        },
    ]
}

/// `value` rounded to `grain`.
pub fn round(value: f64, grain: Grain) -> f64 {
    match grain {
        Grain::Real => value,
        Grain::Multiple(m) => ((value / m).round() * m).max(m),
    }
}

/// The value one step of `step` (a fraction) up or down from `value` reaches,
/// rounded to `grain` and held to `[min, max]`; `None` when it lands where it
/// started — the step is finer than the grain, or the range ends there. A
/// value at zero steps by the grain, or by `step` of the range for a real one.
pub fn propose(value: f64, up: bool, step: f64, grain: Grain, min: f64, max: f64) -> Option<f64> {
    let delta = if value.abs() > f64::EPSILON {
        value.abs() * step
    } else {
        match grain {
            Grain::Real => (max - min) * step,
            Grain::Multiple(m) => m,
        }
    };
    let raw = if up { value + delta } else { value - delta };
    let mut next = round(raw.clamp(min, max), grain);
    // A rounded step that lands on the start moves by one grain instead, so a
    // small integer lever still moves.
    if let Grain::Multiple(m) = grain {
        if (next - value).abs() < f64::EPSILON {
            next = if up { value + m } else { value - m };
        }
    }
    let next = next.clamp(min, max);
    ((next - value).abs() > f64::EPSILON).then_some(next)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A width steps by its fraction, rounded to whole units.**
    #[test]
    fn a_width_steps_by_its_fraction_in_whole_units() {
        let g = Grain::Multiple(1.0);
        assert_eq!(propose(64.0, true, 0.25, g, 1.0, 256.0), Some(80.0));
        assert_eq!(propose(64.0, false, 0.25, g, 1.0, 256.0), Some(48.0));
    }

    /// **A step finer than the grain still moves one grain.**
    #[test]
    fn a_step_finer_than_the_grain_moves_one_grain() {
        let g = Grain::Multiple(1.0);
        assert_eq!(propose(3.0, true, 0.05, g, 1.0, 60.0), Some(4.0));
        assert_eq!(propose(3.0, false, 0.05, g, 1.0, 60.0), Some(2.0));
    }

    /// **The range holds**: a step past an end lands on it, and one already
    /// there proposes nothing.
    #[test]
    fn the_range_holds() {
        let g = Grain::Multiple(1.0);
        assert_eq!(propose(120.0, true, 0.25, g, 1.0, 128.0), Some(128.0));
        assert_eq!(propose(128.0, true, 0.25, g, 1.0, 128.0), None);
        assert_eq!(propose(1.0, false, 0.25, g, 1.0, 128.0), None);
    }

    /// **A coarse grain rounds to its multiple**: rows by the chunk.
    #[test]
    fn a_coarse_grain_rounds_to_its_multiple() {
        let g = Grain::Multiple(32.0);
        assert_eq!(propose(128.0, true, 0.25, g, 32.0, 2048.0), Some(160.0));
        assert_eq!(propose(128.0, false, 0.25, g, 32.0, 2048.0), Some(96.0));
    }

    /// **A real lever at zero steps by its fraction of the range.**
    #[test]
    fn a_real_lever_at_zero_steps_by_the_range() {
        let up = propose(0.0, true, 0.1, Grain::Real, 0.0, 0.5).unwrap();
        assert!((up - 0.05).abs() < 1e-12);
        assert_eq!(propose(0.0, false, 0.1, Grain::Real, 0.0, 0.5), None);
    }
}
