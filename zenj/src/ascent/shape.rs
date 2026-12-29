//! The night's shape in ranks: where in the ranking the night should be at
//! midnight, what counts as the trance end it holds to until 1:00, and where
//! it ends. Each is a place in a stage, measured from the ranking's own
//! stages, so songs added to the ranking move the ranks and not the night.

use super::ranking::Ranked;

/// The stage the walk back down ends in, where the night began.
const END: &str = "r&b / soul";
/// The last stage of the day before the doors, which plays to its end by
/// then.
const DAY: &str = "hip hop";
/// The stage midnight is in.
const PEAK: &str = "trance / techno";
/// How far into the R&B the night ends, in thousandths: past its liveliest
/// songs, so the last of the night is R&B and not the step into it.
const CLOSE: u32 = 500;
/// How far into the trance the trance end starts, in thousandths.
const HOLD: u32 = 365;
/// How far into the trance midnight is, in thousandths.
const MIDNIGHT: u32 = 460;

/// The ranks the pace walks between.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct Shape {
    /// The last rank, the hardest trance.
    pub top: u32,
    /// Where the night should be at the doors: the last of the R&B and hip
    /// hop the day before them plays.
    pub doors: u32,
    /// Where the night should be at midnight.
    pub midnight: u32,
    /// The lowest rank of the trance end, which the hour after midnight
    /// holds to.
    pub peak_lo: u32,
    /// Where the night should be at the end, 3:00: the middle of the R&B.
    pub end: u32,
    /// The lowest rank an anthem saved for midnight may have: the last
    /// before the trance.
    pub saved_from: u32,
}

impl Shape {
    /// The shape of the ranking `tracks`, rank 1 first.
    pub fn of(tracks: &[Ranked]) -> Result<Shape, String> {
        let of = |stage: &str| {
            let mut ranks = tracks.iter().filter(|t| t.stage == stage).map(|t| t.rank);
            let first = ranks
                .next()
                .ok_or_else(|| format!("ranking.md ranks no {stage}"))?;
            Ok::<_, String>((first, ranks.next_back().unwrap_or(first)))
        };
        let (close, day, peak) = (of(END)?, of(DAY)?, of(PEAK)?);
        let into =
            |(first, last): (u32, u32), share: u32| first + (last + 1 - first) * share / 1000;
        Ok(Shape {
            top: tracks.len() as u32,
            doors: day.1,
            midnight: into(peak, MIDNIGHT),
            peak_lo: into(peak, HOLD),
            end: into(close, CLOSE),
            saved_from: peak.0.saturating_sub(1).max(1),
        })
    }
}

#[cfg(test)]
pub mod fixture {
    use super::Shape;

    /// A ranking of 307: R&B to #15, hip hop to #40, trance from #201.
    pub const OF_307: Shape = Shape {
        top: 307,
        doors: 40,
        midnight: 250,
        peak_lo: 240,
        end: 8,
        saved_from: 200,
    };
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::songs::Priority;
    use crate::ascent::Voice;

    fn tracks(stages: &[(&str, u32)]) -> Vec<Ranked> {
        let stages = stages
            .iter()
            .flat_map(|(s, n)| (0..*n).map(move |_| s.to_string()));
        stages
            .zip(1..)
            .map(|(stage, rank)| Ranked {
                rank,
                song: String::new(),
                stage,
                bpm: None,
                key: None,
                energy: None,
                voice: Voice::Unknown,
                sets: 0,
                card: String::new(),
                flavour: None,
                people: Vec::new(),
                priority: Priority::Normal,
            })
            .collect()
    }

    /// **The shape is measured from the stages**: songs added before the
    /// trance move every goal with it.
    #[test]
    fn the_shape_is_measured_from_the_stages() {
        let t = tracks(&[
            ("r&b / soul", 15),
            ("hip hop", 25),
            ("house", 160),
            ("trance / techno", 107),
        ]);
        assert_eq!(Shape::of(&t), Ok(fixture::OF_307));
        let t = tracks(&[
            ("r&b / soul", 55),
            ("hip hop", 25),
            ("house", 160),
            ("trance / techno", 107),
        ]);
        assert_eq!(
            Shape::of(&t),
            Ok(Shape {
                top: 347,
                doors: 80,
                midnight: 290,
                peak_lo: 280,
                end: 28,
                saved_from: 240,
            })
        );
        assert_eq!(
            Shape::of(&tracks(&[("r&b / soul", 3)])),
            Err("ranking.md ranks no hip hop".into())
        );
    }
}
