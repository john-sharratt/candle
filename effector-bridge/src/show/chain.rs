//! Which of a track's drops is its big one (`docs/house_lights.md` §6.9), and
//! how long the rise into one is in each kind of music.

use super::library::Genre;

/// How near the hardest drop another is and is as hard.
const AS_HARD: f32 = 0.05;

/// The longest a rise into something loud is in music of `genre`, in beats:
/// sixteen bars in dance music, a pre-chorus in pop, and none where a verse
/// runs into its chorus as it is — which is music that is not struck.
pub fn rise(genre: Option<Genre>) -> f64 {
    match genre {
        Some(Genre::Rnb | Genre::HipHop | Genre::Afro | Genre::Latin | Genre::Disco) => 0.0,
        Some(Genre::Pop) => 32.0,
        _ => 64.0,
    }
}

/// The biggest of a track's drops, each `hard`, in order; `None` with none.
/// The first is it only when it is hardest by a margin, or alone, and of the
/// rest as hard as each other the earliest is: a track mixed out early has
/// still had it.
pub fn biggest(hard: &[f32]) -> Option<usize> {
    let hardest = hard.iter().copied().fold(0.0, f32::max);
    let as_hard = |h: &f32| *h >= hardest - AS_HARD;
    let later = hard.iter().skip(1).position(as_hard).map(|n| n + 1);
    later.or((!hard.is_empty()).then_some(0))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The second drop is the big one** and a third as hard no bigger; a
    /// first harder than every other is, and so is an only one.
    #[test]
    fn one_drop_is_the_big_one() {
        assert_eq!(biggest(&[0.9, 0.88, 0.9]), Some(1));
        assert_eq!(biggest(&[1.0, 0.7]), Some(0));
        assert_eq!(biggest(&[0.4]), Some(0));
        assert_eq!(biggest(&[]), None);
    }
}
