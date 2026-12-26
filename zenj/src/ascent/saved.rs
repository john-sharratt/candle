//! The anthems saved for midnight and the hour after it: the night's biggest
//! at the dance end, by how many published NYE sets played them. The brain
//! offers none of them for a play before [`SAVED_UNTIL`], and the question
//! names them, so Zen knows what the night is climbing to.

use std::collections::HashSet;

use super::pace::minutes;
use super::ranking::Ranking;

/// How many are saved.
pub const SAVED: usize = 4;
/// Until when they are saved.
pub const SAVED_UNTIL: (u32, u32) = (23, 45);

/// How many published NYE sets played the track at `rank`.
pub fn sets(r: &Ranking, rank: u32) -> u32 {
    r.get(rank).map_or(0, |t| t.sets)
}

/// The ranks saved at `now`, in minutes of the night, biggest first: none of
/// those `gone`, which have played or are promised to someone.
pub fn saved(r: &Ranking, gone: &HashSet<u32>, now: i64) -> Vec<u32> {
    if now >= minutes(SAVED_UNTIL.0, SAVED_UNTIL.1) {
        return Vec::new();
    }
    let mut out: Vec<u32> = (r.shape().saved_from..=r.len())
        .filter(|x| !gone.contains(x) && sets(r, *x) > 1)
        .collect();
    out.sort_by(|a, b| sets(r, *b).cmp(&sets(r, *a)).then(a.cmp(b)));
    out.truncate(SAVED);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::ascent::ranking::fixture::nye;

    /// **The four biggest anthems are saved until 23:45**: one gone is
    /// followed by the next biggest, and from then on none is.
    #[test]
    fn the_biggest_anthems_are_saved() {
        let r = nye();
        let none = HashSet::new();
        assert_eq!(saved(&r, &none, minutes(23, 44)), [408, 440, 383, 415]);
        let gone = HashSet::from([408]);
        assert_eq!(saved(&r, &gone, minutes(21, 0)), [440, 383, 415, 355]);
        assert_eq!(saved(&r, &none, minutes(23, 45)), [] as [u32; 0]);
        assert_eq!(saved(&r, &none, minutes(0, 30)), [] as [u32; 0]);
    }
}
