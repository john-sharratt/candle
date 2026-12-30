//! The spotlight: one, two or three lights at full white and every other off,
//! cut to new places on the beat.

use super::house::{kitchen, off, on, DESK, ENTRANCE, LOUNGE};

/// How many sets of spots it goes through before it comes round.
const SETS: usize = 8;

/// The next of a repeatable run of numbers from `seed` (splitmix64).
fn next(seed: &mut u64) -> u64 {
    *seed = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *seed;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

/// The lights of each set, `count` of them, by `seed`: none lit in the set
/// before it, the last set being before the first, and each on a track of its
/// own while there is one.
pub fn sets(count: usize, seed: u64) -> Vec<Vec<&'static str>> {
    let tracks: [&[&'static str]; 3] = [&DESK, &LOUNGE, &ENTRANCE];
    let mut seed = seed;
    let mut out: Vec<Vec<&'static str>> = Vec::new();
    for k in 0..SETS {
        let mut barred: Vec<&str> = out.last().cloned().unwrap_or_default();
        if k == SETS - 1 {
            barred.extend(&out[0]);
        }
        let from = next(&mut seed) as usize;
        let mut set = Vec::new();
        for t in 0..count.clamp(1, 3) {
            let free = |track: &[&'static str], set: &[&str]| -> Vec<&'static str> {
                let clear = |l: &&&str| !barred.contains(*l) && !set.contains(*l);
                track.iter().filter(clear).copied().collect()
            };
            // Its own track, else the next with a light to spare.
            let pick = (0..3)
                .map(|n| free(tracks[(from + t + n) % 3], &set))
                .find(|f| !f.is_empty());
            if let Some(f) = pick {
                set.push(f[next(&mut seed) as usize % f.len()]);
            }
        }
        out.push(set);
    }
    out
}

/// Its phrases, each standing `beats`.
pub fn text(count: usize, beats: f64, seed: u64) -> String {
    sets(count, seed)
        .iter()
        .map(|set| {
            format!(
                "{beats} beats: {} + {} + {}",
                off(),
                kitchen(0.7),
                on("white 6500 @1", set)
            )
        })
        .collect::<Vec<_>>()
        .join("\n")
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **No light is lit twice running**, round the end too, and each set has
    /// as many as were asked for.
    #[test]
    fn no_light_is_lit_twice_running() {
        for seed in 0..200 {
            for count in 1..=3 {
                let s = sets(count, seed);
                assert_eq!(s.len(), 8);
                for (k, set) in s.iter().enumerate() {
                    assert_eq!(set.len(), count, "seed {seed}");
                    let before = &s[(k + 7) % 8];
                    assert!(
                        set.iter().all(|l| !before.contains(l)),
                        "seed {seed}: {s:?}"
                    );
                }
            }
        }
        assert_eq!(sets(2, 7), sets(2, 7), "the same each time");
    }
}
