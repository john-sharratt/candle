//! Where a row sits in its section, counted from the section's first row: the
//! fine buckets the run-off reports an error by, and the coarse bands a
//! learned map keeps a map per.

/// Upper bounds of the bands a learned map keeps a map per; the last band is
/// every row past the last bound.
pub const MAP_BOUNDS: [usize; 4] = [16, 64, 256, 1024];

/// How many bands a learned map keeps.
pub const MAP_BANDS: usize = MAP_BOUNDS.len() + 1;

/// The band of a row `offset` rows into its section.
pub fn map_band(offset: usize) -> usize {
    MAP_BOUNDS
        .iter()
        .position(|&b| offset < b)
        .unwrap_or(MAP_BOUNDS.len())
}

/// How many fine buckets the error is reported by: the last holds every row
/// at or past 16,384.
pub const DEPTH_BUCKETS: usize = 16;

/// The fine bucket of a row `offset` rows into its section: 0 for the first
/// row, then one bucket per power of two — 1, 2–3, 4–7, … — the last open.
pub fn depth_bucket(offset: usize) -> usize {
    if offset == 0 {
        return 0;
    }
    let log = usize::BITS - 1 - offset.leading_zeros();
    (log as usize + 1).min(DEPTH_BUCKETS - 1)
}

/// A fine bucket's rows, as a label: `0`, `1`, `2-3`, …, `16384+`.
pub fn bucket_label(bucket: usize) -> String {
    match bucket {
        0 => "0".to_string(),
        1 => "1".to_string(),
        b if b == DEPTH_BUCKETS - 1 => format!("{}+", 1usize << (b - 1)),
        b => format!("{}-{}", 1usize << (b - 1), (1usize << b) - 1),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A row's band is the first bound it falls under**, the last band open.
    #[test]
    fn a_rows_band_is_the_first_bound_it_falls_under() {
        assert_eq!(map_band(0), 0);
        assert_eq!(map_band(15), 0);
        assert_eq!(map_band(16), 1);
        assert_eq!(map_band(255), 2);
        assert_eq!(map_band(1023), 3);
        assert_eq!(map_band(1024), 4);
        assert_eq!(map_band(90_000), 4);
    }

    /// **The fine buckets are powers of two**, the first row alone and the
    /// last bucket open.
    #[test]
    fn the_fine_buckets_are_powers_of_two() {
        let got: Vec<usize> = [0, 1, 2, 3, 4, 7, 8, 1023, 1024, 16_383, 16_384, 1 << 20]
            .iter()
            .map(|&o| depth_bucket(o))
            .collect();
        assert_eq!(got, vec![0, 1, 2, 2, 3, 3, 4, 10, 11, 14, 15, 15]);
        assert_eq!(bucket_label(0), "0");
        assert_eq!(bucket_label(1), "1");
        assert_eq!(bucket_label(2), "2-3");
        assert_eq!(bucket_label(11), "1024-2047");
        assert_eq!(bucket_label(15), "16384+");
    }
}
