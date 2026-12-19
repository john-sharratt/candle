//! Where a placed token sits, and the fit's statistics split by it
//! (`docs/kv_reading_adapter.md` §5.2).
//!
//! The adapter applies one map per KV head to every placed token alike. Whether
//! that is enough — or whether the correction should scale with where a token
//! sits, or differ outright between kinds of section — is read from the data:
//! each placed row is bucketed along three axes, one at a time, and every
//! bucket keeps its own sufficient statistics beside the whole fit's.
//!
//! - **Offset**: the token's position within its section, in widening bands.
//! - **Ordinal**: the section's place among the sections the adapter corrects
//!   (every placed one but the first).
//! - **Kind**: the section's collection, or a bare section's own name; the
//!   knowledge base's members, which the dump names `section#<id>`, are one
//!   kind, `section`.

use std::collections::BTreeMap;

use serde::Serialize;

use super::stats::HeadStats;

/// Where one placed token sits in its prompt.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RowPlace {
    /// Its position within its section.
    pub offset: usize,
    /// Its section's place among the corrected sections — every placed one
    /// but the first — from 0.
    pub ordinal: usize,
    /// Its section's collection, or a bare section's name.
    pub kind: String,
}

impl RowPlace {
    /// The kind of the section named `name`: what precedes its first `/`, the
    /// whole name when it has none, less a `#<id>` the dump names an unnamed
    /// section by — so a knowledge-base member, `section#<id>`, is `section`.
    pub fn kind_of(name: &str) -> String {
        let head = name.split('/').next().unwrap_or(name);
        head.split('#').next().unwrap_or(head).to_string()
    }
}

/// One way of splitting the placed rows.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize)]
#[serde(rename_all = "snake_case")]
pub enum Axis {
    Offset,
    Ordinal,
    Kind,
}

pub const AXES: [Axis; 3] = [Axis::Offset, Axis::Ordinal, Axis::Kind];

/// A bucket: an axis and the band or name along it.
pub type Bucket = (Axis, String);

/// `n`'s band among `edges`, each band `[edge, next edge)`, the last open.
fn band(n: usize, edges: &[usize]) -> String {
    let at = edges.iter().rposition(|&e| e <= n).unwrap_or(0);
    match edges.get(at + 1) {
        Some(&next) if next - edges[at] == 1 => edges[at].to_string(),
        Some(&next) => format!("{}-{}", edges[at], next - 1),
        None => format!("{}+", edges[at]),
    }
}

/// Offsets: a section's first rows apart from its body.
const OFFSET_EDGES: [usize; 5] = [0, 8, 32, 128, 512];
/// Ordinals: the first sections apart from the rest.
const ORDINAL_EDGES: [usize; 5] = [0, 1, 2, 4, 8];

/// `place`'s bucket along `axis`.
pub fn bucket(axis: Axis, place: &RowPlace) -> String {
    match axis {
        Axis::Offset => band(place.offset, &OFFSET_EDGES),
        Axis::Ordinal => band(place.ordinal, &ORDINAL_EDGES),
        Axis::Kind => place.kind.clone(),
    }
}

/// The rows of each bucket, along every axis, in row order.
pub fn rows_by_bucket(places: &[RowPlace]) -> BTreeMap<Bucket, Vec<usize>> {
    let mut out: BTreeMap<Bucket, Vec<usize>> = BTreeMap::new();
    for axis in AXES {
        for (row, place) in places.iter().enumerate() {
            out.entry((axis, bucket(axis, place)))
                .or_default()
                .push(row);
        }
    }
    out
}

/// The rows `rows` of `values`, rows of `d` floats.
pub fn select(values: &[f32], d: usize, rows: &[usize]) -> Vec<f32> {
    rows.iter()
        .flat_map(|&r| values[r * d..(r + 1) * d].iter().copied())
        .collect()
}

/// One KV head's statistics per bucket.
pub type BucketStats = BTreeMap<Bucket, HeadStats>;

/// Add one head's matched rows, `sealed` and `fresh` (`rows × d`), to each
/// bucket `by_bucket` puts them in.
pub fn add_by_bucket(
    stats: &mut BucketStats,
    by_bucket: &BTreeMap<Bucket, Vec<usize>>,
    sealed: &[f32],
    fresh: &[f32],
    d: usize,
) -> anyhow::Result<()> {
    for (bucket, rows) in by_bucket {
        stats
            .entry(bucket.clone())
            .or_insert_with(|| HeadStats::new(d))
            .add(&select(sealed, d, rows), &select(fresh, d, rows))?;
    }
    Ok(())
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

    /// **A kind is the name's collection**, or a bare name whole.
    #[test]
    fn a_kind_is_the_collection() {
        assert_eq!(RowPlace::kind_of("files/src/a.rs#2"), "files");
        assert_eq!(RowPlace::kind_of("workspace_map"), "workspace_map");
        assert_eq!(RowPlace::kind_of("section#4259311619"), "section");
        assert_eq!(RowPlace::kind_of("persona:assistant"), "persona:assistant");
        assert_eq!(RowPlace::kind_of(""), "");
    }

    /// **Bands are named by their bounds**: a band one wide by its value, the
    /// last open.
    #[test]
    fn bands_are_named_by_their_bounds() {
        let names: Vec<String> = [0, 7, 8, 31, 32, 127, 128, 511, 512, 9000]
            .iter()
            .map(|&n| bucket(Axis::Offset, &at(n, 0, "")))
            .collect();
        assert_eq!(
            names,
            [
                "0-7", "0-7", "8-31", "8-31", "32-127", "32-127", "128-511", "128-511", "512+",
                "512+"
            ]
        );
        let names: Vec<String> = [0, 1, 2, 3, 4, 7, 8, 20]
            .iter()
            .map(|&n| bucket(Axis::Ordinal, &at(0, n, "")))
            .collect();
        assert_eq!(names, ["0", "1", "2-3", "2-3", "4-7", "4-7", "8+", "8+"]);
    }

    /// **Every row lands in one bucket on each axis.**
    #[test]
    fn every_row_lands_once_per_axis() {
        let places = [at(0, 0, "tools"), at(9, 0, "tools"), at(3, 1, "files")];
        let by = rows_by_bucket(&places);
        let get = |axis, name: &str| by[&(axis, name.to_string())].clone();
        assert_eq!(get(Axis::Offset, "0-7"), vec![0, 2]);
        assert_eq!(get(Axis::Offset, "8-31"), vec![1]);
        assert_eq!(get(Axis::Ordinal, "0"), vec![0, 1]);
        assert_eq!(get(Axis::Ordinal, "1"), vec![2]);
        assert_eq!(get(Axis::Kind, "tools"), vec![0, 1]);
        assert_eq!(get(Axis::Kind, "files"), vec![2]);
        assert_eq!(by.len(), 6);
    }

    /// **A bucket's statistics are those of its rows alone.**
    #[test]
    fn a_buckets_statistics_are_its_rows() {
        // Rows of d = 1: sealed 1, 2, 3; fresh 2, 2, 5 → y 1, 0, 2.
        let places = [at(0, 0, "a"), at(0, 0, "b"), at(0, 0, "a")];
        let mut stats = BucketStats::new();
        add_by_bucket(
            &mut stats,
            &rows_by_bucket(&places),
            &[1.0, 2.0, 3.0],
            &[2.0, 2.0, 5.0],
            1,
        )
        .unwrap();
        let a = &stats[&(Axis::Kind, "a".to_string())];
        assert_eq!(
            (a.rows, a.g.clone(), a.c.clone(), a.y_sq),
            (2, vec![10.0], vec![7.0], 5.0)
        );
        let all = &stats[&(Axis::Offset, "0-7".to_string())];
        assert_eq!((all.rows, all.g.clone(), all.y_sq), (3, vec![14.0], 5.0));
    }
}
