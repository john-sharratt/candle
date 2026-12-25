//! The paper's data figures (`docs/unbounded_agents.md` §9.12, §9.6) as
//! inline-SVG snippets, drawn from the CSVs `analyse` writes — ten, and the
//! secondary family's forest when the answers hold a baseline: each a
//! `<figure class="fig">` coloured only by the site's chart classes, written
//! to `<dir>/figures/<name>.svg.html` for the paper's markdown to carry as is.
//! The three figures over time also write the points they plot as a CSV
//! beside the snippet, so a plot is reproduced from its own data.

mod by_arm;
mod context;
mod curve;
mod effects;
mod forest;
mod mix;
mod needle;
mod placed;
mod questions;
mod samples;
mod speed;
mod svg;
mod table;
mod text;
mod timeline;
mod vram;

use std::fs::{self, File};
use std::io::BufReader;
use std::path::{Path, PathBuf};

use anyhow::{anyhow, Context};

use samples::{MIX, VRAM};
use table::Table;
use timeline::Drawn;

/// The most points a figure over time plots.
pub const MAX_POINTS: usize = 96;

/// The secondary family's CSV; a file `analyse` wrote before the baselines
/// has none, and an answers file without them writes it header-only.
pub const SECONDARY_CSV: &str = "fig_9_12_2b_effects_secondary.csv";

/// The needle ranks' CSV, which `analyse` does not write: the needle figure
/// is drawn only where it is.
pub const NEEDLE_CSV: &str = "fig_9_12_7_needle_ranks.csv";

/// The needle figure of `dir`'s [`NEEDLE_CSV`], ranked among `gallery_files`
/// files; `None` where the folder has no such file. The needle ranks are
/// measured by a run of their own, so a folder `analyse` alone wrote draws
/// every other figure without them.
pub fn needle_figure(dir: &Path, gallery_files: u32) -> anyhow::Result<Option<String>> {
    let path = dir.join(NEEDLE_CSV);
    if !path.is_file() {
        return Ok(None);
    }
    let needles = needle::needles(&Table::read(&path)?)?;
    Ok(Some(needle::svg(
        &needle::analysed(&needles, gallery_files),
        needles.len(),
        gallery_files,
    )))
}

/// Write every figure of `dir`'s CSVs into `dir/figures`, a gallery of
/// `gallery_files` files ranked for the needle figure and a token taking
/// `bf16_per_token` bytes at BF16 for the context figure; the paths written.
pub fn write(dir: &Path, gallery_files: u32, bf16_per_token: f64) -> anyhow::Result<Vec<PathBuf>> {
    let out = dir.join("figures");
    fs::create_dir_all(&out).with_context(|| format!("creating {}", out.display()))?;
    let read = |name: &str| Table::read(&dir.join(name));
    let mut snippets: Vec<(&str, String)> = Vec::new();

    snippets.push((
        "fig_9_12_1_recall_by_arm",
        by_arm::svg(&by_arm::points(&read("fig_9_12_1_recall_by_arm.csv")?)?),
    ));
    let contrasts = read("fig_9_12_2_effects.csv")?;
    if contrasts.records().next().is_none() {
        return Err(anyhow!("no contrasts"));
    }
    snippets.push((
        "fig_9_12_2_effects",
        effects::contrasts_svg(
            &effects::contrast_rows(&contrasts)?,
            &effects::paired_questions(&contrasts)?,
        ),
    ));
    // The secondary family, drawn when the answers held a baseline to test.
    let secondary_csv = dir.join(SECONDARY_CSV);
    if secondary_csv.is_file() {
        let secondary = Table::read(&secondary_csv)?;
        if secondary.records().next().is_some() {
            snippets.push((
                "fig_9_12_2b_effects_secondary",
                effects::secondary_svg(
                    &effects::contrast_rows(&secondary)?,
                    &effects::paired_questions(&secondary)?,
                ),
            ));
        }
    }
    snippets.push((
        "fig_9_12_3_questions",
        questions::svg(&questions::points(&read("fig_9_12_3_questions.csv")?)?),
    ));
    snippets.push((
        "fig_9_12_4_gain_by_naming",
        effects::naming_svg(&effects::naming_rows(&read(
            "fig_9_12_4_gain_by_naming.csv",
        )?)?),
    ));
    snippets.push((
        "fig_9_12_5_retrieval_curve",
        curve::svg(&curve::curves(&read("fig_9_12_5_retrieval_curve.csv")?)?),
    ));
    snippets.push((
        "fig_9_12_6_recall_by_placement",
        placed::svg(&placed::halves(&read(
            "fig_9_12_6_recall_by_placement.csv",
        )?)?),
    ));
    let speed_csv = dir.join(speed::CSV);
    if speed_csv.is_file() {
        let rows = speed::points(&Table::read(&speed_csv)?)?;
        if rows.len() > 1 {
            snippets.push(("fig_9_12_8_speed", speed::svg(&rows)));
        }
    }
    match needle_figure(dir, gallery_files)? {
        Some(svg) => snippets.push(("fig_9_12_7_needle_ranks", svg)),
        None => println!(
            "no {NEEDLE_CSV} in {}: fig_9_12_7_needle_ranks is not drawn",
            dir.display()
        ),
    }

    let telemetry = dir.join("fig_9_6_telemetry.csv");
    let raw = samples::read(
        BufReader::new(
            File::open(&telemetry).with_context(|| format!("opening {}", telemetry.display()))?,
        ),
        |h| h.starts_with(VRAM) || h.starts_with(MIX),
    )
    .with_context(|| format!("reading {}", telemetry.display()))?;
    let points = raw.downsample(MAX_POINTS)?;
    let drawn: Vec<(&str, Drawn)> = vec![
        ("fig_9_6_1_vram_by_tenant", vram::figure(&points, &raw)?),
        ("fig_9_6_2_format_mix", mix::figure(&points, &raw)?),
        (
            "fig_9_6_3_context_vs_bf16",
            context::figure(&points, &raw, bf16_per_token)?,
        ),
    ];

    let mut written = Vec::new();
    for (name, d) in drawn {
        let path = out.join(format!("{name}.csv"));
        fs::write(&path, d.csv).with_context(|| format!("writing {}", path.display()))?;
        written.push(path);
        snippets.push((name, d.svg));
    }
    for (name, svg) in snippets {
        if svg.contains("\n\n") {
            return Err(anyhow!(
                "{name} has a blank line, which would end its HTML block"
            ));
        }
        let path = out.join(format!("{name}.svg.html"));
        fs::write(&path, svg).with_context(|| format!("writing {}", path.display()))?;
        written.push(path);
    }
    Ok(written)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **The needle figure is drawn where its ranks are, and nowhere else.**
    /// A folder `analyse` wrote holds no needle ranks: there is no figure and
    /// no error, so the other figures are drawn. With the CSV there, it is
    /// drawn; a CSV that is there and cannot be read is still an error.
    #[test]
    fn the_needle_figure_needs_its_own_csv_alone() {
        let dir = tempfile::tempdir().unwrap();
        assert_eq!(needle_figure(dir.path(), 5_000).unwrap(), None);
        fs::write(
            dir.path().join(NEEDLE_CSV),
            "id,category,best_rank,answer_files_ranked\na,x,1,1\nb,x,3,2\nc,x,,1\nd,x,10,1\n",
        )
        .unwrap();
        let svg = needle_figure(dir.path(), 5_000).unwrap().unwrap();
        assert!(svg.starts_with("<figure class=\"fig\">"), "{svg}");
        fs::write(dir.path().join(NEEDLE_CSV), "id,category\na,x\n").unwrap();
        assert!(needle_figure(dir.path(), 5_000).is_err());
    }
}
