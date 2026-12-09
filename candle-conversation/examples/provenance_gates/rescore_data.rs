//! A lock dump (`lock-dump`) read for `rescore`: each question's rows and
//! candidate files, as the formulas read them.

use std::fs;
use std::path::Path;

use anyhow::Context;
use serde_json::Value;

/// One question row.
#[derive(Debug, Clone, PartialEq)]
pub struct Row {
    /// Its scales, two heads at each signed layer.
    pub scales: [f32; 6],
    /// The sample sections its lock reaches θ in.
    pub count: u32,
    /// The pool's sections holding its token.
    pub df: u32,
}

/// One run: the question rows it spans, and each pair's value.
#[derive(Debug, Clone, PartialEq)]
pub struct Run {
    pub rows: (usize, usize),
    pub values: Vec<i32>,
}

/// One candidate section: its best runs and its longest exact match's rows.
#[derive(Debug, Clone, PartialEq)]
pub struct Section {
    pub score: u32,
    pub runs: Vec<Run>,
    pub exact: (usize, usize),
}

/// One candidate file.
#[derive(Debug, Clone, PartialEq)]
pub struct File {
    pub answer: bool,
    pub score: u32,
    pub rank: usize,
    pub sections: Vec<Section>,
}

/// One question's dump.
#[derive(Debug, Clone, PartialEq)]
pub struct Question {
    pub id: String,
    pub rows: Vec<Row>,
    pub files: Vec<File>,
    /// The pool's sections, what a token's rarity is over.
    pub pool: usize,
}

fn num(v: &Value, k: &str) -> anyhow::Result<u64> {
    v[k].as_u64().with_context(|| format!("{k} is not a count"))
}

fn pair(v: &Value) -> anyhow::Result<(usize, usize)> {
    Ok((
        v[0].as_u64().context("a range's start")? as usize,
        v[1].as_u64().context("a range's end")? as usize,
    ))
}

fn row(v: &Value) -> anyhow::Result<Row> {
    let mut scales = [0f32; 6];
    for (k, s) in scales.iter_mut().enumerate() {
        *s = v["scales"][k].as_f64().context("a scale")? as f32;
    }
    Ok(Row {
        scales,
        count: num(v, "count")? as u32,
        df: num(v, "df")? as u32,
    })
}

fn section(v: &Value) -> anyhow::Result<Section> {
    let runs = v["runs"]
        .as_array()
        .context("runs")?
        .iter()
        .map(|r| {
            Ok(Run {
                rows: pair(&r["rows"])?,
                values: r["values"]
                    .as_array()
                    .context("values")?
                    .iter()
                    .map(|x| x.as_i64().unwrap_or(0) as i32)
                    .collect(),
            })
        })
        .collect::<anyhow::Result<_>>()?;
    Ok(Section {
        score: num(v, "score")? as u32,
        runs,
        exact: pair(&v["exact_rows"])?,
    })
}

fn file(v: &Value) -> anyhow::Result<File> {
    Ok(File {
        answer: v["answer"].as_bool().context("answer")?,
        score: num(v, "score")? as u32,
        rank: num(v, "rank")? as usize,
        sections: v["sections"]
            .as_array()
            .context("sections")?
            .iter()
            .map(section)
            .collect::<anyhow::Result<_>>()?,
    })
}

/// The questions of the dump at `path`.
pub fn read(path: &Path) -> anyhow::Result<Vec<Question>> {
    let text = fs::read_to_string(path).with_context(|| format!("reading {}", path.display()))?;
    let v: Value = serde_json::from_str(&text).context("the dump is not JSON")?;
    if let Some(e) = v["error"].as_str() {
        anyhow::bail!("the dump failed: {e}");
    }
    let pool = num(&v, "pool_sections")? as usize;
    v["questions"]
        .as_array()
        .context("questions")?
        .iter()
        .map(|q| {
            let c = &q["candidates"];
            Ok(Question {
                id: q["id"].as_str().context("id")?.to_string(),
                rows: c["rows"]
                    .as_array()
                    .context("rows")?
                    .iter()
                    .map(row)
                    .collect::<anyhow::Result<_>>()?,
                files: c["files"]
                    .as_array()
                    .context("files")?
                    .iter()
                    .map(file)
                    .collect::<anyhow::Result<_>>()?,
                pool,
            })
        })
        .collect()
}
