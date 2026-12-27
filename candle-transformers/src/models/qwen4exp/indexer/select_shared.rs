//! The selection of rows that stand inside one sequence
//! (`docs/knots_and_twigs.md` §3.4): each scored against that sequence's own
//! index, as it is, and cut at the row's own position.
//!
//! The rows' keys are not appended. The index keeps the ones the sections were
//! sealed with, their anchors' among them, so nothing here writes and every row
//! reads one cache.

use super::*;

/// A row's place: the position its first token is read at, and how many it has.
pub type Placed = (usize, usize);

/// The packed queries of consecutive rows of `placed` under one rung, and the rung: each
/// run is scored by a launch of its own.
pub fn rung_runs(
    placed: &[Placed],
    rung_for: impl Fn(usize) -> Result<u32>,
) -> Result<Vec<(Range<usize>, u32)>> {
    let mut out: Vec<(Range<usize>, u32)> = Vec::new();
    let mut at = 0;
    for &(position, len) in placed {
        let rung = rung_for(position + len)?;
        match out.last_mut() {
            Some((queries, r)) if *r == rung => queries.end = at + len,
            _ => out.push((at..at + len, rung)),
        }
        at += len;
    }
    Ok(out)
}

/// The selection of the rows at `placed`, ascending, whose activations `h` holds
/// packed in that order, over `cache`, a layer pooling `ratio` tokens a block.
/// `runs` is the slot's positions against its tokens. `None` where no row sees
/// more than the budget, and each then reads everything before it.
#[allow(clippy::too_many_arguments)]
pub fn select_shared(
    cache: &IndexCache,
    ratio: usize,
    indexer: &IndexerWeights,
    rope: &FactoredRope,
    h: &Tensor,
    placed: &[Placed],
    runs: Option<&[[u32; 2]]>,
    cfg: &IndexerConfig,
    eps: f64,
    device: &Device,
    ticket: Option<WaveTicket>,
) -> Result<Option<QsaSelection>> {
    let total: usize = placed.iter().map(|p| p.1).sum();
    let engages = placed
        .iter()
        .any(|&(at, len)| selection_engages(at + len, cfg, ratio));
    if ratio == 0 || !engages {
        return Ok(None);
    }
    let positions: Vec<usize> = placed.iter().flat_map(|&(at, len)| at..at + len).collect();
    let by_rung = rung_runs(placed, |reach| rope.rung_for(reach))?;
    let widest = positions
        .iter()
        .map(|&p| cache.candidates_at(p, ratio))
        .max()
        .unwrap_or(0)
        .max(1);
    let mut table =
        SelectionTable::new(total, ratio, cfg.top_k, widest, &cfg.strata, device, ticket)?;
    let row_rungs: Vec<u32> = by_rung
        .iter()
        .flat_map(|(q, rung)| std::iter::repeat_n(*rung, q.len()))
        .collect();
    let rungs = match by_rung.as_slice() {
        [(_, only)] => RowRungs::Uniform(*only),
        _ => RowRungs::PerGroup(&row_rungs),
    };
    let q = project_queries(h, indexer, cfg, rope, &positions, rungs, eps, ticket)?;
    for (rows, rung) in by_rung {
        let at = &positions[rows.clone()];
        let scores = wave_empty_ticketed((rows.len(), widest), DType::F32, device, ticket)?;
        let cand = cache.score_rows(
            &q.narrow(0, rows.start, rows.len())?,
            at,
            cfg,
            ratio,
            rope,
            rung,
            &scores,
            widest,
            0,
            ticket,
        )?;
        let tail = at
            .iter()
            .map(|&p| cache.tail_len(p, ratio))
            .collect::<Result<Vec<u32>>>()?;
        expect_dense(&scores, "qsa shared selection scores")?;
        table.fill_rows(
            &scores,
            &cand,
            at,
            &tail,
            &vec![cache.prompt_blocks(ratio) as u32; rows.len()],
            &vec![cache.pin_row(ratio, cfg.strata.pin_blocks); rows.len()],
            ratio,
            cfg.top_k,
            rows.start,
        )?;
    }
    let (sel, _) = table.into_selection()?;
    if !cache.needs_page_table() {
        return Ok(Some(sel));
    }
    let mut pages = cache.page_prefixes();
    if let Some(runs) = runs {
        pages_to_tokens(&mut pages, runs);
    }
    let n = pages.len() / 2;
    let windows: Vec<u32> = (0..total).flat_map(|_| [0, n as u32]).collect();
    let pages = wave_from_vec_ticketed(pages, (n, 2), device, ticket)?;
    let windows = wave_from_vec_ticketed(windows, (total, 2), device, ticket)?;
    Ok(Some(sel.with_pages(pages, windows)?))
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Rows under one rung are scored together**, the packed queries of each run
    /// following the last's: a rung turned at 100 parts the rows that reach past
    /// it.
    #[test]
    fn rows_under_one_rung_are_scored_together() {
        let placed = [(0, 10), (40, 60), (90, 20), (200, 5)];
        let runs = rung_runs(&placed, |reach| Ok(u32::from(reach > 100))).unwrap();
        assert_eq!(runs, [(0..70, 0), (70..95, 1)]);
        assert!(rung_runs(&[], |_| Ok(0)).unwrap().is_empty());
    }
}
