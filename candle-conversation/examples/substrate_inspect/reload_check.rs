//! `substrate_inspect reload-check` — what a restart reads of every turn, timed and compared.
//!
//! Opens the store read-only, beside its writer if it has one, and recovers every turn as a restart
//! does: a window at a time, ahead of the replay ([`recover_ahead`]). A sample of the turns is then
//! recovered one after another through the store itself, which is how the replay recovers a turn that
//! was left out, and each is compared with what came ahead of it. Nothing is written.

use std::path::Path;
use std::time::Instant;

use anyhow::{ensure, Context, Result};
use candle_conversation::persistence::resume::{
    derive_layer_count, recover_ahead, recover_turn_cold_refs, recover_turn_meta,
    recovered_turn_decls, Recovered, WINDOW,
};
use candle_conversation::persistence::SubstratePersistence;
use candle_conversation::projection::TimelineId;
use candle_conversation::substrate::{StoredSequence, Substrate};

fn same_cold(one: &Option<Vec<StoredSequence>>, other: &Option<Vec<StoredSequence>>) -> bool {
    match (one, other) {
        (None, None) => true,
        (Some(one), Some(other)) => {
            one.len() == other.len()
                && one
                    .iter()
                    .zip(other)
                    .all(|(a, b)| a.token_count == b.token_count && a.chunks == b.chunks)
        }
        _ => false,
    }
}

/// Recover every turn of the segmented store at `substrate_dir`, and one in `every` again by itself.
pub fn reload_check(substrate_dir: &Path, every: usize) -> Result<()> {
    let began = Instant::now();
    let mut substrate = Substrate::new();
    let mut persistence = SubstratePersistence::open_store_read_only(substrate_dir, &mut substrate)
        .with_context(|| format!("opening {} read-only", substrate_dir.display()))?;
    println!("opened in {:.1} s", began.elapsed().as_secs_f64());

    let decls = recovered_turn_decls(&substrate);
    let n_layers = derive_layer_count(&substrate, &decls).context("no turn names a layer count")?;
    let reader = persistence.sealed_reader();
    let began = Instant::now();
    let mut turns: Vec<Option<Recovered>> = Vec::with_capacity(decls.len());
    for window in decls.chunks(WINDOW) {
        turns.extend(recover_ahead(&reader, &substrate, window, n_layers));
    }
    let left = turns.iter().filter(|turn| turn.is_none()).count();
    println!(
        "{} turns of {n_layers} layers recovered ahead in {:.1} s, {left} left for the replay",
        decls.len(),
        began.elapsed().as_secs_f64()
    );

    let began = Instant::now();
    let (mut compared, mut different, mut left_but_whole) = (0usize, 0usize, 0usize);
    for (decl, ahead) in decls.iter().zip(&turns).step_by(every.max(1)) {
        let distilled = TimelineId::from_raw(decl.timeline_id)
            .is_some_and(|timeline| substrate.distill_mode(timeline).is_some());
        let meta = recover_turn_meta(&mut persistence, &substrate, decl);
        let cold = match distilled {
            true => Ok(None),
            false => recover_turn_cold_refs(&substrate, decl, n_layers),
        };
        compared += 1;
        match (ahead, meta, cold) {
            (Some((ahead_meta, ahead_cold)), Ok(meta), Ok(cold)) => {
                if *ahead_meta != meta || !same_cold(ahead_cold, &cold) {
                    different += 1;
                    println!("DIFFERENT: {} turn {}", decl.timeline_id, decl.turn_index);
                }
            }
            (Some(_), ..) => {
                different += 1;
                println!(
                    "RECOVERED AHEAD ONLY: {} turn {}",
                    decl.timeline_id, decl.turn_index
                );
            }
            // A turn without a tokens record, and one that is not durable yet, are the replay's.
            (None, Ok(meta), Ok(_)) if !meta.token_ids.is_empty() => left_but_whole += 1,
            (None, ..) => {}
        }
    }
    println!(
        "{compared} compared one by one in {:.1} s: {different} different, {left_but_whole} left out though whole",
        began.elapsed().as_secs_f64()
    );
    ensure!(different == 0, "{different} turns differ");
    Ok(())
}
