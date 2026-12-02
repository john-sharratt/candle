//! `calibrate_alignment` — reproduce the §16 call→definition CCA (Top-1 90% /
//! Top-5 95%) in a standalone harness, then generalize it to corpus-trained
//! calibration while holding 90%.
//!
//! Step 1 (this build): the **control** — fit the CCA directly on call↔def pairs
//! with §16's exact recipe and confirm ~90% on held-out tool calls. Only once the
//! pipeline reproduces the baseline is any corpus comparison meaningful.
//!
//! §16 recipe (locked): K over **L24–40**, probe = first 8 tokens of the call
//! (per-token, raw), def = first 12 tokens (mean-pooled, raw), per-token×per-copy
//! pairs, PCA→d, CCA→r=32, mean-pool the probe at eval, fold-by-tool max.
//!
//! ```bash
//! cargo run -p zend --example calibrate_alignment --release -- .
//! ```

// Offline calibration harness. The numerical passes walk layer × head × dim
// index grids to mirror the shapes in the write-up, and several report structs
// exist only so a stage can be re-run in isolation — so the index loops and the
// unconstructed variants are deliberate here, not leftovers.
#![allow(
    clippy::needless_range_loop,
    clippy::type_complexity,
    clippy::unnecessary_sort_by,
    clippy::useless_vec,
    clippy::for_kv_map,
    clippy::collapsible_if,
    clippy::collapsible_match,
    clippy::doc_lazy_continuation,
    clippy::print_literal,
    clippy::repeat_vec_with_capacity,
    dead_code
)]

use std::collections::{HashMap, HashSet};
use std::path::PathBuf;

use candle::quantized::ggml_file::qtensor_from_ggml;
use candle::quantized::k_quants::{BlockQ4_KS, BlockQ8_KS, GgmlType};
use candle::quantized::GgmlDType;
use candle::{DType, Device};
use candle_conversation::persistence::record::ChunkPayload;
use candle_conversation::persistence::resume::decode_token_ids;
use candle_conversation::persistence::streams::{StreamDecl, StreamId};
use candle_conversation::persistence::{SubstratePersistence, SUBSTRATE_DIR};
use candle_conversation::substrate::Substrate;
use candle_nn::kv_cache::KvFormat;
use tokenizers::Tokenizer;

const N_LAYERS: usize = 48;

const N_KV_HEAD: usize = 4;

const HEAD_DIM: usize = 128;

const N_PAL: usize = 4;

const SUB: usize = HEAD_DIM / N_PAL;

// 32
const ELEMS_PER_SUBBAND: usize = 32 * SUB;

// 1024
const FLOATS_PER_HEAD: usize = N_PAL * ELEMS_PER_SUBBAND;

// 4096
const PER_LAYER_DIM: usize = N_KV_HEAD * HEAD_DIM;

// 512

const BAND_LO: usize = 0;

const BAND_HI: usize = 48;

// FULL stack (all 48 layers). (§50's noise floor needs
// L24..40 to match the 8192-dim calibration — set 24/40 to
// run §50; full stack here for §51's blind-selection suite.)
const PWIN: usize = 12;

// probe call window (sweet spot)
const SWIN: usize = 32;

/// What `main` loads once and the sections read: the substrate, the tool
/// definitions and the reconstructed tool conversations with their per-phase
/// bands and sign packs.
struct Data {
    substrate: Substrate,
    persistence: SubstratePersistence,
    def_streams: Vec<(StreamId, String)>,
    def_mw: Vec<(String, Vec<f32>)>,
    def_tok: Vec<(String, Vec<Vec<f32>>)>,
    def_sign: Vec<(String, Vec<Vec<u64>>)>,
    def_content: Vec<(String, Vec<f32>)>,
    tool_set: HashSet<String>,
    tool_phase_tool: Vec<String>,
    tool_k_sigs: Vec<Vec<Vec<u64>>>,
    tool_q_sigs: Vec<Vec<Vec<u64>>>,
    tool_ranges: Vec<[Vec<usize>; 4]>,
    tool_q_phase: Vec<[Vec<f32>; 4]>,
    tool_k_phase: Vec<[Vec<f32>; 4]>,
    tool_q_float: Vec<Vec<Vec<f32>>>,
}

fn main() -> anyhow::Result<()> {
    let workspace = std::env::args()
        .nth(1)
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    eprintln!("loading substrate at {} …", workspace.display());
    let mut substrate = Substrate::new();
    let mut persistence = SubstratePersistence::open_in_with_substrate(&workspace, &mut substrate)
        .map_err(|e| anyhow::anyhow!("open: {e}"))?;
    let tok = Tokenizer::from_file(workspace.join(SUBSTRATE_DIR).join("tokenizer.json"))
        .map_err(|e| anyhow::anyhow!("tok: {e}"))?;

    // ── KCHECK: for a turn with dead wide-Q tokens, are the K values also zero? ──
    //  Decode's `write_regs_to_r16` writes K (d[]) and Q (q[]) in one loop, so if
    //  the write never ran BOTH are zero → attention degraded. If K is present
    //  while q[] is dead, the loss is Q-specific (a post-write snapshot path that
    //  carries d[] but drops q[]) and attention is unaffected. This reads BOTH
    //  from the persisted R16 chunk and reports per-token ||K|| vs ||Q||.
    if std::env::var("KCHECK").is_ok() {
        use candle_conversation::persistence::resume::decode_token_ids;
        use candle_conversation::provenance::decode_wide_sigs;
        let want = std::env::args().nth(2).unwrap_or_default();
        let norm = |v: &[f32]| -> f32 { v.iter().map(|x| x * x).sum::<f32>().sqrt() };
        let zeros = |v: &[f32]| -> usize { v.iter().filter(|&&x| x == 0.0).count() };
        for (sid, e) in substrate.all_streams() {
            if !matches!(e.decl, Some(StreamDecl::Turn(_))) {
                continue;
            }
            let Some(hist) = e
                .wide_q_sigs
                .as_ref()
                .and_then(|v| substrate.located_bytes(v, e.ids.wide_q_sigs).ok())
                .and_then(|b| decode_wide_sigs(&b))
            else {
                continue;
            };
            let Some(ids) = persistence
                .read_tokens(&substrate, sid)
                .ok()
                .flatten()
                .and_then(|b| decode_token_ids(&b).ok())
            else {
                continue;
            };
            let full = hist.first().map(|s| s.n_heads as u32 * 128).unwrap_or(0);
            let dead: Vec<usize> = hist
                .iter()
                .enumerate()
                .filter(|(_, s)| s.popcount() == full || s.popcount() == 0)
                .map(|(i, _)| i)
                .collect();
            if dead.is_empty() {
                continue;
            }
            let text = tok.decode(&ids, false).unwrap_or_default();
            if !want.is_empty() && !text.contains(&want) {
                continue;
            }
            let n_tok = ids.len();
            let Some((q_bands, k_bands)) =
                read_token_qk_bands(&mut persistence, &substrate, sid, n_tok)
            else {
                eprintln!("stream {}: no R16 chunk read", sid.0);
                continue;
            };
            let dim = q_bands.first().map(|v| v.len()).unwrap_or(0);
            println!(
                "\n=== KCHECK stream {} ({n_tok} Tokens, {} wide-Q, {} dead, band dim {dim}) ===",
                sid.0,
                hist.len(),
                dead.len()
            );
            println!(
                "  per-token: ||K|| = key norm, ||Q|| = query norm, z = zero-count of that band"
            );
            let mut k_alive_on_dead = 0usize;
            let mut checked = 0usize;
            for &i in &dead {
                if i >= n_tok {
                    continue; // trailing over-capture: no persisted chunk token
                }
                checked += 1;
                let kn = norm(&k_bands[i]);
                let qn = norm(&q_bands[i]);
                if kn > 1e-6 {
                    k_alive_on_dead += 1;
                }
                if checked <= 12 {
                    println!(
                        "  idx {i:>4} {:>14}  ||K||={kn:>9.3} (z {:>5}/{dim})   ||Q||={qn:>9.3} (z {:>5}/{dim})",
                        format!("{:?}", tok.id_to_token(ids[i]).unwrap_or_default()),
                        zeros(&k_bands[i]),
                        zeros(&q_bands[i]),
                    );
                }
            }
            // A live baseline: a mid-think token that is NOT dead.
            if let Some(&alive) = (4..n_tok).find(|j| !dead.contains(j)).as_ref() {
                println!(
                    "  --- live baseline idx {alive}: ||K||={:>9.3} ||Q||={:>9.3}",
                    norm(&k_bands[alive]),
                    norm(&q_bands[alive])
                );
            }
            println!(
                "  VERDICT: of {checked} in-range dead-Q tokens, {k_alive_on_dead} have LIVE K (||K||>0).  \
                 {} → K present, Q-only loss (attention OK)",
                if k_alive_on_dead == checked { "all" } else { "NOT all" }
            );
            return Ok(());
        }
        println!("(no dead-Q turn matched)");
        return Ok(());
    }

    // ── CHUNKLAYOUT: per-chunk K-fill map — is the "hole" partial-chunk padding? ──
    //  Dumps layer-0 chunks in order with their actual filled-slot pattern. If
    //  interior chunks are partial (X…X..… trailing dots) with the NEXT chunk
    //  continuing the sequence, the wide-Q "dead tokens" are legitimate padding that
    //  the block×32 gather mislabels — NOT attention-visible corruption.
    if std::env::var("CHUNKLAYOUT").is_ok() {
        use candle_conversation::persistence::resume::decode_token_ids;
        use candle_conversation::provenance::decode_wide_sigs;
        let want = std::env::args().nth(2).unwrap_or_default();
        let all_zero = |v: &[f32]| v.iter().all(|&x| x == 0.0);
        for (sid, e) in substrate.all_streams() {
            if !matches!(e.decl, Some(StreamDecl::Turn(_))) {
                continue;
            }
            let Some(hist) = e
                .wide_q_sigs
                .as_ref()
                .and_then(|v| substrate.located_bytes(v, e.ids.wide_q_sigs).ok())
                .and_then(|b| decode_wide_sigs(&b))
            else {
                continue;
            };
            let full = hist.first().map(|s| s.n_heads as u32 * 128).unwrap_or(0);
            let dead: Vec<usize> = hist
                .iter()
                .enumerate()
                .filter(|(_, s)| s.popcount() == full || s.popcount() == 0)
                .map(|(i, _)| i)
                .collect();
            if dead.is_empty() {
                continue;
            }
            let Some(ids) = persistence
                .read_tokens(&substrate, sid)
                .ok()
                .flatten()
                .and_then(|b| decode_token_ids(&b).ok())
            else {
                continue;
            };
            let text = tok.decode(&ids, false).unwrap_or_default();
            if !want.is_empty() && !text.contains(&want) {
                continue;
            }
            let n_tok = ids.len();
            let chunks = persistence
                .read_stream_chunks(&substrate, sid)
                .unwrap_or_default();
            let n_chunks = chunks.len();
            if n_chunks == 0 || n_chunks % N_LAYERS != 0 {
                println!(
                    "stream {}: {n_chunks} chunks not divisible by {N_LAYERS}",
                    sid.0
                );
                continue;
            }
            let cpl = n_chunks / N_LAYERS;
            let mut by_idx: HashMap<u64, &ChunkPayload> = HashMap::new();
            for (ci, p) in &chunks {
                by_idx.insert(*ci, p);
            }
            println!(
                "\n=== CHUNKLAYOUT stream {}  n_tok={n_tok}  wideQ={}  dead={}  chunks/layer={cpl} ===",
                sid.0,
                hist.len(),
                dead.len()
            );
            println!(
                "  (layer-0 chunks; X=nonzero-K slot, .=zero-K slot; cum = block×32 position)"
            );
            let mut real_tokens = 0usize;
            for b in 0..cpl {
                let Some(payload) = by_idx.get(&(b as u64)) else {
                    println!("  block {b:>2}: MISSING");
                    continue;
                };
                let Some((_q, k)) = parse_r16_chunk(&payload.kv_bytes) else {
                    println!(
                        "  block {b:>2}: off={:>2}  NON-R16 ({} B)",
                        payload.offset,
                        payload.kv_bytes.len()
                    );
                    continue;
                };
                let mut map = String::new();
                let mut fill = 0usize;
                for t in 0..32 {
                    let z = all_zero(&token_k(&k, t));
                    map.push(if z { '.' } else { 'X' });
                    if !z {
                        fill += 1;
                    }
                }
                real_tokens += fill;
                println!(
                    "  block {b:>2}: off={:>2} fill={fill:>2}/32  cum {:>4}..{:<4} [{map}]",
                    payload.offset,
                    b * 32,
                    b * 32 + 32
                );
            }
            println!(
                "  SUM real (nonzero-K) slots = {real_tokens}   vs Tokens-record = {n_tok}   vs wide-Q = {}",
                hist.len()
            );
            println!(
                "  dead wide-Q (block:offset): {}",
                dead.iter()
                    .take(50)
                    .map(|&i| format!("{}:{}", i / 32, i % 32))
                    .collect::<Vec<_>>()
                    .join(" ")
            );
            return Ok(());
        }
        println!("(no dead-Q turn matched)");
        return Ok(());
    }

    let m = Markers {
        im_start: tok.token_to_id("<|im_start|>").expect("im_start"),
        im_end: tok.token_to_id("<|im_end|>").expect("im_end"),
        think_end: tok.token_to_id("</think>"),
    };

    // ── Tool-def sections: first 12 tokens, mean-pooled, L24–40 (one+ copy/tool) ─
    let def_streams: Vec<(StreamId, String)> = substrate
        .all_streams()
        .filter_map(|(sid, e)| match &e.decl {
            Some(StreamDecl::PromptSection(d)) => Some((sid, d.debug_name.clone())),
            _ => None,
        })
        .filter(|(_, n)| {
            // Tool-definition sections only: drop the system-prompt framing sections
            // (frame, reasoning_stance, grounding, …) that share the alphabetic-name
            // shape — they are NOT tool defs and the attention sink makes `frame`
            // dominate every dot product. THIS FILTER IS WHY §21–§29 NOW WORK:
            // before it, `frame` (attention sink, positions 0–3) scored ~8700 vs ~1600
            // for any real tool and won on essentially every probe, pinning every
            // call→def readout at chance. The scan was ranking the system scaffold, not
            // the definitions. See §30 (the diagnostic that found it) and docs §21.2.
            let base = n.split(':').next().unwrap_or(n);
            n.as_bytes()
                .first()
                .map(|b| b.is_ascii_alphabetic())
                .unwrap_or(false)
                && !n.starts_with("section_")
                && !matches!(
                    base,
                    "frame"
                        | "reasoning_stance"
                        | "grounding"
                        | "history_stance"
                        | "tools_overview"
                        | "thinking_effort"
                        | "response_length"
                )
        })
        .collect();
    let mut defs: Vec<(String, Vec<f32>)> = Vec::new();
    let mut def_mw: Vec<(String, Vec<f32>)> = Vec::new(); // mean-whole-filtered def
    let mut def_tok: Vec<(String, Vec<Vec<f32>>)> = Vec::new(); // §29: per-token def K (first SWIN)
    let mut def_sign: Vec<(String, Vec<Vec<u64>>)> = Vec::new(); // §31: ALL def tokens, sign-packed
    let mut def_content: Vec<(String, Vec<f32>)> = Vec::new(); // §49: ALWAYS content-only mean K
    let mut tool_set: std::collections::HashSet<String> = std::collections::HashSet::new();
    for (sid, name) in &def_streams {
        let Some(tbytes) = persistence.read_tokens(&substrate, *sid).ok().flatten() else {
            continue;
        };
        let Ok(toks) = decode_token_ids(&tbytes) else {
            continue;
        };
        let Some(tb) = read_token_bands(&mut persistence, &substrate, *sid, toks.len()) else {
            continue;
        };
        defs.push((name.clone(), mean_band(&tb, 0..SWIN.min(toks.len()))));
        let whole: Vec<usize> = (0..toks.len())
            .filter(|&t| t < tb.len() && !is_structural(&tok, toks[t]))
            .collect();
        let w = if whole.len() >= 3 {
            whole
        } else {
            (0..tb.len()).collect()
        };
        def_mw.push((name.clone(), mean_of(&tb, &w)));
        // Content-only mean K (structural rules ALWAYS applied, ignoring KEEP_STRUCT) —
        // a sharp def-def similarity basis for §49 even when scoring keeps all tokens.
        let content: Vec<usize> = (0..toks.len())
            .filter(|&t| t < tb.len() && !is_structural_rules(&tok, toks[t]))
            .collect();
        let cw = if content.len() >= 3 {
            content
        } else {
            (0..tb.len()).collect()
        };
        def_content.push((name.clone(), mean_of(&tb, &cw)));
        def_tok.push((name.clone(), tb.iter().take(SWIN).cloned().collect()));
        // §31–§45 score the call against ONLY the def's non-structural tokens (`w`),
        // dropping the shared JSON/markup scaffold from the definition side too.
        def_sign.push((name.clone(), w.iter().map(|&t| sign_pack(&tb[t])).collect()));
        tool_set.insert(name.clone());
    }
    eprintln!(
        "tool defs: {} copies over {} tools",
        defs.len(),
        tool_set.len()
    );

    // ── Tool-call probes: first 8 tokens of the call, PER-TOKEN, L24–40 ─────────
    let mut turn_streams: Vec<StreamId> = substrate
        .all_streams()
        .filter_map(|(sid, e)| match &e.decl {
            Some(StreamDecl::Turn(_)) => Some(sid),
            _ => None,
        })
        .collect();
    turn_streams.sort_by_key(|s| s.0);
    {
        // group by timeline; the highest turn_index stream holds the full conversation
        let mut tl: HashMap<u64, (u32, StreamId)> = HashMap::new();
        for (sid, e) in substrate.all_streams() {
            if let Some(StreamDecl::Turn(t)) = &e.decl {
                let ent = tl.entry(t.timeline_id).or_insert((t.turn_index, sid));
                if t.turn_index >= ent.0 {
                    *ent = (t.turn_index, sid);
                }
            }
        }
        let (mut tool_c, mut indep_c, mut shown) = (0usize, 0usize, 0usize);
        for (_tlid, (_ti, sid)) in &tl {
            let Some(tb) = persistence.read_tokens(&substrate, *sid).ok().flatten() else {
                continue;
            };
            let Ok(toks) = decode_token_ids(&tb) else {
                continue;
            };
            let msgs = parse_messages(&toks, &m, &tok);
            let text: String = toks.iter().map(|&t| detok(&tok, t)).collect();
            let is_tool = text.contains("<tool_call>") || text.contains("tool_call");
            if is_tool {
                tool_c += 1;
            } else {
                indep_c += 1;
            }
            if !is_tool && shown < 5 {
                let roles: String = msgs
                    .iter()
                    .map(|x| match x.role {
                        Role::System => 'S',
                        Role::User => 'U',
                        Role::Assistant => 'A',
                        _ => '?',
                    })
                    .collect();
                let head: String = toks.iter().take(24).map(|&t| detok(&tok, t)).collect();
                eprintln!(
                    "  indep[{}]: {} msgs [{}]  «{}»",
                    shown,
                    msgs.len(),
                    roles,
                    head.replace('\n', "⏎").chars().take(80).collect::<String>()
                );
                shown += 1;
            }
        }
        eprintln!(
            "TIMELINES: {} total → {} tool-call, {} independent conversations",
            tl.len(),
            tool_c,
            indep_c
        );
    }
    // (tool, per-token bands of the 8-token call window)
    let mut probes: Vec<(String, Vec<Vec<f32>>)> = Vec::new();
    let mut probe_mw: Vec<(String, Vec<f32>)> = Vec::new(); // mean-whole-filtered call
    let mut probe_win: Vec<(String, Vec<f32>)> = Vec::new(); // §16 name-window mean (memory lane)
    let mut tool_phase: [Vec<Vec<f32>>; 4] = [Vec::new(), Vec::new(), Vec::new(), Vec::new()]; // §21.2 phases: user / user+think / think+asst / asst
    let mut tool_phase_tool: Vec<String> = Vec::new();
    // §21.2 per-token sign packs (K and Q) + the four phase token ranges, per case —
    // for the per-token MAX readout and Q·K fusion (the mean-pooled `tool_phase`
    // above is kept for §20 / §21.1).
    let mut tool_k_sigs: Vec<Vec<Vec<u64>>> = Vec::new();
    let mut tool_q_sigs: Vec<Vec<Vec<u64>>> = Vec::new();
    let mut tool_ranges: Vec<[Vec<usize>; 4]> = Vec::new();
    // §27: per-phase summed Q/K float band per case — `Σ_{token∈phase} band`, so the
    // full-precision attention score Σ_t (Q_t·K_def) = (Σ_t Q_t)·K_def is one dot.
    let mut tool_q_phase: Vec<[Vec<f32>; 4]> = Vec::new();
    let mut tool_k_phase: Vec<[Vec<f32>; 4]> = Vec::new();
    // §28: every token's Q/K float band (not pooled) — for real per-token attention.
    let mut tool_q_float: Vec<Vec<Vec<f32>>> = Vec::new();
    let (mut n_asst, mut n_named, mut n_matched, mut n_banded, mut dbg) = (0usize, 0, 0, 0, 0);
    for sid in &turn_streams {
        let Some(tb) = persistence.read_tokens(&substrate, *sid).ok().flatten() else {
            continue;
        };
        let Ok(toks) = decode_token_ids(&tb) else {
            continue;
        };
        let msgs = parse_messages(&toks, &m, &tok);
        if !msgs.iter().any(|x| x.role == Role::Assistant) {
            continue;
        }
        n_asst += 1;
        // scan EVERY assistant message for a tool_call naming a known tool. The call
        // sits at the assistant START (driver prefills `<tool_call>`, and even a
        // natural call is the first thing emitted) — §16's asst_start+8 window.
        let mut found: Option<(String, usize, usize)> = None;
        let mut any_text = String::new();
        for a in msgs.iter().filter(|x| x.role == Role::Assistant) {
            let text: String = (a.start..a.end)
                .filter(|&t| t < toks.len())
                .map(|t| detok(&tok, toks[t]))
                .collect();
            if any_text.is_empty() {
                any_text = text.clone();
            }
            if let Some(tool) = tool_name_from_text(&text) {
                if tool_set.contains(&tool) {
                    found = Some((tool, a.start, a.end));
                    break;
                }
            }
        }
        let Some((tool, call_start, a_end)) = found else {
            if dbg < 8 {
                eprintln!(
                    "    [no-call] {:?}",
                    any_text.chars().take(90).collect::<String>()
                );
                dbg += 1;
            }
            continue;
        };
        n_named += 1;
        n_matched += 1;
        let Some(bands) = read_token_bands(&mut persistence, &substrate, *sid, toks.len()) else {
            continue;
        };
        n_banded += 1;
        let win: Vec<Vec<f32>> = (call_start..(call_start + PWIN).min(a_end))
            .filter(|&t| t < bands.len())
            .map(|t| bands[t].clone())
            .collect();
        if win.is_empty() {
            continue;
        }
        let cwhole: Vec<usize> = (call_start..a_end)
            .filter(|&t| t < bands.len() && !is_structural(&tok, toks[t]))
            .collect();
        let cw = if cwhole.len() >= 2 {
            cwhole
        } else {
            (call_start..a_end.min(bands.len())).collect()
        };
        probe_mw.push((tool.clone(), mean_of(&bands, &cw)));
        let widx: Vec<usize> = (call_start..(call_start + PWIN).min(a_end))
            .filter(|&t| t < bands.len())
            .collect();
        probe_win.push((tool.clone(), mean_of(&bands, &widx)));
        probes.push((tool, win));
    }
    eprintln!(
        "probe funnel: {} turns → {} w/asst → {} named → {} matched-def → {} banded → {} probes",
        turn_streams.len(),
        n_asst,
        n_named,
        n_matched,
        n_banded,
        probes.len()
    );
    {
        let mut per: HashMap<&str, usize> = HashMap::new();
        for (t, _) in &probes {
            *per.entry(t.as_str()).or_default() += 1;
        }
        let multi = per.values().filter(|&&c| c >= 2).count();
        eprintln!(
            "  tools with ≥2 probes: {} / {} (mean {:.2} probes/tool)",
            multi,
            per.len(),
            probes.len() as f64 / per.len().max(1) as f64
        );
    }

    // ── tool-conversation 3-phase parse — reconstruct each FULL conversation from its
    //    timeline (user turn + assistant turn are separate streams), then apply the
    //    IDENTICAL phase recipe as the corpus: user / user+think / think+call.
    {
        let mut timelines: HashMap<u64, Vec<(u32, StreamId)>> = HashMap::new();
        for (sid, e) in substrate.all_streams() {
            if let Some(StreamDecl::Turn(t)) = &e.decl {
                timelines
                    .entry(t.timeline_id)
                    .or_default()
                    .push((t.turn_index, sid));
            }
        }
        let (mut c_toks, mut c_found, mut c_ci, mut c_u) = (0usize, 0usize, 0usize, 0usize);
        // Deterministic case order: iterate timelines sorted by id (the HashMap's
        // own order varies run-to-run, which made `case 0` a different tool each run).
        let mut tl_sorted: Vec<(&u64, &Vec<(u32, StreamId)>)> = timelines.iter().collect();
        tl_sorted.sort_by_key(|(tlid, _)| **tlid);
        for (_tlid, turns) in tl_sorted {
            let mut turns = turns.clone();
            turns.sort_by_key(|x| x.0);
            let mut all_toks: Vec<u32> = Vec::new();
            let mut all_kbands: Vec<Vec<f32>> = Vec::new();
            let mut all_qbands: Vec<Vec<f32>> = Vec::new();
            for (_ti, sid) in &turns {
                let Some(tb) = persistence.read_tokens(&substrate, *sid).ok().flatten() else {
                    continue;
                };
                let Ok(toks) = decode_token_ids(&tb) else {
                    continue;
                };
                // Probe chunks are R16 (quantization disabled) → both Q and K present.
                let Some((qbands, kbands)) =
                    read_token_qk_bands(&mut persistence, &substrate, *sid, toks.len())
                else {
                    continue;
                };
                let n = toks.len().min(kbands.len());
                all_toks.extend_from_slice(&toks[..n]);
                all_kbands.extend(kbands.into_iter().take(n));
                all_qbands.extend(qbands.into_iter().take(n));
            }
            if all_toks.is_empty() {
                continue;
            }
            c_toks += 1;
            // The prompt has no <|im_start|> marker (parse_messages drops it); the FIRST
            // <|im_start|> begins the assistant turn. Everything before = the user prompt.
            let Some(asst_start) = all_toks.iter().position(|&t| t == m.im_start) else {
                continue;
            };
            let nb = all_toks.len().min(all_kbands.len());
            if asst_start == 0 || asst_start >= nb {
                continue;
            }
            let asst_text: String = (asst_start..all_toks.len())
                .map(|t| detok(&tok, all_toks[t]))
                .collect();
            let Some(tool) = tool_name_from_text(&asst_text).filter(|t| tool_set.contains(t))
            else {
                continue;
            };
            c_found += 1;
            c_ci += 1;
            let resp_start = match m.think_end {
                Some(t1) => (asst_start..nb)
                    .find(|&i| all_toks[i] == t1)
                    .map(|e| e + 1)
                    .unwrap_or(asst_start),
                None => asst_start,
            };
            let u: Vec<usize> = (0..asst_start.min(nb))
                .filter(|&t| !is_structural(&tok, all_toks[t]))
                .collect();
            let th: Vec<usize> = (asst_start..resp_start.min(nb))
                .filter(|&t| !is_structural(&tok, all_toks[t]))
                .collect();
            let r: Vec<usize> = (resp_start.min(nb)..nb)
                .filter(|&t| !is_structural(&tok, all_toks[t]))
                .collect();
            if u.is_empty() {
                continue;
            }
            c_u += 1;
            let mut ut = u.clone();
            ut.extend(&th);
            let mut tr = th.clone();
            tr.extend(&r);
            tool_phase[0].push(mean_of(&all_kbands, &u));
            tool_phase[1].push(mean_of(&all_kbands, &ut));
            tool_phase[2].push(mean_of(&all_kbands, &tr));
            tool_phase[3].push(mean_of(&all_kbands, &r));
            tool_phase_tool.push(tool);
            // §21.2: per-token sign packs (K and Q) over all tokens + the 4 ranges.
            tool_k_sigs.push(all_kbands.iter().map(|b| sign_pack(b)).collect());
            tool_q_sigs.push(all_qbands.iter().map(|b| sign_pack(b)).collect());
            // §27: sum each phase's per-token float bands once (full-precision attention).
            let phase_idx: [&Vec<usize>; 4] = [&u, &ut, &tr, &r];
            let bdim = all_kbands.first().map(|b| b.len()).unwrap_or(0);
            tool_q_phase.push(std::array::from_fn(|pi| {
                let mut s = vec![0f32; bdim];
                for &t in phase_idx[pi].iter() {
                    for (d, &x) in all_qbands[t].iter().enumerate() {
                        s[d] += x;
                    }
                }
                s
            }));
            tool_k_phase.push(std::array::from_fn(|pi| {
                let mut s = vec![0f32; bdim];
                for &t in phase_idx[pi].iter() {
                    for (d, &x) in all_kbands[t].iter().enumerate() {
                        s[d] += x;
                    }
                }
                s
            }));
            tool_q_float.push(all_qbands.clone());
            tool_ranges.push([u.clone(), ut.clone(), tr.clone(), r.clone()]);
        }
        eprintln!("tool 3-phase: {} conversations reconstructed (from {} timelines); toks={} found={} ci>0={} u_ok={}", tool_phase_tool.len(), timelines.len(), c_toks, c_found, c_ci, c_u);
    }

    let mut d = Data {
        substrate,
        persistence,
        def_streams,
        def_mw,
        def_tok,
        def_sign,
        def_content,
        tool_set,
        tool_phase_tool,
        tool_k_sigs,
        tool_q_sigs,
        tool_ranges,
        tool_q_phase,
        tool_k_phase,
        tool_q_float,
    };
    // §21.1–§23 always run; every later section runs when its `S<n>` is set.
    s21_1(&mut d)?;
    s21_2(&mut d)?;
    s22(&mut d)?;
    s23(&mut d)?;
    s26(&mut d)?;
    s27(&mut d)?;
    s28(&mut d)?;
    s29(&mut d)?;
    s30(&mut d)?;
    s31(&mut d)?;
    s32(&mut d)?;
    s33(&mut d)?;
    s34(&mut d)?;
    s35(&mut d)?;
    s36(&mut d)?;
    s37(&mut d)?;
    s38(&mut d)?;
    s39(&mut d)?;
    s40(&mut d)?;
    s41(&mut d)?;
    s42(&mut d)?;
    s43(&mut d)?;
    s44(&mut d)?;
    s45(&mut d)?;
    s46(&mut d)?;
    s47(&mut d)?;
    s48(&mut d)?;
    s49(&mut d)?;
    s51(&mut d)?;
    s52(&mut d)?;
    s53(&mut d)?;
    s54(&mut d)?;
    s55(&mut d)?;
    s56(&mut d)?;
    s57(&mut d)?;
    s58(&mut d)?;
    s59(&mut d)?;
    s60(&mut d)?;
    s61(&mut d)?;
    s62(&mut d)?;
    s63(&mut d)?;
    s64(&mut d)?;
    s65(&mut d)?;
    s66(&mut d)?;
    s67(&mut d)?;
    s68(&mut d)?;
    s69(&mut d)?;
    s70(&mut d)?;
    s71(&mut d)?;
    s72(&mut d)?;
    s73(&mut d)?;
    s74(&mut d)?;
    s75(&mut d)?;
    s76(&mut d)?;
    s77(&mut d)?;
    s78(&mut d)?;
    Ok(())
}

mod aggregation;
mod attention;
mod bands;
mod blind_layers;
mod chat;
mod consensus;
mod dumps;
mod hit_sharing;
mod learned_selector;
mod locked_formula;
mod probe_cases;
mod qq_retrieval;
mod raw_sign;
mod stats;
mod weighting;

use aggregation::*;
use attention::*;
use bands::*;
use blind_layers::*;
use chat::*;
use consensus::*;
use dumps::*;
use hit_sharing::*;
use learned_selector::*;
use locked_formula::*;
use probe_cases::*;
use qq_retrieval::*;
use raw_sign::*;
use stats::*;
use weighting::*;
