//! Tier 2 — the version-2 signature captured from the real prescribed model.
//!
//! Tier 1 signs synthetic Q under any parameters it likes. What it cannot do is
//! read the model's own identity and geometry off a real GGUF, and every claim
//! here is about those: that the engine signs under the parameters listed for
//! that model, that a sealed turn's records carry every token's id, and that
//! every signed layer's signs and levels hold bits.
//!
//! ```text
//! cargo test -p zend --release --features cuda --test provenance_signature_real_model \
//!   -- --ignored --nocapture --test-threads=1
//! ```

use std::path::PathBuf;

use candle::Device;
use candle_conversation::models::Model;
use candle_conversation::projection;
use candle_conversation::projection::{TimelineId, TurnIndex};
use candle_conversation::provenance::sig_v2::models::qwen4exp;
use candle_conversation::provenance::sig_v2::record::{LEVELS_AT, SIGNS_AT};
use candle_conversation::provenance::sig_v2::{decode_history, history_stamp};
use candle_conversation::provenance::SIG_LAYERS;
use candle_conversation::{provenance_captures, ConversationEngine, SamplingConfig, Sequence};

const PROJECTION_YAML: &str = include_str!("../src/prompts/projection.yaml");

/// The model whose signature parameters are listed (`sig_v2::models::qwen4exp`);
/// a model with none is signed under the approximation, which this test does
/// not cover.
const PRESCRIBED: Model = Model::Qwen38_FlashNext;

fn build_engine(
    model: Model,
    workspace: PathBuf,
    device: &Device,
) -> (ConversationEngine, Sequence) {
    let dialect = model.clone().spec().dialect.clone();
    let workspace_str = workspace.display().to_string();
    let mut proj_builder = projection::Builder::from_yaml_with_vars_and_dialect(
        PROJECTION_YAML,
        &[
            ("workspace", workspace_str.as_str()),
            ("model", "test-model"),
        ],
        Some(&dialect),
    )
    .expect("parse projection.yaml");
    let dialogue_layer = proj_builder
        .id_for_layer("dialogue")
        .expect("dialogue layer");
    let primary_group = proj_builder
        .id_for_group("primary_conversation")
        .expect("primary group");

    let mut builder = model
        .builder()
        .workspace_path(workspace)
        .sampling(SamplingConfig::argmax())
        .seed(0)
        .max_response_tokens(24)
        .thinking(false);
    let conv_config = builder.conversation_config();
    let engine = builder.engine(device).expect("engine load");

    let tokenizer = engine.tokenizer().clone();
    proj_builder
        .tokenize_templates::<anyhow::Error, _>(|s| {
            let encoded = tokenizer
                .encode(s, false)
                .map_err(|e| anyhow::anyhow!("template tokenise: {e}"))?;
            Ok(encoded.get_ids().to_vec())
        })
        .expect("tokenize templates");

    let formatted_prompt = builder.format_system_prompt();
    let conv = engine
        .new_conversation_with_projection(
            &formatted_prompt,
            proj_builder,
            dialogue_layer,
            primary_group,
            conv_config,
        )
        .expect("new conv");
    (engine, conv)
}

/// The stored signature history of the first sealed turn on `timeline`.
///
/// Polls: the seal enqueues onto the off-thread persistence writer, so a single
/// read that found nothing would be reporting its own timing rather than a
/// missing capture.
fn first_turn_sig_blob(engine: &ConversationEngine, timeline: TimelineId) -> Vec<u8> {
    let conv = engine.conversation();
    for _ in 0..100 {
        if let Ok(Some(b)) = conv.read().wide_q_sigs_blob(timeline, TurnIndex(0)) {
            if !b.is_empty() {
                return b.to_vec();
            }
        }
        std::thread::sleep(std::time::Duration::from_millis(100));
    }
    panic!(
        "no signature was stored for the first turn — provenance retrieval has \
         nothing to match against, and the conversation would fall back to \
         recency without saying so"
    );
}

/// **A sealed turn of the prescribed model is signed under its listed
/// parameters, every record carries its token, and every signed layer holds
/// bits.**
///
/// The stamp is the parameters' identity, so equal stamps are the claim that
/// the engine found the model by its `general.name` and signed under its own
/// listed layers rather than the approximation. A record with no token id is a
/// capture whose records and the turn's tokens did not line up; a layer whose
/// signs or levels are all zero agrees with everything it is scored against.
#[test]
#[ignore = "Tier 2: loads the prescribed model's GGUF and seals one turn. Run with: \
            cargo test -p zend --release --features cuda --test \
            provenance_signature_real_model -- --ignored --nocapture --test-threads=1"]
fn the_prescribed_model_signs_under_its_own_parameters() {
    let device = Device::new_cuda(0).expect("cuda");
    let tmp = tempfile::tempdir().expect("tempdir");
    let (engine, mut conv) = build_engine(PRESCRIBED, tmp.path().to_path_buf(), &device);
    let timeline = conv.timeline_id();
    let reply = conv
        .send_turn("Name the capital of France in one word.")
        .expect("send_turn");
    eprintln!("reply: {}", reply.text.trim());
    let blob = first_turn_sig_blob(&engine, timeline);
    drop(engine);

    let params = qwen4exp::params();
    assert_eq!(
        history_stamp(&blob),
        Some(params.stamp()),
        "the turn was not signed under the prescribed model's listed parameters"
    );
    let records = decode_history(&params, &blob).expect("the history decodes");
    assert!(!records.is_empty(), "the history holds no token");
    assert!(
        records.iter().all(|r| r.token() != u32::MAX),
        "a record carries no token id: the capture and the turn's tokens did not \
         line up"
    );
    for l in 0..SIG_LAYERS {
        let signs = |r: &[u8]| r[SIGNS_AT + 64 * l..SIGNS_AT + 64 * (l + 1)].to_vec();
        let levels = |r: &[u8]| r[LEVELS_AT + 16 * l..LEVELS_AT + 16 * (l + 1)].to_vec();
        assert!(
            records.iter().any(|r| signs(&r.0).iter().any(|&b| b != 0)),
            "signed layer {l}'s signs are all zero"
        );
        assert!(
            records.iter().any(|r| levels(&r.0).iter().any(|&b| b != 0)),
            "signed layer {l}'s levels are all zero"
        );
    }
    assert!(provenance_captures() > 0, "no capture was counted");
}
