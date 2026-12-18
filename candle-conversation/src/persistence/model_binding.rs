//! Binding a substrate to the model that writes it.
//!
//! Everything model-derived in a substrate — K/V, recurrent snapshots,
//! provenance signatures, index pages, content-addressed sections, token ids —
//! is valid only under a model that computes it the same way. So a substrate
//! records its model's [`ModelKey`] and opens under that model, or another
//! head on the same trunk ([`ModelKey::shares_kv`]), alone: any other model is
//! refused before it writes or reads anything, and nothing is regenerated,
//! injected or tombstoned (`docs/shared_model_host.md` §4).
//!
//! A substrate written before keys named the trunk carries a key without one.
//! It opens under the exact model it names — the trunk cannot be known otherwise
//! — and that model's key, trunk and all, is written over it.
//!
//! A substrate written before keys carries the spec text that preceded them. It
//! is checked once against the running model — architecture, repository,
//! checkpoint name and the recorded tokenizer — and, if it matches, the key is
//! written over it and decides from then on.
//!
//! A writable open checks the model it opens the store for ([`Admit`]) before
//! anything is rewritten, so a store written before record identities that the
//! running model would refuse is refused as it was found, not adopted first.

use std::path::PathBuf;

use crate::models::identity::{LegacySpec, ModelIdentity, ModelKey, RecordedModel};

use super::record::RecordType;
use super::{PersistenceError, Result, SharedSubstrate, SubstratePersistence};

/// What binding found, and what it wrote.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ModelBinding {
    /// The substrate already records this key. Nothing written.
    Same,
    /// A new substrate: the key is written.
    New,
    /// A substrate written before keys whose spec matches the running model:
    /// the key is written over it.
    Adopted,
    /// The same model under a different description — moved repository or
    /// renamed file. The key is rewritten so the record names it as it is now.
    Redescribed,
    /// The same model, recorded before keys named the trunk: the key is
    /// rewritten with it.
    Trunked,
    /// Another model of the same trunk — another head on the same K/V
    /// ([`ModelKey::shares_kv`]). The key is rewritten to name the model that
    /// runs on it now.
    Reheaded,
}

/// The decision, made from what the record holds and nothing else.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(super) enum Decision {
    Keep,
    Write(ModelBinding),
    Refuse,
}

/// Decide whether a substrate recording `recorded` (and a tokenizer digest
/// `recorded_tokenizer`) opens under `running`.
pub(super) fn decide(
    recorded: Option<&RecordedModel>,
    recorded_tokenizer: Option<[u8; 32]>,
    running: &ModelKey,
) -> Decision {
    match recorded {
        None => Decision::Write(ModelBinding::New),
        Some(RecordedModel::Key(k)) if k == running => Decision::Keep,
        Some(RecordedModel::Key(k)) if k.same_model(running) => {
            Decision::Write(ModelBinding::Redescribed)
        }
        Some(RecordedModel::Key(k)) if k.shares_kv(running) => {
            Decision::Write(ModelBinding::Reheaded)
        }
        Some(RecordedModel::Key(_)) => Decision::Refuse,
        // Recorded before keys named the trunk, so only the exact model it
        // names can say what that trunk was.
        Some(RecordedModel::BeforeTrunk(k)) if k.same_model(running) => {
            Decision::Write(ModelBinding::Trunked)
        }
        Some(RecordedModel::BeforeTrunk(_)) => Decision::Refuse,
        Some(RecordedModel::Legacy(spec)) => {
            let vocabulary_matches = recorded_tokenizer.is_none_or(|t| t == running.tokenizer);
            if spec.matches(running) && vocabulary_matches {
                Decision::Write(ModelBinding::Adopted)
            } else {
                Decision::Refuse
            }
        }
    }
}

/// The model a writable open admits a store for, as far as it is known when the
/// store opens.
#[derive(Debug, Clone, Copy)]
pub enum Admit<'a> {
    /// No model: a tool or a test opening the store for itself. Every store is
    /// admitted.
    Unbound,
    /// The running model's key: the whole of the binding check.
    Key(&'a ModelKey),
    /// The running model as its spec names it, before its pack is resolved:
    /// compared on architecture, and against a record written before keys on
    /// repository too. Not on the file — a record holds the checkpoint's own
    /// `general.name`, which nothing knows before the pack is read — and a
    /// recorded key's repository describes the model without identifying it.
    /// The key decides the rest when the substrate is bound.
    Spec(&'a LegacySpec),
}

impl Admit<'_> {
    fn describe(&self) -> String {
        match self {
            Admit::Unbound => "no model".into(),
            Admit::Key(key) => key.describe(),
            Admit::Spec(spec) => format!("arch {}, from {}", spec.arch, spec.model_repo),
        }
    }
}

/// Whether a store recording `recorded` (and a tokenizer digest
/// `recorded_tokenizer`) is admitted for `admit`.
pub(super) fn admits(
    recorded: Option<&RecordedModel>,
    recorded_tokenizer: Option<[u8; 32]>,
    admit: Admit<'_>,
) -> bool {
    match (admit, recorded) {
        (Admit::Unbound, _) | (_, None) => true,
        (Admit::Key(key), recorded) => {
            decide(recorded, recorded_tokenizer, key) != Decision::Refuse
        }
        (Admit::Spec(spec), Some(RecordedModel::Legacy(held))) => {
            held.arch == spec.arch && held.model_repo == spec.model_repo
        }
        (Admit::Spec(spec), Some(RecordedModel::Key(held))) => held.arch == spec.arch,
        (Admit::Spec(spec), Some(RecordedModel::BeforeTrunk(held))) => held.arch == spec.arch,
    }
}

impl SubstratePersistence {
    /// Refuse with [`PersistenceError::WrongModel`] a store `admit`'s model
    /// cannot open. Writes nothing.
    pub(super) fn admit(&self, admit: Admit<'_>) -> Result<()> {
        let recorded = self
            .recorded_model()
            .transpose()
            .map_err(|e| PersistenceError::Corrupt(format!("{}: {e}", self.dir().display())))?;
        if admits(recorded.as_ref(), self.tokenizer_sha256, admit) {
            return Ok(());
        }
        Err(PersistenceError::WrongModel {
            dir: self.dir().to_path_buf(),
            recorded: recorded.map(|r| r.describe()).unwrap_or_default(),
            running: admit.describe(),
        })
    }

    /// The model this substrate records, decoded. `None` on a substrate no
    /// model has written yet.
    pub fn recorded_model(&self) -> Option<std::result::Result<RecordedModel, String>> {
        self.model_record.as_deref().map(RecordedModel::decode)
    }

    /// Bind this substrate to `key`, or refuse with
    /// [`PersistenceError::WrongModel`].
    ///
    /// Appends a `ModelKey` record when the substrate records none, records the
    /// spec that preceded keys, or describes the same model differently. A
    /// read-only handle refuses exactly as a writable one does and writes
    /// nothing. The caller commits.
    pub fn bind_model(&mut self, key: &ModelKey) -> Result<ModelBinding> {
        let recorded = self
            .recorded_model()
            .transpose()
            .map_err(|e| PersistenceError::Corrupt(format!("{}: {e}", self.dir().display())))?;
        match decide(recorded.as_ref(), self.tokenizer_sha256, key) {
            Decision::Keep => Ok(ModelBinding::Same),
            Decision::Refuse => Err(PersistenceError::WrongModel {
                dir: self.dir().to_path_buf(),
                recorded: recorded.map(|r| r.describe()).unwrap_or_default(),
                running: key.describe(),
            }),
            Decision::Write(binding) => {
                if !self.is_read_only() {
                    let payload = key.encode();
                    self.append_record(RecordType::ModelKey, 0, 0, 0, 0, 0, &payload)?;
                    self.model_record = Some(payload);
                }
                Ok(binding)
            }
        }
    }
}

/// A substrate bound to the model that is about to run on it — the only form
/// in which an engine accepts one, so no engine can open a substrate its model
/// did not write.
#[derive(Clone, Debug)]
pub struct BoundSubstrate {
    shared: SharedSubstrate,
    key: ModelKey,
}

impl BoundSubstrate {
    /// Bind `shared` to `identity`: refuse a substrate another model wrote,
    /// record the key on one no model has, and embed the model's
    /// `tokenizer.json` so the log detokenizes offline.
    pub fn bind(shared: SharedSubstrate, identity: &ModelIdentity) -> Result<Self> {
        let binding = shared.persistence.call(|persistence| {
            let binding = persistence.bind_model(identity.key())?;
            let wrote_tokenizer = persistence.set_tokenizer(identity.tokenizer_json())?;
            if binding != ModelBinding::Same || wrote_tokenizer {
                persistence.commit()?;
            }
            Ok::<_, PersistenceError>(binding)
        })?;
        tracing::info!(
            ?binding,
            model = %identity.key().describe(),
            dir = %shared.persistence.dir().display(),
            "substrate bound to its model"
        );
        Ok(Self {
            shared,
            key: identity.key().clone(),
        })
    }

    /// The bound substrate.
    pub fn shared(&self) -> &SharedSubstrate {
        &self.shared
    }

    /// The model the substrate is bound to.
    pub fn model_key(&self) -> &ModelKey {
        &self.key
    }

    /// The directory the substrate lives in.
    pub fn dir(&self) -> PathBuf {
        self.shared.persistence.dir().to_path_buf()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use crate::models::identity::{KeyBeforeTrunk, LegacySpec};

    fn key() -> ModelKey {
        ModelKey {
            arch: "Qwen35Hybrid".into(),
            repo: "mradermacher/Qwen3.6-35B-A3B-AntiLoop-GGUF".into(),
            file: "Qwen3.6-35B-A3B-AntiLoop.gguf".into(),
            weights: [7; 32],
            trunk: [3; 32],
            tokenizer: [1; 32],
            rope: "lineage".into(),
        }
    }

    /// `key()` as a substrate recorded it before keys named the trunk.
    fn before_trunk() -> KeyBeforeTrunk {
        let k = key();
        KeyBeforeTrunk {
            arch: k.arch,
            repo: k.repo,
            file: k.file,
            weights: k.weights,
            tokenizer: k.tokenizer,
            rope: k.rope,
        }
    }

    /// **The store every member holds today opens.** Its record is a key with
    /// no trunk; the model it names exactly is admitted and the key —
    /// trunk and all — is written over it. Anything else it is refused under,
    /// a head that would share its trunk included: the trunk is unknown until
    /// that rewrite.
    #[test]
    fn a_key_recorded_before_trunks_opens_under_its_own_model() {
        let v1 = RecordedModel::BeforeTrunk(before_trunk());
        assert_eq!(
            decide(Some(&v1), Some([1; 32]), &key()),
            Decision::Write(ModelBinding::Trunked)
        );
        assert!(admits(Some(&v1), Some([1; 32]), Admit::Key(&key())));
        let other_head = ModelKey {
            weights: [8; 32],
            ..key()
        };
        assert_eq!(decide(Some(&v1), None, &other_head), Decision::Refuse);
        assert!(admits(Some(&v1), None, Admit::Spec(&legacy())));
    }

    /// **Another head on the recorded trunk opens it**, and the record is
    /// rewritten to name it; a different trunk is refused.
    #[test]
    fn another_head_on_the_trunk_is_reheaded() {
        let k = RecordedModel::Key(key());
        let other_head = ModelKey {
            weights: [8; 32],
            repo: "elsewhere/StyleTune".into(),
            ..key()
        };
        assert_eq!(
            decide(Some(&k), None, &other_head),
            Decision::Write(ModelBinding::Reheaded)
        );
        let other_trunk = ModelKey {
            weights: [8; 32],
            trunk: [4; 32],
            ..key()
        };
        assert_eq!(decide(Some(&k), None, &other_trunk), Decision::Refuse);
    }

    fn legacy() -> LegacySpec {
        LegacySpec {
            arch: "Qwen35Hybrid".into(),
            model_repo: "mradermacher/Qwen3.6-35B-A3B-AntiLoop-GGUF".into(),
            model_filename: "Qwen3.6-35B-A3B-AntiLoop.gguf".into(),
        }
    }

    #[test]
    fn a_new_substrate_takes_the_key() {
        assert_eq!(
            decide(None, None, &key()),
            Decision::Write(ModelBinding::New)
        );
    }

    #[test]
    fn the_same_key_opens_and_writes_nothing() {
        let k = RecordedModel::Key(key());
        assert_eq!(decide(Some(&k), Some([1; 32]), &key()), Decision::Keep);
    }

    /// Another trunk is another model, whatever its head.
    #[test]
    fn another_trunk_is_refused() {
        let mut other = key();
        other.weights = [8; 32];
        other.trunk = [8; 32];
        let k = RecordedModel::Key(other);
        assert_eq!(decide(Some(&k), None, &key()), Decision::Refuse);
    }

    #[test]
    fn another_rope_schedule_is_refused() {
        let mut other = key();
        other.rope = "file-stated".into();
        let k = RecordedModel::Key(other);
        assert_eq!(decide(Some(&k), None, &key()), Decision::Refuse);
    }

    #[test]
    fn a_moved_repository_is_redescribed_not_refused() {
        let mut moved = key();
        moved.repo = "a-mirror/AntiLoop".into();
        let k = RecordedModel::Key(moved);
        assert_eq!(
            decide(Some(&k), None, &key()),
            Decision::Write(ModelBinding::Redescribed)
        );
    }

    #[test]
    fn a_matching_older_spec_is_adopted() {
        let l = RecordedModel::Legacy(legacy());
        assert_eq!(
            decide(Some(&l), Some([1; 32]), &key()),
            Decision::Write(ModelBinding::Adopted)
        );
        // With no tokenizer recorded, the spec alone decides.
        assert_eq!(
            decide(Some(&l), None, &key()),
            Decision::Write(ModelBinding::Adopted)
        );
    }

    #[test]
    fn an_older_spec_for_another_model_is_refused() {
        let mut flash = legacy();
        flash.arch = "Qwen4Exp".into();
        let l = RecordedModel::Legacy(flash);
        assert_eq!(decide(Some(&l), Some([1; 32]), &key()), Decision::Refuse);
    }

    #[test]
    fn an_older_spec_under_another_vocabulary_is_refused() {
        let l = RecordedModel::Legacy(legacy());
        assert_eq!(decide(Some(&l), Some([2; 32]), &key()), Decision::Refuse);
    }

    /// An open with no model admits any store; a store no model has written
    /// is admitted for any model.
    #[test]
    fn an_unbound_open_and_an_unwritten_store_admit_everything() {
        let l = RecordedModel::Legacy(legacy());
        let k = RecordedModel::Key(key());
        assert!(admits(Some(&l), Some([9; 32]), Admit::Unbound));
        assert!(admits(Some(&k), None, Admit::Unbound));
        assert!(admits(None, None, Admit::Key(&key())));
        assert!(admits(None, None, Admit::Spec(&legacy())));
    }

    /// A key is admitted exactly where it would bind.
    #[test]
    fn a_key_is_admitted_where_it_binds() {
        let l = RecordedModel::Legacy(legacy());
        assert!(admits(Some(&l), Some([1; 32]), Admit::Key(&key())));
        assert!(!admits(Some(&l), Some([2; 32]), Admit::Key(&key())));
        let mut other_head = key();
        other_head.weights = [0xcd; 32];
        assert!(admits(
            Some(&RecordedModel::Key(other_head.clone())),
            None,
            Admit::Key(&key())
        ));
        let mut other_trunk = other_head;
        other_trunk.trunk = [0xcd; 32];
        assert!(!admits(
            Some(&RecordedModel::Key(other_trunk)),
            None,
            Admit::Key(&key())
        ));
    }

    /// Before its pack is resolved, a model is admitted by the architecture and
    /// repository a store written before keys holds of it. The file is not
    /// compared: the record holds the checkpoint's `general.name`, which the
    /// spec does not know.
    #[test]
    fn a_spec_admits_the_older_spec_of_its_arch_and_repository() {
        let l = RecordedModel::Legacy(legacy());
        assert!(admits(Some(&l), Some([7; 32]), Admit::Spec(&legacy())));
        let mut artifact = legacy();
        artifact.model_filename = "Qwen3.6-35B-A3B-AntiLoop.Q4_K_M.gguf".into();
        assert!(admits(Some(&l), None, Admit::Spec(&artifact)));
        let mut elsewhere = legacy();
        elsewhere.model_repo = "unsloth/Qwen3.6-35B-A3B-GGUF".into();
        assert!(!admits(Some(&l), None, Admit::Spec(&elsewhere)));
        let mut flash = legacy();
        flash.arch = "Qwen4Exp".into();
        assert!(!admits(Some(&l), None, Admit::Spec(&flash)));
    }

    /// Against a recorded key a spec can compare only the architecture.
    #[test]
    fn a_spec_admits_a_key_of_its_architecture() {
        let k = RecordedModel::Key(key());
        let mut moved = legacy();
        moved.model_repo = "elsewhere/mirror".into();
        assert!(admits(Some(&k), None, Admit::Spec(&moved)));
        let mut flash = legacy();
        flash.arch = "Qwen4Exp".into();
        assert!(!admits(Some(&k), None, Admit::Spec(&flash)));
    }
}
