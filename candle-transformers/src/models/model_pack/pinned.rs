//! A model pack built from one GGUF pinned on the hub: fetched, held to its
//! published length and SHA-256, twinned at a mode ([`super::twins`]), and
//! released once the pack holds it. The route a guest's weights take — the
//! vision towers', the voice parasite's.
//!
//! The pack stores every matmul weight as the KO twin the model's matmuls
//! read, and the tensors the model reads densely — a table it gathers rows
//! from — as the file has them. A load copies each tensor to the card as it
//! is: no source upload, no repack, no scratch.
//!
//! **The tokenizer** goes into the pack as a `tokenizer.json`, from one of two
//! places: a repository's `tokenizer.json` (a vision tower records its text
//! model's), or a SentencePiece `.model` pinned like the checkpoint and
//! converted ([`crate::sentencepiece`]) — Kyutai's models ship only that.
//!
//! A model names its pack with a [`PinnedPack`] constant in its own file.
//! Resolved by whoever is about to need the pack, on that caller's thread —
//! never by a guest drain that reads it, which runs with every wave stopped.

use candle::quantized::Int8Mode;

use super::request::{PackFamily, PackRequest};

/// One file on the hub: its repository, the commit it is pinned at, and
/// `(path, bytes, SHA-256)`.
#[derive(Debug, PartialEq, Eq)]
pub struct PinnedFile {
    pub repo: &'static str,
    pub rev: &'static str,
    pub file: (&'static str, u64, &'static str),
}

/// Where a pack's `tokenizer.json` comes from.
#[derive(Debug, PartialEq, Eq)]
pub enum PinnedTokenizer {
    /// The `tokenizers` file at `file` within `repo` at `rev` —
    /// `tokenizer.json` for a repo that keeps it at its root.
    Json {
        repo: &'static str,
        rev: &'static str,
        file: &'static str,
    },
    /// A SentencePiece `.model`, converted.
    SentencePiece(PinnedFile),
}

impl PinnedTokenizer {
    /// The `(repo, rev)` the pack records its tokenizer as.
    pub fn source(&self) -> (&'static str, &'static str) {
        match self {
            Self::Json { repo, rev, .. } => (repo, rev),
            Self::SentencePiece(f) => (f.repo, f.rev),
        }
    }

    /// The path the request reads the tokenizer from within [`Self::source`]'s
    /// repo: a `Json` tokenizer's file, or a SentencePiece model's, which the
    /// build converts.
    pub fn file(&self) -> &'static str {
        match self {
            Self::Json { file, .. } => file,
            Self::SentencePiece(f) => f.file.0,
        }
    }
}

/// A model's pack: its name, the pinned GGUF it is built from, its tokenizer,
/// and the tensors kept as the file has them.
#[derive(Debug, PartialEq, Eq)]
pub struct PinnedPack {
    /// Names the model wherever its output is kept: two models' rows for one
    /// input are two records.
    pub name: &'static str,
    pub checkpoint: PinnedFile,
    pub tokenizer: PinnedTokenizer,
    /// Tensors the model reads densely rather than through a matmul.
    pub verbatim: &'static [&'static str],
}

impl PinnedPack {
    /// The pack at `mode`, as the resolver is asked for it.
    pub fn request(&self, mode: Int8Mode) -> PackRequest {
        let c = &self.checkpoint;
        PackRequest::of(
            PackFamily::Twinned(self.verbatim),
            (c.repo, c.rev, c.file.0),
            self.tokenizer.source(),
            Some(mode),
        )
        .with_tokenizer_file(self.tokenizer.file())
    }
}

#[cfg(all(feature = "cuda", any(test, feature = "hub")))]
mod resolve {
    use std::fs::{self, File};
    use std::io;
    use std::path::{Path, PathBuf};
    use std::sync::Mutex;
    use std::time::SystemTime;

    use candle::quantized::Int8Mode;
    use candle::{Device, Result};
    use hf_hub::{Repo, RepoType};
    use sha2::{Digest, Sha256};

    use super::{PinnedFile, PinnedPack, PinnedTokenizer};
    use crate::models::hub_download::repo_file;
    use crate::models::model_pack::{
        cache_root, existing_pack, model_pack, Fetched, HubFetch, SourceFetch, SourceRef,
    };
    use crate::sentencepiece::{tokenizer_json, SpmModel};

    /// The pack each `(model, mode)` last resolved to in this process.
    ///
    /// Judging a pack opens its header, and the tokenizer it carries makes
    /// that megabytes of metadata. A guest drain asks for the path with every
    /// wave stopped, so it is judged once a process — and again only if the
    /// file is gone.
    static RESOLVED: Mutex<Vec<(&'static str, Int8Mode, PathBuf)>> = Mutex::new(Vec::new());

    /// The paths whose digest matched their pin, and their modification times
    /// then.
    static VERIFIED: Mutex<Vec<(PathBuf, SystemTime)>> = Mutex::new(Vec::new());

    impl PinnedFile {
        /// The file, fetched when it is not cached, its length checked every
        /// call and its SHA-256 whenever the file is not the one last
        /// verified. Only a match is remembered, so a file fetched again after
        /// a failure is checked again.
        pub fn path(&self) -> Result<PathBuf> {
            let (name, bytes, sha) = self.file;
            let repo =
                Repo::with_revision(self.repo.to_string(), RepoType::Model, self.rev.to_string());
            let path = repo_file(&repo, name)?;
            let meta = fs::metadata(&path)?;
            if meta.len() != bytes {
                candle::bail!("{path:?} is {} bytes, the pin is {bytes}", meta.len());
            }
            let modified = meta.modified()?;
            let mut verified = VERIFIED.lock().unwrap_or_else(|e| e.into_inner());
            if verified.iter().any(|(p, m)| *p == path && *m == modified) {
                return Ok(path);
            }
            let mut f = File::open(&path)?;
            let mut h = Sha256::new();
            io::copy(&mut f, &mut h)?;
            let got: String = h.finalize().iter().map(|b| format!("{b:02x}")).collect();
            if got != sha {
                candle::bail!("{path:?} has SHA-256 {got}, the pin is {sha}");
            }
            verified.retain(|(p, _)| *p != path);
            verified.push((path.clone(), modified));
            Ok(path)
        }
    }

    impl PinnedTokenizer {
        /// The `tokenizer.json` this names.
        pub fn json(&self) -> Result<String> {
            match self {
                Self::Json { repo, rev, file } => HubFetch.tokenizer_json(repo, rev, file),
                Self::SentencePiece(f) => tokenizer_json(&SpmModel::read(&fs::read(f.path()?)?)?),
            }
        }
    }

    impl PinnedPack {
        fn remembered(&self, mode: Int8Mode) -> Option<PathBuf> {
            let resolved = RESOLVED.lock().unwrap_or_else(|e| e.into_inner());
            resolved
                .iter()
                .find(|(n, m, p)| *n == self.name && *m == mode && p.is_file())
                .map(|(_, _, p)| p.clone())
        }

        fn remember(&self, mode: Int8Mode, path: &Path) {
            let mut resolved = RESOLVED.lock().unwrap_or_else(|e| e.into_inner());
            resolved.retain(|(n, m, _)| !(*n == self.name && *m == mode));
            resolved.push((self.name, mode, path.to_path_buf()));
        }

        /// The pack at `mode`, if this machine already holds it, with no
        /// network and no build. The request names its mode, so no card is
        /// consulted to pick one, and the device the check is given is the
        /// host's.
        pub fn cached_pack(&self, mode: Int8Mode) -> Option<PathBuf> {
            if let Some(path) = self.remembered(mode) {
                return Some(path);
            }
            let path = existing_pack(&self.request(mode), &cache_root(), &Device::Cpu)?;
            self.remember(mode, &path);
            Some(path)
        }

        /// The pack at `mode`, built — from the pinned checkpoint, fetched
        /// when it is not cached — when there is none. The build is the
        /// host's: the twins are converted on the CPU.
        pub fn pack(&'static self, mode: Int8Mode) -> Result<PathBuf> {
            if let Some(path) = self.remembered(mode) {
                return Ok(path);
            }
            let path = model_pack(
                &self.request(mode),
                &cache_root(),
                &Device::Cpu,
                &PinnedFetch(self),
            )?;
            self.remember(mode, &path);
            Ok(path)
        }
    }

    /// The hub, with a pack's checkpoint and tokenizer held to their pins
    /// before a pack is built from them.
    struct PinnedFetch(&'static PinnedPack);

    impl SourceFetch for PinnedFetch {
        fn fetch(&self, source: &SourceRef) -> Result<Fetched> {
            let file = self.0.checkpoint.file.0;
            if source.file != file {
                candle::bail!(
                    "the {} pack is built from {file}, not {}",
                    self.0.name,
                    source.file
                );
            }
            Ok(Fetched {
                path: self.0.checkpoint.path()?,
                cached: true,
            })
        }

        fn tokenizer_json(&self, repo: &str, rev: &str, file: &str) -> Result<String> {
            let (want_repo, want_rev) = self.0.tokenizer.source();
            let want_file = self.0.tokenizer.file();
            if (repo, rev, file) != (want_repo, want_rev, want_file) {
                candle::bail!(
                    "the {} pack's tokenizer is {want_repo}@{want_rev}/{want_file}, not \
                     {repo}@{rev}/{file}",
                    self.0.name
                );
            }
            self.0.tokenizer.json()
        }

        fn release(&self, fetched: &Fetched) -> Result<()> {
            HubFetch.release(fetched)
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TEST_PACK: PinnedPack = PinnedPack {
        name: "test-model",
        checkpoint: PinnedFile {
            repo: "org/model-GGUF",
            rev: "0123456789abcdef0123456789abcdef01234567",
            file: ("model-Q8_0.gguf", 1, "00"),
        },
        tokenizer: PinnedTokenizer::SentencePiece(PinnedFile {
            repo: "org/common",
            rev: "fedcba9876543210fedcba9876543210fedcba98",
            file: ("tokenizer.model", 1, "00"),
        }),
        verbatim: &["emb.weight"],
    };

    /// A pack is named for its checkpoint and mode, in its repo's directory,
    /// records its tokenizer's repo and commit — a SentencePiece one's file's —
    /// and keeps its verbatim tensors out of its twins.
    #[test]
    fn a_pinned_pack_is_named_for_its_checkpoint() {
        let r = TEST_PACK.request(Int8Mode::Precision);
        assert_eq!(
            r.file_name(Int8Mode::Precision, None),
            "model-Q8_0.precision.pack.gguf"
        );
        assert_eq!(r.family, PackFamily::Twinned(&["emb.weight"]));
        assert_eq!(r.checkpoint().repo, "org/model-GGUF");
        assert_eq!(r.checkpoint().rev, TEST_PACK.checkpoint.rev);
        assert_eq!(
            (r.tokenizer_repo.as_str(), r.tokenizer_rev.as_str()),
            ("org/common", "fedcba9876543210fedcba9876543210fedcba98")
        );
    }

    /// A `Json` tokenizer's file is the one the request reads.
    #[test]
    fn a_json_tokenizer_names_its_file_in_the_request() {
        let pack = PinnedPack {
            tokenizer: PinnedTokenizer::Json {
                repo: "org/text",
                rev: "0123456789abcdef0123456789abcdef01234567",
                file: "tokenizer-compat/tokenizer.json",
            },
            ..TEST_PACK
        };
        let r = pack.request(Int8Mode::Precision);
        assert_eq!(r.tokenizer_file, "tokenizer-compat/tokenizer.json");
        assert_eq!(r.tokenizer_repo, "org/text");
    }
}
