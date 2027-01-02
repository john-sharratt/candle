//! The mind read from the substrate (`docs/substrate_git.md` §8).
//!
//! With `--mind-repo <name>`, the mind is a repository the cluster's agents
//! hold. Its packs and branches are records in this member's substrate, and
//! its files are read at the commit the log names for `--mind-branch`, from
//! its object database — no checkout, no mirror, no folder. The database is
//! opened once and shared: what reads the mind, what the operations' stores
//! read through, and what keeps it with the log are one database. The first
//! member to need it pulls it through an agent while it loads
//! ([`substrate_git::member::Repos`]); the rest catch it up.

use std::sync::Arc;

use candle_conversation::persistence::SharedSubstrate;
use substrate_git::Store;
use zend_vfs::{BranchName, LogRange, ObjectDb, Oid, RefName, RemoteName, Repo, Rev, ORIGIN};

use crate::engine::schema;
use crate::mind::files::MindFiles;

/// How many commits behind its branch's the mind is looked for in one whose schema can be
/// read.
const BACK: usize = 50;

/// Which repository and branch the mind is.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct MindSource {
    pub name: String,
    pub branch: String,
}

impl MindSource {
    /// Where the store holds the branch as the record: `origin`'s tracking
    /// ref. Refuses a branch name git would not take.
    fn record_ref(&self) -> anyhow::Result<RefName> {
        Ok(RemoteName::parse(ORIGIN)?.tracking(&BranchName::parse(&self.branch)?))
    }
}

/// The mind as this member's log holds it now: its object database brought up
/// to the log, and the files of the branch's commit — `None` while the log
/// names no such branch, or its packs have not all arrived.
pub fn from_log(
    source: &MindSource,
    shared: &SharedSubstrate,
) -> anyhow::Result<(ObjectDb, Option<Arc<MindFiles>>)> {
    let store = Store::open(Arc::new(shared.clone()), &source.name)?;
    store.sync(shared)?;
    let files = at_record(store.repo(), source)?;
    Ok((store.objects().clone(), files))
}

/// The files at the branch's commit as the store `repo` holds it as the
/// record, or `None` when it holds none.
///
/// **A commit whose schema cannot be read is passed over, and the newest before it that
/// can is the mind.** Under no schema a character has neither its guides nor its view nor
/// its journal, and acts on as if it had: what is pushed in error is said in the log and
/// changes nothing.
pub fn at_record(repo: &Repo, source: &MindSource) -> anyhow::Result<Option<Arc<MindFiles>>> {
    let Some(tip) = record_tip(repo, source)? else {
        return Ok(None);
    };
    let held = MindFiles::at_commit(repo, &tip)?;
    let Some(fault) = schema::fault(&held) else {
        return Ok(Some(Arc::new(held)));
    };
    tracing::error!(commit = %tip, "mind: NOT TAKEN, its projection.yaml cannot be read: {fault}");
    for older in repo.log(&LogRange::of(Rev::Oid(tip)), BACK)?.iter().skip(1) {
        let files = MindFiles::at_commit(repo, &older.oid)?;
        if schema::fault(&files).is_none() {
            tracing::error!(commit = %older.oid, "mind: the newest commit that can be read is used in its place");
            return Ok(Some(Arc::new(files)));
        }
    }
    anyhow::bail!("none of the mind's last {BACK} commits has a projection.yaml that can be read")
}

/// [`at_record`], when that is another commit than the one `held` was read at:
/// `None` when the mind has not moved since, or only to what cannot be read.
pub fn moved(
    repo: &Repo,
    source: &MindSource,
    held: Option<&MindFiles>,
) -> anyhow::Result<Option<Arc<MindFiles>>> {
    let tip = record_tip(repo, source)?;
    match tip.as_ref() == held.and_then(MindFiles::commit) {
        true => Ok(None),
        false => Ok(at_record(repo, source)?
            .filter(|files| files.commit() != held.and_then(MindFiles::commit))),
    }
}

/// The branch's commit as the store `repo` holds it as the record.
pub fn record_tip(repo: &Repo, source: &MindSource) -> anyhow::Result<Option<Oid>> {
    Ok(repo.ref_target(&source.record_ref()?)?)
}

#[cfg(test)]
mod tests {
    use super::*;
    use candle_conversation::persistence::SubstratePersistence;
    use candle_conversation::substrate::Substrate;
    use std::path::Path;
    use std::process::Command;

    /// The least a schema can say and be read.
    const SCHEMA: &str = "system_prompt:\n  items:\n    - kind: section\n      id: frame\n      \
                          content: hello\nlayers: []\n";

    fn git(dir: &Path, args: &[&str]) {
        let out = Command::new("git")
            .current_dir(dir)
            .args(["-c", "user.name=t", "-c", "user.email=t@t"])
            .args(args)
            .output()
            .unwrap();
        assert!(
            out.status.success(),
            "{}",
            String::from_utf8_lossy(&out.stderr)
        );
    }

    /// **A mind adopted into the log reads from the log alone**: another
    /// member, with no checkout, finds its files at the commit — and its
    /// database names the repository it holds.
    #[test]
    fn a_mind_in_the_log_reads_with_no_checkout() {
        let tmp = tempfile::tempdir().unwrap();
        let mind = tmp.path().join("mind");
        std::fs::create_dir_all(mind.join("layers/eras")).unwrap();
        std::fs::write(mind.join("projection.yaml"), SCHEMA).unwrap();
        std::fs::write(mind.join("layers/eras/first.md"), "# First\n").unwrap();
        git(&mind, &["init", "-q", "-b", "main"]);
        git(&mind, &["add", "-A"]);
        git(&mind, &["commit", "-q", "-m", "mind"]);

        let sub = tmp.path().join("substrate");
        std::fs::create_dir(&sub).unwrap();
        let mut substrate = Substrate::new();
        let persistence =
            SubstratePersistence::open_in_with_substrate(&sub, &mut substrate).unwrap();
        let shared = SharedSubstrate::new(substrate, persistence);
        substrate_git::adopt(&shared, "battle-mind", &Repo::open(&mind).unwrap()).unwrap();

        let source = MindSource {
            name: "battle-mind".into(),
            branch: "main".into(),
        };
        let (db, files) = from_log(&source, &shared).unwrap();
        let files = files.unwrap();
        assert_eq!(db.name(), "battle-mind");
        assert_eq!(
            files.read("projection.yaml").as_deref(),
            Some(SCHEMA)
        );
        assert!(files.is_file("layers/eras/first.md"));
        assert!(files.folder_root().is_none());

        let other = MindSource {
            name: "battle-mind".into(),
            branch: "elsewhere".into(),
        };
        assert!(from_log(&other, &shared).unwrap().1.is_none());

        // What is held at the record's commit has not moved; a mind not held yet,
        // or held at another commit, has.
        let store = Store::open(Arc::new(shared.clone()), &source.name).unwrap();
        store.sync(&shared).unwrap();
        let moved = |held: Option<&MindFiles>| moved(store.repo(), &source, held).unwrap();
        assert!(moved(Some(&files)).is_none());
        assert!(moved(None).is_some());
        std::fs::write(mind.join("layers/eras/first.md"), "# The first\n").unwrap();
        git(&mind, &["commit", "-q", "-a", "-m", "more"]);
        let tip = MindFiles::at_commit(
            &Repo::open(&mind).unwrap(),
            &Oid::parse(&head(&mind)).unwrap(),
        );
        assert!(moved(Some(&tip.unwrap())).is_some());
    }

    /// **A schema pushed in error changes nothing**: the newest commit whose schema can be
    /// read is the mind, for who starts now and for who holds it, until one that can is pushed.
    #[test]
    fn a_commit_whose_schema_cannot_be_read_is_passed_over() {
        let tmp = tempfile::tempdir().unwrap();
        let mind = tmp.path();
        git(mind, &["init", "-q", "-b", "main"]);
        let source = MindSource {
            name: "battle-mind".into(),
            branch: "main".into(),
        };
        let push = |yaml: &str| {
            std::fs::write(mind.join("projection.yaml"), yaml).unwrap();
            git(mind, &["add", "-A"]);
            git(mind, &["commit", "-q", "-m", "mind"]);
            git(mind, &["update-ref", "refs/remotes/origin/main", "HEAD"]);
            Oid::parse(&head(mind)).unwrap()
        };
        let repo = Repo::open(mind).unwrap();
        let bad = push("layers: [x]\n");
        assert!(at_record(&repo, &source).is_err(), "no commit can be read");
        let good = push(SCHEMA);
        let held = at_record(&repo, &source).unwrap().unwrap();
        assert_eq!(held.commit(), Some(&good));

        let worse = push("layers: [x, y]\n");
        assert!(worse != bad && moved(&repo, &source, Some(&held)).unwrap().is_none());
        let started = at_record(&repo, &source).unwrap().unwrap();
        assert_eq!(started.commit(), Some(&good));

        let mended = push(&format!("{SCHEMA}# mended\n"));
        let now = moved(&repo, &source, Some(&held)).unwrap().unwrap();
        assert_eq!(now.commit(), Some(&mended));
    }

    fn head(dir: &Path) -> String {
        let out = Command::new("git")
            .current_dir(dir)
            .args(["rev-parse", "HEAD"])
            .output()
            .unwrap();
        String::from_utf8(out.stdout).unwrap().trim().to_string()
    }
}
