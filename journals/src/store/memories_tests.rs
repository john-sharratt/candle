//! Memories in the store, against real repositories (`docs/memories.md` §2):
//! written as one commit the tree never reads, pushed with the rest, carried
//! across a replay, and refused for any file that is not a memory's.

use super::diff::Changes;
use super::tests::{git, note, Repos};
use super::Store;
use crate::imports::is_import;
use crate::memories::{Address, Category, STATED};
use crate::ops::fixture::{now, yen};

fn ben() -> Address {
    Address::new(Category::People, "ben").unwrap()
}

/// **A memory is one commit the tree never reads**, found again by a fresh
/// clone once pushed.
#[test]
fn a_memory_is_one_commit_the_tree_never_reads() {
    let r = Repos::new();
    let dir = r.clone("a");
    let mut s = Store::open(&dir).unwrap();
    let before = s.tree().clone();
    let opened = s
        .memories()
        .add(
            &ben(),
            STATED,
            "Peer CTO at SCB",
            Some("Ben, a peer CTO"),
            None,
        )
        .unwrap();
    s.write_memories(&opened).unwrap();
    assert_eq!(s.tree(), &before, "the tree does not read memories/");
    assert!(s.tree().problems.is_empty(), "{:?}", s.tree().problems);
    assert_eq!(
        s.memories().read(&ben()).unwrap(),
        "people/ben\n(Ben, a peer CTO)\n1. [stated] Peer CTO at SCB"
    );
    let head = s.head().to_string();
    assert_eq!(
        git(&dir, &["log", "-1", "--format=%an <%ae>|%B", &head]),
        "journal service <journals@tokera>|memories: update\n\nJournal-Memories: update"
    );
    assert!(s.write_memories(&opened).is_err(), "nothing changed");
    let stray = Changes::from([("groups/zen/x.md".to_string(), Some(vec![1]))]);
    assert!(s.write_memories(&stray).is_err(), "only memories' files");
    s.sync().unwrap();
    let reopened = Store::open(&r.clone("b")).unwrap();
    assert!(reopened.memories().read(&ben()).is_ok());
    assert!(reopened.tree().problems.is_empty());
}

/// **What another writer pushes beside the journals is read from the
/// service's head after a sync**, never from a working tree: an import
/// committed and pushed by hand reaches a store opened before it.
#[test]
fn files_beside_are_the_heads_after_a_sync() {
    let r = Repos::new();
    let mut a = Store::open(&r.clone("a")).unwrap();
    assert!(a.files_beside(is_import).is_empty());
    let hand = r.clone("hand");
    let path = "imports/claude-ai/2026-05-04-1037-pump.md";
    std::fs::create_dir_all(hand.join("imports/claude-ai")).unwrap();
    std::fs::write(hand.join(path), b"---\ncue: the pump\n---\n").unwrap();
    git(&hand, &["add", path]);
    git(&hand, &["commit", "-q", "-m", "an import"]);
    git(&hand, &["push", "-q", "origin", "HEAD:main"]);
    a.sync().unwrap();
    let beside = a.files_beside(is_import);
    assert_eq!(
        beside.into_iter().collect::<Vec<_>>(),
        [(path.to_string(), b"---\ncue: the pump\n---\n".to_vec())]
    );
    assert!(a.tree().problems.is_empty(), "{:?}", a.tree().problems);
}

/// **A memory written while origin moved is replayed onto it**, beside the
/// newer origin's own writes, and a removal is carried the same way.
#[test]
fn a_memories_commit_is_replayed_whole_onto_a_moved_origin() {
    let r = Repos::new();
    let mut a = Store::open(&r.clone("a")).unwrap();
    let mut b = Store::open(&r.clone("b")).unwrap();
    b.write(&yen(), &note("Origin moved first."), now())
        .unwrap();
    b.sync().unwrap();
    let opened = a
        .memories()
        .add(
            &ben(),
            STATED,
            "Peer CTO at SCB",
            Some("Ben, a peer CTO"),
            None,
        )
        .unwrap();
    a.write_memories(&opened).unwrap();
    let synced = a.sync().unwrap();
    assert_eq!(synced.replayed, 1);
    assert!(synced.dropped.is_empty(), "{:?}", synced.dropped);
    assert!(Store::open(&r.clone("check"))
        .unwrap()
        .memories()
        .read(&ben())
        .is_ok());
    let removed = a.memories().remove(&ben(), None).unwrap();
    a.write_memories(&removed).unwrap();
    a.sync().unwrap();
    assert!(Store::open(&r.clone("after"))
        .unwrap()
        .memories()
        .read(&ben())
        .is_err());
}
