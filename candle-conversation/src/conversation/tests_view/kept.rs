//! A slot that is kept: one text for everybody, replaced without anybody waiting, and
//! there again after a restart.

use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::time::Instant;

use super::*;
use crate::persistence::record::ChunkPayload;
use crate::persistence::resume::{ChunkImage, TurnChunkGrid};
use crate::persistence::{Admit, SharedSubstrate};

/// What the kept spots are sealed under.
pub(super) const KEPT: &str = "view/kept/";

/// How the scheduler seals the kept spots.
#[derive(Default)]
pub(super) struct KeptSeals {
    /// It does not come to them.
    busy: AtomicBool,
    /// It has no ground for them.
    fails: AtomicBool,
}

impl KeptSeals {
    /// Seal one into `substrate` and write it to the log.
    pub(super) fn seal(
        &self,
        substrate: &Conversation,
        section: SectionId,
        tokens: &[u32],
        address: ContentAddress,
        name: &str,
    ) -> crate::Result<SealResult> {
        while self.busy.load(Ordering::Acquire) {
            thread::sleep(Duration::from_millis(1));
        }
        if self.fails.load(Ordering::Acquire) {
            return Err(ConversationError::Other("no ground".into()));
        }
        let stream = substrate.declare_section_stream(address, name).unwrap();
        substrate.enqueue_tokens(stream, tokens.to_vec());
        substrate.update(|s| {
            s.set_section_full(
                section,
                stream,
                tokens.len(),
                Vec::new(),
                Arc::new(tokens.to_vec()),
            )
        });
        let grid = TurnChunkGrid::new(vec![vec![chunk(tokens.len() as u16)]]);
        substrate.persist_section_chunks(stream, &grid).unwrap();
        Ok(one_block(tokens.len()))
    }
}

fn chunk(token_count: u16) -> ChunkImage {
    let kv_bytes = vec![7; 64];
    ChunkImage {
        token_count,
        golden: candle::fletcher::fletcher32(&kv_bytes),
        payload: ChunkPayload {
            offset: 0,
            k_formats: vec![4; 4],
            v_formats: vec![5; 4],
            k_pal: vec![1; 3],
            v_pal: vec![2; 3],
            k_scale: vec![1.0, 1.5],
            v_scale: vec![0.75],
            kv_bytes,
        },
    }
}

/// [`YAML`] with a handbook of two chapters ahead of its missions, behind a frame that
/// says `frame`.
fn with_handbook(frame: &str) -> String {
    let missions = "    - { kind: view, name: missions,";
    let handbook = "    - { kind: view, name: handbook, from: 'http://local/perceive', spots: 2, \
                    blank: handbook.md, range: { tokens: 16 }, kept: true }\n";
    YAML.replace("you are ann", frame)
        .replace(missions, &format!("{handbook}{missions}"))
}

fn reader(bench: &Bench) -> Sequence {
    let yaml = with_handbook("you are ann");
    bench.opens_on(&yaml, "nothing here").unwrap()
}

fn handbook(chapters: Vec<Option<SpotText>>) -> [SlotFill; 1] {
    [fill("handbook", chapters)]
}

fn hunt() -> Option<SpotText> {
    says("hunt:", "the wolves")
}

/// What `of` reads in its handbook.
fn reads(of: &Sequence) -> [String; 2] {
    let stands = stands(of);
    [stands[1].1.clone(), stands[2].1.clone()]
}

/// The sections `of` reads it in.
fn sections(of: &Sequence) -> Vec<SectionId> {
    let prompt = &of.projection.schema().system_prompt;
    prompt.all_section_ids().skip(1).take(2).collect()
}

fn until(what: &str, mut is: impl FnMut() -> bool) {
    let began = Instant::now();
    while !is() {
        assert!(began.elapsed() < Duration::from_secs(20), "{what}");
        thread::sleep(Duration::from_millis(1));
    }
}

/// Show `of` `book` turn after turn until it reads `want`.
fn shown_until(bench: &Bench, of: &mut Sequence, book: &[SlotFill], want: [&str; 2]) {
    until(&format!("it reads {want:?}"), || {
        bench.show(of, book);
        reads(of) == want
    });
}

/// **Everybody reads the one copy, sealed once**, and who is first waits for it no more
/// than anybody: until it is sealed the blank is read.
#[test]
fn two_read_the_same_sealed_copy() {
    let bench = Bench::new();
    let (mut ann, mut ben) = (reader(&bench), reader(&bench));
    let book = handbook(vec![hunt(), says("guard:", "the gate")]);
    let want = ["hunt: the wolves", "guard: the gate"];
    bench.kept.busy.store(true, Ordering::Release);
    bench.show(&mut ann, &book);
    bench.show(&mut ben, &book);
    assert_eq!(reads(&ann), ["nothing here", "nothing here"]);
    bench.kept.busy.store(false, Ordering::Release);
    shown_until(&bench, &mut ann, &book, want);
    bench.show(&mut ben, &book);
    assert_eq!(reads(&ben), want);
    assert_eq!(sections(&ann), sections(&ben));
    let mut sealed = bench.spots_sealed();
    sealed.sort();
    assert_eq!(sealed, ["view/kept/w/handbook/0", "view/kept/w/handbook/1"]);
    // Another world's is its own.
    let held = ben.hold_view(&bench.store, "moon", &[], &book).unwrap();
    ben.read_view(held.settled()).unwrap();
    assert_eq!(reads(&ben), ["nothing here", "nothing here"]);
}

/// **A changed text delays no turn**: the old one is read while the changed chapter
/// alone is sealed, and the new one by each reader from its next turn. The old chapter
/// goes with its last reader.
#[test]
fn a_changed_text_is_there_once_it_is_sealed() {
    let bench = Bench::new();
    let (mut ann, mut ben) = (reader(&bench), reader(&bench));
    let old = handbook(vec![hunt(), says("guard:", "the gate")]);
    let was = ["hunt: the wolves", "guard: the gate"];
    shown_until(&bench, &mut ann, &old, was);
    bench.show(&mut ben, &old);
    let gone = sections(&ann)[1];
    bench.spots_sealed();

    let new = handbook(vec![hunt(), says("guard:", "the wolves")]);
    let now = ["hunt: the wolves", "guard: the wolves"];
    bench.kept.busy.store(true, Ordering::Release);
    for _ in 0..3 {
        bench.show(&mut ann, &new);
        assert_eq!(reads(&ann), was, "read on, and waited for by no turn");
    }
    bench.kept.busy.store(false, Ordering::Release);
    shown_until(&bench, &mut ann, &new, now);
    assert_eq!(bench.spots_sealed(), ["view/kept/w/handbook/1"]);
    assert!(
        bench.substrate.read().section_exists(gone),
        "Ben has had no turn since, and reads it"
    );
    bench.show(&mut ben, &new);
    assert_eq!(reads(&ben), now);
    until("the old chapter goes", || {
        !bench.substrate.read().section_exists(gone)
    });
}

/// **A text that cannot stand leaves the old one, and is tried no more**: one too long
/// for its spot, an empty one, one said twice, none at all. One whose seal failed is
/// left out the same way.
#[test]
fn a_failed_edit_leaves_the_old_text() {
    let bench = Bench::new();
    let mut ann = reader(&bench);
    let was = ["hunt: the wolves", "nothing here"];
    shown_until(&bench, &mut ann, &handbook(vec![hunt()]), was);
    bench.spots_sealed();
    let long = "long ".repeat(8);
    for wrong in [
        vec![hunt(), says("guard:", &long)],
        vec![hunt(), says("guard:", "\n\n")],
        vec![hunt(), hunt()],
        vec![None, None],
        vec![],
    ] {
        for _ in 0..2 {
            bench.show(&mut ann, &handbook(wrong.clone()));
            assert_eq!(reads(&ann), was);
        }
    }
    assert!(bench.spots_sealed().is_empty(), "none of it was begun");

    bench.kept.fails.store(true, Ordering::Release);
    let new = handbook(vec![hunt(), says("guard:", "the gate")]);
    bench.show(&mut ann, &new);
    let tried = || bench.sealed.lock().unwrap().len();
    until("it is tried", || tried() == 1);
    for _ in 0..50 {
        bench.show(&mut ann, &new);
        assert_eq!(reads(&ann), was);
        thread::sleep(Duration::from_millis(1));
    }
    assert_eq!(tried(), 1, "not turn after turn");
    bench.kept.fails.store(false, Ordering::Release);
    // Another edit is another text.
    let other = handbook(vec![hunt(), says("guard:", "the wolves")]);
    let now = ["hunt: the wolves", "guard: the wolves"];
    shown_until(&bench, &mut ann, &other, now);
}

/// The substrate in `dir`, once whoever had it has let it go.
fn open(dir: &Path) -> Conversation {
    let mut opened = None;
    until("the substrate opens", || {
        opened = SharedSubstrate::open_in(dir, Admit::Unbound).ok();
        opened.is_some()
    });
    Conversation::from_shared(opened.unwrap())
}

/// **A start reads what stood before it, from its first turn and with no prefill**,
/// under another prompt as well, and takes up the text of today as it takes any edit.
#[test]
fn a_start_reads_the_old_text_first() {
    let dir = tempfile::tempdir().unwrap();
    let old = handbook(vec![hunt(), says("guard:", "the gate")]);
    let was = ["hunt: the wolves", "guard: the gate"];
    {
        let bench = Bench::on(open(dir.path()));
        let mut ann = reader(&bench);
        shown_until(&bench, &mut ann, &old, was);
        bench.substrate.flush_writer();
    }
    let new = handbook(vec![hunt(), says("guard:", "the wolves")]);
    let now = ["hunt: the wolves", "guard: the wolves"];
    {
        let bench = Bench::on(open(dir.path()));
        bench.kept.busy.store(true, Ordering::Release);
        let yaml = with_handbook("you are the gate");
        let mut ann = bench.opens_on(&yaml, "nothing here").unwrap();
        bench.show(&mut ann, &new);
        assert_eq!(reads(&ann), was);
        assert!(bench.spots_sealed().is_empty());
        // What nothing is given for is read on as well: its world is away.
        bench.show(&mut ann, &handbook(vec![]));
        assert_eq!(reads(&ann), was);
        bench.kept.busy.store(false, Ordering::Release);
        shown_until(&bench, &mut ann, &new, now);
        assert_eq!(bench.spots_sealed(), ["view/kept/w/handbook/1"]);
        bench.substrate.flush_writer();
    }
    let bench = Bench::on(open(dir.path()));
    let named = |bench: &Bench| bench.substrate.read().section_streams_under(KEPT).len();
    let mut ann = reader(&bench);
    bench.show(&mut ann, &new);
    assert_eq!(reads(&ann), now);
    assert!(bench.spots_sealed().is_empty());
    assert_eq!(
        named(&bench),
        2,
        "the chapter that was replaced has left the log"
    );
}
