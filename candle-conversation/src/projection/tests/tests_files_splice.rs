//! The knowledge base's files spliced into the system prompt
//! (`docs/provenance_system_collection.md` §3, §4).

use std::collections::HashMap;
use std::sync::Arc;

use super::*;
use crate::files::names::chunk_name;
use crate::files::scope::{Candidate, RangeScope};
use crate::files::{
    ChunkRecord, FileKey, FileUnit, FilesPin, LineSpan, MandatoryFiles, MemberRef, PlacedFile,
    SectionGroups, SectionKey, SectionRun, SectionStanding,
};
use crate::persistence::content_hash::ContentHash;
use crate::persistence::streams::ContentAddress;
use crate::projection::project::{files_splice, ProjectionSegment, SealedKind};
use crate::projection::SystemPromptItem;

const YAML: &str = r#"
system_prompt:
  sections:
    - id: alpha
      content: "alpha"
layers:
  - name: code_reading
    window: 4000
    score_formula: max
    budget:
      priority: 20
    summary: &summary
      turns:
        max_tokens: 256
        user: { system_prompt: c, user_prompt: c }
        assistant: { system_prompt: c, user_prompt: c }
    groups:
      - id: scopes
        selection: { kind: working_set, share: readings }
  - name: dialogue
    window: 4000
    score_formula: max
    budget:
      priority: 100
    summary: *summary
    groups:
      - id: convo
        selection:
          kind: conversation
          recent: 4
          historical_top_k: 4
"#;

fn member(tokens: u32) -> MemberRef {
    MemberRef {
        address: ContentAddress {
            prefix_hash: ContentHash::ZERO,
            section_hash: ContentHash::ZERO,
        },
        tokens,
    }
}

fn record(path: &str, spans: &[(u32, u32)]) -> FileRecord {
    FileRecord {
        content_key: format!("v1:{path}@b"),
        path: path.into(),
        blob: "b".into(),
        unit: FileUnit::File,
        lines: spans.last().map_or(0, |s| s.1),
        lang: "rs".into(),
        branches: vec![],
        chunks: spans
            .iter()
            .map(|&(first, last)| ChunkRecord {
                lines: LineSpan { first, last },
                member: member(100),
            })
            .collect(),
        sealed_by: 0,
        groups: None,
        headers: None,
    }
}

/// Every section of `file`, of `records`, in line order.
fn sections_of(records: &[FileRecord], file: FileKey) -> Vec<SectionKey> {
    records
        .iter()
        .find(|r| r.key() == file)
        .map_or(Vec::new(), FileRecord::section_keys)
}

/// A resolver holding `records`, every member registered, and a files set
/// of the readings kind in which every section of each file of `momentum`
/// stands at its file's momentum — less a thousandth per section after the
/// first, so a file's sections rank in line order — and `placed`'s files'
/// sections the range as last placed, the first at the top.
fn resolver(
    b: &Builder,
    records: &[FileRecord],
    momentum: &[(FileKey, f32)],
    placed: Vec<FileKey>,
) -> (MockResolver, HashMap<String, SectionId>) {
    let scopes = b.id_for_group("scopes").unwrap();
    let mut members: HashMap<String, SectionId> = HashMap::new();
    let mut next = 500u32;
    let mut id = |name: String, members: &mut HashMap<String, SectionId>| {
        next += 1;
        members.insert(name, SectionId::new(next));
    };
    for r in records {
        for c in &r.chunks {
            id(chunk_name(&r.path, &r.blob, c.lines), &mut members);
        }
    }
    let mut set = FilesSet::default();
    for &(f, m) in momentum {
        for (i, s) in sections_of(records, f).into_iter().enumerate() {
            let standing = SectionStanding {
                momentum: m - i as f32 / 1_000.0,
                kind: scopes,
                file: f,
            };
            Arc::make_mut(&mut set.members).insert(s, standing);
        }
    }
    if !placed.is_empty() {
        let mut scope = RangeScope::new(usize::MAX / 2);
        for f in placed {
            let first = |s: SectionKey| {
                let r = records
                    .iter()
                    .find(|r| r.key() == f)
                    .expect("a placed file");
                let i = r.section_keys().iter().position(|&k| k == s).unwrap();
                r.chunks[i].lines.first
            };
            for s in sections_of(records, f) {
                let c = Candidate {
                    key: s,
                    tokens: 100,
                    file: f,
                    first: first(s),
                    head: false,
                };
                scope.enter(c, false);
            }
        }
        set.set_scope(scope);
        // Placed by the last question: this projection opens the next one's.
        set.opened = false;
    }
    let mut mock = MockResolver::new();
    mock.files = Some(set);
    mock.file_records = records.to_vec();
    mock.members = members.clone();
    (mock, members)
}

fn ids(segments: &[ProjectionSegment]) -> Vec<SectionId> {
    segments
        .iter()
        .map(|s| match s {
            ProjectionSegment::Sealed(SealedKind::Section(r)) => r.id,
            other => panic!("not a section: {other:?}"),
        })
        .collect()
}

/// **The opening places the strongest file at the top of the range, nearest
/// the question, and each file's sections together in line order**
/// (`docs/placed_section_layout.md` §3.2): b (900) at the top, a (800) in
/// front of it, its first lines furthest from the question — so from the
/// front of the range to its top the prompt reads a 1-200, a 401-600, b,
/// nothing between them.
#[test]
fn the_opening_places_the_strongest_at_the_top() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 200), (401, 600)]);
    let fb = record("candle/b.rs", &[(1, 50)]);
    let records = [fa.clone(), fb.clone()];
    let (mock, m) = resolver(
        &b,
        &records,
        &[(fa.key(), 800.0), (fb.key(), 900.0)],
        vec![],
    );
    let splice = files_splice(b.schema(), &mock, |_| 10_000, true, true);
    assert_eq!(splice.order(), vec![fa.key(), fb.key()]);
    // Each run names the lines of the sections it placed, in the order they
    // sit.
    assert_eq!(
        splice.placed[0],
        PlacedFile {
            file: fa.key(),
            chunks: vec![
                LineSpan {
                    first: 1,
                    last: 200
                },
                LineSpan {
                    first: 401,
                    last: 600
                },
            ],
        }
    );
    assert_eq!(
        ids(&splice.segments),
        vec![
            m[&chunk_name(
                "candle/a.rs",
                "b",
                LineSpan {
                    first: 1,
                    last: 200
                }
            )],
            m[&chunk_name(
                "candle/a.rs",
                "b",
                LineSpan {
                    first: 401,
                    last: 600
                }
            )],
            m[&chunk_name("candle/b.rs", "b", LineSpan { first: 1, last: 50 })],
        ]
    );
    let scope = splice.scope.expect("a free knowledge base keeps its range");
    assert_eq!(
        scope.sections().map(|e| e.key).collect::<Vec<_>>(),
        vec![fb.section_key(0), fa.section_key(1), fa.section_key(0)]
    );
}

/// **A ranked section brings its group, and the range keeps the group cap**
/// (`docs/placed_section_layout.md` §3.5c): only a's last section ranks; a
/// is code — its head 0 — with an `impl` over sections 2-3, so the opening
/// places 0, 2 and 3, not 1, in line order. The cap is an eighth of the
/// readings' 10,000.
#[test]
fn a_ranked_section_brings_its_group() {
    let b = Builder::from_yaml(YAML).unwrap();
    let mut fa = record(
        "candle/a.rs",
        &[(1, 100), (101, 200), (201, 300), (301, 400)],
    );
    fa.groups = Some(SectionGroups {
        head: true,
        runs: vec![SectionRun { first: 2, last: 3 }],
    });
    let fb = record("candle/b.rs", &[(1, 50)]);
    let records = [fa.clone(), fb.clone()];
    let (mut mock, _) = resolver(&b, &records, &[(fb.key(), 900.0)], vec![]);
    let set = mock.files.as_mut().unwrap();
    let standing = SectionStanding {
        momentum: 950.0,
        kind: b.id_for_group("scopes").unwrap(),
        file: fa.key(),
    };
    Arc::make_mut(&mut set.members).insert(fa.section_key(3), standing);
    let splice = files_splice(b.schema(), &mock, |_| 10_000, true, true);
    let scope = splice.scope.expect("a free knowledge base keeps its range");
    assert_eq!(scope.group_cap, 1_250);
    assert_eq!(
        scope.sections().map(|e| e.key).collect::<Vec<_>>(),
        vec![
            fa.section_key(3),
            fa.section_key(2),
            fa.section_key(0),
            fb.section_key(0)
        ]
    );
    assert!(scope.entry(fa.section_key(0)).unwrap().head);
}

/// **A pinned knowledge base holds its one file whole, or nothing**: pinned
/// to a, a's every section is placed under a cap that holds none of it, in
/// line order — its first section in front, its second beside the question —
/// b is left out though stronger; pinned empty, nothing is placed.
#[test]
fn a_pinned_knowledge_base_holds_its_file_whole_or_nothing() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 200), (201, 260)]);
    let fb = record("candle/b.rs", &[(1, 10)]);
    let records = [fa.clone(), fb.clone()];
    let (mut mock, m) = resolver(
        &b,
        &records,
        &[(fa.key(), 100.0), (fb.key(), 900.0)],
        vec![],
    );
    mock.files.as_mut().unwrap().pin = FilesPin::Only(fa.section_keys());
    let splice = files_splice(b.schema(), &mock, |_| 0, true, true);
    assert_eq!(splice.order(), vec![fa.key()]);
    assert_eq!(
        ids(&splice.segments),
        vec![
            m[&chunk_name(
                "candle/a.rs",
                "b",
                LineSpan {
                    first: 1,
                    last: 200
                }
            )],
            m[&chunk_name(
                "candle/a.rs",
                "b",
                LineSpan {
                    first: 201,
                    last: 260
                }
            )],
        ]
    );
    let scope = splice
        .scope
        .expect("a pinned knowledge base keeps its range");
    assert!(
        scope.sections().all(|e| e.mandatory),
        "no pinned section leaves"
    );
    mock.files.as_mut().unwrap().pin = FilesPin::Empty;
    let empty = files_splice(b.schema(), &mock, |_| 10_000, true, true);
    assert!(empty.placed.is_empty());
    assert!(empty.segments.is_empty());
    assert!(empty.sections.is_empty());
    assert!(empty.scope.is_none(), "an empty pin keeps no range");
}

/// **Pinned files sit in the pin's order, whatever ranks them**: a pinned in
/// front of b keeps the front though stronger, and b stands beside the
/// question.
#[test]
fn pinned_files_sit_in_the_pins_order() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 10)]);
    let fb = record("candle/b.rs", &[(1, 10)]);
    let records = [fa.clone(), fb.clone()];
    let (mut mock, m) = resolver(
        &b,
        &records,
        &[(fa.key(), 900.0), (fb.key(), 100.0)],
        vec![],
    );
    mock.files.as_mut().unwrap().pin =
        FilesPin::Only([fa.section_keys(), fb.section_keys()].concat());
    let splice = files_splice(b.schema(), &mock, |_| 0, true, true);
    assert_eq!(splice.order(), vec![fa.key(), fb.key()]);
    let chunk = |path: &str| m[&chunk_name(path, "b", LineSpan { first: 1, last: 10 })];
    assert_eq!(
        ids(&splice.segments),
        vec![chunk("candle/a.rs"), chunk("candle/b.rs")]
    );
}

/// **Of a pin larger than the range, the files nearest the question are
/// placed**: a, b and c at 100 tokens each in a 250-token range — a, the
/// furthest, is left out, and b and c keep the pin's order.
#[test]
fn a_pin_larger_than_the_range_keeps_what_is_nearest_the_question() {
    let yaml = YAML.replace(
        "  sections:\n    - id: alpha\n      content: \"alpha\"\n",
        concat!(
            "  items:\n",
            "    - kind: section\n      id: alpha\n      content: \"alpha\"\n",
            "    - kind: collection\n      name: files\n",
            "      selection: { kind: always_visible }\n",
            "      range: { tokens: 250 }\n      sections: []\n",
        ),
    );
    let b = Builder::from_yaml(&yaml).unwrap();
    let [fa, fb, fc] = ["a", "b", "c"].map(|f| record(&format!("candle/{f}.rs"), &[(1, 10)]));
    let records = [fa.clone(), fb.clone(), fc.clone()];
    let (mut mock, _) = resolver(&b, &records, &[], vec![]);
    mock.files.as_mut().unwrap().pin =
        FilesPin::Only(records.iter().flat_map(FileRecord::section_keys).collect());
    let splice = files_splice(b.schema(), &mock, |_| 0, true, true);
    assert_eq!(splice.order(), vec![fb.key(), fc.key()]);
}

/// **A pinned knowledge base is placed for a target whose layer declares no
/// working set** — a calibration's draft and frames fork the files layer's
/// base, which has none: the pinned file sits where the `files` collection is
/// declared, after `files_open`, and an unpinned set on the same target places
/// nothing.
#[test]
fn a_pinned_knowledge_base_is_placed_for_a_layer_with_no_working_set() {
    const PINNED_YAML: &str = r#"
system_prompt:
  items:
    - kind: section
      id: alpha
      content: "alpha"
    - kind: section
      id: files_open
      content: "kb"
    - kind: collection
      name: files
      selection: { kind: always_visible }
      sections: []
layers:
  - name: code_reading
    window: 4000
    score_formula: max
    budget:
      priority: 20
    summary:
      turns:
        max_tokens: 256
        user: { system_prompt: c, user_prompt: c }
        assistant: { system_prompt: c, user_prompt: c }
    groups:
      - id: scopes
        selection: { kind: working_set, share: readings }
"#;
    let b = Builder::from_yaml(PINNED_YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 10)]);
    let (mut mock, m) = resolver(&b, std::slice::from_ref(&fa), &[(fa.key(), 900.0)], vec![]);
    let target = ProjectionTarget {
        layer: b.id_for_layer("code_reading").unwrap(),
        group: b.id_for_group("scopes").unwrap(),
        timeline: TimelineId::for_test(1),
    };
    let free = b.project(target, &mock);
    assert!(
        free.files_placed.is_empty(),
        "no working set: provenance places nothing"
    );
    mock.files.as_mut().unwrap().pin = FilesPin::Only(fa.section_keys());
    let proj = b.project(target, &mock);
    assert_eq!(proj.files_order(), fa.section_keys());
    let first = m[&chunk_name("candle/a.rs", "b", LineSpan { first: 1, last: 10 })];
    let sections: Vec<SectionId> = proj
        .segments
        .iter()
        .filter_map(|s| match s {
            ProjectionSegment::Sealed(SealedKind::Section(r)) => Some(r.id),
            _ => None,
        })
        .collect();
    let kb = b.schema().system_prompt.items.iter().find_map(|i| match i {
        SystemPromptItem::Section(s) if s.name == "files_open" => Some(s.id),
        _ => None,
    });
    let at = sections.iter().position(|&s| Some(s) == kb).unwrap();
    assert_eq!(sections[at + 1], first, "the file follows files_open");
}

/// **What is placed keeps its place and a newcomer enters beside the
/// question**: a in front of b, a now the stronger, and c, new and weakest — c
/// still stands last, and neither a nor b is passed (`docs/section_scaffold.md`).
#[test]
fn a_newcomer_enters_after_what_is_placed() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 10)]);
    let fb = record("candle/b.rs", &[(1, 10)]);
    let fc = record("candle/c.rs", &[(1, 10)]);
    let records = [fa.clone(), fb.clone(), fc.clone()];
    let (mock, _) = resolver(
        &b,
        &records,
        &[(fa.key(), 900.0), (fb.key(), 500.0), (fc.key(), 100.0)],
        vec![fa.key(), fb.key()],
    );
    assert_eq!(
        files_splice(b.schema(), &mock, |_| 10_000, true, true).order(),
        vec![fa.key(), fb.key(), fc.key()]
    );
}

/// **The mandatory files open a free knowledge base, whole and outside the
/// caps, at the range's front, and the seed dial leaves them out**: m, bigger
/// than the cap, is placed whole at the front, a's one section (under a
/// 150-token cap) beside the question; with the dial off, a alone; on a
/// turn with no tools, the tool-free files alone, so m, which mentions tools,
/// is left out. A pinned knowledge base holds its pin alone.
#[test]
fn the_mandatory_files_open_a_free_knowledge_base() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fm = record("candle/README.md", &[(1, 200), (201, 300)]);
    let fa = record("candle/a.rs", &[(1, 10)]);
    let records = [fm.clone(), fa.clone()];
    let (mut mock, _) = resolver(&b, &records, &[(fm.key(), 10.0), (fa.key(), 900.0)], vec![]);
    mock.mandatory_files = MandatoryFiles {
        with_tools: vec!["candle/README.md".into(), "candle/AGENTS.md".into()],
        without_tools: Vec::new(),
    };
    let on = files_splice(b.schema(), &mock, |_| 150, true, true);
    assert_eq!(on.order(), vec![fm.key(), fa.key()]);
    assert_eq!(on.placed[0].chunks.len(), 2, "whole, whatever the cap");
    assert!(
        on.scope
            .as_ref()
            .unwrap()
            .entry(fm.section_key(0))
            .unwrap()
            .mandatory
    );
    assert_eq!(on.segments.len(), 3);
    let off = files_splice(b.schema(), &mock, |_| 150, false, true);
    assert_eq!(off.order(), vec![fa.key()]);
    let no_tools = files_splice(b.schema(), &mock, |_| 150, true, false);
    assert_eq!(no_tools.order(), vec![fa.key()]);
    mock.files.as_mut().unwrap().pin = FilesPin::Only(fa.section_keys());
    let pinned = files_splice(b.schema(), &mock, |_| 150, true, true);
    assert_eq!(pinned.order(), vec![fa.key()]);
}

/// **The question's first reading orders what it opens on, after the
/// mandatory files** (`docs/placed_section_layout.md` §3.2): scanned, b (900)
/// sits beside the question over a (500); the first reading's index read a's
/// sections at 800 and 700, m's at 900 and b's at 100, so a stands beside the
/// question in line order, b in front of it, and m at the range's front, where
/// it stands for every conversation.
#[test]
fn the_first_reading_orders_the_opening_after_the_mandatory() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fm = record("candle/README.md", &[(1, 100)]);
    let fa = record("candle/a.rs", &[(1, 200), (201, 300)]);
    let fb = record("candle/b.rs", &[(1, 10)]);
    let records = [fm.clone(), fa.clone(), fb.clone()];
    let (mut mock, _) = resolver(
        &b,
        &records,
        &[(fa.key(), 500.0), (fb.key(), 900.0)],
        vec![],
    );
    mock.mandatory_files = MandatoryFiles {
        with_tools: vec!["candle/README.md".into()],
        without_tools: Vec::new(),
    };
    assert_eq!(
        files_splice(b.schema(), &mock, |_| 10_000, true, true).order(),
        vec![fm.key(), fa.key(), fb.key()],
        "by the scan alone"
    );
    let rates: HashMap<SectionKey, f32> = [
        (fa.section_key(0), 800.0),
        (fa.section_key(1), 700.0),
        (fm.section_key(0), 900.0),
        (fb.section_key(0), 100.0),
    ]
    .into_iter()
    .collect();
    mock.files.as_mut().unwrap().observe_hits(&rates);
    let read = files_splice(b.schema(), &mock, |_| 10_000, true, true);
    assert_eq!(
        read.sections,
        vec![
            fm.section_key(0),
            fb.section_key(0),
            fa.section_key(0),
            fa.section_key(1)
        ]
    );
}

/// **A file's sections compete apart** (`docs/placed_section_layout.md`
/// §3.5c): a's first section (900) takes the top, b (500) stands in front of
/// it, and a's second (100) no longer fits the 200-token cap — the placed
/// runs are b, a, and each names only what it placed.
#[test]
fn a_files_sections_compete_apart() {
    let b = Builder::from_yaml(YAML).unwrap();
    let fa = record("candle/a.rs", &[(1, 200), (201, 400)]);
    let fb = record("candle/b.rs", &[(1, 10)]);
    let records = [fa.clone(), fb.clone()];
    let (mut mock, _) = resolver(
        &b,
        &records,
        &[(fa.key(), 900.0), (fb.key(), 500.0)],
        vec![],
    );
    let second = fa.section_key(1);
    let set = mock.files.as_mut().unwrap();
    Arc::make_mut(&mut set.members)
        .get_mut(&second)
        .unwrap()
        .momentum = 100.0;
    let splice = files_splice(b.schema(), &mock, |_| 200, true, true);
    assert_eq!(splice.order(), vec![fb.key(), fa.key()]);
    assert_eq!(splice.sections, vec![fb.section_key(0), fa.section_key(0)]);
    assert_eq!(
        splice.placed[1].chunks,
        vec![LineSpan {
            first: 1,
            last: 200
        }]
    );
}
