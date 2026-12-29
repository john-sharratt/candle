//! The battery's arms (`docs/unbounded_agents.md` §9.12, *Arms*). The seven
//! memory arms are each a setting of the turn's three retrieval dials, sent as
//! the chat request's `seed`, `projection` and `reprojection` fields. The
//! baselines project nothing: R1 is handed the files a BM25 ranking of the
//! repository retrieves for the question (`rag/`), R2 the same ranking filled
//! to the memory's own budget in the model's tokens (`rag/token_budget.rs`),
//! and T1 may call the daemon's tools to read the repository itself. CT1 is
//! C1's memory with T1's tools and T1's instruction, as the daemon serves its
//! users: it differs from T1 in the memory alone. P1 is
//! handed, as R1 is and under R1's budget, the files provenance selection
//! placed when C1 asked the question (`selected.rs`): the two differ only in
//! who chose them.
//!
//! **An arm that projects nothing selects only at its opening.** The daemon
//! reads an absent `reprojection` as its configured one, which re-selects as
//! the turn reasons: its reasoning windows then widen the knowledge base and
//! its boundaries place what they chose, whatever the projection level
//! (`candle_conversation::scheduler::reasoning_widen`). `opening` runs no
//! decode boundary, so no window is read; and at the opening a `minimal`
//! projection gives every kind of the knowledge base a cap of nothing, which
//! leaves the seed files alone. The run refuses an answer of such an arm that
//! was placed anything more (`placement::beyond_the_seed`).
//!
//! The probe arms ([`PROBES`]) ask where the selected files are best placed.
//! Each takes P1's selection — one C1 ask per question, shared by the three —
//! and runs on the daemon's passthrough route, whose context is the request's
//! own (`probe.rs`): S1 places the files at the end of the system prompt, M1
//! in a system block of their own after it, U1 in the user message ahead of
//! the question, S2 at the end of the system prompt behind the seed files,
//! under a budget four times P1's, and Q1 as S1 in Qwen-Agent's knowledge
//! format. They are asked only when named.

use serde::Serialize;
use serde_json::{json, Value};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord, Serialize)]
pub enum Arm {
    A0,
    A1,
    D1,
    B0,
    B1,
    C0,
    C1,
    R1,
    R2,
    P1,
    T1,
    CT1,
    S1,
    M1,
    U1,
    S2,
    Q1,
    E1,
    K1,
    L1,
}

/// D1 in a share of its room: the composer's balanced provenance. Asked only when
/// `--arms` names it.
pub const LIGHT: [Arm; 1] = [Arm::L1];

/// The probe arms: asked only when `--arms` names them.
pub const PROBES: [Arm; 5] = [Arm::S1, Arm::M1, Arm::U1, Arm::S2, Arm::Q1];

/// The arms held to a calibration set (`docs/conversation_experience.md` §3.2):
/// E1 is C1 drawing on the set `--set` names and on no other conversation. Asked
/// only when `--arms` names it.
pub const HELD: [Arm; 1] = [Arm::E1];

/// C1 with its sections' knots and twigs read live over their sealed bodies
/// (`docs/knots_and_twigs.md`). Asked only when `--arms` names it.
pub const ANCHORED: [Arm; 1] = [Arm::K1];

/// The parts whose fences K1 reads live: those of at least this many tokens.
pub const TWIGS: u16 = 32;

/// Every arm, in the order the paper tables them.
pub const ARMS: [Arm; 12] = [
    Arm::A0,
    Arm::A1,
    Arm::D1,
    Arm::B0,
    Arm::B1,
    Arm::C0,
    Arm::C1,
    Arm::R1,
    Arm::R2,
    Arm::P1,
    Arm::T1,
    Arm::CT1,
];

/// One contrast: `(name, arm, against)`, tested as `arm − against`.
pub type Contrast = (&'static str, Arm, Arm);

/// The five contrasts the paper pre-registers: its primary family, Holm-
/// corrected across the five.
pub const CONTRASTS: [Contrast; 5] = [
    ("The memory", Arm::C1, Arm::A1),
    ("Reasoning-time reprojection", Arm::C1, Arm::B1),
    ("Continuous against retrieve-once", Arm::C1, Arm::D1),
    (
        "Reasoning-time reprojection without the seed",
        Arm::C0,
        Arm::B0,
    ),
    ("The seed files", Arm::C1, Arm::C0),
];

/// The memory against the two baselines, and retrieval against the seed files
/// alone for reference: the secondary family, Holm-corrected across the
/// contrasts of it the answers can test.
pub const SECONDARY: [Contrast; 7] = [
    (
        "Provenance memory against retrieval-augmented generation",
        Arm::C1,
        Arm::R1,
    ),
    (
        "Provenance memory against retrieval-augmented generation at the memory's budget",
        Arm::C1,
        Arm::R2,
    ),
    (
        "Retrieval-augmented generation at the memory's budget against its own",
        Arm::R2,
        Arm::R1,
    ),
    (
        "Provenance selection against BM25 retrieval, both read as text",
        Arm::P1,
        Arm::R1,
    ),
    ("Provenance memory against tool use", Arm::C1, Arm::T1),
    ("Memory and tools against tools alone", Arm::CT1, Arm::T1),
    (
        "Retrieval-augmented generation against the seed files",
        Arm::R1,
        Arm::A1,
    ),
];

impl Arm {
    pub fn id(self) -> &'static str {
        match self {
            Arm::A0 => "a0",
            Arm::A1 => "a1",
            Arm::D1 => "d1",
            Arm::B0 => "b0",
            Arm::B1 => "b1",
            Arm::C0 => "c0",
            Arm::C1 => "c1",
            Arm::R1 => "r1",
            Arm::R2 => "r2",
            Arm::P1 => "p1",
            Arm::T1 => "t1",
            Arm::CT1 => "ct1",
            Arm::S1 => "s1",
            Arm::M1 => "m1",
            Arm::U1 => "u1",
            Arm::S2 => "s2",
            Arm::Q1 => "q1",
            Arm::E1 => "e1",
            Arm::K1 => "k1",
            Arm::L1 => "l1",
        }
    }

    pub fn of(id: &str) -> Option<Self> {
        ARMS.into_iter()
            .chain(PROBES)
            .chain(HELD)
            .chain(ANCHORED)
            .chain(LIGHT)
            .find(|a| a.id() == id)
    }

    /// Whether the arm runs on the passthrough route with P1's selection.
    pub fn probe(self) -> bool {
        PROBES.contains(&self)
    }

    /// Whether the arm's conversation opens on its seed files.
    pub fn seed(self) -> bool {
        matches!(
            self,
            Arm::A1 | Arm::D1 | Arm::B1 | Arm::C1 | Arm::CT1 | Arm::E1 | Arm::K1 | Arm::L1
        )
    }

    /// Whether the arm projects the memory at all.
    pub fn projects(self) -> bool {
        !matches!(
            self,
            Arm::A0 | Arm::A1 | Arm::R1 | Arm::R2 | Arm::P1 | Arm::T1
        ) && !self.probe()
    }

    /// Whether the arm's prompt carries the files a BM25 ranking retrieved.
    pub fn retrieves(self) -> bool {
        matches!(self, Arm::R1 | Arm::R2)
    }

    /// The tools mode the arm's turns run in, as the chat request's `tools`
    /// names it. T1 asks for `restricted`: the battery speaks as a `user`
    /// (`host/roles.yaml`), for whom `comprehensive` is served as
    /// `restricted` anyway (`zend::access`), and restricted holds the
    /// workspace's read and search tools.
    pub fn tools(self) -> &'static str {
        match self {
            Arm::T1 | Arm::CT1 => "restricted",
            _ => "none",
        }
    }

    /// The retrieval dials the arm's requests carry. An arm that projects
    /// nothing selects only at its opening, where a minimal projection places
    /// none of the knowledge base: left unnamed, its reprojection is the
    /// daemon's configured one, which places the memory as the turn reasons.
    /// A probe arm asks on the passthrough route, which reads no dial.
    pub fn dials(self) -> Value {
        let reprojection = match self {
            Arm::S1 | Arm::M1 | Arm::U1 | Arm::S2 | Arm::Q1 => None,
            Arm::A0
            | Arm::A1
            | Arm::R1
            | Arm::R2
            | Arm::P1
            | Arm::T1
            | Arm::D1
            | Arm::L1 => Some("opening"),
            Arm::B0 | Arm::B1 => Some("held"),
            Arm::C0 | Arm::C1 | Arm::CT1 | Arm::E1 | Arm::K1 => Some("full"),
        };
        let mut d = json!({
            "seed": self.seed(),
            "projection": match self {
                Arm::L1 => "light",
                _ if self.projects() => "full",
                _ => "minimal",
            },
        });
        if let Some(r) = reprojection {
            d["reprojection"] = json!(r);
        }
        d
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Each arm is the row the paper's table gives it.**
    #[test]
    fn each_arm_sets_the_dials_its_row_names() {
        let rows: Vec<(&str, Value, &str)> = ARMS
            .iter()
            .map(|a| (a.id(), a.dials(), a.tools()))
            .collect();
        assert_eq!(
            rows,
            vec![
                (
                    "a0",
                    json!({"seed": false, "projection": "minimal", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "a1",
                    json!({"seed": true, "projection": "minimal", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "d1",
                    json!({"seed": true, "projection": "full", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "b0",
                    json!({"seed": false, "projection": "full", "reprojection": "held"}),
                    "none"
                ),
                (
                    "b1",
                    json!({"seed": true, "projection": "full", "reprojection": "held"}),
                    "none"
                ),
                (
                    "c0",
                    json!({"seed": false, "projection": "full", "reprojection": "full"}),
                    "none"
                ),
                (
                    "c1",
                    json!({"seed": true, "projection": "full", "reprojection": "full"}),
                    "none"
                ),
                (
                    "r1",
                    json!({"seed": false, "projection": "minimal", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "r2",
                    json!({"seed": false, "projection": "minimal", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "p1",
                    json!({"seed": false, "projection": "minimal", "reprojection": "opening"}),
                    "none"
                ),
                (
                    "t1",
                    json!({"seed": false, "projection": "minimal", "reprojection": "opening"}),
                    "restricted"
                ),
                (
                    "ct1",
                    json!({"seed": true, "projection": "full", "reprojection": "full"}),
                    "restricted"
                ),
            ]
        );
        assert_eq!(Arm::of("b1"), Some(Arm::B1));
        assert_eq!(Arm::of("t1"), Some(Arm::T1));
        assert_eq!(Arm::of("r2"), Some(Arm::R2));
        assert_eq!(Arm::of("x"), None);
        assert_eq!(Arm::of("e1"), Some(Arm::E1));
        assert_eq!(Arm::E1.dials(), Arm::C1.dials());
        assert_eq!(Arm::of("k1"), Some(Arm::K1));
        assert_eq!(Arm::K1.dials(), Arm::C1.dials());
        assert_eq!(Arm::of("l1"), Some(Arm::L1));
        assert_eq!(
            Arm::L1.dials(),
            json!({"seed": true, "projection": "light", "reprojection": "opening"})
        );
        assert!(!Arm::R1.projects() && !Arm::P1.projects() && !Arm::T1.projects());
        assert!(!Arm::R2.projects());
    }

    /// **Every arm names its reprojection**: none is left to the daemon's
    /// configured one, which re-selects as the turn reasons. An arm that
    /// projects nothing selects only at its opening.
    #[test]
    fn no_arm_leaves_its_reprojection_to_the_daemon() {
        let named: Vec<(&str, Value)> = ARMS
            .iter()
            .map(|a| (a.id(), a.dials()["reprojection"].clone()))
            .collect();
        assert_eq!(
            named,
            vec![
                ("a0", json!("opening")),
                ("a1", json!("opening")),
                ("d1", json!("opening")),
                ("b0", json!("held")),
                ("b1", json!("held")),
                ("c0", json!("full")),
                ("c1", json!("full")),
                ("r1", json!("opening")),
                ("r2", json!("opening")),
                ("p1", json!("opening")),
                ("t1", json!("opening")),
                ("ct1", json!("full")),
            ]
        );
        assert!(ARMS
            .iter()
            .filter(|a| !a.projects())
            .all(|a| a.dials()["projection"] == json!("minimal")));
    }

    /// **The two BM25 arms are the ones that retrieve**, and neither projects.
    #[test]
    fn the_bm25_arms_retrieve() {
        let retrieving: Vec<Arm> = ARMS.into_iter().filter(|a| a.retrieves()).collect();
        assert_eq!(retrieving, vec![Arm::R1, Arm::R2]);
        assert!(PROBES.iter().all(|a| !a.retrieves()));
    }

    /// **The probe arms are named, project nothing, and are no paper arm.**
    #[test]
    fn the_probe_arms_stand_apart() {
        assert_eq!(PROBES.map(Arm::id), ["s1", "m1", "u1", "s2", "q1"]);
        assert_eq!(Arm::of("s2"), Some(Arm::S2));
        assert!(PROBES
            .iter()
            .all(|a| a.probe() && !a.projects() && !a.seed()));
        assert!(PROBES.iter().all(|a| !ARMS.contains(a)));
        assert!(!Arm::P1.probe());
    }

    /// **The primary family is the five the paper pre-registers**, and the
    /// secondary family sets the memory against the two baselines.
    #[test]
    fn the_families_hold_their_contrasts() {
        let primary: Vec<(Arm, Arm)> = CONTRASTS.iter().map(|&(_, a, b)| (a, b)).collect();
        assert_eq!(
            primary,
            vec![
                (Arm::C1, Arm::A1),
                (Arm::C1, Arm::B1),
                (Arm::C1, Arm::D1),
                (Arm::C0, Arm::B0),
                (Arm::C1, Arm::C0),
            ]
        );
        let secondary: Vec<(Arm, Arm)> = SECONDARY.iter().map(|&(_, a, b)| (a, b)).collect();
        assert_eq!(
            secondary,
            vec![
                (Arm::C1, Arm::R1),
                (Arm::C1, Arm::R2),
                (Arm::R2, Arm::R1),
                (Arm::P1, Arm::R1),
                (Arm::C1, Arm::T1),
                (Arm::CT1, Arm::T1),
                (Arm::R1, Arm::A1)
            ]
        );
    }
}
