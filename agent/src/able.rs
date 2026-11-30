//! Which agent a device call goes to (`docs/zen_moon_mind.md` §15).
//!
//! Every in-network agent reaches the same devices, but what an agent's build
//! can work differs: one built before WiZ signing sends a change unsigned and
//! the bulb refuses it. So a member does not hand a device call to whichever
//! agent the gateway draws. It asks each agent once per build what it can work
//! ([`BridgeCall::Abilities`](crate::wire::BridgeCall::Abilities)), keeps the
//! answers in [`Declared`], and sends the call to a ready agent declaring the
//! ability the call needs. An agent that cannot answer the question — built
//! before it — declares nothing and is never sent a device call.

use std::collections::HashMap;
use std::sync::Mutex;

use cluster::frame::BuildId;
use cluster::gateway::AgentRow;

/// What each agent declared it can work, with the build it declared it from:
/// asked again only once the agent runs another build.
#[derive(Default)]
pub struct Declared {
    by_node: Mutex<HashMap<u64, (BuildId, Vec<String>)>>,
}

impl Declared {
    /// What agent `node`, running `build`, declared — `None` until it has been
    /// asked on that build.
    pub fn of(&self, node: u64, build: &BuildId) -> Option<Vec<String>> {
        let by_node = self.by_node.lock().unwrap_or_else(|p| p.into_inner());
        by_node
            .get(&node)
            .filter(|(b, _)| b == build)
            .map(|(_, a)| a.clone())
    }

    /// Keep what agent `node`, running `build`, declared.
    pub fn keep(&self, node: u64, build: BuildId, abilities: Vec<String>) {
        let mut by_node = self.by_node.lock().unwrap_or_else(|p| p.into_inner());
        by_node.insert(node, (build, abilities));
    }
}

/// An agent as the choice weighs it: listed and ready.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Candidate {
    pub node: u64,
    pub build: BuildId,
    pub load_milli: u32,
    pub standby: bool,
}

/// The ready agents among `rows`, each with its node read from hex.
pub fn candidates(rows: &[AgentRow]) -> Vec<Candidate> {
    rows.iter()
        .filter(|r| r.state == "ready")
        .filter_map(|r| {
            Some(Candidate {
                node: u64::from_str_radix(&r.node, 16).ok()?,
                build: r.build.clone(),
                load_milli: r.load_milli,
                standby: r.standby,
            })
        })
        .collect()
}

/// The agent among `ready` that `declared` says can do `need`: a regular
/// agent before one standing by, then the least loaded, then the lower node.
/// `None` when none declares it.
pub fn choose(ready: &[Candidate], declared: &Declared, need: &str) -> Option<u64> {
    ready
        .iter()
        .filter(|c| {
            declared
                .of(c.node, &c.build)
                .is_some_and(|a| a.iter().any(|x| x == need))
        })
        .min_by_key(|c| (c.standby, c.load_milli, c.node))
        .map(|c| c.node)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn build(count: u32) -> BuildId {
        BuildId {
            count,
            hash: format!("h{count}"),
            local: String::new(),
        }
    }

    fn candidate(node: u64, count: u32, load_milli: u32, standby: bool) -> Candidate {
        Candidate {
            node,
            build: build(count),
            load_milli,
            standby,
        }
    }

    fn row(node: u64, state: &str, count: u32) -> AgentRow {
        AgentRow {
            node: format!("{node:016x}"),
            host: format!("h{node}"),
            build: build(count),
            state: state.into(),
            os: "windows".into(),
            cores: 8,
            load_milli: 1_500,
            mem_free_mib: 0,
            slots_free: 1,
            jobs: 0,
            toolchains: Vec::new(),
            low_priority: false,
            standby: false,
            repos: Vec::new(),
            connected_ms: 0,
        }
    }

    fn wiz() -> Vec<String> {
        vec!["sonos".into(), "wiz-signed".into(), "wake".into()]
    }

    /// **A WiZ change goes only to an agent declaring it signs**: an agent
    /// that declared nothing — built before the question — is passed over
    /// however idle, and with no agent declaring it there is none to send to.
    #[test]
    fn a_call_goes_only_to_an_agent_declaring_its_need() {
        let declared = Declared::default();
        let (old, new) = (
            candidate(1, 5859, 0, false),
            candidate(2, 5900, 4_000, false),
        );
        declared.keep(1, build(5859), Vec::new());
        declared.keep(2, build(5900), wiz());
        assert_eq!(
            choose(&[old.clone(), new.clone()], &declared, "wiz-signed"),
            Some(2)
        );
        assert_eq!(choose(&[old], &declared, "wiz-signed"), None);
        assert_eq!(choose(&[new], &declared, "androidtv"), None);
    }

    /// **Among the agents able, a regular one comes before a standby one,
    /// then the least loaded, then the lower node.**
    #[test]
    fn the_least_loaded_regular_agent_is_chosen() {
        let declared = Declared::default();
        for node in 1..=4 {
            declared.keep(node, build(9), wiz());
        }
        let ready = [
            candidate(1, 9, 0, true),
            candidate(2, 9, 3_000, false),
            candidate(3, 9, 1_000, false),
            candidate(4, 9, 1_000, false),
        ];
        assert_eq!(choose(&ready, &declared, "wiz-signed"), Some(3));
        assert_eq!(choose(&ready[..1], &declared, "wiz-signed"), Some(1));
    }

    /// **What an agent declared holds for its build alone**: once it runs
    /// another build it has declared nothing until it is asked again.
    #[test]
    fn a_declaration_lapses_with_a_new_build() {
        let declared = Declared::default();
        declared.keep(7, build(5859), Vec::new());
        assert_eq!(declared.of(7, &build(5859)), Some(Vec::new()));
        assert_eq!(declared.of(7, &build(5900)), None);
        declared.keep(7, build(5900), wiz());
        assert_eq!(declared.of(7, &build(5900)), Some(wiz()));
        let ready = [candidate(7, 5900, 0, false)];
        assert_eq!(choose(&ready, &declared, "wiz-signed"), Some(7));
    }

    /// **Only ready agents are candidates**, each by its node read from hex.
    #[test]
    fn only_ready_agents_are_candidates() {
        let rows = [
            row(0xa6be, "ready", 1),
            row(2, "disabled", 1),
            row(3, "loading", 1),
        ];
        assert_eq!(
            candidates(&rows),
            [Candidate {
                node: 0xa6be,
                build: build(1),
                load_milli: 1_500,
                standby: false,
            }]
        );
    }
}
