//! Which agent runs a job (§11.3).
//!
//! A conversation's jobs go to the agent that last ran them — the holder of
//! its lineage key — which keeps incremental builds warm. While that agent has
//! no free job slot the job spills to the **best idle agent**: the one on the
//! machine the table prefers to build on (`builds`, lower first), then with
//! the most idle cores, `cores × (1 − load / cores)`, among the agents that
//! hold the job's repository (with push rights, for a job that pushes) and its
//! toolchain. A job with no holder goes to the best idle agent. When every
//! agent is busy the job queues on its holder, or on the best of them — the
//! agent queues it on its checkout and answers at once, so the gateway never
//! holds a job back.
//!
//! **An agent at low priority** — one sharing its host with a model member
//! (§11.5) — is chosen only when no dedicated agent fit for the job, on a
//! machine the table prefers as much, has a free slot: among machines of one
//! `builds` preference it is never the best idle agent beside a dedicated one,
//! and a lineage it holds moves to a free dedicated agent rather than staying
//! on it. A machine the table prefers to build on is chosen first, low
//! priority or not: the strongest machine is worth sharing.
//!
//! **A standby agent** — one on a host the gateway's `standby_agents` names —
//! is a spare: a job goes to it only when no other ready agent can run the
//! job at all, because they are down, switched off, or hold neither its
//! repository nor its toolchain ([`choose_with_standby`]). An agent that is
//! merely busy is queued on, never spilled past onto a standby one. A job
//! that names its agent (`x-tokera-node`) runs there, standby or not.

use std::cmp::Reverse;
use std::collections::BTreeSet;

use super::registry::MemberView;
use crate::machines::MachineTable;

/// The header a job's lineage travels in: a conversation's id, a fork
/// carrying its parent's.
pub const LINEAGE_HEADER: &str = "x-tokera-lineage";

/// The header naming the repository a job runs in.
pub const REPO_HEADER: &str = "x-tokera-repo";

/// The header naming the program a job starts; absent for a git job.
pub const TOOLCHAIN_HEADER: &str = "x-tokera-toolchain";

/// The header naming the workspace of its own a job builds, by the folder its
/// manifest is in (`zenj`); absent for the repository's own.
pub const WORKSPACE_HEADER: &str = "x-tokera-workspace";

/// The header a job that pushes carries, set to `1`.
pub const PUSH_HEADER: &str = "x-tokera-push";

/// The header addressing one member: an admin's on any request, and a
/// member's on a job stream, reading back a job from the agent that ran it —
/// which the gateway names in the same header on the job's answer.
pub const NODE_HEADER: &str = "x-tokera-node";

/// What a job needs of the agent that runs it.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Need {
    pub repo: String,
    /// The program it starts; `None` for a git job.
    pub toolchain: Option<String>,
    /// The workspace of its own it builds; `None` for the repository's.
    pub workspace: Option<String>,
    /// It pushes to the repository's origin.
    pub push: bool,
}

/// Where a job goes.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Choice {
    Run(u64),
    /// No ready agent holds its repository and toolchain.
    NoAgent,
}

/// Whether `agent` can run a job needing `need`.
///
/// A job that names no repository — a device-bridge job, which works the house
/// network, not a checkout (`docs/zen_moon_mind.md` §15) — needs no repo held
/// and runs on any ready agent; a git job always names one, so it still routes
/// to an agent that holds it.
fn fits(agent: &MemberView, need: &Need) -> bool {
    let holds = need.repo.is_empty()
        || agent
            .repos
            .iter()
            .any(|r| r.name == need.repo && (r.push || !need.push));
    let has = need.toolchain.as_ref().is_none_or(|t| {
        agent
            .capacity
            .as_ref()
            .is_some_and(|c| c.toolchains.contains(t))
    });
    holds && has
}

/// A free slot the jobs handed to it since its last `CAPACITY` have not
/// already taken.
fn free(agent: &MemberView) -> bool {
    agent
        .capacity
        .as_ref()
        .is_some_and(|c| c.slots_free > agent.handed)
}

/// Its idle cores, less one for each job handed to it since its last
/// `CAPACITY`, which that report does not yet show running.
fn idle_cores(agent: &MemberView) -> i64 {
    agent.capacity.as_ref().map_or(i64::MIN, |c| {
        c.idle_cores_milli() - 1_000 * i64::from(agent.handed)
    })
}

fn dedicated(agent: &MemberView) -> bool {
    agent.capacity.as_ref().is_some_and(|c| !c.low_priority)
}

/// Its machine's place among the machines that build, lower first; a machine
/// the table gives no preference comes after every one it does.
fn build_rank(agent: &MemberView, machines: &MachineTable, need: &Need) -> Reverse<u32> {
    let rank = machines.builds_for(&agent.host, need.workspace.as_deref());
    Reverse(rank.unwrap_or(u32::MAX))
}

/// Choose among `ready` agents for a job needing `need`, whose lineage
/// `holder` holds. Among the agents it may go to, the machine table's
/// `builds` preference (`docs/static_placement.md` §2) comes first — before a
/// dedicated agent over one at low priority, and before idle cores: the
/// strongest machine builds whenever it has a slot, though a model member
/// shares it, and a weaker one only while it has none.
///
/// The choice is made at once, never waited on: an agent answers a run the
/// moment it has checked it and queues it on its checkout itself, so a job
/// with nowhere free queues on an agent rather than in the gateway.
pub fn choose(
    ready: &[&MemberView],
    machines: &MachineTable,
    holder: Option<u64>,
    need: &Need,
) -> Choice {
    let fit: Vec<&MemberView> = ready.iter().copied().filter(|a| fits(a, need)).collect();
    if fit.is_empty() {
        return Choice::NoAgent;
    }
    // What one agent is preferred over another for, before idle cores.
    let standing = |a: &MemberView| (build_rank(a, machines, need), dedicated(a));
    let held = holder.and_then(|h| fit.iter().copied().find(|a| a.node == h));
    if let Some(h) = held {
        let outranked = fit.iter().any(|a| free(a) && standing(a) > standing(h));
        if free(h) && !outranked {
            return Choice::Run(h.node);
        }
    }
    let best = |among: &mut dyn Iterator<Item = &&MemberView>| {
        among
            .max_by_key(|a| {
                (
                    build_rank(a, machines, need),
                    dedicated(a),
                    idle_cores(a),
                    Reverse(a.node),
                )
            })
            .map(|a| a.node)
    };
    if let Some(node) = best(&mut fit.iter().filter(|a| free(a))) {
        return Choice::Run(node);
    }
    // Every agent is busy: it queues on its holder, whose build is warm, or
    // on the best of them by the same order — the machine the table prefers
    // to build on, then a dedicated agent, then the most idle cores.
    held.map(|h| h.node)
        .or_else(|| best(&mut fit.iter()))
        .map_or(Choice::NoAgent, Choice::Run)
}

/// The programs the `ready` agents holding `repo` start, in order: what a job
/// refused for its program can run instead.
pub fn programs(ready: &[&MemberView], repo: &str) -> Vec<String> {
    let held = ready
        .iter()
        .filter(|a| a.repos.iter().any(|r| r.name == repo))
        .filter_map(|a| a.capacity.as_ref());
    let every: BTreeSet<&String> = held.flat_map(|c| c.toolchains.iter()).collect();
    every.into_iter().cloned().collect()
}

/// Whether `host` is one `standby` names, in any case: `AlienWorld` and
/// `alienworld` are one machine.
pub fn named_standby(standby: &BTreeSet<String>, host: &str) -> bool {
    standby.iter().any(|s| s.eq_ignore_ascii_case(host))
}

/// [`choose`] among the `ready` agents whose host `standby` does not name,
/// and among the standby ones only when none of the others can run the job.
pub fn choose_with_standby(
    ready: &[&MemberView],
    standby: &BTreeSet<String>,
    machines: &MachineTable,
    holder: Option<u64>,
    need: &Need,
) -> Choice {
    let (spares, regular): (Vec<&MemberView>, Vec<&MemberView>) = ready
        .iter()
        .copied()
        .partition(|a| named_standby(standby, &a.host));
    match choose(&regular, machines, holder, need) {
        Choice::NoAgent => choose(&spares, machines, holder, need),
        chosen => chosen,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::frame::{BuildId, Capacity, MemberState, RepoAd};

    fn agent(node: u64, cores: u16, load_milli: u32, slots_free: u32) -> MemberView {
        MemberView {
            node,
            host: format!("a{node}"),
            card: node,
            app: "agent".into(),
            build: BuildId {
                count: 1,
                hash: "h".into(),
                local: String::new(),
            },
            weight: 1,
            session: node,
            repos: vec![
                RepoAd {
                    name: "candle".into(),
                    origin: "git@h:candle.git".into(),
                    push: true,
                },
                RepoAd {
                    name: "site".into(),
                    origin: "git@h:site.git".into(),
                    push: false,
                },
            ],
            capacity: Some(Capacity {
                state: MemberState::Ready,
                slots_free,
                cores,
                load_milli,
                toolchains: vec!["cargo".into()],
                ..Capacity::default()
            }),
            routes: None,
            high_water: 0,
            applied: Vec::new(),
            lagging: false,
            syncing: false,
            behind: false,
            silent: false,
            in_flight: 0,
            drawing: 0,
            unfollowed: 0,
            handed: 0,
            closing: false,
        }
    }

    fn need(repo: &str, toolchain: Option<&str>, push: bool) -> Need {
        Need {
            repo: repo.into(),
            toolchain: toolchain.map(str::to_string),
            workspace: None,
            push,
        }
    }

    fn cargo() -> Need {
        need("candle", Some("cargo"), false)
    }

    /// [`super::choose`] with a table that ranks no machine for builds.
    fn choose(ready: &[&MemberView], holder: Option<u64>, need: &Need) -> Choice {
        super::choose(ready, &MachineTable::default(), holder, need)
    }

    /// **A workspace with an order of its own is built by it**, and every other
    /// build by the machines' own.
    #[test]
    fn a_workspace_is_built_where_the_table_says() {
        let machines = MachineTable::from_yaml(
            "BlackWorld:\n  builds: 1\n  builds_of: {zenj: 2}\n\
             WhiteWorld:\n  builds: 2\n  builds_of: {zenj: 1}\n",
        )
        .unwrap();
        let (mut bw, mut ww) = (agent(1, 32, 0, 1), beside(2, 8, 4_000, 1));
        bw.host = "BlackWorld".into();
        ww.host = "WhiteWorld".into();
        let zenj = Need {
            workspace: Some("zenj".into()),
            ..cargo()
        };
        let picked = |ww: &MemberView, holder, need: &Need| {
            super::choose(&[&bw, ww], &machines, holder, need)
        };
        assert_eq!(picked(&ww, None, &zenj), Choice::Run(2));
        assert_eq!(picked(&ww, Some(1), &zenj), Choice::Run(2));
        assert_eq!(picked(&ww, None, &cargo()), Choice::Run(1));
        ww.handed = 1;
        assert_eq!(picked(&ww, None, &zenj), Choice::Run(1), "WhiteWorld full");
    }

    /// **The machine the table prefers to build on takes the job** while it has
    /// a slot — at low priority beside a model member, and with fewer idle
    /// cores than another; full, the next does; a machine the table ranks
    /// nowhere comes last. A lineage stays on BlackWorld beside a free
    /// dedicated agent, spills off it at once while it is busy, and moves off
    /// a holder a free agent outranks.
    #[test]
    fn the_preferred_build_machine_builds_first() {
        let machines = MachineTable::from_yaml(
            "BlackWorld:\n  builds: 1\nAlienWorld:\n  builds: 2\nWhiteWorld: {}\n",
        )
        .unwrap();
        let mut bw = beside(1, 8, 4_000, 1);
        bw.host = "BlackWorld".into();
        let mut aw = agent(2, 16, 0, 1);
        aw.host = "AlienWorld".into();
        let mut ww = agent(3, 32, 0, 1);
        ww.host = "WhiteWorld".into();
        let ready = [&ww, &aw, &bw];
        assert_eq!(
            super::choose(&ready, &machines, None, &cargo()),
            Choice::Run(1),
            "BlackWorld, with the fewest idle cores"
        );
        assert_eq!(
            super::choose(&ready, &machines, Some(1), &cargo()),
            Choice::Run(1),
            "a lineage on BlackWorld stays there, though AlienWorld is dedicated"
        );
        bw.handed = 1;
        let ready = [&ww, &aw, &bw];
        assert_eq!(
            super::choose(&ready, &machines, Some(1), &cargo()),
            Choice::Run(2),
            "a busy BlackWorld holder is spilled from at once"
        );
        assert_eq!(
            super::choose(&ready, &machines, None, &cargo()),
            Choice::Run(2),
            "BlackWorld full: AlienWorld before an unranked WhiteWorld"
        );
        assert_eq!(
            super::choose(&ready, &machines, Some(2), &cargo()),
            Choice::Run(2),
            "a lineage's holder keeps it while none it ranks below is free"
        );
        assert_eq!(
            super::choose(&ready, &machines, Some(3), &cargo()),
            Choice::Run(2),
            "a lineage on an unranked machine moves to a free ranked one"
        );
        let (mut free_bw, mut busy_ww) = (beside(1, 8, 4_000, 1), agent(3, 32, 0, 0));
        free_bw.host = "BlackWorld".into();
        busy_ww.host = "WhiteWorld".into();
        assert_eq!(
            super::choose(&[&busy_ww, &aw, &free_bw], &machines, Some(3), &cargo()),
            Choice::Run(1),
            "a busy WhiteWorld holder is passed over while BlackWorld is free"
        );
        assert_eq!(machines.builds("blackworld"), Some(1));
    }

    /// **What can run instead is what the agents holding the repository
    /// start**, each program once, and nothing of an agent that does not hold
    /// it.
    #[test]
    fn the_programs_are_those_of_agents_holding_the_repository() {
        let (a, mut b, mut c) = (agent(1, 4, 0, 1), agent(2, 4, 0, 1), agent(3, 4, 0, 1));
        b.capacity.as_mut().unwrap().toolchains = vec!["python".into(), "cargo".into()];
        c.repos.clear();
        c.capacity.as_mut().unwrap().toolchains = vec!["go".into()];
        assert_eq!(programs(&[&a, &b, &c], "candle"), ["cargo", "python"]);
        assert!(programs(&[&a, &b, &c], "not-held").is_empty());
    }

    /// **A repo-less job runs on any ready agent** — a device-bridge job holds
    /// no checkout and needs no repository — while a job naming a repository
    /// the agent does not hold still finds none.
    #[test]
    fn a_repo_less_job_fits_any_ready_agent() {
        let a = agent(1, 4, 0, 1);
        assert_eq!(choose(&[&a], None, &need("", None, false)), Choice::Run(1));
        assert_eq!(
            choose(&[&a], None, &need("not-held", None, false)),
            Choice::NoAgent
        );
    }

    /// A lineage's job goes back to its holder while the holder has a slot,
    /// even with an idler agent beside it.
    #[test]
    fn a_job_sticks_to_the_agent_that_last_ran_its_lineage() {
        let (a, b) = (agent(1, 4, 3_000, 1), agent(2, 32, 0, 4));
        assert_eq!(choose(&[&a, &b], Some(1), &cargo()), Choice::Run(1));
    }

    /// **A busy holder's job spills to the best idle agent at once** — no
    /// wait in the gateway — and queues on the holder when nothing is free.
    #[test]
    fn a_busy_holders_job_spills_at_once() {
        let (a, b, c) = (
            agent(1, 8, 0, 0),
            agent(2, 16, 8_000, 2),
            agent(3, 8, 1_000, 2),
        );
        // b has 16 − 8 = 8 idle cores, c 8 − 1 = 7.
        assert_eq!(choose(&[&a, &b, &c], Some(1), &cargo()), Choice::Run(2));
        let (busy_b, busy_c) = (agent(2, 16, 8_000, 0), agent(3, 8, 1_000, 0));
        assert_eq!(
            choose(&[&a, &busy_b, &busy_c], Some(1), &cargo()),
            Choice::Run(1),
            "every agent busy: the job queues on its warm holder"
        );
    }

    /// Without a holder the job goes to the most idle cores at once; ties go
    /// to the lower node.
    #[test]
    fn the_best_idle_agent_has_the_most_idle_cores() {
        let (a, b, c) = (
            agent(5, 8, 2_000, 1),
            agent(6, 12, 6_500, 1),
            agent(4, 6, 0, 1),
        );
        // 6000, 5500, 6000 idle: 4 and 5 tie, the lower node wins.
        assert_eq!(choose(&[&a, &b, &c], None, &cargo()), Choice::Run(4));
    }

    /// **Jobs handed since an agent's last `CAPACITY` count against it**: a
    /// slot one of them took is not free, and each takes a core off its idle
    /// ones — so a burst spreads instead of all reading the same report.
    #[test]
    fn jobs_handed_since_the_last_report_count_against_an_agent() {
        let mut a = agent(1, 8, 0, 1);
        let b = agent(2, 8, 0, 1);
        assert_eq!(choose(&[&a, &b], None, &cargo()), Choice::Run(1));
        a.handed = 1;
        assert_eq!(
            choose(&[&a, &b], None, &cargo()),
            Choice::Run(2),
            "a's one slot is taken"
        );
        let (mut c, d) = (agent(3, 8, 0, 4), agent(4, 8, 2_500, 4));
        c.handed = 3;
        // c: 8000 − 3000 = 5000 idle; d: 8000 − 2500 = 5500.
        assert_eq!(choose(&[&c, &d], None, &cargo()), Choice::Run(4));
    }

    /// Only agents holding the repository, the push right when it pushes, and
    /// the toolchain are considered.
    #[test]
    fn repository_push_and_toolchain_filter_the_agents() {
        let mut plain = agent(1, 64, 0, 4);
        plain.repos.retain(|r| r.name == "site");
        let fit = agent(2, 2, 1_500, 1);
        assert_eq!(choose(&[&plain, &fit], None, &cargo()), Choice::Run(2));
        assert_eq!(
            choose(&[&plain, &fit], None, &need("candle", Some("npm"), false)),
            Choice::NoAgent
        );
        assert_eq!(
            choose(&[&plain, &fit], None, &need("site", None, true)),
            Choice::NoAgent
        );
        assert_eq!(
            choose(&[&plain, &fit], None, &need("site", None, false)),
            Choice::Run(1)
        );
        assert_eq!(
            choose(&[&plain, &fit], None, &need("candle", None, true)),
            Choice::Run(2)
        );
    }

    /// An agent at low priority.
    fn beside(node: u64, cores: u16, load_milli: u32, slots_free: u32) -> MemberView {
        let mut a = agent(node, cores, load_milli, slots_free);
        a.capacity.as_mut().unwrap().low_priority = true;
        a
    }

    /// **An agent at low priority is chosen only when no dedicated agent can
    /// take the job**: never the best idle agent beside a free dedicated one,
    /// however idler; taken at once when the dedicated ones are full; and a
    /// lineage it holds moves to a free dedicated agent.
    #[test]
    fn a_low_priority_agent_is_chosen_last() {
        let (gpu, a) = (beside(1, 32, 0, 4), agent(2, 4, 3_000, 1));
        assert_eq!(choose(&[&gpu, &a], None, &cargo()), Choice::Run(2));
        assert_eq!(choose(&[&gpu, &a], Some(1), &cargo()), Choice::Run(2));
        let full = agent(2, 4, 3_000, 0);
        assert_eq!(choose(&[&gpu, &full], None, &cargo()), Choice::Run(1));
        assert_eq!(choose(&[&gpu, &full], Some(1), &cargo()), Choice::Run(1));
        // A busy dedicated holder spills to the free low-priority agent.
        assert_eq!(choose(&[&gpu, &full], Some(2), &cargo()), Choice::Run(1));
        // Every agent full: a job queues on a dedicated one first.
        let gpu_full = beside(1, 32, 0, 0);
        assert_eq!(choose(&[&gpu_full, &full], None, &cargo()), Choice::Run(2));
    }

    /// An agent on `host`.
    fn on(host: &str, node: u64, slots_free: u32) -> MemberView {
        let mut a = agent(node, 16, 0, slots_free);
        a.host = host.into();
        a
    }

    /// **A standby agent runs a job only when no other agent can**: never
    /// beside a free or merely busy regular agent, at once when the regular
    /// ones are gone or hold neither repository nor toolchain, and a lineage
    /// it held goes back to a regular agent as soon as one fits.
    #[test]
    fn a_standby_agent_runs_only_what_no_other_agent_can() {
        let standby: BTreeSet<String> = ["alienworld".to_string()].into();
        let spare = on("AlienWorld", 9, 4);
        assert!(named_standby(&standby, "ALIENWORLD"));
        assert!(!named_standby(&standby, "BlackWorld"));
        let free = on("blackworld", 1, 2);
        let busy = on("blackworld", 1, 0);
        let pick = |ready: &[&MemberView], holder, need: &Need| {
            choose_with_standby(ready, &standby, &MachineTable::default(), holder, need)
        };
        assert_eq!(pick(&[&spare, &free], None, &cargo()), Choice::Run(1));
        assert_eq!(
            pick(&[&spare, &busy], None, &cargo()),
            Choice::Run(1),
            "a busy regular agent is queued on, never spilled past"
        );
        assert_eq!(pick(&[&spare], None, &cargo()), Choice::Run(9));
        assert_eq!(
            pick(&[&spare, &free], Some(9), &cargo()),
            Choice::Run(1),
            "a lineage the spare held goes back to a regular agent"
        );
        let mut elsewhere = on("blackworld", 1, 2);
        elsewhere.repos.retain(|r| r.name == "site");
        assert_eq!(
            pick(&[&spare, &elsewhere], None, &cargo()),
            Choice::Run(9),
            "no regular agent holds the repository"
        );
        let mut gone = spare.clone();
        gone.repos.clear();
        assert_eq!(pick(&[&gone], None, &cargo()), Choice::NoAgent);
        // With no standby hosts named, every agent is a regular one.
        assert_eq!(
            choose_with_standby(
                &[&spare, &busy],
                &BTreeSet::new(),
                &MachineTable::default(),
                None,
                &cargo(),
            ),
            Choice::Run(9)
        );
    }

    /// With every fit agent busy a job without a holder queues on the most
    /// idle at once; a holder that no longer fits is passed over.
    #[test]
    fn all_busy_queues_on_the_most_idle() {
        let (a, b) = (agent(1, 8, 4_000, 0), agent(2, 8, 1_000, 0));
        assert_eq!(choose(&[&a, &b], None, &cargo()), Choice::Run(2));
        let mut gone = agent(3, 8, 0, 4);
        gone.repos.clear();
        assert_eq!(choose(&[&gone, &b], Some(3), &cargo()), Choice::Run(2));
        assert_eq!(choose(&[], Some(3), &cargo()), Choice::NoAgent);
    }
}
