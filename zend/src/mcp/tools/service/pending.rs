//! One deploy of a service on a machine for one commit
//! (`docs/battlecities_app.md` §4.3).
//!
//! A deploy asked for while another of the same service is under way on the
//! same machine is answered from what the machine's agent and keep already
//! hold, so any member answers the same:
//!
//! | What is under way | The commit asked for | The answer |
//! |---|---|---|
//! | a build of it, of that commit | the same | [`Ask::Watch`] it |
//! | a dev build of it | a release build, of any | [`Ask::Replace`] it |
//! | a build of it, still fetching origin | any | [`Ask::Watch`] it: it will build what origin holds |
//! | a build of it, of another commit | a newer one | [`Ask::Replace`] it: cancel, and build again |
//! | a trial of it, of that commit | the same | [`Ask::Watch`] it |
//! | a trial of it, of another commit | a newer one | [`Ask::Start`]: the trial is left to end, and the new build follows it |
//! | a trial of a dev build of it, of that commit | the same, as a release | [`Ask::Start`]: the release build follows the trial |
//! | nothing | any | [`Ask::Start`] |
//!
//! A release build answers a request for a dev one of its commit, never the
//! reverse ([`Profile::serves`]).
//!
//! A build is known by its command ([`built_service`]) and is of the commit
//! its agent recorded once it had fetched origin (`JobLine::base`). An agent
//! that records none names no commit, and a deploy beside such a build starts
//! as it always did.

use agent::wire::{JobKind, JobLine, Phase};
use serde_json::Value;

use super::profile::Profile;
use super::{built_service, trials_of};

/// The branch a deploy builds.
const BRANCH: &str = "main";

/// What a request for a deploy is answered with.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum Ask {
    /// Nothing of it is under way: build it.
    Start,
    /// The deploy whose build job is this is already of the commit, built in
    /// this profile: watch it.
    Watch(String, Profile),
    /// The build job named, of this profile, is of an older commit or is a dev
    /// build where a release was asked for: cancel it, then build.
    Replace(String, Profile),
}

/// The newest build of `service` still under way among `jobs`, an agent's
/// jobs newest first.
pub fn building<'a>(jobs: &'a [JobLine], service: &str) -> Option<&'a JobLine> {
    jobs.iter().find(|job| {
        job.kind == JobKind::Run
            && !job.status.is_finished()
            && job.branch.as_deref() == Some(BRANCH)
            && built_service(&job.command) == Some(service)
    })
}

/// The build job of the deploy keep is trying as `service`, from keep's
/// `state`: the id after the node in the handle the trial records.
pub fn trying(state: &Value, service: &str) -> Option<String> {
    let handle = trials_of(state, service)?
        .get("running")?
        .get("deploy")?
        .as_str()?;
    handle.split_once(':').map(|(_, id)| id.to_string())
}

/// The profile of `job`, a deploy's build: [`building`] and a trial's job are
/// known by a command that names one.
fn profile_of(job: &JobLine) -> Profile {
    Profile::of(&job.command).unwrap_or(Profile::Dev)
}

/// What a request to deploy `service` at commit `tip` in `asked` is answered
/// with, given the agent's `jobs` (newest first) and the build job of the trial keep is
/// running for it (`trying`).
pub fn decide(
    jobs: &[JobLine],
    service: &str,
    asked: Profile,
    trying: Option<&str>,
    tip: &str,
) -> Ask {
    if let Some(job) = building(jobs, service) {
        let (id, profile) = (job.id.clone(), profile_of(job));
        if !profile.serves(asked) {
            return Ask::Replace(id, profile);
        }
        return match job.base.as_deref() {
            Some(base) if base == tip => Ask::Watch(id, profile),
            Some(_) => Ask::Replace(id, profile),
            None if job.phase == Phase::Fetching => Ask::Watch(id, profile),
            None => Ask::Start,
        };
    }
    let tried = trying.and_then(|id| jobs.iter().find(|job| job.id == id));
    match tried {
        Some(job) if job.base.as_deref() == Some(tip) && profile_of(job).serves(asked) => {
            Ask::Watch(job.id.clone(), profile_of(job))
        }
        _ => Ask::Start,
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;
    use zend_vfs::JobStatus;

    use super::Profile::{Dev, Release};
    use super::*;

    const OLD: &str = "1111111111111111111111111111111111111111";
    const NEW: &str = "2222222222222222222222222222222222222222";

    fn job(id: &str, command: &str, base: Option<&str>, phase: Phase, running: bool) -> JobLine {
        JobLine {
            id: id.into(),
            repo: "battle-cities".into(),
            kind: JobKind::Run,
            branch: Some("main".into()),
            base: base.map(str::to_string),
            command: command.split(' ').map(str::to_string).collect(),
            status: match running {
                true => JobStatus::Running,
                false => JobStatus::Exited { code: Some(0) },
            },
            lines: 0,
            bytes: 0,
            started_ms: 0,
            slot_ms: None,
            ended_ms: None,
            changed: 0,
            phase,
        }
    }

    const GAME: &str = "cargo build --release -p battle-cities-server";
    const GAME_DEV: &str = "cargo build --profile dev -p battle-cities-server";

    /// **A release asked for replaces a dev build under way**, of whatever
    /// commit and however far; a release build under way answers a request
    /// for a dev one of its commit.
    #[test]
    fn a_release_asked_for_replaces_a_dev_build() {
        let dev = [job("Dv", GAME_DEV, Some(NEW), Phase::Running, true)];
        let ask = |jobs: &[JobLine], asked| decide(jobs, "battlecities", asked, None, NEW);
        assert_eq!(ask(&dev, Dev), Ask::Watch("Dv".into(), Dev));
        assert_eq!(ask(&dev, Release), Ask::Replace("Dv".into(), Dev));
        let fetching = [job("Ft", GAME_DEV, None, Phase::Fetching, true)];
        assert_eq!(ask(&fetching, Release), Ask::Replace("Ft".into(), Dev));
        let release = [job("Rl", GAME, Some(NEW), Phase::Running, true)];
        assert_eq!(ask(&release, Dev), Ask::Watch("Rl".into(), Release));
        let older = [job("Ol", GAME, Some(OLD), Phase::Running, true)];
        assert_eq!(ask(&older, Dev), Ask::Replace("Ol".into(), Release));
    }

    /// **A dev build being tried is left to end, and the release follows it**;
    /// a release being tried answers whoever asks for a dev build of it.
    #[test]
    fn a_release_asked_for_follows_a_dev_builds_trial() {
        let ask = |command, asked| {
            let jobs = [job("Tr", command, Some(NEW), Phase::Ended, false)];
            decide(&jobs, "battlecities", asked, Some("Tr"), NEW)
        };
        assert_eq!(ask(GAME_DEV, Dev), Ask::Watch("Tr".into(), Dev));
        assert_eq!(ask(GAME_DEV, Release), Ask::Start);
        assert_eq!(ask(GAME, Dev), Ask::Watch("Tr".into(), Release));
    }

    /// **Asking again for the commit being built is answered with that
    /// deploy**, whoever asked first; a build that has not fetched yet will
    /// build what origin holds, so it is the same deploy too.
    #[test]
    fn a_build_of_the_same_commit_is_watched() {
        let jobs = [job("Bd", GAME, Some(NEW), Phase::Running, true)];
        assert_eq!(
            decide(&jobs, "battlecities", Release, None, NEW),
            Ask::Watch("Bd".into(), Release)
        );
        let fetching = [job("Ft", GAME, None, Phase::Fetching, true)];
        assert_eq!(
            decide(&fetching, "battlecities", Release, None, NEW),
            Ask::Watch("Ft".into(), Release)
        );
    }

    /// **A newer commit replaces a build of an older one.**
    #[test]
    fn a_build_of_an_older_commit_is_replaced() {
        let jobs = [job("Bd", GAME, Some(OLD), Phase::Running, true)];
        assert_eq!(
            decide(&jobs, "battlecities", Release, None, NEW),
            Ask::Replace("Bd".into(), Release)
        );
        let waiting = [job(
            "Wt",
            GAME,
            Some(OLD),
            Phase::Waiting {
                behind: vec!["Xx".into()],
            },
            true,
        )];
        assert_eq!(
            decide(&waiting, "battlecities", Release, None, NEW),
            Ask::Replace("Wt".into(), Release)
        );
    }

    /// **A deploy that has reached its trial is left to finish**: the same
    /// commit watches it, a newer one starts and follows it.
    #[test]
    fn a_trial_is_watched_for_its_commit_and_never_replaced() {
        let jobs = [job("Tr", GAME, Some(OLD), Phase::Ended, false)];
        assert_eq!(
            decide(&jobs, "battlecities", Release, Some("Tr"), OLD),
            Ask::Watch("Tr".into(), Release)
        );
        assert_eq!(decide(&jobs, "battlecities", Release, Some("Tr"), NEW), Ask::Start);
        // A build that ended with no trial running is no deploy under way.
        assert_eq!(decide(&jobs, "battlecities", Release, None, OLD), Ask::Start);
        // A trial whose build job the agent no longer holds names no commit.
        assert_eq!(decide(&[], "battlecities", Release, Some("Tr"), OLD), Ask::Start);
    }

    /// Another service's build, a build on another branch, a test run and a
    /// build whose agent recorded no commit are not this deploy.
    #[test]
    fn only_a_build_of_the_service_on_main_is_its_deploy() {
        let web = job(
            "Wb",
            "cargo build --release -p web",
            Some(NEW),
            Phase::Running,
            true,
        );
        let mut branch = job("Br", GAME, Some(NEW), Phase::Running, true);
        branch.branch = Some("zen/x".into());
        let test = job(
            "Ts",
            "cargo test -p battle-cities-server",
            Some(NEW),
            Phase::Running,
            true,
        );
        let unnamed = job("Un", GAME, None, Phase::Running, true);
        let jobs = [web.clone(), branch, test, unnamed];
        assert_eq!(building(&jobs, "web").map(|j| j.id.as_str()), Some("Wb"));
        assert_eq!(
            building(&jobs, "battlecities").map(|j| j.id.as_str()),
            Some("Un")
        );
        assert_eq!(decide(&jobs, "battlecities", Release, None, NEW), Ask::Start);
        assert_eq!(decide(&[web], "battlecities", Release, None, NEW), Ask::Start);
    }

    #[test]
    fn the_trial_keep_runs_names_its_build_job() {
        let state = json!({"services": [
            {"name": "battlecities", "trials": {"last": null,
                "running": {"artifact": "x", "deploy": "00000000000031f6:0lt"}}},
            {"name": "web", "trials": {"running": null, "last": {"deploy": "00000000000031f6:Old"}}},
        ]});
        assert_eq!(trying(&state, "battlecities"), Some("0lt".to_string()));
        assert_eq!(trying(&state, "web"), None);
        assert_eq!(trying(&state, "mcp"), None);
    }
}
