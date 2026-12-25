//! Landing a change set on a workspace repository: the one path
//! `file_edit_and_commit`, `file_download_and_commit` and
//! `file_upload_and_commit` share (`docs/mcp_file_tools.md` §3.2, §3.6).
//!
//! The repository, its author and the branch come from the call and the
//! workspace manifest; the changes become one commit on the branch's tip by
//! that author, pushed through the repository's pusher — so a gated
//! repository's gate is asked first and every subscriber to `repo/<repo>`
//! hears of it. The answer is **live**, with the commit, or **refused**, with
//! why; on a refusal nothing moved anywhere.
//!
//! **A commit is an admin's**, or a person's on the one repository granted to
//! them ([`target`]), checked before anything is fetched or read.

use std::time::{SystemTime, UNIX_EPOCH};

use serde_json::{json, Value};
use web::auth::{repo_grants, RepoGrants};
use zend_tools::tools::git::open;
use zend_vfs::{BranchName, GitError, GitTime, Signature};

use super::{string, Answer, Ctx, LOADING};
use crate::file_commit::change::Change;
use crate::file_commit::commit::{commit, Outcome};
use crate::mcp::caller::Caller;

/// The author a commit to `repo` is made by, now.
fn author(name: &str, email: &str) -> Result<Signature, String> {
    let seconds = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map_or(0, |d| d.as_secs() as i64);
    Signature::new(
        name,
        email,
        GitTime {
            seconds,
            offset_minutes: 0,
        },
    )
    .map_err(|e| e.to_string())
}

/// The repository and message `args` name, read before the changes are made:
/// what a transfer checks before it fetches anything.
pub fn target(ctx: &Ctx, args: &Value) -> Result<(String, String), Answer> {
    target_for(&ctx.caller, repo_grants(), args).map_err(Answer::error)
}

/// [`target`] for `caller`, over `grants`: a commit is an admin's, or a
/// person's the repository it names is granted to (`web::auth::repo_grants`).
/// What lands on a repository runs, is deployed and says who may do what, so
/// being a user of the estate is not enough to write one.
fn target_for(
    caller: &Caller,
    grants: &RepoGrants,
    args: &Value,
) -> Result<(String, String), String> {
    let repo = string(args, "repo")?;
    if !grants.allows(caller.role, &caller.person.identity(), repo) {
        return Err(format!(
            "committing to `{repo}` is an Admin's, or its owner's; you are `{}`, and may read it \
             with `file_read`",
            caller.role
        ));
    }
    Ok((repo.to_string(), string(args, "message")?.to_string()))
}

/// What a failure says to whoever asked: which kind it is. A failure that
/// carries git's own words — a command line, its error output, a path on this
/// machine — is logged whole and said only to be one.
fn told(repo: &str, e: &GitError) -> String {
    let kind = match e {
        GitError::AuthFailed { remote, .. } => {
            format!("Zen could not sign in to the remote `{remote}`")
        }
        GitError::RemoteUnreachable { remote, .. } => {
            format!("the remote `{remote}` could not be reached")
        }
        GitError::Timeout { after, .. } => format!("git did not finish within {after:?}"),
        GitError::GitMissing(_)
        | GitError::NotARepository { .. }
        | GitError::StaleRef { .. }
        | GitError::Malformed { .. }
        | GitError::Io(_)
        | GitError::Unclassified { .. }
        | GitError::Packs(_)
        | GitError::NoFolder { .. } => "git failed".to_string(),
        GitError::GitTooOld { .. }
        | GitError::UnknownRevision { .. }
        | GitError::NotABlob { .. }
        | GitError::BlobTooLarge { .. }
        | GitError::RefLocked { .. }
        | GitError::CheckedOutBranch { .. }
        | GitError::UnknownRemote { .. }
        | GitError::RemoteExists { .. }
        | GitError::InvalidInput(_) => return e.to_string(),
    };
    tracing::warn!(repo, "mcp: a commit did not land: {e}");
    format!("{kind}; nothing was committed (the member's log has the detail)")
}

/// `changes` landed on the repository and branch `args` name, with `args`'
/// message, as the repository's author.
pub fn land(ctx: &Ctx, args: &Value, changes: &[Change]) -> Answer {
    let (repo_name, message) = match target(ctx, args) {
        Ok(t) => t,
        Err(a) => return a,
    };
    let repo_name = repo_name.as_str();
    let Some((tools, bases)) = ctx.session.repository_tools(ctx.caller.role) else {
        return Answer::error(LOADING);
    };
    let Some(workspace) = tools.files.workspace() else {
        return Answer::error("this daemon serves no workspace");
    };
    let Some(spec) = workspace.repo(repo_name) else {
        return Answer::error(format!(
            "there is no repository `{repo_name}`; the workspace has {}",
            workspace.names().join(", ")
        ));
    };
    let Some(who) = spec.author.clone() else {
        return Answer::error(format!(
            "the workspace names no author for `{repo_name}`, so there is no one to commit as"
        ));
    };
    let branch_name = match args.get("branch").and_then(Value::as_str) {
        Some(b) => b.to_string(),
        None => match bases.get(repo_name) {
            Some(b) => b.clone(),
            None => return Answer::error(format!("`{repo_name}` has no main branch to commit on")),
        },
    };
    let branch = match BranchName::parse(&branch_name) {
        Ok(b) => b,
        Err(e) => return Answer::error(e.to_string()),
    };
    let signature = match author(&who.name, &who.email) {
        Ok(s) => s,
        Err(e) => return Answer::error(e),
    };
    let repo = match open(&tools, repo_name) {
        Ok(r) => r,
        Err(e) => return Answer::error(e.to_string()),
    };
    match commit(&repo, &branch, changes, &message, &signature) {
        Ok(Outcome::Live { commit, .. }) => {
            let paths: Vec<&str> = changes.iter().flat_map(Change::paths).collect();
            Answer::ok(
                json!({
                    "status": "live",
                    "repo": repo_name,
                    "branch": branch_name,
                    "commit": commit.as_str(),
                    "author": who.name,
                    "paths": paths,
                })
                .to_string(),
            )
        }
        Ok(Outcome::Refused(why)) => Answer::error(
            json!({"status": "refused", "repo": repo_name, "reason": why}).to_string(),
        ),
        Err(e) => refused(repo_name, &told(repo_name, &e)),
    }
}

/// A refusal before anything was committed, in the shape a refused commit
/// answers.
pub fn refused(repo: &str, why: &str) -> Answer {
    Answer::error(json!({"status": "refused", "repo": repo, "reason": why}).to_string())
}

#[cfg(test)]
mod tests {
    use std::path::PathBuf;

    use web::auth::{Role, Roles};
    use zend_vfs::RemoteName;

    use super::*;
    use crate::mcp::caller::Person;

    /// The caller `sub` is, by a table naming an admin, Zen's own service, the
    /// person `yenbot` is granted to, and another user.
    fn caller(provider: &str, sub: &str) -> Caller {
        let roles: Roles = serde_yaml::from_str(
            "people:\n\
             \x20 - {email: boss@example.com, role: admin}\n\
             \x20 - {sub: 'service:zen', role: admin}\n\
             \x20 - {email: editor@example.com, role: user}\n\
             \x20 - {email: friend@example.com, role: user}\n",
        )
        .unwrap();
        let email = if sub.starts_with("service:") {
            String::new()
        } else {
            format!("{sub}@example.com")
        };
        let person = Person {
            provider: provider.into(),
            sub: sub.into(),
            email,
            name: String::new(),
        };
        Caller {
            role: person.role(&roles),
            person,
        }
    }

    /// Whether `who` may land on `repo`, by the check every committing tool
    /// makes before it does anything.
    fn lands(who: &Caller, repo: &str) -> Result<(String, String), String> {
        let grants: RepoGrants = serde_yaml::from_str(
            "repos:\n  - {name: yenbot, people: [{email: editor@example.com}]}\n",
        )
        .unwrap();
        target_for(who, &grants, &json!({"repo": repo, "message": "m"}))
    }

    /// **A commit is an admin's, or its owner's on the one repository granted
    /// to them.** The owner lands on `yenbot` and is refused on `candle` —
    /// which holds the grant and the role table — and on the memory's
    /// repository; another user is refused on all of them; an admin, and Zen
    /// itself, land on any.
    #[test]
    fn a_commit_is_an_admins_or_its_owners() {
        let target = |repo: &str| Ok((repo.to_string(), "m".to_string()));
        let refusal = |repo: &str, role: Role| {
            Err(format!(
                "committing to `{repo}` is an Admin's, or its owner's; you are `{role}`, and may \
                 read it with `file_read`"
            ))
        };
        let everything = ["yenbot", "candle", "journals", "battle-cities"];
        let editor = caller("google", "editor");
        assert_eq!(lands(&editor, "yenbot"), target("yenbot"));
        for repo in &everything[1..] {
            assert_eq!(lands(&editor, repo), refusal(repo, Role::User));
        }
        let friend = caller("google", "friend");
        let guest = caller("google", "stranger");
        for repo in everything {
            assert_eq!(lands(&friend, repo), refusal(repo, Role::User));
            assert_eq!(lands(&guest, repo), refusal(repo, Role::Guest));
            assert_eq!(lands(&caller("google", "boss"), repo), target(repo));
            assert_eq!(
                lands(&caller("service-key", "service:zen"), repo),
                target(repo)
            );
        }
    }

    /// **A git failure says its kind and no more**: not the command, its
    /// output, or a path on this machine.
    #[test]
    fn a_git_failure_says_its_kind_alone() {
        const TAIL: &str = "nothing was committed (the member's log has the detail)";
        let secret = "https://user:hunter2@example.com/r.git at D:/agent/r";
        let unclassified = GitError::Unclassified {
            args: vec!["push".into(), secret.into()],
            status: Some(128),
            stderr: secret.into(),
        };
        assert_eq!(told("r", &unclassified), format!("git failed; {TAIL}"));
        let unreachable = GitError::RemoteUnreachable {
            remote: RemoteName::parse("origin").unwrap(),
            detail: secret.into(),
        };
        assert_eq!(
            told("r", &unreachable),
            format!("the remote `origin` could not be reached; {TAIL}")
        );
        let nowhere = GitError::NotARepository {
            dir: PathBuf::from("D:/agent/r"),
        };
        assert_eq!(told("r", &nowhere), format!("git failed; {TAIL}"));
        // What names only the caller's own words is said as it is.
        assert_eq!(
            told("r", &GitError::InvalidInput("no such mode".into())),
            "invalid input: no such mode"
        );
    }
}
