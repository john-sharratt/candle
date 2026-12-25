//! Who may work on one repository without being an admin: commit to it through
//! the file tools (`zend::mcp::tools::landing`), and read the log of the site
//! served from it, which goes by the repository's name
//! (`crate::cluster::site_logs`).
//!
//! Both are an admin's by default. `host/repo_grants.yaml` names, repository
//! by repository, the people of the role table who have them for that one. It
//! is compiled in, as the daemons' role table is: a grant widens only with a
//! build of this repository, which no one it names may commit to.

use std::sync::LazyLock;

use serde::Deserialize;

use super::role::{NamedPrincipal, Principal, Role, Roles};
use super::session::Identity;

/// The estate's grants, as committed.
const ESTATE: &str = include_str!("../../../host/repo_grants.yaml");

static GRANTS: LazyLock<RepoGrants> =
    LazyLock::new(|| serde_yaml::from_str(ESTATE).expect("host/repo_grants.yaml is valid"));

/// The estate's grants.
pub fn repo_grants() -> &'static RepoGrants {
    &GRANTS
}

/// The people one repository is granted to.
#[derive(Debug, Clone, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
struct RepoGrant {
    name: String,
    people: Vec<NamedPrincipal>,
}

/// Every repository somebody below an admin may work on.
#[derive(Debug, Clone, Default, PartialEq, Eq, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct RepoGrants {
    repos: Vec<RepoGrant>,
}

impl RepoGrants {
    /// Whether `identity`, whose role is `role`, may work on `repo`: an admin
    /// on any, and a user on one granted to them. A guest is granted nothing,
    /// whatever names them.
    pub fn allows(&self, role: Role, identity: &Identity, repo: &str) -> bool {
        if role.at_least(Role::Admin) {
            return true;
        }
        role.at_least(Role::User)
            && self
                .repos
                .iter()
                .filter(|r| r.name == repo)
                .flat_map(|r| &r.people)
                .any(|NamedPrincipal(who)| who.matches(identity))
    }

    /// [`Self::allows`] for a caller who may be nobody, their role read from
    /// `roles`.
    pub fn allows_caller(&self, roles: &Roles, caller: Option<&Identity>, repo: &str) -> bool {
        caller.is_some_and(|id| self.allows(roles.of(Some(id)), id, repo))
    }

    /// Each repository granted, and whom it names.
    pub fn granted(&self) -> impl Iterator<Item = (&str, Vec<&Principal>)> {
        self.repos
            .iter()
            .map(|r| (r.name.as_str(), r.people.iter().map(|p| &p.0).collect()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const GRANT: &str =
        "repos:\n  - name: yenbot\n    people:\n      - email: editor@example.com\n";

    fn id(email: &str) -> Identity {
        Identity {
            provider: "google".into(),
            sub: format!("sub-{email}"),
            email: email.into(),
            name: String::new(),
            picture: String::new(),
            exp: u64::MAX,
        }
    }

    /// **A grant is one person's on one repository**: they have it there and
    /// nowhere else, another user has it nowhere, an admin has every one, and
    /// a guest named by it has nothing.
    #[test]
    fn a_grant_is_one_persons_on_one_repository() {
        let grants: RepoGrants = serde_yaml::from_str(GRANT).unwrap();
        let editor = id("editor@example.com");
        assert!(grants.allows(Role::User, &editor, "yenbot"));
        for other in [
            "candle",
            "journals",
            "battle-cities",
            "Yenbot",
            "yenbot/x",
            "",
        ] {
            assert!(!grants.allows(Role::User, &editor, other), "{other}");
        }
        assert!(!grants.allows(Role::User, &id("friend@example.com"), "yenbot"));
        assert!(!grants.allows(Role::Guest, &editor, "yenbot"));
        for repo in ["yenbot", "candle"] {
            assert!(
                grants.allows(Role::Admin, &id("boss@example.com"), repo),
                "{repo}"
            );
        }
        let roles: Roles =
            serde_yaml::from_str("people:\n  - email: editor@example.com\n    role: user\n")
                .unwrap();
        assert!(grants.allows_caller(&roles, Some(&editor), "yenbot"));
        assert!(!grants.allows_caller(&roles, None, "yenbot"));
    }

    /// **The estate grants `yenbot` to one person, named by hash, and no other
    /// repository to anybody** — and that person is in the role table as a
    /// user, whom the grant is for.
    #[test]
    fn the_estate_grants_yenbot_alone() {
        const OWNER: &str = "583eaf0ef44aa1ad59a8db43e029df5cfc6b9b77bb473d51ea0beed2b86f7225";
        let granted: Vec<(&str, Vec<&Principal>)> = repo_grants().granted().collect();
        assert_eq!(
            granted,
            [("yenbot", vec![&Principal::EmailSha256(OWNER.into())])]
        );
        let mut table = include_str!("../../../host/roles.yaml")
            .lines()
            .map(str::trim);
        let entry = format!("- email_sha256: {OWNER}");
        assert!(table.any(|line| line == entry));
        assert_eq!(table.next(), Some("role: user"));
    }
}
