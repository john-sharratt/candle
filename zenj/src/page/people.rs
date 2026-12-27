//! Who may do what on the page (§14.1). The night's admins are the config's
//! (`page.admins`); everyone else who signs in is a viewer, until an admin
//! makes them a contributor. They are kept in `people.yaml` in the page's
//! folder, which is read once at start and written when somebody new comes or
//! a role changes.

use std::cmp::Reverse;
use std::collections::BTreeMap;
use std::fs;
use std::path::PathBuf;

use chrono::{DateTime, Local};
use serde::{Deserialize, Serialize};
use web::auth::role::NamedPrincipal;
use web::auth::session::Identity;

use super::kept::write_whole;

/// The most people kept: the page is on the internet, and anyone with an
/// account may sign in. Past it a newcomer views, and is not listed.
const MOST: usize = 500;

/// The longest a name is kept.
const NAME: usize = 60;

/// What a person may do, least first.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum Role {
    /// Look.
    Viewer,
    /// And ask for songs.
    Contributor,
    /// And work the lights and the stereo, and say who contributes.
    Admin,
}

/// Somebody who signed in.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub struct Known {
    pub name: String,
    pub email: String,
    /// Whether an admin lets them ask for songs.
    #[serde(default)]
    pub contributor: bool,
    /// When they first came.
    pub since: DateTime<Local>,
}

#[derive(Default, Serialize, Deserialize)]
struct Kept {
    #[serde(default)]
    people: BTreeMap<String, Known>,
}

/// One line of the admins' list.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Listed {
    pub id: String,
    pub name: String,
    pub email: String,
    pub role: Role,
}

pub struct People {
    path: PathBuf,
    admins: Vec<NamedPrincipal>,
    kept: Kept,
}

/// The account `p` is kept by.
pub fn key(p: &Identity) -> String {
    format!("{}:{}", p.provider, p.sub)
}

impl People {
    /// The people kept at `path`, none when there is no file yet; refused for
    /// one that does not read, so a slip in it is not written over.
    pub fn open(path: PathBuf, admins: Vec<NamedPrincipal>) -> Result<People, String> {
        let kept = match fs::read_to_string(&path) {
            Ok(text) => {
                serde_yaml::from_str(&text).map_err(|e| format!("{}: {e}", path.display()))?
            }
            Err(_) if !path.exists() => Kept::default(),
            Err(e) => return Err(format!("{}: {e}", path.display())),
        };
        Ok(People { path, admins, kept })
    }

    fn save(&self) -> Result<(), String> {
        let text = serde_yaml::to_string(&self.kept).map_err(|e| e.to_string())?;
        write_whole(&self.path, &text)
    }

    pub fn role(&self, p: &Identity) -> Role {
        if self.admins.iter().any(|NamedPrincipal(a)| a.matches(p)) {
            return Role::Admin;
        }
        match self.kept.people.get(&key(p)) {
            Some(k) if k.contributor => Role::Contributor,
            _ => Role::Viewer,
        }
    }

    /// `p` has come: kept, the first time, as a viewer.
    pub fn arrive(&mut self, p: &Identity, now: DateTime<Local>) -> Result<(), String> {
        let id = key(p);
        if self.kept.people.contains_key(&id) || self.kept.people.len() >= MOST {
            return Ok(());
        }
        let known = Known {
            name: p.name.chars().take(NAME).collect(),
            email: p.email.clone(),
            contributor: false,
            since: now,
        };
        self.kept.people.insert(id, known);
        self.save()
    }

    /// Let the person kept as `id` ask for songs, or no longer.
    pub fn promote(&mut self, id: &str, contributor: bool) -> Result<(), String> {
        let k = self
            .kept
            .people
            .get_mut(id)
            .ok_or("Nobody by that id has signed in.")?;
        k.contributor = contributor;
        self.save()
    }

    /// Everyone who has signed in, the newest first.
    pub fn list(&self) -> Vec<Listed> {
        let mut all: Vec<(&String, &Known)> = self.kept.people.iter().collect();
        all.sort_by_key(|(_, k)| Reverse(k.since));
        let listed = |(id, k): (&String, &Known)| {
            let (provider, sub) = id.split_once(':').unwrap_or(("", id));
            let role = self.role(&Identity {
                provider: provider.into(),
                sub: sub.into(),
                email: k.email.clone(),
                name: k.name.clone(),
                picture: String::new(),
                exp: 0,
            });
            Listed {
                id: id.clone(),
                name: k.name.clone(),
                email: k.email.clone(),
                role,
            }
        };
        all.into_iter().map(listed).collect()
    }
}

#[cfg(test)]
mod tests {
    use web::auth::role::Principal;

    use super::*;
    use crate::tools::fixture::person;

    fn someone(sub: &str, email: &str) -> Identity {
        Identity {
            sub: sub.into(),
            ..person(email, "Someone")
        }
    }

    /// **Whoever signs in views; an admin makes them a contributor and takes
    /// it back; the config's admins are admins**, and it is all there after a
    /// restart.
    #[test]
    fn people_view_until_an_admin_says_otherwise() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("page").join("people.yaml");
        let admins = vec![NamedPrincipal(Principal::Email("john@example.com".into()))];
        let (john, guest) = (
            someone("1", "John@example.com"),
            someone("2", "g@example.com"),
        );
        let mut p = People::open(path.clone(), admins.clone()).unwrap();
        assert_eq!((p.role(&john), p.role(&guest)), (Role::Admin, Role::Viewer));
        assert!(p.promote("google:2", true).is_err(), "never came");
        p.arrive(&guest, Local::now()).unwrap();
        p.promote("google:2", true).unwrap();

        let mut p = People::open(path.clone(), admins.clone()).unwrap();
        assert_eq!(p.role(&guest), Role::Contributor);
        p.arrive(&guest, Local::now()).unwrap();
        assert_eq!(
            p.role(&guest),
            Role::Contributor,
            "coming again changes nothing"
        );
        assert_eq!(p.list().len(), 1);
        p.promote("google:2", false).unwrap();
        assert_eq!(p.role(&guest), Role::Viewer);

        fs::write(&path, "people: 7").unwrap();
        assert!(People::open(path, admins).is_err());
    }

    /// **The person who shares an email with an admin's account is the admin;
    /// one with no email is nobody's.**
    #[test]
    fn no_email_is_no_admin() {
        let dir = tempfile::tempdir().unwrap();
        let admins = vec![NamedPrincipal(Principal::Email(String::new()))];
        let p = People::open(dir.path().join("people.yaml"), admins).unwrap();
        assert_eq!(p.role(&someone("3", "")), Role::Viewer);
    }
}
