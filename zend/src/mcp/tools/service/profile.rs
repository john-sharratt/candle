//! The cargo profile a deploy builds (`docs/nightly.md` §3.2): `dev`, unless a
//! release build is asked for. By day a change goes live on a dev build; the
//! night's deploys, and the service that mixes live audio, are release builds.
//!
//! **A deploy's command names its profile either way** — `--profile dev` or
//! `--release` — so a deploy is told from a plain `cargo build -p web`, a
//! worker's own build of the same package.

use serde_json::Value;

use super::ZENJ;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Profile {
    Dev,
    Release,
}

impl Profile {
    /// What `service_deploy`'s `release` asks for `service`. ZenJ mixes live
    /// audio in real time, so it is a release build whatever is asked.
    pub fn asked(service: &str, args: &Value) -> Result<Profile, String> {
        let release = match args.get("release") {
            None | Some(Value::Null) => false,
            Some(Value::Bool(release)) => *release,
            Some(other) => return Err(format!("`release` is true or false, not {other}")),
        };
        Ok(if release || service == ZENJ {
            Profile::Release
        } else {
            Profile::Dev
        })
    }

    /// The profile `command` names, if it names one as a deploy does.
    pub fn of(command: &[String]) -> Option<Profile> {
        let dev = command.windows(2).any(|w| w == Profile::Dev.args());
        let release = command.iter().any(|w| w == "--release");
        match (dev, release) {
            (true, false) => Some(Profile::Dev),
            (false, true) => Some(Profile::Release),
            _ => None,
        }
    }

    /// The arguments that name it to cargo.
    pub fn args(self) -> &'static [&'static str] {
        match self {
            Profile::Dev => &["--profile", "dev"],
            Profile::Release => &["--release"],
        }
    }

    /// The folder of `target` cargo builds it in.
    pub fn folder(self) -> &'static str {
        match self {
            Profile::Dev => "debug",
            Profile::Release => "release",
        }
    }

    /// Whether a build of this profile answers a request for `asked`: a
    /// release build serves who asked for a dev one, never the reverse.
    pub fn serves(self, asked: Profile) -> bool {
        self == asked || self == Profile::Release
    }

    /// What it is called to a reader.
    pub fn name(self) -> &'static str {
        match self {
            Profile::Dev => "dev",
            Profile::Release => "release",
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn words(s: &str) -> Vec<String> {
        s.split(' ').map(str::to_string).collect()
    }

    /// **A deploy is a dev build unless a release is asked for**; ZenJ is a
    /// release build always.
    #[test]
    fn a_deploy_is_a_dev_build_unless_a_release_is_asked_for() {
        let asked = |service, args| Profile::asked(service, &args);
        assert_eq!(asked("web", json!({})), Ok(Profile::Dev));
        assert_eq!(asked("web", json!({"release": null})), Ok(Profile::Dev));
        assert_eq!(asked("web", json!({"release": false})), Ok(Profile::Dev));
        assert_eq!(asked("web", json!({"release": true})), Ok(Profile::Release));
        assert_eq!(asked("zenj", json!({})), Ok(Profile::Release));
        assert_eq!(asked("zenj", json!({"release": false})), Ok(Profile::Release));
        assert!(asked("web", json!({"release": "yes"})).is_err());
    }

    /// A profile is read back from the command it writes; a build that names
    /// none, or both, is no deploy's.
    #[test]
    fn a_command_names_its_profile() {
        assert_eq!(
            Profile::of(&words("cargo build --profile dev -p web")),
            Some(Profile::Dev)
        );
        assert_eq!(
            Profile::of(&words("cargo build --release -p web")),
            Some(Profile::Release)
        );
        assert_eq!(Profile::of(&words("cargo build -p web")), None);
        assert_eq!(Profile::of(&words("cargo build --profile fast -p web")), None);
        assert_eq!(
            Profile::of(&words("cargo build --profile dev --release -p web")),
            None
        );
    }

    #[test]
    fn a_release_build_serves_whoever_asked_for_a_dev_one() {
        assert!(Profile::Release.serves(Profile::Dev));
        assert!(Profile::Release.serves(Profile::Release));
        assert!(Profile::Dev.serves(Profile::Dev));
        assert!(!Profile::Dev.serves(Profile::Release));
    }
}
