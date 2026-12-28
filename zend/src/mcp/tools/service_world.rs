//! `service_world {host, action, branch?, name?, confirm?}`: the world the
//! Battle Cities game server plays on a machine, moved whole to and from the
//! branches of the world's own repository (`docs/battlecities_app.md` §3.1).
//!
//! The work is the game's own tool, `battle-cities-world`, run by that
//! machine's build agent from its checkout of the game at `main`: the job is
//! started as [`repo_job::start`] starts any, so it is waited on, read and
//! cancelled with the `job_*` tools. The tool stops and starts the server
//! through keep itself, and starts it again whatever fails.
//!
//! Looking reads only. Everything else changes or stops the game being
//! played, which is a decision the user approves. Admins only.

use serde_json::{json, Value};

use super::{repo_job, string, Answer, Ctx};
use crate::mcp::ops;
use crate::mcp::ops_tools::OpsCall;

pub const NAME: &str = "service_world";

/// The game's repository and the package in it that moves worlds.
const REPO: &str = "battle-cities";
const PACKAGE: &str = "battle-cities-world";

/// The longest a move may take: a world is half a million files.
const TIMEOUT_S: u64 = 3_600;

pub fn definition() -> Value {
    json!({
        "name": NAME,
        "description": "Move the whole world the Battle Cities game server plays on a machine to or from a \
            branch of the world's repository (`battle-cities-data`). `look` says which worlds are on the \
            machine and the branch the played one came from. `import` puts the world on `branch` in the \
            played one's place: it is laid out beside it while the game runs, and the server is stopped only \
            while the two change places. `reset` does the same with the commit last imported, so the game \
            is as it was before anybody played on it. `export` stops the server while the played world is \
            written out and committed, then pushes it to `branch`: a new one, or on top of one that is \
            there, never by force and never to `main`. `back` returns to a world an earlier move set aside, \
            by the `name` that move printed. No world is deleted: the one replaced is always set aside. If a \
            move fails the server is started again on the world it had. Everything but `look` interrupts the \
            game and is a decision: ask the user, and pass `confirm: \"approved by the user\"` only with \
            their approval. Answers at once with a job's handle; wait on it with `job_status`. To put a new \
            build of the server on, use `service_deploy`. Admins only.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "host": {"type": "string", "minLength": 1, "maxLength": 32, "description": "The machine the game server runs on, as `service_status` names it: `BlackWorld`."},
                "action": {"type": "string", "enum": ["look", "import", "reset", "export", "back"]},
                "branch": {"type": "string", "minLength": 1, "maxLength": 200, "description": "For `import` and `export`: the branch of the world's repository."},
                "name": {"type": "string", "minLength": 1, "maxLength": 64, "description": "For `back`: the name the world was set aside under, `aside-1798500000`."},
                "confirm": {"type": "string", "description": "`approved by the user`, for everything but `look`."}
            },
            "required": ["host", "action"],
            "additionalProperties": false
        }
    })
}

/// `key`'s value as one word of the tool's command line: never empty, and
/// never an option.
fn word<'a>(args: &'a Value, key: &str) -> Result<&'a str, String> {
    let value = string(args, key)?;
    if value.starts_with('-') {
        return Err(format!("`{key}` does not begin with a hyphen"));
    }
    Ok(value)
}

/// The words `battle-cities-world` is given for the call `args` make, once
/// the user has approved what needs it.
fn command_of(args: &Value) -> Result<Vec<String>, String> {
    let action = string(args, "action")?;
    let mut words = vec![action.to_string()];
    match action {
        "look" => return Ok(words),
        "reset" => {}
        "import" | "export" => words.push(word(args, "branch")?.to_string()),
        "back" => words.push(word(args, "name")?.to_string()),
        other => {
            return Err(format!(
                "`{other}` is not look, import, reset, export or back"
            ))
        }
    }
    let confirm = args.get("confirm").and_then(Value::as_str);
    ops::approved(confirm, "interrupting the game to move its world")?;
    Ok(words)
}

/// The job that does it, as `repo_job_start` takes one.
fn job_of(args: &Value) -> Result<Value, String> {
    let mut words: Vec<String> = ["run", "--release", "-p", PACKAGE, "--"]
        .map(str::to_string)
        .into();
    words.extend(command_of(args)?);
    Ok(json!({
        "repo": REPO,
        "branch": "main",
        "program": "cargo",
        "args": words,
        "timeout_s": TIMEOUT_S,
        "node": string(args, "host")?,
    }))
}

pub async fn call(ctx: &Ctx, args: &Value) -> Answer {
    if let Err(e) = ops::admin_only(&ctx.caller, NAME) {
        return Answer::error(e);
    }
    match job_of(args) {
        Ok(job) => repo_job::start::run(&OpsCall::of(ctx), &job).await,
        Err(e) => Answer::error(e),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_look_runs_the_games_tool_on_the_machine_and_asks_nobody() {
        assert_eq!(
            job_of(&json!({"host": "BlackWorld", "action": "look"})).unwrap(),
            json!({
                "repo": "battle-cities",
                "branch": "main",
                "program": "cargo",
                "args": ["run", "--release", "-p", "battle-cities-world", "--", "look"],
                "timeout_s": 3600,
                "node": "BlackWorld",
            })
        );
    }

    #[test]
    fn each_move_names_what_it_needs_and_waits_for_the_users_approval() {
        for (action, key, value) in [
            ("import", "branch", "new-year-2027"),
            ("export", "branch", "tried/one"),
            ("back", "name", "aside-1798500000"),
        ] {
            let mut args = json!({"host": "BlackWorld", "action": action});
            args["confirm"] = json!(ops::APPROVED);
            assert!(command_of(&args).is_err(), "{action} without its {key}");
            args[key] = json!(value);
            assert_eq!(command_of(&args).unwrap(), [action, value]);
            args["confirm"] = Value::Null;
            assert!(
                command_of(&args).unwrap_err().contains("is a decision"),
                "{action}"
            );
        }
        let reset = json!({"host": "BlackWorld", "action": "reset"});
        assert!(command_of(&reset).is_err());
        let reset = json!({"action": "reset", "confirm": ops::APPROVED});
        assert_eq!(command_of(&reset).unwrap(), ["reset"]);
    }

    /// **A branch is never read as one of the tool's options.**
    #[test]
    fn an_option_is_no_branch_and_a_made_up_action_is_refused() {
        let option =
            json!({"action": "import", "branch": "--leave-stopped", "confirm": ops::APPROVED});
        assert!(command_of(&option).unwrap_err().contains("hyphen"));
        let made_up = json!({"action": "delete", "confirm": ops::APPROVED});
        assert!(command_of(&made_up).is_err());
    }
}
