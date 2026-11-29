//! Static registry of all 107 tool implementations.
//!
//! # How a tool is registered
//!
//! Each tool module defines:
//! ```text
//! pub const MY_TOOL: RegisteredTool = RegisteredTool::new::<MyToolImpl>();
//! ```
//! The const is a zero-cost type-erasure: `RegisteredTool::new` captures three
//! function pointers (`schema`, `run`, `confirmation`) at compile time, erasing
//! the concrete `Request`/`Response`/`Error` types so the registry can hold a
//! flat `&[RegisteredTool]`.
//!
//! # Dispatch pipeline
//!
//! `tool_run::<T>` does the following in order:
//! 1. `serde_json::from_value` — JSON → `T::Request` (returns `invalid_arguments` on failure)
//! 2. `req.validate()` — field constraints (returns `invalid_arguments` with per-field messages)
//! 3. `T::run(ctx, req)` — actual execution
//! 4. `serde_json::to_value(resp)` — serialize (returns `internal_error` only if this fails,
//!    which should never happen for well-formed `Serialize` impls)
//!
//! # Error codes from this layer
//!
//! | Code | Cause |
//! |------|-------|
//! | `invalid_arguments` | Serde parse failure or validator constraint violation |
//! | `unknown_tool` | No entry in [`all_tools`] for the given name |
//! | `internal_error` | Response serialization failure |

use serde_json::{json, Value};
use validator::Validate;

use crate::context::ToolContext;
use crate::grants::{Capability, NotPermitted};
use crate::tool::{ConfirmationDetails, Replay, Tool, ToolError};

/// A type-erased **execution** registration for the static tool table. Tool
/// *definitions* — name (shared here as the execution binding), description, the
/// `parameters` schema, high-risk flag, and calibration examples — live in the
/// bundled `definitions/*.yaml` ([`crate::definitions`]); this table carries
/// only what running a call needs.
#[derive(Copy, Clone)]
pub struct RegisteredTool {
    /// The tool's canonical name — the key a model call and a tool definition
    /// bind to this executor by.
    pub name: &'static str,
    /// Dispatch entry — parses, validates, runs the tool, encodes result.
    /// Private: [`RegisteredTool::call`] is the only way to reach it, and it
    /// checks [`Self::requires`] first.
    run: fn(&ToolContext, &Value) -> Value,
    /// The capabilities a call needs — see [`crate::grants`]. Checked against
    /// the context's grants before the tool's code runs.
    pub requires: &'static [Capability],
    /// Returns confirmation details if this tool wants a user prompt.
    /// Returns `None` if either no confirmation is needed *or* the args
    /// could not be parsed (in which case `run` will surface the error).
    pub confirmation: fn(&Value) -> Option<ConfirmationDetails>,
    /// Whether this call may be re-issued when a turn resumes after a restart
    /// ([`Tool::replay`]). Consulted only on the resume path; a live turn runs
    /// every call it asks for.
    pub replay: fn(&Value) -> Replay,
    /// The JSON Schema `schemars` derives from this tool's `Request` type.
    ///
    /// The schema a model is *shown* is the hand-written one in the tool's
    /// bundled definition (`zend::tool_def`), not this — the two are separate
    /// on purpose, because the definition carries trigger-rich prose the
    /// derive could never produce. This exists so the two can be compared: a
    /// definition that names a field the request does not have is a parameter
    /// the model is told to send and the tool silently ignores, and one that
    /// omits a required field is a call the grammar can never complete.
    /// Neither shows up until a call fails at run time.
    pub schema: fn() -> Value,
}

impl RegisteredTool {
    /// Build an execution registration for a `Tool` impl.
    pub const fn new<T: Tool>() -> Self {
        Self {
            name: T::NAME,
            run: tool_run::<T>,
            requires: &[],
            confirmation: tool_confirmation::<T>,
            replay: tool_replay::<T>,
            schema: tool_schema::<T>,
        }
    }

    /// This registration, needing `caps` — see [`register_all`].
    pub const fn requires(mut self, caps: &'static [Capability]) -> Self {
        self.requires = caps;
        self
    }

    /// Run a call. The returned `Value` is what the orchestrator places inside
    /// the `<tool_response>` block (success payload OR an `{"error": ...}`
    /// shape).
    ///
    /// **Refused without running when the context lacks a capability this tool
    /// requires** — before its arguments are parsed, so nothing the call
    /// carries is acted on.
    pub fn call(&self, ctx: &ToolContext, args: &Value) -> Value {
        if let Err(denied) = ctx.grants().require_all(self.requires) {
            tracing::warn!(
                tool = self.name,
                capability = %denied.0,
                "tool call refused: the context lacks a capability this tool requires",
            );
            return json!({
                "error": NotPermitted::CODE,
                "detail": denied.to_string(),
            });
        }
        (self.run)(ctx, args)
    }
}

/// Set on an `invalid_arguments` the tool itself gave, past parsing and
/// validation: the call had the right shape and a value was wrong, which its
/// `detail` names. The caller takes this off, and knows the tool's schema would
/// tell the model nothing.
pub const VALUE_REFUSED: &str = "value_refused";

// ── Type-erasing shims ────────────────────────────────────────────────────────

fn tool_run<T: Tool>(ctx: &ToolContext, args: &Value) -> Value {
    let req: T::Request = match serde_json::from_value(args.clone()) {
        Ok(r) => r,
        Err(e) => return invalid_arguments(&e.to_string()),
    };
    if let Err(e) = req.validate() {
        return invalid_arguments(&format_validation_errors(&e));
    }
    match T::run(ctx, req) {
        Ok(resp) => serde_json::to_value(&resp).unwrap_or_else(|e| {
            // Serialization should be infallible for well-formed types,
            // but surface it cleanly if it isn't.
            json!({
                "error": "internal_error",
                "detail": format!("response serialization failed: {e}"),
            })
        }),
        Err(e) if e.code() == "invalid_arguments" => json!({
            "error": e.code(),
            "detail": e.detail(),
            VALUE_REFUSED: true,
        }),
        Err(e) => json!({
            "error": e.code(),
            "detail": e.detail(),
        }),
    }
}

fn tool_confirmation<T: Tool>(args: &Value) -> Option<ConfirmationDetails> {
    let req: T::Request = serde_json::from_value(args.clone()).ok()?;
    if req.validate().is_err() {
        return None;
    }
    T::confirmation(&req)
}

/// The schema `schemars` derives from `T::Request`.
fn tool_schema<T: Tool>() -> Value {
    let root = schemars::gen::SchemaGenerator::default().into_root_schema_for::<T::Request>();
    serde_json::to_value(root).unwrap_or(Value::Null)
}

fn tool_replay<T: Tool>(args: &Value) -> Replay {
    // Arguments that do not parse or validate never reach `run`, so re-issuing
    // the call has no effect beyond the `invalid_arguments` it already returns
    // — and answering it with that is more use to the model than a refusal.
    let Ok(req) = serde_json::from_value::<T::Request>(args.clone()) else {
        return Replay::Safe;
    };
    if req.validate().is_err() {
        return Replay::Safe;
    }
    T::replay(&req)
}

// ── Error formatters ──────────────────────────────────────────────────────────

fn invalid_arguments(detail: &str) -> Value {
    json!({
        "error": "invalid_arguments",
        "detail": detail,
    })
}

fn format_validation_errors(errs: &validator::ValidationErrors) -> String {
    // Produce a deterministic, LLM-actionable error string.
    // Example: "max_results: must be <= 10; query: must not be empty"
    let mut parts: Vec<String> = errs
        .field_errors()
        .iter()
        .flat_map(|(field, fes)| {
            fes.iter().map(move |fe| {
                let msg = fe
                    .message
                    .as_ref()
                    .map(|m| m.to_string())
                    .unwrap_or_else(|| fe.code.to_string());
                format!("{field}: {msg}")
            })
        })
        .collect();
    parts.sort();
    parts.join("; ")
}

// ── Static table of all registered tools ──────────────────────────────────────

/// Every tool known to the registry. Built by [`register_all`].
pub fn all_tools() -> &'static [RegisteredTool] {
    register_all()
}

/// Look up a tool by its canonical name or any registered alias.
pub fn find(name: &str) -> Option<&'static RegisteredTool> {
    if let Some(t) = all_tools().iter().find(|t| t.name == name) {
        return Some(t);
    }
    let canon = ALIAS_GROUPS
        .iter()
        .find(|(_, aliases)| aliases.contains(&name))?
        .0;
    all_tools().iter().find(|t| t.name == canon)
}

/// The alternate names `canonical` answers to — empty for a tool with none,
/// or a name that is not a registered tool.
pub fn aliases(canonical: &str) -> &'static [&'static str] {
    ALIAS_GROUPS
        .iter()
        .find(|(c, _)| *c == canonical)
        .map_or(&[], |(_, aliases)| *aliases)
}

/// Alternate names the model may emit for a tool, beyond its canonical
/// [`Tool::NAME`]. Drawn from prior-training conventions, other models'/agents'
/// tool names (e.g. Qwen-Agent's `code_interpreter`), and common abbreviations.
/// [`find`] resolves any alias to the canonical tool so an invocation under a
/// variant name still runs the right tool. **Aliases are not shown in the system
/// prompt** — only the canonical name is. Every alias is globally unique and
/// distinct from every canonical name (enforced by the `aliases_unique` test).
static ALIAS_GROUPS: &[(&str, &[&str])] = &[
    (
        "datetime",
        &[
            "get_current_time",
            "current_time",
            "get_time",
            "get_date",
            "current_date",
            "get_datetime",
            "now",
            "time_now",
        ],
    ),
    (
        "calculator",
        &[
            "calc",
            "compute",
            "evaluate",
            "eval",
            "do_math",
            "arithmetic",
        ],
    ),
    (
        "unit_convert",
        &[
            "convert",
            "convert_units",
            "unit_conversion",
            "convert_unit",
        ],
    ),
    (
        "random",
        &[
            "random_number",
            "rng",
            "roll_dice",
            "random_choice",
            "get_random",
            "generate_random",
            "coin_flip",
            "roll",
        ],
    ),
    (
        "web_search",
        &[
            "search",
            "search_web",
            "google",
            "internet_search",
            "search_internet",
            "web_query",
        ],
    ),
    (
        "web_fetch",
        &[
            "fetch",
            "fetch_url",
            "get_url",
            "fetch_page",
            "open_url",
            "get_webpage",
            "browse",
            "read_url",
        ],
    ),
    (
        "weather",
        &[
            "get_weather",
            "weather_forecast",
            "current_weather",
            "check_weather",
            "forecast",
        ],
    ),
    (
        "write",
        &[
            "file_write",
            "file_create",
            "create_file",
            "write_file",
            "save_file",
            "new_file",
            "fs_write",
        ],
    ),
    (
        "file_read",
        &[
            "read_file",
            "read",
            "cat",
            "get_file",
            "open_file",
            "view_file",
            "fs_read",
        ],
    ),
    (
        "file_edit",
        &[
            "edit",
            "modify",
            "edit_file",
            "modify_file",
            "update_file",
            "str_replace",
            "replace_in_file",
            "patch_file",
        ],
    ),
    (
        "file_list",
        &[
            "list_files",
            "ls",
            "dir",
            "list_dir",
            "list_directory",
            "fs_list",
        ],
    ),
    (
        "file_search",
        &[
            "find_file",
            "find_files",
            "locate_file",
            "search_filenames",
            "search_files",
            "find_by_name",
            "which_file",
            "glob",
            "fd",
            "where_is",
        ],
    ),
    (
        "file_grep",
        &[
            "grep",
            "rg",
            "ripgrep",
            "search_code",
            "code_search",
            "find_in_files",
            "search_contents",
            "find_text",
            "find_usages",
            "find_references",
            "search_source",
        ],
    ),
    (
        "file_delete",
        &["delete_file", "rm", "remove_file", "fs_delete", "unlink"],
    ),
    (
        "file_move",
        &["move_file", "rename_file", "mv", "fs_move", "fs_rename"],
    ),
    (
        "file_image",
        &["resize_image", "image_resize", "convert_image", "make_icon"],
    ),
    (
        "file_present",
        &["show_file", "present_file", "display_file"],
    ),
    (
        "git_status",
        &["git_state", "repo_status", "working_tree_status", "git_st"],
    ),
    (
        "git_log",
        &[
            "git_history",
            "commit_log",
            "commit_history",
            "list_commits",
        ],
    ),
    // `git_diff`, `git_blame` and the like are what a model reaches for by
    // habit, and each is one of git_show's modes: the name lands on the tool
    // that does the job, and the mode is picked from `what` inside it.
    (
        "git_show",
        &[
            "git_diff",
            "git_file",
            "git_blame",
            "git_patch",
            "show_commit",
            "commit_patch",
            "commit_diff",
            "git_changes",
            "changed_files",
            "blame",
            "annotate",
            "line_history",
            "git_cat_file",
            "file_at_revision",
            "show_file_at",
            "git_show_file",
            "git_ls_tree",
        ],
    ),
    (
        "git_grep",
        &["grep_revision", "search_history", "grep_at_revision"],
    ),
    // Remote lookups land here rather than on git_fetch. `git_remote_update`
    // is a fetch in git itself, but measured live the model reached for it to
    // learn where a repository pushes — was refused for want of `disk_write`,
    // and burned a round. A name about a remote is, for the model, a question
    // about the remote, so it resolves to the tool that answers one.
    (
        "git_refs",
        &[
            "git_branches",
            "git_tags",
            "git_remotes",
            "list_branches",
            "branches",
            "show_branches",
            "list_tags",
            "tags",
            "show_tags",
            "list_remotes",
            "remotes",
            "show_remotes",
            "git_remote",
            "git_remote_show",
            "git_remote_update",
            "git_remote_get_url",
            "remote_url",
            "get_remote_url",
        ],
    ),
    (
        "git_commit",
        &[
            "commit",
            "make_commit",
            "record_commit",
            "git_ci",
            "git_apply",
            "apply_patch",
            "land_patch",
            "apply_diff",
            "git_pick",
            "cherry_pick",
            "git_cherry_pick",
            "git_revert",
            "revert_commit",
            "backport",
        ],
    ),
    (
        "git_ref",
        &[
            "git_branch",
            "git_tag",
            "create_branch",
            "delete_branch",
            "move_branch",
            "new_branch",
            "create_tag",
            "delete_tag",
            "make_tag",
        ],
    ),
    (
        "git_switch",
        &[
            "git_checkout",
            "checkout",
            "switch_branch",
            "checkout_branch",
            "git_checkout_branch",
        ],
    ),
    (
        "git_merge",
        &["merge", "git_pull", "pull", "merge_branch", "pull_latest"],
    ),
    (
        "git_reset",
        &[
            "reset",
            "undo_commit",
            "discard_changes",
            "git_restore",
            "reset_branch",
        ],
    ),
    ("git_fetch", &["fetch_remote", "fetch_origin"]),
    (
        "git_push",
        &["push", "publish_branch", "push_branch", "git_publish"],
    ),
    (
        "notes_write",
        &[
            "write_note",
            "save_note",
            "create_note",
            "add_note",
            "note_write",
            "store_note",
        ],
    ),
    (
        "notes_read",
        &["read_note", "get_note", "note_read", "fetch_note"],
    ),
    (
        "notes_search",
        &["search_notes", "find_notes", "note_search", "query_notes"],
    ),
    ("notes_list", &["list_notes", "note_list", "browse_notes"]),
    (
        "journal_read",
        &[
            "read_journal",
            "journal_entry",
            "read_entry",
            "journal_show",
        ],
    ),
    (
        "journal_grep",
        &[
            "search_journal",
            "journal_search",
            "grep_journal",
            "find_in_journal",
        ],
    ),
    (
        "credential_save",
        &[
            "save_credential",
            "store_credential",
            "add_credential",
            "credential_store",
            "save_secret",
        ],
    ),
    (
        "cred_list",
        &[
            "list_credentials",
            "cred",
            "credlist",
            "credentials_list",
            "get_credentials",
            "list_creds",
        ],
    ),
    (
        "credential_delete",
        &[
            "delete_credential",
            "remove_credential",
            "revoke_credential",
            "delete_cred",
        ],
    ),
    (
        "ssh_open",
        &[
            "ssh",
            "ssh_connect",
            "open_ssh",
            "ssh_session",
            "connect_ssh",
            "ssh_login",
        ],
    ),
    (
        "ssh_session_exec",
        &[
            "ssh_exec",
            "ssh_run",
            "ssh_command",
            "exec_ssh",
            "run_ssh",
            "ssh_run_command",
        ],
    ),
    (
        "ssh_session_exec_async",
        &["ssh_exec_async", "ssh_run_async", "ssh_async"],
    ),
    (
        "ssh_session_poll",
        &["ssh_poll", "poll_ssh", "ssh_poll_output"],
    ),
    (
        "ssh_session_list",
        &["ssh_list", "list_ssh", "list_ssh_sessions", "ssh_sessions"],
    ),
    (
        "ssh_session_close",
        &["ssh_close", "close_ssh", "disconnect_ssh", "ssh_disconnect"],
    ),
    (
        "telnet_session_open",
        &[
            "telnet_open",
            "open_telnet",
            "telnet_connect",
            "connect_telnet",
        ],
    ),
    (
        "telnet_send",
        &[
            "telnet",
            "telnet_send_command",
            "telnet_command",
            "telnet_write",
        ],
    ),
    (
        "telnet_session_list",
        &["telnet_list", "list_telnet", "telnet_sessions"],
    ),
    (
        "telnet_session_close",
        &["telnet_close", "close_telnet", "disconnect_telnet"],
    ),
    (
        "http_session_open",
        &[
            "http_open",
            "open_http",
            "http_connect",
            "http_client",
            "create_http_session",
        ],
    ),
    (
        "http_request",
        &[
            "http",
            "http_call",
            "api_request",
            "send_request",
            "http_req",
            "rest_call",
        ],
    ),
    (
        "http_session_list",
        &["http_list", "list_http", "http_sessions"],
    ),
    (
        "http_session_close",
        &["http_close", "close_http", "disconnect_http"],
    ),
    (
        "tcp_session_open",
        &["tcp_open", "open_tcp", "tcp_connect", "connect_tcp"],
    ),
    ("tcp_session_send", &["tcp_send", "send_tcp", "tcp_write"]),
    ("tcp_session_recv", &["tcp_recv", "recv_tcp", "tcp_read"]),
    (
        "tcp_session_list",
        &["tcp_list", "list_tcp", "tcp_sessions"],
    ),
    ("tcp_session_close", &["tcp_close", "close_tcp"]),
    (
        "udp_session_open",
        &["udp_open", "open_udp", "udp_bind", "bind_udp"],
    ),
    ("udp_session_send", &["udp_send", "send_udp"]),
    ("udp_session_recv", &["udp_recv", "recv_udp", "udp_read"]),
    (
        "udp_session_list",
        &["udp_list", "list_udp", "udp_sessions"],
    ),
    ("udp_session_close", &["udp_close", "close_udp"]),
    (
        "tls_session_open",
        &["tls_open", "open_tls", "tls_connect", "connect_tls"],
    ),
    ("tls_session_send", &["tls_send", "send_tls", "tls_write"]),
    ("tls_session_recv", &["tls_recv", "recv_tls", "tls_read"]),
    (
        "tls_session_list",
        &["tls_list", "list_tls", "tls_sessions"],
    ),
    ("tls_session_close", &["tls_close", "close_tls"]),
    (
        "sql_session_open",
        &[
            "sql_open",
            "open_db",
            "db_connect",
            "sql_connect",
            "connect_db",
            "open_database",
        ],
    ),
    (
        "sql_session_query",
        &[
            "sql_query",
            "query",
            "sql",
            "run_query",
            "execute_sql",
            "db_query",
            "exec_sql",
        ],
    ),
    (
        "sql_session_list",
        &["sql_list", "list_db", "db_sessions", "sql_sessions"],
    ),
    (
        "sql_session_close",
        &["sql_close", "close_db", "disconnect_db"],
    ),
    (
        "remote_fs_session_open",
        &[
            "sftp_open",
            "open_sftp",
            "sftp_connect",
            "remote_fs_open",
            "connect_sftp",
        ],
    ),
    (
        "remote_fs_session_list_dir",
        &[
            "sftp_list_dir",
            "sftp_ls",
            "remote_ls",
            "sftp_listdir",
            "list_remote_dir",
        ],
    ),
    (
        "remote_fs_session_stat",
        &["sftp_stat", "remote_stat", "stat_remote"],
    ),
    (
        "remote_fs_session_get",
        &[
            "sftp_get",
            "sftp_download",
            "download_file",
            "remote_get",
            "sftp_download_file",
        ],
    ),
    (
        "remote_fs_session_put",
        &[
            "sftp_upload",
            "sftp_put",
            "upload_file",
            "remote_put",
            "sftp_upload_file",
        ],
    ),
    (
        "remote_fs_session_delete",
        &["sftp_delete", "remote_delete", "sftp_rm", "remote_rm"],
    ),
    (
        "remote_fs_session_mkdir",
        &["sftp_mkdir", "remote_mkdir", "make_remote_dir"],
    ),
    (
        "remote_fs_session_rename",
        &["sftp_rename", "remote_rename", "move_remote", "remote_move"],
    ),
    (
        "remote_fs_session_list",
        &[
            "sftp_list",
            "list_sftp",
            "sftp_sessions",
            "remote_fs_sessions",
        ],
    ),
    (
        "remote_fs_session_close",
        &["sftp_close", "close_sftp", "disconnect_sftp"],
    ),
    (
        "dns_lookup",
        &[
            "dns",
            "nslookup",
            "dig",
            "resolve",
            "resolve_host",
            "dns_resolve",
            "lookup_dns",
        ],
    ),
    ("ping_icmp", &["ping", "icmp_ping", "ping_host"]),
    (
        "trace_route",
        &["traceroute", "tracert", "trace", "trace_path"],
    ),
    (
        "port_scan",
        &["scan_ports", "portscan", "port_check", "check_ports"],
    ),
    (
        "ip_scan",
        &[
            "scan_ips",
            "network_scan",
            "subnet_scan",
            "scan_subnet",
            "scan_network",
        ],
    ),
    (
        "host_info",
        &["hostinfo", "whois", "host_lookup", "profile_host"],
    ),
    (
        "hash_scan",
        &[
            "identify_hash",
            "hash_identify",
            "detect_hash",
            "recognize_hash",
        ],
    ),
    (
        "hash_compute",
        &["hash", "compute_hash", "digest", "checksum", "hash_data"],
    ),
    (
        "totp",
        &[
            "totp_generate",
            "generate_totp",
            "get_otp",
            "otp",
            "get_totp",
            "totp_code",
            "mfa_code",
            "two_factor_code",
        ],
    ),
    ("aead_encrypt", &["encrypt", "aead_enc", "encrypt_aead"]),
    ("aead_decrypt", &["decrypt", "aead_dec", "decrypt_aead"]),
    ("hmac_compute", &["hmac", "compute_hmac", "hmac_sign"]),
    (
        "signature_verify",
        &["verify_signature", "verify_sig", "verify"],
    ),
    (
        "signature_sign",
        &["sign", "sign_message", "sign_data", "create_signature"],
    ),
    ("kdf_derive", &["derive_key", "kdf", "derive"]),
    ("hkdf_extract", &["hkdf", "hkdf_prk"]),
    ("hkdf_expand_label", &["hkdf_expand", "expand_label"]),
    ("hash_state_init", &["hash_init", "init_hash", "start_hash"]),
    (
        "hash_state_update",
        &["hash_update", "update_hash", "feed_hash"],
    ),
    (
        "hash_state_finalize",
        &[
            "hash_final",
            "hash_finalize",
            "finalize_hash",
            "hash_digest",
        ],
    ),
    (
        "bytes_transcode",
        &["transcode", "encode", "decode", "convert_bytes", "reencode"],
    ),
    ("bytes_pack", &["pack", "struct_pack", "pack_bytes"]),
    ("bytes_unpack", &["unpack", "struct_unpack", "unpack_bytes"]),
    ("bytes_xor", &["xor", "xor_bytes"]),
    (
        "code_run",
        &[
            "run_code",
            "execute_code",
            "run",
            "exec",
            "code_interpreter",
            "python",
            "run_python",
            "eval_code",
        ],
    ),
    (
        "code_session_open",
        &[
            "code_open",
            "open_code",
            "start_code",
            "open_repl",
            "code_session_start",
        ],
    ),
    (
        "code_session_exec",
        &[
            "code_exec",
            "exec_code",
            "run_in_session",
            "code_session_run",
        ],
    ),
    (
        "code_session_list",
        &["code_sessions", "list_code_sessions", "list_code_sandboxes"],
    ),
    (
        "code_session_close",
        &["code_close", "close_code", "close_repl", "end_code_session"],
    ),
    (
        "run_command",
        &[
            "execute_command",
            "run_shell_command",
            "shell",
            "bash",
            "terminal",
            "run_tests",
            "exec_command",
            "run_terminal_cmd",
        ],
    ),
    ("run_output", &["command_output", "read_output", "run_log"]),
    ("job_list", &["jobs", "list_jobs", "jobs_list"]),
    (
        "job_status",
        &["job_wait", "wait_job", "jobs_status", "wait_jobs"],
    ),
    (
        "job_read",
        &["job_log", "read_job", "job_page", "job_output"],
    ),
    ("job_grep", &["job_search", "grep_job", "search_job"]),
    (
        "job_cancel",
        &["job_stop", "cancel_job", "stop_job", "job_kill"],
    ),
];

use crate::tools::{
    bytes::{BYTES_PACK, BYTES_TRANSCODE, BYTES_UNPACK, BYTES_XOR},
    calculator::REGISTRATION as CALC,
    code::{CODE_RUN, CODE_SESSION_CLOSE, CODE_SESSION_EXEC, CODE_SESSION_LIST, CODE_SESSION_OPEN},
    credentials::{CREDENTIAL_DELETE, CREDENTIAL_LIST, CREDENTIAL_SAVE},
    crypto::{
        AEAD_DECRYPT, AEAD_ENCRYPT, HKDF_EXPAND_LABEL, HKDF_EXTRACT, HMAC_COMPUTE, KDF_DERIVE,
        SIGNATURE_SIGN, SIGNATURE_VERIFY,
    },
    datetime::REGISTRATION as DATETIME,
    file::{
        FILE_DELETE, FILE_DOWNLOAD, FILE_EDIT, FILE_GREP, FILE_IMAGE, FILE_LIST, FILE_MOVE,
        FILE_PRESENT, FILE_READ, FILE_SEARCH, FILE_UPLOAD, FILE_WRITE,
    },
    git::{
        GIT_COMMIT, GIT_FETCH, GIT_GREP, GIT_LOG, GIT_MERGE, GIT_PUSH, GIT_REF, GIT_REFS,
        GIT_RESET, GIT_SHOW, GIT_STATUS, GIT_SWITCH,
    },
    guide::{GUIDE_LIST, GUIDE_READ},
    hash::{HASH_COMPUTE, HASH_SCAN},
    hash_state::{HASH_STATE_FINALIZE, HASH_STATE_INIT, HASH_STATE_UPDATE},
    http_session::{
        HTTP_SESSION_CLOSE, HTTP_SESSION_LIST, HTTP_SESSION_OPEN, HTTP_SESSION_REQUEST,
    },
    journal::{
        JOURNAL_CHECK, JOURNAL_CREATE, JOURNAL_GREP, JOURNAL_LINK, JOURNAL_MOVE, JOURNAL_NOTE,
        JOURNAL_READ,
    },
    memory::{MEMORY_ADD, MEMORY_EDIT, MEMORY_GREP, MEMORY_READ, MEMORY_REMOVE},
    network_diag::{DNS_LOOKUP, HOST_INFO, IP_SCAN, PING_ICMP, PORT_SCAN, TRACE_ROUTE},
    notes::{NOTES_LIST, NOTES_READ, NOTES_SEARCH, NOTES_WRITE},
    ops::act::{
        CLUSTER_COMMAND, GATEWAY_COMMAND, LAYER_TOGGLE, REPO_JOB_START, SERVICE_CONTROL,
        TIMELINE_DELETE,
    },
    ops::bots::{
        BOT_CHANNEL_POST, BOT_CHANNEL_READ, BOT_DISCORD_READ, BOT_LIST, BOT_MESSAGE_READ,
        BOT_MESSAGE_SEND, BOT_MISSION_CANCEL, BOT_MISSION_GIVE, BOT_MISSION_READ, BOT_MISSION_STEP,
        BOT_THREAD_READ, IMAGE_EDIT, IMAGE_GENERATE,
    },
    ops::cluster::{CLUSTER_AUDIT, CLUSTER_LOGS, CLUSTER_STATUS, MEMBER_STATUS},
    ops::job::{JOB_CANCEL, JOB_GREP, JOB_LIST, JOB_READ, JOB_STATUS},
    ops::service::{SERVICE_DEPLOY, SERVICE_STATUS},
    ops::task::{REPO_TASK_NUDGE, REPO_TASK_REPLY, REPO_TASK_START},
    ops::timeline::{LAYER_READ, TIMELINE_READ},
    random::REGISTRATION as RANDOM,
    remote_fs::{
        REMOTE_FS_SESSION_CLOSE, REMOTE_FS_SESSION_DELETE, REMOTE_FS_SESSION_GET,
        REMOTE_FS_SESSION_LIST, REMOTE_FS_SESSION_LIST_DIR, REMOTE_FS_SESSION_MKDIR,
        REMOTE_FS_SESSION_OPEN, REMOTE_FS_SESSION_PUT, REMOTE_FS_SESSION_RENAME,
        REMOTE_FS_SESSION_STAT,
    },
    run::{RUN_COMMAND, RUN_OUTPUT},
    sql_session::{SQL_SESSION_CLOSE, SQL_SESSION_LIST, SQL_SESSION_OPEN, SQL_SESSION_QUERY},
    ssh::{
        SSH_SESSION_CLOSE, SSH_SESSION_EXEC, SSH_SESSION_EXEC_ASYNC, SSH_SESSION_LIST,
        SSH_SESSION_OPEN, SSH_SESSION_POLL,
    },
    tcp_session::{
        TCP_SESSION_CLOSE, TCP_SESSION_LIST, TCP_SESSION_OPEN, TCP_SESSION_RECV, TCP_SESSION_SEND,
    },
    telnet::{TELNET_SESSION_CLOSE, TELNET_SESSION_LIST, TELNET_SESSION_OPEN, TELNET_SESSION_SEND},
    tls_session::{
        TLS_SESSION_CLOSE, TLS_SESSION_LIST, TLS_SESSION_OPEN, TLS_SESSION_RECV, TLS_SESSION_SEND,
    },
    totp::REGISTRATION as TOTP,
    udp_session::{
        UDP_SESSION_CLOSE, UDP_SESSION_LIST, UDP_SESSION_OPEN, UDP_SESSION_RECV, UDP_SESSION_SEND,
    },
    unit_convert::REGISTRATION as UNIT_CONVERT,
    weather::REGISTRATION as WEATHER,
    web_fetch::REGISTRATION as WEB_FETCH,
    web_search::REGISTRATION as WEB_SEARCH,
};

fn register_all() -> &'static [RegisteredTool] {
    use Capability::{DiskWrite, Exec, Network, Sandbox, Secrets};
    // What each family needs from the context — see `crate::grants`. A tool
    // with no entry needs nothing: it computes, or works on the in-memory
    // stores. The file tools need nothing here because the store never writes
    // the disk: their changes stay in the conversation's overlay.
    const NET: &[Capability] = &[Network];
    const NET_EXEC: &[Capability] = &[Network, Exec];
    const NET_SECRETS: &[Capability] = &[Network, Secrets];
    const EXEC: &[Capability] = &[Exec];
    const SANDBOX: &[Capability] = &[Sandbox];
    const SECRETS: &[Capability] = &[Secrets];
    // SQLite opens any path it is given, and `ATTACH` or `VACUUM INTO` create
    // files from any session, `:memory:` included — so the whole family is a
    // disk writer.
    const DISK: &[Capability] = &[DiskWrite];
    // A git fetch or push both reaches a remote and writes refs locally.
    const NET_DISK: &[Capability] = &[Network, DiskWrite];
    // A command starts a program on a checkout of the repository's folder, and
    // the programs a sandbox lists reach the network themselves (`npm
    // install`, `cargo fetch`) — nothing stands between them and it.
    const NET_EXEC_DISK: &[Capability] = &[Network, Exec, DiskWrite];

    // Which tools Restricted mode offers is decided in `zend` from each
    // definition's `high_risk` flag and these declarations together; the
    // family comments below note why a family needs what it declares.
    static TOOLS: &[RegisteredTool] = &[
        // Shared tools (7) — compute, and web reads that need the network
        DATETIME,
        CALC,
        UNIT_CONVERT,
        RANDOM,
        WEB_SEARCH.requires(NET),
        WEB_FETCH.requires(NET),
        WEATHER.requires(NET),
        // File tools (10) — all safe: every change is held in the overlay
        FILE_WRITE,
        FILE_READ,
        FILE_EDIT,
        FILE_LIST,
        FILE_SEARCH,
        FILE_GREP,
        FILE_DELETE,
        FILE_MOVE,
        FILE_IMAGE,
        FILE_PRESENT,
        // The transfers fetch or send over the network; what they write stays
        // in the overlay like every file tool's.
        FILE_DOWNLOAD.requires(NET),
        FILE_UPLOAD.requires(NET),
        // Git tools (9) — the split that decides the whole family.
        //
        // The readers declare nothing and are not high-risk, so every mode
        // offers them: they answer questions about the repository's history
        // and change none of it. Running the `git` program is deliberately
        // not `Exec` — see the family's module docs — because every argument
        // is built by the layer from values validated at their type boundary,
        // never a command the model composed.
        //
        // Four tools rather than a dozen readers: `git_show`'s `what` and
        // `git_refs`' `kind` carry distinctions that used to be separate
        // tools, where the choice between them was made in the projection's
        // top-k and went wrong. Inside a call, the grammar decides them.
        GIT_STATUS,
        GIT_LOG,
        GIT_SHOW,
        GIT_GREP,
        GIT_REFS,
        // The writers declare DiskWrite, which Restricted's grants withhold —
        // so changing a repository is Comprehensive's alone, and a call that
        // arrives anyway is refused before its arguments are parsed.
        // Every one of them also reaches origin: a branch write is kept only
        // once origin has it.
        GIT_COMMIT.requires(NET_DISK),
        GIT_MERGE.requires(NET_DISK),
        GIT_REF.requires(NET_DISK),
        GIT_SWITCH.requires(NET_DISK),
        GIT_RESET.requires(NET_DISK),
        GIT_FETCH.requires(NET_DISK),
        GIT_PUSH.requires(NET_DISK),
        // Notes tools (4) — reads safe, write high-risk
        NOTES_WRITE,
        NOTES_READ,
        NOTES_SEARCH,
        NOTES_LIST,
        // Journal tools — read the conversation's own journal text, and note
        // what a turn's thinking concluded (kept in the turn itself)
        JOURNAL_READ,
        JOURNAL_GREP,
        JOURNAL_NOTE,
        // The memory's journals, written as the conversation's person through
        // the daemon's runner, which holds a write from a read-out turn
        JOURNAL_CREATE,
        JOURNAL_LINK,
        JOURNAL_CHECK,
        JOURNAL_MOVE,
        // The household's memories, read and kept as the conversation's
        // person through the daemon's runner, which holds a write from a
        // read-out turn
        MEMORY_READ,
        MEMORY_GREP,
        MEMORY_ADD,
        MEMORY_EDIT,
        MEMORY_REMOVE,
        // Credential tools (3) — all high-risk (secrets)
        CREDENTIAL_SAVE.requires(SECRETS),
        CREDENTIAL_LIST.requires(SECRETS),
        CREDENTIAL_DELETE.requires(SECRETS),
        // SSH tools (6) — all high-risk. Commands run on the remote host, not
        // this one, so a session is network (and its credential), not `Exec`.
        SSH_SESSION_OPEN.requires(NET_SECRETS),
        SSH_SESSION_EXEC.requires(NET),
        SSH_SESSION_EXEC_ASYNC.requires(NET),
        SSH_SESSION_POLL.requires(NET),
        SSH_SESSION_LIST.requires(NET),
        SSH_SESSION_CLOSE.requires(NET),
        // Telnet tools (4) — all high-risk (a remote shell, as SSH)
        TELNET_SESSION_OPEN.requires(NET_SECRETS),
        TELNET_SESSION_SEND.requires(NET),
        TELNET_SESSION_LIST.requires(NET),
        TELNET_SESSION_CLOSE.requires(NET),
        // HTTP session tools (4) — all high-risk (network). Opening one with a
        // credential needs `Secrets` too, which the open itself checks: a
        // session with none reads nothing stored.
        HTTP_SESSION_OPEN.requires(NET),
        HTTP_SESSION_REQUEST.requires(NET),
        HTTP_SESSION_LIST.requires(NET),
        HTTP_SESSION_CLOSE.requires(NET),
        // TCP tools (5) — all high-risk (raw sockets)
        TCP_SESSION_OPEN.requires(NET),
        TCP_SESSION_SEND.requires(NET),
        TCP_SESSION_RECV.requires(NET),
        TCP_SESSION_LIST.requires(NET),
        TCP_SESSION_CLOSE.requires(NET),
        // UDP tools (5) — all high-risk (raw sockets)
        UDP_SESSION_OPEN.requires(NET),
        UDP_SESSION_SEND.requires(NET),
        UDP_SESSION_RECV.requires(NET),
        UDP_SESSION_LIST.requires(NET),
        UDP_SESSION_CLOSE.requires(NET),
        // TLS tools (5) — all high-risk (raw sockets)
        TLS_SESSION_OPEN.requires(NET),
        TLS_SESSION_SEND.requires(NET),
        TLS_SESSION_RECV.requires(NET),
        TLS_SESSION_LIST.requires(NET),
        TLS_SESSION_CLOSE.requires(NET),
        // SQL tools (4) — all high-risk (SQLite files on the host's disk)
        SQL_SESSION_OPEN.requires(DISK),
        SQL_SESSION_QUERY.requires(DISK),
        SQL_SESSION_LIST.requires(DISK),
        SQL_SESSION_CLOSE.requires(DISK),
        // Remote FS tools (10) — all high-risk (remote files)
        REMOTE_FS_SESSION_OPEN.requires(NET_SECRETS),
        REMOTE_FS_SESSION_LIST_DIR.requires(NET),
        REMOTE_FS_SESSION_STAT.requires(NET),
        REMOTE_FS_SESSION_GET.requires(NET),
        REMOTE_FS_SESSION_PUT.requires(NET),
        REMOTE_FS_SESSION_DELETE.requires(NET),
        REMOTE_FS_SESSION_MKDIR.requires(NET),
        REMOTE_FS_SESSION_RENAME.requires(NET),
        REMOTE_FS_SESSION_LIST.requires(NET),
        REMOTE_FS_SESSION_CLOSE.requires(NET),
        // Network diagnostics (6) — every one reaches the network; ping and
        // trace_route also start a local program
        DNS_LOOKUP.requires(NET),
        PING_ICMP.requires(NET_EXEC),
        TRACE_ROUTE.requires(NET_EXEC),
        PORT_SCAN.requires(NET),
        IP_SCAN.requires(NET),
        HOST_INFO.requires(NET),
        // Security utilities (3) — compute; TOTP reads its seed from the
        // credential store
        HASH_SCAN,
        HASH_COMPUTE,
        TOTP.requires(SECRETS),
        // Crypto primitives (8) — pure compute over the arguments, except
        // signing, which reads its private key from the credential store
        AEAD_ENCRYPT,
        AEAD_DECRYPT,
        HMAC_COMPUTE,
        SIGNATURE_VERIFY,
        SIGNATURE_SIGN.requires(SECRETS),
        KDF_DERIVE,
        HKDF_EXTRACT,
        HKDF_EXPAND_LABEL,
        // Hash state tools (3) — all safe (compute)
        HASH_STATE_INIT,
        HASH_STATE_UPDATE,
        HASH_STATE_FINALIZE,
        // Byte tools (4) — all safe (compute)
        BYTES_TRANSCODE,
        BYTES_PACK,
        BYTES_UNPACK,
        BYTES_XOR,
        // Code execution (5) — JavaScript on the embedded sandboxed engine,
        // whose only filesystem is the context's file store
        CODE_RUN.requires(SANDBOX),
        CODE_SESSION_OPEN.requires(SANDBOX),
        CODE_SESSION_EXEC.requires(SANDBOX),
        CODE_SESSION_LIST.requires(SANDBOX),
        CODE_SESSION_CLOSE.requires(SANDBOX),
        // Commands (2) — a program run on this host, in a repository's
        // sandbox: `Exec` to start it, `DiskWrite` for the checkout it runs
        // on, `Network` for what the listed toolchains fetch. Reading a run's
        // log needs `Exec` too — only a context that may run programs has
        // runs to read.
        RUN_COMMAND.requires(NET_EXEC_DISK),
        RUN_OUTPUT.requires(EXEC),
        // Jobs, builds and deploys (7) — through the daemon to the cluster's
        // agents and keeps. A deploy replaces a running service on a machine,
        // and a cancel stops a build or rolls a trial back: both act as a
        // command does. The readers reach the cluster and change nothing.
        SERVICE_DEPLOY.requires(NET_EXEC_DISK),
        JOB_CANCEL.requires(NET_EXEC_DISK),
        SERVICE_STATUS.requires(NET),
        JOB_LIST.requires(NET),
        JOB_STATUS.requires(NET),
        JOB_READ.requires(NET),
        JOB_GREP.requires(NET),
        // The cluster (4) — read through the gateway as the person the
        // conversation works for; nothing changes.
        CLUSTER_STATUS.requires(NET),
        CLUSTER_LOGS.requires(NET),
        CLUSTER_AUDIT.requires(NET),
        MEMBER_STATUS.requires(NET),
        // Stored conversations (2) — read through the daemon; nothing
        // changes. `probe` runs a prefill, and changes nothing either.
        TIMELINE_READ.requires(NET),
        LAYER_READ.requires(NET),
        // Acting on the cluster (6) — a build on a named agent, a member's
        // command, a service's restart, a layer's switch, the gateway's floor,
        // a timeline's delete. Each acts as a command does; the daemon's
        // runner holds a decision for a person's approval.
        REPO_JOB_START.requires(NET_EXEC_DISK),
        CLUSTER_COMMAND.requires(NET_EXEC_DISK),
        SERVICE_CONTROL.requires(NET_EXEC_DISK),
        LAYER_TOGGLE.requires(NET_EXEC_DISK),
        GATEWAY_COMMAND.requires(NET_EXEC_DISK),
        TIMELINE_DELETE.requires(NET_EXEC_DISK),
        // The bots and the pictures (13) — npcd's own tools, reached through
        // the daemon as the conversation's person. Reading a bot and drawing
        // a picture reach the network; managing a bot acts as a command does.
        BOT_LIST.requires(NET),
        BOT_MISSION_READ.requires(NET),
        BOT_MESSAGE_READ.requires(NET),
        BOT_CHANNEL_READ.requires(NET),
        BOT_DISCORD_READ.requires(NET),
        BOT_THREAD_READ.requires(NET),
        IMAGE_GENERATE.requires(NET),
        IMAGE_EDIT.requires(NET),
        BOT_MISSION_GIVE.requires(NET_EXEC_DISK),
        BOT_MISSION_STEP.requires(NET_EXEC_DISK),
        BOT_MISSION_CANCEL.requires(NET_EXEC_DISK),
        BOT_MESSAGE_SEND.requires(NET_EXEC_DISK),
        BOT_CHANNEL_POST.requires(NET_EXEC_DISK),
        // Tasks (3) — a conversation's, never a task's: a task's grammar
        // holds none of them. A task runs programs and pushes as its starter.
        REPO_TASK_START.requires(NET_EXEC_DISK),
        REPO_TASK_REPLY.requires(NET_EXEC_DISK),
        REPO_TASK_NUDGE.requires(NET_EXEC_DISK),
        // Guides (2) — read from the library embedded in this binary.
        GUIDE_LIST,
        GUIDE_READ,
    ];
    TOOLS
}

#[cfg(test)]
mod capability_tests {
    use serde_json::json;

    use super::*;
    use crate::grants::Grants;

    /// **With no grants, every tool that needs one is refused before it runs.**
    /// Each is called with arguments that would otherwise do something real
    /// (or at least reach its code); the answer must be the refusal naming the
    /// capability, whatever the arguments.
    #[test]
    fn every_capability_bearing_tool_refuses_a_context_without_it() {
        let ctx = ToolContext::new();
        let gated: Vec<&RegisteredTool> = all_tools()
            .iter()
            .filter(|t| !t.requires.is_empty())
            .collect();
        assert!(
            gated.len() > 50,
            "only {} tools declare a capability",
            gated.len()
        );
        for tool in gated {
            let out = tool.call(
                &ctx,
                &json!({"host": "127.0.0.1", "code": "1", "url": "http://127.0.0.1/"}),
            );
            assert_eq!(out["error"], NotPermitted::CODE, "{} ran: {out}", tool.name);
        }
    }

    /// Granting one capability does not open tools that need another.
    #[test]
    fn a_partial_grant_opens_only_what_it_covers() {
        let ctx = ToolContext::new().granting(Grants::NONE.with(Capability::Network));
        let exec = find("code_run").unwrap();
        assert_eq!(
            exec.call(&ctx, &json!({"code": "1"}))["error"],
            NotPermitted::CODE
        );
        let ping = find("ping_icmp").unwrap();
        assert_eq!(
            ping.call(&ctx, &json!({"host": "127.0.0.1"}))["error"],
            NotPermitted::CODE,
            "network alone does not start a local program"
        );
    }

    /// The families that act outside the conversation all declare it: the
    /// names are the policy, spelled out, so a change to it is a visible diff.
    #[test]
    fn the_high_risk_families_declare_their_capabilities() {
        let needs = |name: &str| find(name).unwrap_or_else(|| panic!("{name}")).requires;
        for name in [
            "web_fetch",
            "web_search",
            "weather",
            "http_request",
            "tcp_session_open",
            "dns_lookup",
            "port_scan",
        ] {
            assert!(needs(name).contains(&Capability::Network), "{name}");
        }
        // Exec is a program running on this host.
        for name in ["ping_icmp", "trace_route", "run_output"] {
            assert!(needs(name).contains(&Capability::Exec), "{name}");
        }
        // A command runs on a checkout of the repository's folder, and what
        // it runs reaches the network.
        assert_eq!(
            needs("run_command"),
            [Capability::Network, Capability::Exec, Capability::DiskWrite]
        );
        // Model-written code runs in the sandbox, not as a host program.
        for name in ["code_run", "code_session_exec", "code_session_open"] {
            assert_eq!(needs(name), [Capability::Sandbox], "{name}");
        }
        // A remote shell runs on the remote host.
        for name in ["ssh_session_exec", "telnet_send"] {
            assert!(!needs(name).contains(&Capability::Exec), "{name}");
        }
        for name in ["credential_delete", "credential_save", "ssh_open"] {
            assert!(needs(name).contains(&Capability::Secrets), "{name}");
        }
        for name in ["sql_session_open", "sql_session_query"] {
            assert!(needs(name).contains(&Capability::DiskWrite), "{name}");
        }
        for name in ["file_read", "file_write", "calculator", "notes_read"] {
            assert!(needs(name).is_empty(), "{name}");
        }
    }

    /// **The git family's whole safety story, as one assertion.**
    ///
    /// Reading a repository is available wherever tools are; changing one is
    /// not. The mechanism is `DiskWrite`, which `zend::access::grants`
    /// withholds from Restricted and gives to Comprehensive — so declaring it
    /// here is what confines a writer to Comprehensive, both in what is
    /// offered and in what would run.
    ///
    /// A new git tool must land in one of these two lists, and the final
    /// assertion makes forgetting a compile-time-visible test failure rather
    /// than a tool that quietly escapes the split.
    #[test]
    fn git_reads_are_open_and_every_git_write_needs_disk_write() {
        let needs = |name: &str| find(name).unwrap_or_else(|| panic!("{name}")).requires;

        const READERS: [&str; 5] = ["git_status", "git_log", "git_show", "git_grep", "git_refs"];
        const WRITERS: [&str; 7] = [
            "git_commit",
            "git_merge",
            "git_ref",
            "git_switch",
            "git_reset",
            "git_fetch",
            "git_push",
        ];

        for name in READERS {
            assert!(
                needs(name).is_empty(),
                "{name} is a read and must need no capability",
            );
        }
        for name in WRITERS {
            assert!(
                needs(name).contains(&Capability::DiskWrite),
                "{name} changes a repository and must declare DiskWrite",
            );
        }
        // Reaching origin is declared on top of the disk write: every write
        // is kept only once origin has it.
        for name in WRITERS {
            assert!(needs(name).contains(&Capability::Network), "{name}");
        }
        // Nothing here is `Exec`: the layer runs `git` with arguments it
        // built itself, never a command the model composed.
        for name in READERS.iter().chain(WRITERS.iter()) {
            assert!(
                !needs(name).contains(&Capability::Exec),
                "{name} must not declare Exec",
            );
        }

        let registered: Vec<&str> = all_tools()
            .iter()
            .map(|t| t.name)
            .filter(|n| n.starts_with("git_"))
            .collect();
        assert_eq!(
            registered.len(),
            READERS.len() + WRITERS.len(),
            "a git tool was registered without being placed on the read/write \
             split: {registered:?}",
        );
    }

    /// **A writer is refused before its arguments are parsed.** The context
    /// here holds every capability but `DiskWrite` and still cannot commit, so
    /// the refusal is the capability and not a missing workspace.
    #[test]
    fn a_grant_set_without_disk_write_refuses_every_git_writer() {
        let all_but_disk = Grants::NONE
            .with(Capability::Network)
            .with(Capability::Exec)
            .with(Capability::Sandbox)
            .with(Capability::Secrets);
        let ctx = ToolContext::new().granting(all_but_disk);
        for name in [
            "git_commit",
            "git_merge",
            "git_ref",
            "git_switch",
            "git_reset",
            "git_fetch",
            "git_push",
        ] {
            let out = find(name).unwrap().call(&ctx, &json!({"repo": "app"}));
            assert_eq!(out["error"], NotPermitted::CODE, "{name} ran: {out}");
        }
    }
}

#[cfg(test)]
mod alias_tests {
    use super::*;

    /// Every canonical name is unique, every alias group points at a real tool,
    /// and every alias is globally unique (no collision with a canonical name or
    /// another alias). Keeps the variant coverage unambiguous.
    #[test]
    fn aliases_unique() {
        let mut seen: std::collections::HashSet<&str> = std::collections::HashSet::new();
        for t in all_tools() {
            assert!(
                seen.insert(t.name),
                "duplicate canonical tool name {:?}",
                t.name
            );
        }
        for (canon, aliases) in ALIAS_GROUPS {
            let resolved = all_tools().iter().find(|t| t.name == *canon);
            assert!(
                resolved.is_some(),
                "alias group canonical {canon:?} is not a registered tool"
            );
            for a in *aliases {
                assert!(
                    seen.insert(a),
                    "alias {a:?} (group {canon:?}) collides with a tool name or another alias",
                );
                assert_eq!(
                    find(a).map(|t| t.name),
                    Some(*canon),
                    "alias {a:?} must resolve to {canon:?}"
                );
            }
        }
    }
}
