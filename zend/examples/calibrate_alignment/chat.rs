//! the ChatML structure of a turn's tokens and which tokens are structural.
//!
//! The ChatML structure of a turn: `parse_messages` splits a token run into
//! `Msg`s by role between `Markers`, `tool_name_from_text` reads the tool a
//! call names, and `is_structural` says which tokens are scaffold and carry
//! no tool identity (kept only under `KEEP_STRUCT`).

use super::*;

// ── ChatML token structure ──────────────────────────────────────────────────────
#[derive(Clone, Copy, PartialEq)]
pub(super) enum Role {
    System,
    User,
    Assistant,
    Other,
}

pub(super) struct Msg {
    pub(super) role: Role,
    pub(super) start: usize,
    pub(super) end: usize,
}

pub(super) struct Markers {
    pub(super) im_start: u32,
    pub(super) im_end: u32,
    pub(super) think_end: Option<u32>,
}

pub(super) fn detok(tok: &Tokenizer, id: u32) -> String {
    tok.id_to_token(id)
        .unwrap_or_default()
        .replace('\u{0120}', " ")
        .replace('\u{010A}', "\n")
}

/// Structural token: carries no tool identity, only scaffold/formatting. Dropped from
/// BOTH the probe decode tokens and the def tokens we score against (it is shared
/// common-mode noise). Covers four classes:
///   1. whitespace-only — spaces, tabs, newlines (`Ġ`/`Ċ` decode to ` `/`\n`);
///   2. pure punctuation / JSON syntax — `{ } [ ] " ' : ,` and friends;
///   3. special / markup tokens emitted whole — `<tool_call>`, `</think>`,
///      `<|im_start|>`, `<|im_end|>`, `<|endoftext|>`, …;
///   4. tool-call JSON scaffold keywords — `name`, `arguments`, `tool_call`, …
/// `KEEP_STRUCT=1` disables structural filtering everywhere (all tokens kept on both
/// the decode and definition sides) — the experiment toggle. Cached once.
pub(super) fn keep_struct() -> bool {
    use std::sync::OnceLock;
    static K: OnceLock<bool> = OnceLock::new();
    *K.get_or_init(|| std::env::var("KEEP_STRUCT").is_ok())
}

/// The structural rules themselves, ALWAYS applied (ignores `KEEP_STRUCT`). Used to
/// build a content-only def mean K even when scoring keeps all tokens (§49 decouples
/// the similarity from the scoring).
pub(super) fn is_structural_rules(tok: &Tokenizer, id: u32) -> bool {
    let s = detok(tok, id);
    let t = s.trim();
    if t.is_empty() {
        return true;
    }
    if t.chars()
        .all(|c| "{}[]\"':,<>|`.!?;-_=/\\()~@#$%^&*+".contains(c))
    {
        return true;
    }
    if t.starts_with('<') && t.ends_with('>') {
        return true;
    }
    matches!(
        t.to_ascii_lowercase().as_str(),
        "name" | "arguments" | "tool_call" | "tool_response" | "think" | "function" | "parameters"
    )
}

pub(super) fn is_structural(tok: &Tokenizer, id: u32) -> bool {
    if keep_struct() {
        return false;
    }
    is_structural_rules(tok, id)
}

pub(super) fn parse_messages(toks: &[u32], m: &Markers, tok: &Tokenizer) -> Vec<Msg> {
    let mut out = Vec::new();
    let mut i = 0;
    while i < toks.len() {
        if toks[i] != m.im_start {
            i += 1;
            continue;
        }
        let role = if i + 1 < toks.len() {
            match detok(tok, toks[i + 1]).trim() {
                "system" => Role::System,
                "user" => Role::User,
                "assistant" => Role::Assistant,
                _ => Role::Other,
            }
        } else {
            Role::Other
        };
        let mut j = i + 2;
        while j < toks.len() && toks[j] != m.im_end {
            j += 1;
        }
        out.push(Msg {
            role,
            start: (i + 2).min(toks.len()),
            end: j.min(toks.len()),
        });
        i = j + 1;
    }
    out
}

pub(super) fn tool_name_from_text(s: &str) -> Option<String> {
    let i = s.find("\"name\"")?;
    let after = &s[i + 6..];
    let colon = after.find(':')?;
    let rest = &after[colon + 1..];
    let q1 = rest.find('"')?;
    let q2 = rest[q1 + 1..].find('"')?;
    let name = &rest[q1 + 1..q1 + 1 + q2];
    (!name.is_empty()).then(|| name.to_string())
}
