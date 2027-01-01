//! The file tools of a workspace (`docs/world_workspace.md` §3): finding what is there,
//! and reading and writing it.
//!
//! The names and fields are those a model knows from any codebase. Some are names the
//! catalog has for a desk's documents ([`crate::engine::bench`]); a character of a
//! workspace is offered these, and nobody is offered both.

use super::acts::{is_workspace_act, Said, CATEGORY};
use crate::engine::act::Act;
use crate::engine::tools::{Availability, Example, Param, Plane, Tool, ACT_VALUE_TOKENS};

/// The most tokens one piece of a file may run to in a call. A program is written whole,
/// so it is far past an act's argument, and still leaves half a turn to think in.
const PIECE_TOKENS: u32 = 8192;

/// The field that holds a whole file.
const CONTENT: &str = "content";
/// The field that holds the words an edit puts in place of the old.
const TEXT: &str = "text";
/// The field that holds the words an edit changes.
const OLD: &str = "old";

/// What is in a folder.
pub const FILE_LIST: Tool = Tool {
    name: "file_list",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "See what is in a folder: each file, what it is for, and whether you may write \
                  it. A folder's name ends in `/`.",
    params: &[Param {
        name: "path",
        ty: "string",
        required: false,
        description: "The folder, from the top. Left out, the top itself.",
    }],
    examples: &[Example {
        situation: "You want a program that counts, and do not know what there is.",
        call: r#"{"path": "std"}"#,
        because: "It names what is there, and what each is for.",
    }],
};

/// Where a text stands.
pub const FILE_GREP: Tool = Tool {
    name: "file_grep",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Find the lines that hold a text, in every file you may read: each with its \
                  file and its number.",
    params: &[
        Param {
            name: "pattern",
            ty: "string",
            required: true,
            description: "The text, or a regular expression.",
        },
        Param {
            name: "prefix",
            ty: "string",
            required: false,
            description: "Only files whose path begins so. Left out, all of them.",
        },
    ],
    examples: &[Example {
        situation: "You want to know which programs take a shelf as an argument.",
        call: r#"{"pattern": "--shelf", "prefix": "std/"}"#,
        because: "The word itself stands in them.",
    }],
};

/// Which files are about a thing.
pub const FILE_SEARCH: Tool = Tool {
    name: "file_search",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Find the files that are about something, said in your own words.",
    params: &[
        Param {
            name: "query",
            ty: "string",
            required: true,
            description: "What it is about, in a few words.",
        },
        Param {
            name: "prefix",
            ty: "string",
            required: false,
            description: "Only files whose path begins so. Left out, all of them.",
        },
    ],
    examples: &[Example {
        situation: "You want to put the shelves in order, and do not know what such a program is \
                    called.",
        call: r#"{"query": "sort shelves by size"}"#,
        because: "You know what it does and not its name.",
    }],
};

/// Read a file.
pub const FILE_READ: Tool = Tool {
    name: "file_read",
    at: &[],
    category: CATEGORY,
    plane: Plane::Internal,
    availability: Availability::Always,
    description: "Read a file, or some lines of it, up to 200 at once.",
    params: &[
        Param {
            name: "path",
            ty: "string",
            required: true,
            description: "The file, from the top.",
        },
        Param {
            name: "lines",
            ty: "string",
            required: false,
            description: "A line, or the first and the last: `84`, or `120-180`. Left out, it \
                          begins at the top.",
        },
    ],
    examples: &[Example {
        situation: "`std/count` ended in an error at line 12.",
        call: r#"{"path": "std/count", "lines": "1-40"}"#,
        because: "What is wrong is seen in the lines before it.",
    }],
};

/// Write a file whole.
pub const FILE_WRITE: Tool = Tool {
    name: "file_write",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Write a file whole: a new one, or one of yours in place of what it held. It is \
                  checked as it is saved, and the answer names what is wrong with it, line by \
                  line.",
    params: &[
        Param {
            name: "path",
            ty: "string",
            required: true,
            description: "The file, from the top, in a folder that you may write.",
        },
        Param {
            name: CONTENT,
            ty: "string",
            required: true,
            description: "All that the file is to hold, 500 lines at the most. What is longer is \
                          better as several files.",
        },
    ],
    examples: &[Example {
        situation: "No program there is counts two shelves, one after the other.",
        call: r#"{"path": "mine/both", "content": "count 4\ncount 5\n"}"#,
        because: "It is new, and short enough to write in one go.",
    }],
};

/// Change some words of a file.
pub const FILE_EDIT: Tool = Tool {
    name: "file_edit",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Change some words of a file of yours and leave the rest as it is. It is \
                  checked as it is saved, and the answer names what is wrong with it, line by \
                  line.",
    params: &[
        Param {
            name: "path",
            ty: "string",
            required: true,
            description: "The file, from the top.",
        },
        Param {
            name: OLD,
            ty: "string",
            required: true,
            description: "The words as they stand in the file now, spaces and line ends with \
                          them: enough of them that they stand there once.",
        },
        Param {
            name: TEXT,
            ty: "string",
            required: true,
            description: "What is to stand there instead. Empty takes the old words out.",
        },
        Param {
            name: "all",
            ty: "boolean",
            required: false,
            description: "True to change every place where the old words stand.",
        },
    ],
    examples: &[Example {
        situation: "`mine/both` is to count shelf 6 and not shelf 5.",
        call: r#"{"path": "mine/both", "old": "count 5", "text": "count 6"}"#,
        because: "One word changes, and the rest need not be written again.",
    }],
};

/// Take a file out.
pub const FILE_DELETE: Tool = Tool {
    name: "file_delete",
    at: &[],
    category: CATEGORY,
    plane: Plane::World,
    availability: Availability::Always,
    description: "Take one of your files out.",
    params: &[Param {
        name: "path",
        ty: "string",
        required: true,
        description: "The file, from the top.",
    }],
    examples: &[Example {
        situation: "`mine/try` was written to try something out, and has done so.",
        call: r#"{"path": "mine/try"}"#,
        because: "It would only be in the way of what you look for later.",
    }],
};

/// What the prompt says of each beyond its fields.
pub(super) const SAID: &[Said] = &[
    Said {
        tool: FILE_LIST.name,
        when: "to see what there is, before you write what may be there already.",
        when_not: "to find a word or a subject: that is `file_grep` and `file_search`.",
        answer: "- std/count (1.2 KB, read only): counts what stands on a shelf",
    },
    Said {
        tool: FILE_GREP.name,
        when:
            "when you know a word that stands in what you look for: a name, an argument, an error.",
        when_not: "when you know only what it is about: that is `file_search`.",
        answer: "std/count:3: takes --shelf, the number of the shelf",
    },
    Said {
        tool: FILE_SEARCH.name,
        when: "when you know what a file should do or tell, and not what it is called.",
        when_not: "for a word that must stand in it: that is `file_grep`.",
        answer: "- std/sort: puts the things of a shelf in order",
    },
    Said {
        tool: FILE_READ.name,
        when: "before you change a file, and to learn from a program how yours could be.",
        when_not: "only to learn how a program is started: it says so itself when you run it with \
                   `--help`.",
        answer: "std/count, lines 1 to 2 of 2:\n# counts what stands on a shelf\ncount --shelf",
    },
    Said {
        tool: FILE_WRITE.name,
        when: "for a program that no other does for you, and to write one of yours anew. A \
               program that runs keeps what it began with: stop it and start it again in the \
               same turn for the new one.",
        when_not: "to change a few lines: that is `file_edit`. Nor to copy what an argument would \
                   change.",
        answer: "Saved mine/both. No fault was found in it.",
    },
    Said {
        tool: FILE_EDIT.name,
        when: "to mend a program or to change what it does, as soon as you see that it should do \
               otherwise. Several edits may go in one turn.",
        when_not: "from memory: read the lines first if you have not them before you.",
        answer: "Saved mine/both. This is wrong with it:\n  line 2: there is no shelf 6",
    },
    Said {
        tool: FILE_DELETE.name,
        when: "for a file you need no more.",
        when_not: "to empty a file you mean to write anew: write it.",
        answer: "mine/try is gone.",
    },
];

/// The most tokens `param` of a workspace's tool `t` may run to.
pub fn value_tokens(t: &Tool, param: &str) -> u32 {
    match is_workspace_act(t) && [CONTENT, OLD, TEXT].contains(&param) {
        true => PIECE_TOKENS,
        false => ACT_VALUE_TOKENS,
    }
}

/// Whether nothing is a value of `param` though `t` requires it: an edit that only takes
/// words out.
pub fn may_be_blank(t: &Tool, param: &str) -> bool {
    is_workspace_act(t) && t.name == FILE_EDIT.name && param == TEXT
}

/// How a call of a file tool stands in the character's feed: what it was of, and not
/// what was written.
pub fn row(act: &Act) -> String {
    let said = |name: &str| act.args.get(name).and_then(|v| v.as_str());
    let of = ["path", "pattern", "query"].into_iter().find_map(said);
    let within = ["lines", "prefix"].into_iter().find_map(said);
    let parts: Vec<&str> = of
        .into_iter()
        .chain(within)
        .filter(|s| !s.is_empty())
        .collect();
    match parts.is_empty() {
        true => act.tool.to_string(),
        false => format!("{} — {}", act.tool, parts.join(", ")),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::engine::bench;

    /// **A file is written whole or changed by a passage, longer than an act's argument
    /// may be**, and the desk's tools of the same names keep their own bounds.
    #[test]
    fn a_piece_of_a_file_may_be_long() {
        assert_eq!(value_tokens(&FILE_WRITE, CONTENT), PIECE_TOKENS);
        assert_eq!(value_tokens(&FILE_EDIT, OLD), PIECE_TOKENS);
        assert_eq!(value_tokens(&FILE_WRITE, "path"), ACT_VALUE_TOKENS);
        assert_eq!(value_tokens(&bench::FILE_WRITE, CONTENT), ACT_VALUE_TOKENS);
        assert!(may_be_blank(&FILE_EDIT, TEXT) && !may_be_blank(&FILE_EDIT, OLD));
        assert!(!may_be_blank(&bench::FILE_EDIT, TEXT));
    }

    /// The feed says which file, and holds nothing of what was written in it.
    #[test]
    fn a_row_says_which_file() {
        let row_of = |tool, args: serde_json::Value| {
            row(&Act {
                tool,
                args: args.as_object().unwrap().clone(),
            })
        };
        let wrote = json!({"path": "mine/both", "content": "count 4"});
        assert_eq!(row_of("file_write", wrote), "file_write — mine/both");
        let read = json!({"path": "std/count", "lines": "1-40"});
        assert_eq!(row_of("file_read", read), "file_read — std/count, 1-40");
        assert_eq!(row_of("file_list", json!({})), "file_list");
    }
}
