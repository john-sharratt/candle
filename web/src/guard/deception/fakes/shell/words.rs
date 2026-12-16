//! A command line as a POSIX shell reads it, as far as an intruder's commands
//! need: words with `'…'`, `"…"` and `\` quoting; pipelines joined by `|`;
//! lists joined by `;`, `&&` and `||`; output redirected by `>` and `>>`.
//! `2>&1` and `2>/dev/null` are taken and dropped — every output is merged.

use std::mem::take;

/// How a pipeline joins the one before it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Join {
    /// The first, or after `;`: always runs.
    Then,
    /// After `&&`: runs if the last succeeded.
    And,
    /// After `||`: runs if the last failed.
    Or,
}

/// One command of a pipeline: its words and where its output goes.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct Simple {
    pub argv: Vec<String>,
    /// A file its output is written to, and whether it is appended.
    pub to: Option<(String, bool)>,
}

/// A command line: its pipelines, each with how it joins the last.
pub type Line = Vec<(Join, Vec<Simple>)>;

#[derive(Debug, Clone, PartialEq, Eq)]
enum Token {
    Word(String),
    Pipe,
    Join(Join),
    To(bool),
}

/// `line`'s tokens.
fn tokens(line: &str) -> Vec<Token> {
    let mut out = Vec::new();
    let mut word = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    let flush = |word: &mut String, quoted: &mut bool, out: &mut Vec<Token>| {
        if !word.is_empty() || *quoted {
            out.push(Token::Word(take(word)));
        }
        *quoted = false;
    };
    while let Some(c) = chars.next() {
        match c {
            '\'' => {
                quoted = true;
                for c in chars.by_ref() {
                    if c == '\'' {
                        break;
                    }
                    word.push(c);
                }
            }
            '"' => {
                quoted = true;
                while let Some(c) = chars.next() {
                    match c {
                        '"' => break,
                        '\\' => {
                            if let Some(n) = chars.next() {
                                word.push(n);
                            }
                        }
                        c => word.push(c),
                    }
                }
            }
            '\\' => {
                if let Some(n) = chars.next() {
                    word.push(n);
                }
            }
            ' ' | '\t' | '\n' | '\r' => flush(&mut word, &mut quoted, &mut out),
            ';' => {
                flush(&mut word, &mut quoted, &mut out);
                out.push(Token::Join(Join::Then));
            }
            '|' => {
                flush(&mut word, &mut quoted, &mut out);
                if chars.peek() == Some(&'|') {
                    chars.next();
                    out.push(Token::Join(Join::Or));
                } else {
                    out.push(Token::Pipe);
                }
            }
            '&' if chars.peek() == Some(&'&') => {
                chars.next();
                flush(&mut word, &mut quoted, &mut out);
                out.push(Token::Join(Join::And));
            }
            // A command sent to the background runs all the same.
            '&' => flush(&mut word, &mut quoted, &mut out),
            '>' => {
                // `2>&1` and `2>file` redirect what is merged anyway.
                if word == "2" && !quoted {
                    word.clear();
                    if chars.peek() == Some(&'&') {
                        chars.next();
                        chars.next();
                    } else {
                        while chars.peek() == Some(&' ') {
                            chars.next();
                        }
                        while chars
                            .peek()
                            .is_some_and(|c| !c.is_whitespace() && !";|&".contains(*c))
                        {
                            chars.next();
                        }
                    }
                    continue;
                }
                flush(&mut word, &mut quoted, &mut out);
                let append = chars.peek() == Some(&'>');
                if append {
                    chars.next();
                }
                out.push(Token::To(append));
            }
            c => word.push(c),
        }
    }
    flush(&mut word, &mut quoted, &mut out);
    out
}

/// `line`, parsed.
pub fn parse(line: &str) -> Line {
    let mut out: Line = Vec::new();
    let mut join = Join::Then;
    let mut pipeline: Vec<Simple> = Vec::new();
    let mut simple = Simple::default();
    let mut to: Option<bool> = None;
    let end_simple = |simple: &mut Simple, pipeline: &mut Vec<Simple>| {
        if !simple.argv.is_empty() {
            pipeline.push(take(simple));
        }
    };
    for t in tokens(line) {
        match t {
            Token::Word(w) => match to.take() {
                Some(append) => simple.to = Some((w, append)),
                None => simple.argv.push(w),
            },
            Token::To(append) => to = Some(append),
            Token::Pipe => end_simple(&mut simple, &mut pipeline),
            Token::Join(next) => {
                end_simple(&mut simple, &mut pipeline);
                if !pipeline.is_empty() {
                    out.push((join, take(&mut pipeline)));
                }
                join = next;
            }
        }
    }
    end_simple(&mut simple, &mut pipeline);
    if !pipeline.is_empty() {
        out.push((join, pipeline));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn s(argv: &[&str]) -> Simple {
        Simple {
            argv: argv.iter().map(|w| w.to_string()).collect(),
            to: None,
        }
    }

    /// **A line is read as a shell reads it**: quotes, pipes, lists and
    /// redirects; a merged stream's redirect is dropped.
    #[test]
    fn a_line_is_read_as_a_shell_reads_it() {
        assert_eq!(
            parse("cd /tmp; echo 'a b' \"c\\\"d\" > x.txt && cat x.txt | grep a || id"),
            vec![
                (Join::Then, vec![s(&["cd", "/tmp"])]),
                (
                    Join::Then,
                    vec![Simple {
                        argv: vec!["echo".into(), "a b".into(), "c\"d".into()],
                        to: Some(("x.txt".into(), false)),
                    }]
                ),
                (Join::And, vec![s(&["cat", "x.txt"]), s(&["grep", "a"])]),
                (Join::Or, vec![s(&["id"])]),
            ]
        );
        assert_eq!(
            parse("uname -a 2>&1; ls 2>/dev/null >> l"),
            vec![
                (Join::Then, vec![s(&["uname", "-a"])]),
                (
                    Join::Then,
                    vec![Simple {
                        argv: vec!["ls".into()],
                        to: Some(("l".into(), true)),
                    }]
                ),
            ]
        );
        assert_eq!(
            parse("nohup ./x &"),
            vec![(Join::Then, vec![s(&["nohup", "./x"])])]
        );
        assert_eq!(parse("echo ''"), vec![(Join::Then, vec![s(&["echo", ""])])]);
        assert!(parse("   ").is_empty());
    }
}
