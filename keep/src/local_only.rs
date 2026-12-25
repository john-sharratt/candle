//! What keep's local port refuses before it routes anything.
//!
//! The port is bound to loopback, which keeps other machines out and nothing
//! else: a web page open in a browser on this machine can post to
//! `127.0.0.1:8092` across sites with no preflight, and a page whose name is
//! rebound to `127.0.0.1` reaches the port as its own origin. Neither is a
//! caller of keep's, and each is told apart by what a browser cannot leave off
//! or cannot choose:
//!
//! - **`Host`** names keep's own loopback authority — `127.0.0.1:<port>`,
//!   `localhost:<port>` or `[::1]:<port>` — exactly once. A rebound page sends
//!   the name it was loaded under.
//! - **`Origin`** is absent, and **`Sec-Fetch-Site`** is absent or `none`. A
//!   browser attaches them to a cross-site POST; `curl`, a member's handoff
//!   (`cluster::upgrade::handoff`) and the build agent (`agent::keep`) send
//!   neither.
//!
//! A posted executable's path is a file on a fixed drive of this machine,
//! written as `<drive>:\…` or `<drive>:/…`: never a share (`\\server\share`,
//! `//server/share`), a device path (`\\?\`, `\\.\`) or a relative path. It is
//! checked on its text alone, before the file is looked at, so keep does not
//! so much as open a path that leads off the machine.

use std::path::PathBuf;

#[cfg(windows)]
use windows_sys::Win32::Storage::FileSystem::GetDriveTypeW;

use crate::Answer;

/// What a request with a browser's headers is told.
const FROM_A_PAGE: &str = "refused: keep takes no request from a web page\n";

/// What a request under another `Host` is told.
const NOT_ITS_HOST: &str =
    "refused: a request to keep names keep's own loopback address as its Host\n";

/// The trimmed values of every `wanted` header in `head`, a request's start
/// line and headers.
fn values<'a>(head: &'a str, wanted: &'a str) -> impl Iterator<Item = &'a str> {
    head.lines().skip(1).filter_map(move |line| {
        let (name, value) = line.split_once(':')?;
        name.trim()
            .eq_ignore_ascii_case(wanted)
            .then(|| value.trim())
    })
}

/// Whether `host` is keep's own loopback authority on `port`.
fn own_host(host: &str, port: u16) -> bool {
    let Some((name, at)) = host.rsplit_once(':') else {
        return false;
    };
    at == port.to_string()
        && (name == "127.0.0.1" || name == "[::1]" || name.eq_ignore_ascii_case("localhost"))
}

fn forbidden(body: &str) -> Answer {
    Answer {
        status: 403,
        reason: "Forbidden",
        body: body.into(),
    }
}

/// Why the request whose start line and headers are `head` is refused by keep
/// listening on `port`, if it is: 403 for one a browser sent, or one that
/// reached keep under a name that is not keep's own.
pub fn refused(head: &str, port: u16) -> Option<Answer> {
    if values(head, "origin").next().is_some()
        || values(head, "sec-fetch-site").any(|site| !site.eq_ignore_ascii_case("none"))
    {
        return Some(forbidden(FROM_A_PAGE));
    }
    let mut hosts = values(head, "host");
    let own = hosts.next().is_some_and(|host| own_host(host, port)) && hosts.next().is_none();
    (!own).then(|| forbidden(NOT_ITS_HOST))
}

/// The drive letter of `text` when it is `<drive>:\…` or `<drive>:/…`.
#[cfg(any(windows, test))]
fn drive_rooted(text: &str) -> Option<char> {
    let mut chars = text.chars();
    let drive = chars.next().filter(char::is_ascii_alphabetic)?;
    (chars.next() == Some(':') && matches!(chars.next(), Some('\\' | '/'))).then_some(drive)
}

/// `GetDriveTypeW`'s answer for a disk that cannot be removed and is not a
/// network drive.
#[cfg(windows)]
const DRIVE_FIXED: u32 = 3;

/// Why `text` is not a file of this machine's own, if it is not.
#[cfg(windows)]
fn off_machine(text: &str) -> Option<String> {
    let Some(drive) = drive_rooted(text) else {
        return Some("is not a path from a drive's root".into());
    };
    let root: Vec<u16> = format!("{drive}:\\\0").encode_utf16().collect();
    // SAFETY: `root` is a NUL-terminated UTF-16 string that outlives the call.
    let kind = unsafe { GetDriveTypeW(root.as_ptr()) };
    (kind != DRIVE_FIXED).then(|| format!("is on {drive}:, which is not a fixed drive"))
}

/// Why `text` is not a file of this machine's own, if it is not.
#[cfg(not(windows))]
fn off_machine(text: &str) -> Option<String> {
    (!text.starts_with('/') || text.starts_with("//")).then(|| "is not a path from the root".into())
}

/// The path `text` names, when it is a local absolute path on a fixed drive;
/// otherwise the 400 that refuses it. The text alone decides: nothing is
/// opened.
pub fn posted_path(text: &str) -> Result<PathBuf, Answer> {
    match off_machine(text) {
        None => Ok(PathBuf::from(text)),
        Some(why) => Err(Answer {
            status: 400,
            reason: "Bad Request",
            body: format!(
                "refused: {text} {why}; keep takes an executable on a fixed drive of this \
                 machine by its full path, never a share, a device path or a relative path\n"
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const PORT: u16 = 8092;

    fn head(headers: &[&str]) -> String {
        let mut head = String::from("POST /accept HTTP/1.1");
        for header in headers {
            head.push_str("\r\n");
            head.push_str(header);
        }
        head
    }

    fn told(headers: &[&str]) -> Option<(u16, &'static str, String)> {
        refused(&head(headers), PORT).map(|a| (a.status, a.reason, a.body))
    }

    fn page() -> Option<(u16, &'static str, String)> {
        Some((403, "Forbidden", FROM_A_PAGE.to_string()))
    }

    fn other_host() -> Option<(u16, &'static str, String)> {
        Some((403, "Forbidden", NOT_ITS_HOST.to_string()))
    }

    /// **Every caller keep has is let through as it writes its request**:
    /// `curl`, a member's handoff, and the build agent.
    #[test]
    fn keeps_own_callers_pass() {
        let curl = "POST / HTTP/1.1\r\nHost: 127.0.0.1:8092\r\nUser-Agent: curl/8.9.1\r\n\
                    Accept: */*\r\nContent-Length: 38\r\n\
                    Content-Type: application/x-www-form-urlencoded";
        let handoff = "POST / HTTP/1.0\r\nHost: 127.0.0.1:8092\r\nX-Keep-Force: 1\r\n\
                       Content-Length: 38\r\nConnection: close";
        let agent = "POST /trial HTTP/1.0\r\nHost: 127.0.0.1:8092\r\n\
                     Content-Type: application/json\r\nContent-Length: 27\r\nConnection: close";
        for request in [curl, handoff, agent] {
            assert!(refused(request, PORT).is_none(), "{request}");
        }
    }

    #[test]
    fn each_loopback_name_on_keeps_port_is_keeps_host() {
        assert_eq!(told(&["Host: 127.0.0.1:8092"]), None);
        assert_eq!(told(&["Host: localhost:8092"]), None);
        assert_eq!(told(&["host: LOCALHOST:8092"]), None);
        assert_eq!(told(&["Host: [::1]:8092"]), None);
        assert_eq!(told(&["Host:127.0.0.1:8092  "]), None);
    }

    /// **A rebound name is not keep's**, whatever address it resolves to, and
    /// neither is loopback on another port, no port, or no `Host` at all.
    #[test]
    fn any_other_host_is_refused() {
        for host in [
            "Host: evil.example:8092",
            "Host: 127.0.0.1.evil.example:8092",
            "Host: localhost.evil.example:8092",
            "Host: 127.0.0.1",
            "Host: localhost",
            "Host: 127.0.0.1:80",
            "Host: 127.0.0.1:08092",
            "Host: 127.0.0.2:8092",
            "Host: 192.168.1.2:8092",
            "Host: ::1:8092",
            "Host: user@127.0.0.1:8092",
            "Host: ",
        ] {
            assert_eq!(told(&[host]), other_host(), "{host}");
        }
        assert_eq!(told(&[]), other_host());
        assert_eq!(told(&["Content-Length: 0"]), other_host());
    }

    /// Two `Host` headers are not one name: the second is not taken on the
    /// first's word.
    #[test]
    fn a_second_host_is_refused() {
        assert_eq!(
            told(&["Host: 127.0.0.1:8092", "Host: evil.example:8092"]),
            other_host()
        );
        assert_eq!(
            told(&["Host: 127.0.0.1:8092", "Host: 127.0.0.1:8092"]),
            other_host()
        );
    }

    /// **A browser's cross-site POST carries `Origin`**, and is refused under
    /// keep's own `Host` too — the page posted straight to `127.0.0.1:8092`.
    #[test]
    fn a_request_with_an_origin_is_refused() {
        for origin in [
            "Origin: https://evil.example",
            "origin: http://127.0.0.1:8092",
            "Origin: null",
            "Origin:",
            "Origin : https://evil.example",
        ] {
            assert_eq!(told(&["Host: 127.0.0.1:8092", origin]), page(), "{origin}");
        }
    }

    #[test]
    fn a_fetch_from_a_site_is_refused_and_none_is_not() {
        for site in [
            "Sec-Fetch-Site: cross-site",
            "Sec-Fetch-Site: same-site",
            "sec-fetch-site: same-origin",
            "Sec-Fetch-Site:",
        ] {
            assert_eq!(told(&["Host: 127.0.0.1:8092", site]), page(), "{site}");
        }
        assert_eq!(
            told(&["Host: 127.0.0.1:8092", "Sec-Fetch-Site: none"]),
            None
        );
        assert_eq!(
            told(&[
                "Host: 127.0.0.1:8092",
                "Sec-Fetch-Site: none",
                "Sec-Fetch-Site: cross-site"
            ]),
            page()
        );
    }

    /// A page's headers are named before its host: a rebound page with an
    /// `Origin` is told it is a page.
    #[test]
    fn a_page_under_another_host_is_told_it_is_a_page() {
        assert_eq!(
            told(&[
                "Host: evil.example:8092",
                "Origin: http://evil.example:8092"
            ]),
            page()
        );
    }

    /// The start line is no header: a target that reads like one names nothing.
    #[test]
    fn the_start_line_is_not_a_header() {
        assert_eq!(
            refused("POST /Host: 127.0.0.1:8092", PORT).map(|a| a.status),
            Some(403)
        );
        assert_eq!(
            refused("Origin: x\r\nHost: 127.0.0.1:8092", PORT).map(|a| a.status),
            None
        );
    }

    #[test]
    fn a_drive_rooted_path_names_its_drive() {
        assert_eq!(
            drive_rooted(r"D:\prog\candle\keep\stage\motherd.exe"),
            Some('D')
        );
        assert_eq!(drive_rooted("c:/keep/stage/web.exe"), Some('c'));
        assert_eq!(
            drive_rooted(r"D:\prog\candle\keep/stage/web.exe"),
            Some('D')
        );
    }

    /// **A share, a device path and a relative path name no drive.**
    #[test]
    fn nothing_else_is_drive_rooted() {
        for text in [
            r"\\server\share\web.exe",
            "//server/share/web.exe",
            r"\\?\C:\keep\stage\web.exe",
            r"\\?\UNC\server\share\web.exe",
            r"\\.\C:\keep\stage\web.exe",
            r"\\.\pipe\web.exe",
            "//?/C:/keep/stage/web.exe",
            "//./C:/keep/stage/web.exe",
            r"keep\stage\web.exe",
            "keep/stage/web.exe",
            "web.exe",
            r".\web.exe",
            r"..\web.exe",
            r"\keep\stage\web.exe",
            "/keep/stage/web.exe",
            "C:web.exe",
            "C:",
            "1:/web.exe",
            "é:/web.exe",
            "file:///C:/keep/stage/web.exe",
            "http://evil.example/web.exe",
            r" C:\keep\stage\web.exe",
            "",
        ] {
            assert_eq!(drive_rooted(text), None, "{text}");
        }
    }

    fn answer(text: &str) -> (u16, &'static str, String) {
        let refused = posted_path(text).expect_err(text);
        (refused.status, refused.reason, refused.body)
    }

    #[cfg(windows)]
    #[test]
    fn a_path_off_the_machine_is_a_bad_request() {
        const RULE: &str = "keep takes an executable on a fixed drive of this machine by its \
                            full path, never a share, a device path or a relative path\n";
        for text in [
            r"\\evil.example\share\web.exe",
            "//evil.example/share/web.exe",
            r"\\?\C:\keep\stage\web.exe",
            r"\\.\C:\keep\stage\web.exe",
            r"keep\stage\web.exe",
            "",
        ] {
            assert_eq!(
                answer(text),
                (
                    400,
                    "Bad Request",
                    format!("refused: {text} is not a path from a drive's root; {RULE}")
                )
            );
        }
    }

    /// **The stage folder keep's callers post from is taken**: this crate's
    /// own `stage/`, beside its source, whether or not the file exists.
    #[cfg(windows)]
    #[test]
    fn a_staged_path_on_this_machine_is_taken() {
        let staged = format!(r"{}\stage\motherd.exe", env!("CARGO_MANIFEST_DIR"));
        assert_eq!(posted_path(&staged).ok(), Some(PathBuf::from(&staged)));
    }

    /// A drive letter with no fixed disk behind it — unassigned, a network
    /// drive, a removable one — is refused by its drive.
    #[cfg(windows)]
    #[test]
    fn a_drive_that_is_not_fixed_is_refused() {
        let Some(drive) = ('A'..='Z').find(|d| off_machine(&format!(r"{d}:\web.exe")).is_some())
        else {
            // Every letter of this machine is a fixed disk: nothing to refuse.
            return;
        };
        let text = format!(r"{drive}:\web.exe");
        assert_eq!(
            answer(&text),
            (
                400,
                "Bad Request",
                format!(
                    "refused: {text} is on {drive}:, which is not a fixed drive; keep takes an \
                     executable on a fixed drive of this machine by its full path, never a \
                     share, a device path or a relative path\n"
                )
            )
        );
    }

    #[cfg(not(windows))]
    #[test]
    fn a_path_off_the_machine_is_a_bad_request() {
        for text in ["//server/share/web", "keep/stage/web", "./web", ""] {
            assert_eq!(answer(text).0, 400, "{text}");
        }
        assert_eq!(
            posted_path("/srv/keep/stage/web").ok(),
            Some(PathBuf::from("/srv/keep/stage/web"))
        );
    }
}
