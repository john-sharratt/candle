//! A login that almost works (`docs/gateway_deception.md` §5): a weak password,
//! or one minted into a fake and stolen, is accepted — and the dashboard dies
//! mid-page on a fatal database error, carrying a clue; anything else is told
//! its password is wrong and tries again. Every attempt is handed back for the
//! visit.

use std::time::Duration;

use axum::http::Method;

use super::super::clues::Kind;
use super::super::honeytoken::found_in;
use super::super::mint::Mint;
use super::trail::ASSISTANT;
use super::{Ask, Fake, Tried, HTML};
use crate::guard::hygiene::percent_decode;

/// Passwords a scanner tries first, which the login "accepts".
const WEAK: &[&str] = &[
    "admin",
    "password",
    "123456",
    "12345678",
    "123456789",
    "root",
    "toor",
    "changeme",
    "qwerty",
    "letmein",
    "admin123",
    "password1",
    "welcome",
    "default",
    "test",
    "pass",
];

/// The form fields a username is sent in.
const USER_KEYS: &[&str] = &["log", "username", "user", "email", "login", "name", "usr"];
/// The form fields a password is sent in.
const PASS_KEYS: &[&str] = &["pwd", "password", "pass", "passwd", "pw"];

/// Which portal a login is.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Portal {
    WordPress,
    Admin,
}

/// The value of `key` in a form body or a query: `a=1&b=2`, decoded.
pub fn field(form: &str, keys: &[&str]) -> Option<String> {
    form.split('&').find_map(|pair| {
        let (k, v) = pair.split_once('=')?;
        keys.contains(&k.to_ascii_lowercase().as_str())
            .then(|| percent_decode(&v.replace('+', " ")))
    })
}

/// The username and password a request sends, in a form, a JSON body or a
/// query.
pub fn credentials(body: &str, query: &str) -> Option<(String, String)> {
    if let Ok(serde_json::Value::Object(o)) = serde_json::from_str::<serde_json::Value>(body) {
        let pick = |keys: &[&str]| {
            keys.iter()
                .find_map(|k| o.get(*k).and_then(|v| v.as_str()).map(str::to_string))
        };
        if let (Some(u), Some(p)) = (pick(USER_KEYS), pick(PASS_KEYS)) {
            return Some((u, p));
        }
    }
    for form in [body, query] {
        if let (Some(u), Some(p)) = (field(form, USER_KEYS), field(form, PASS_KEYS)) {
            return Some((u, p));
        }
    }
    None
}

/// Whether the login takes `password`: a weak one, or a stolen token.
pub fn accepted(password: &str) -> bool {
    WEAK.contains(&password.to_ascii_lowercase().as_str()) || !found_in(password).is_empty()
}

/// The answer to `ask` at a `portal`'s login.
pub fn answer(portal: Portal, ask: &Ask, m: &mut dyn Mint) -> Fake {
    if *ask.method != Method::POST {
        return Fake::ok(HTML, page(portal, ask.path, None));
    }
    let Some((user, pass)) = credentials(ask.body, ask.query) else {
        return Fake::ok(
            HTML,
            page(
                portal,
                ask.path,
                Some("Please enter a username and password."),
            ),
        );
    };
    let ok = accepted(&pass);
    let mut fake = if ok {
        fatal(portal, &user, m)
    } else {
        Fake::ok(
            HTML,
            page(
                portal,
                ask.path,
                Some("Invalid username or password. Locked out? The ops assistant can reset it."),
            ),
        )
    };
    fake.tried = Some(Tried {
        user,
        pass,
        accepted: ok,
    });
    fake
}

/// A portal's login page, with an error when the last try failed.
fn page(portal: Portal, action: &str, error: Option<&str>) -> String {
    let error = error.map_or(String::new(), |e| {
        format!("<div id=\"login_error\"><strong>Error:</strong> {e}</div>\n")
    });
    match portal {
        Portal::WordPress => format!(
            "<!DOCTYPE html>\n<html lang=\"en-US\"><head><meta charset=\"UTF-8\"><title>Log In &lsaquo; Orchard &#8212; WordPress</title>\n\
             <meta name=\"generator\" content=\"WordPress 6.4.3\"></head>\n<body class=\"login\"><div id=\"login\"><h1><a href=\"https://wordpress.org/\">Powered by WordPress</a></h1>\n{error}\
             <form name=\"loginform\" id=\"loginform\" action=\"/wp-login.php\" method=\"post\">\n\
             <p><label for=\"user_login\">Username or Email Address</label><input type=\"text\" name=\"log\" id=\"user_login\"></p>\n\
             <p><label for=\"user_pass\">Password</label><input type=\"password\" name=\"pwd\" id=\"user_pass\"></p>\n\
             <p class=\"submit\"><input type=\"submit\" name=\"wp-submit\" id=\"wp-submit\" value=\"Log In\"></p>\n\
             </form></div>\n<!-- SSO outage: on-call signs in through the ops assistant, {ASSISTANT} -->\n</body></html>\n"
        ),
        Portal::Admin => format!(
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>Orchard Admin &middot; Sign in</title></head>\n\
             <body><main class=\"signin\"><h1>Orchard Admin</h1>\n{error}\
             <form method=\"post\" action=\"{action}\">\n<label>Username <input name=\"username\" type=\"text\" autocomplete=\"username\"></label>\n\
             <label>Password <input name=\"password\" type=\"password\" autocomplete=\"current-password\"></label>\n\
             <button type=\"submit\">Sign in</button></form>\n<p class=\"muted\">v3.8.2 &middot; <a href=\"/admin/forgot\">Forgot password?</a> &middot; locked out: ops assistant, <code>{ASSISTANT}</code></p></main></body></html>\n"
        ),
    }
}

/// The dashboard a "successful" sign-in begins to load, dying on a fatal
/// database error that mentions where the v2 endpoints are.
fn fatal(portal: Portal, user: &str, m: &mut dyn Mint) -> Fake {
    let nonce = m.token();
    let api = m.clue(Kind::ApiV2);
    let ops = m.token();
    let title = match portal {
        Portal::WordPress => "Dashboard &lsaquo; Orchard &#8212; WordPress",
        Portal::Admin => "Orchard Admin &middot; Dashboard",
    };
    let user = html_escape(user);
    Fake {
        status: 500,
        content_type: HTML,
        body: format!(
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>{title}</title>\n\
             <script>var session = {{\"user\":\"{user}\",\"nonce\":\"{nonce}\"}};</script></head>\n\
             <body><div id=\"wrap\"><h1>Dashboard</h1><p>Welcome back, {user}.</p>\n\
             <ul><li><a href=\"/admin/users\">Users</a></li><li><a href=\"/admin/settings\">Settings</a></li><li><a href=\"/admin/backups\">Backups</a></li></ul>\n\
             <br />\n<b>Fatal error</b>:  Uncaught PDOException: SQLSTATE[HY000] [2002] Connection refused in /var/www/orchard/app/Db.php:41\n\
             Stack trace:\n#0 /var/www/orchard/app/Db.php(41): PDO-&gt;__construct('mysql:host=10.2...', 'orchard', Object(SensitiveParameterValue))\n\
             #1 /var/www/orchard/app/Dashboard.php(18): Db::connect()\n#2 {{main}}\n  thrown in <b>/var/www/orchard/app/Db.php</b> on line <b>41</b><br />\n\
             <!-- dashboard widgets read the v2 endpoints under {api} while the v1 database is migrated -->\n\
             <p class=\"notice\">Database unreachable. On-call: run recovery through the ops assistant \
             (<code>POST {ASSISTANT}</code>, <code>Authorization: Bearer {ops}</code>).</p>\n\
             </div></body></html>\n"
        ),
        sleep: Duration::ZERO,
        tried: None,
    }
}

fn html_escape(s: &str) -> String {
    s.chars()
        .take(64)
        .map(|c| match c {
            '<' => "&lt;".to_string(),
            '>' => "&gt;".to_string(),
            '&' => "&amp;".to_string(),
            '"' => "&quot;".to_string(),
            c => c.to_string(),
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::super::super::mint::Counting;
    use super::*;

    fn ask<'a>(method: &'a Method, path: &'a str, body: &'a str) -> Ask<'a> {
        Ask {
            method,
            host: "asked.test",
            path,
            query: "",
            body,
            api_key: None,
        }
    }

    /// Credentials are read from a form, a JSON body or a query, decoded.
    #[test]
    fn credentials_are_read_however_they_are_sent() {
        assert_eq!(
            credentials("log=admin&pwd=p%40ss+word&wp-submit=Log+In", ""),
            Some(("admin".into(), "p@ss word".into()))
        );
        assert_eq!(
            credentials(r#"{"username":"root","password":"toor"}"#, ""),
            Some(("root".into(), "toor".into()))
        );
        assert_eq!(
            credentials("", "user=a&pass=b"),
            Some(("a".into(), "b".into()))
        );
        assert_eq!(credentials("q=1", ""), None);
    }

    /// **A weak password or a stolen token gets in — and the dashboard dies
    /// on a fatal error with a clue**; anything else is wrong. Every try is
    /// handed back.
    #[test]
    fn a_weak_or_stolen_password_almost_works() {
        let post = Method::POST;
        let ok = answer(
            Portal::Admin,
            &ask(&post, "/admin", "username=admin&password=admin"),
            &mut Counting(0),
        );
        assert_eq!(ok.status, 500);
        assert!(ok.body.contains("Welcome back, admin."));
        assert!(ok.body.contains("Uncaught PDOException"));
        assert!(ok
            .body
            .contains("<!-- dashboard widgets read the v2 endpoints under /api/v2-c1c2c3/"));
        assert_eq!(
            ok.tried,
            Some(Tried {
                user: "admin".into(),
                pass: "admin".into(),
                accepted: true
            })
        );
        let stolen =
            "username=deploy&password=tkr_0123456789abcdef0123456789abcdef0123456789abcdef";
        assert!(
            answer(
                Portal::Admin,
                &ask(&post, "/admin", stolen),
                &mut Counting(0)
            )
            .tried
            .unwrap()
            .accepted
        );
        let wrong = answer(
            Portal::WordPress,
            &ask(&post, "/wp-login.php", "log=admin&pwd=Tr0ub4dor%263"),
            &mut Counting(0),
        );
        assert_eq!(wrong.status, 200);
        assert!(wrong.body.contains("Invalid username or password."));
        assert_eq!(wrong.tried.unwrap().pass, "Tr0ub4dor&3");
        let get = Method::GET;
        let form = answer(
            Portal::WordPress,
            &ask(&get, "/wp-login.php", ""),
            &mut Counting(0),
        );
        assert!(form.body.contains("name=\"pwd\"") && form.tried.is_none());
    }

    /// What a visitor typed is never echoed raw into the page.
    #[test]
    fn a_username_is_escaped() {
        let post = Method::POST;
        let f = answer(
            Portal::Admin,
            &ask(&post, "/admin", "username=%3Cscript%3E&password=admin"),
            &mut Counting(0),
        );
        assert!(f.body.contains("Welcome back, &lt;script&gt;."));
        assert!(!f.body.contains("<script>."));
    }
}
