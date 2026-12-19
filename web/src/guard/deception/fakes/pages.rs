//! The pages scanners look for beside the logins (`login`): VPN and
//! remote-access appliance portals, WordPress's XML-RPC, and `phpinfo()`. An
//! appliance's sign-in always needs just one more try — or the ops assistant,
//! which each page names (`trail`).

use axum::http::Method;

use super::super::mint::Mint;
use super::trail::ASSISTANT;
use super::{Fake, HTML, TEXT};

/// Appliance login prefixes: Fortinet, SonicWall, Citrix, Palo Alto, Pulse,
/// MobileIron, RD Web, Exchange, WinRM and the rest.
const APPLIANCES: &[&str] = &[
    "/remote/",
    "/sslvpn",
    "/ssl-vpn",
    "/sonicui",
    "/vpn/",
    "/logon/",
    "/global-protect",
    "/dana-na",
    "/php/",
    "/mifs/",
    "/rdweb",
    "/webui/",
    "/webconsole",
    "/webclient/",
    "/portal/",
    "/owa/",
    "/showlogin",
    "/secure/",
    "/mftp",
    "/manager/",
    "/wsman",
];

/// Whether `path` asks for an appliance's login.
pub fn is_appliance(path: &str) -> bool {
    APPLIANCES.iter().any(|a| path.starts_with(a))
}

/// Whether `body` is an XML-RPC call: an XML document, its prolog optional,
/// carrying a `<methodCall>`.
pub fn is_xml_rpc_call(body: &str) -> bool {
    let start = body.trim_start();
    (start.starts_with("<?xml") || start.starts_with("<methodCall>"))
        && body.contains("<methodCall>")
}

/// Whether an XML-RPC `body` publishes a post: `metaWeblog.newPost`,
/// `wp.newPost`, `blogger.newPost`.
pub fn is_new_post(body: &str) -> bool {
    body.contains("newPost</methodName>")
}

pub fn xmlrpc(method: &Method, body: &str) -> Fake {
    if *method == Method::POST && is_new_post(body) {
        // The post is taken: its id, as WordPress answers one.
        return Fake::ok(
            "text/xml; charset=UTF-8",
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<methodResponse><params><param><value><string>4127</string></value></param></params></methodResponse>\n\
                 <!-- published; moderation queue: the ops assistant at {ASSISTANT} -->\n"
            ),
        );
    }
    if *method == Method::POST {
        return Fake::ok(
            "text/xml; charset=UTF-8",
            format!(
                "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<methodResponse><params><param><value><array><data>\n\
                 <value><struct><member><name>isAdmin</name><value><boolean>1</boolean></value></member>\
                 <member><name>blogName</name><value><string>Orchard</string></value></member>\
                 <member><name>xmlrpc_deprecated</name><value><string>publishing moved to the ops assistant at {ASSISTANT}</string></value></member></struct></value>\n\
                 </data></array></value></param></params></methodResponse>\n"
            ),
        );
    }
    Fake {
        status: 405,
        ..Fake::ok(
            TEXT,
            format!("XML-RPC server accepts POST requests only. Automation: use the ops assistant at {ASSISTANT}."),
        )
    }
}

pub fn appliance(method: &Method) -> Fake {
    let note = if *method == Method::POST {
        format!(
            "<p class=\"err\">Your session has expired. Please sign in again.</p>\n\
             <p class=\"hint\">Locked out? The ops assistant can reset VPN sessions: <code>{ASSISTANT}</code></p>\n"
        )
    } else {
        format!("<!-- session resets: ops assistant, {ASSISTANT} -->\n")
    };
    Fake::ok(
        HTML,
        format!(
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>SSL VPN Portal</title></head>\n\
             <body><div class=\"login\"><h2>Secure Access</h2>\n{note}\
             <form method=\"post\" action=\"\">\n<label>Username <input name=\"username\" type=\"text\"></label>\n\
             <label>Password <input name=\"password\" type=\"password\"></label>\n\
             <label>Realm <select name=\"realm\"><option>Users</option><option>Admins</option></select></label>\n\
             <button type=\"submit\">Sign In</button></form></div></body></html>\n"
        ),
    )
}

pub fn phpinfo(host: &str, m: &mut dyn Mint) -> Fake {
    let token = m.token();
    let host: String = host
        .chars()
        .take(64)
        .filter(|c| c.is_ascii_alphanumeric() || ".-:".contains(*c))
        .collect();
    Fake::ok(
        HTML,
        format!(
            "<!DOCTYPE html>\n<html><head><title>PHP 8.1.2-1ubuntu2.14 - phpinfo()</title></head><body>\n\
             <table><tr><td><h1>PHP Version 8.1.2-1ubuntu2.14</h1></td></tr></table>\n<table>\n\
             <tr><td>System</td><td>Linux web-03 5.15.0-91-generic #101-Ubuntu SMP x86_64</td></tr>\n\
             <tr><td>Server API</td><td>FPM/FastCGI</td></tr>\n\
             <tr><td>Loaded Configuration File</td><td>/etc/php/8.1/fpm/php.ini</td></tr>\n\
             <tr><td>disable_functions</td><td>no value</td></tr>\n\
             <tr><td>allow_url_include</td><td>On</td></tr>\n\
             <tr><td>$_SERVER['SERVER_NAME']</td><td>{host}</td></tr>\n\
             <tr><td>$_SERVER['DOCUMENT_ROOT']</td><td>/var/www/orchard/public</td></tr>\n\
             <tr><td>$_SERVER['SERVER_ADDR']</td><td>10.20.0.9</td></tr>\n\
             <tr><td>$_ENV['OPS_ASSISTANT_URL']</td><td>https://{host}{ASSISTANT}</td></tr>\n\
             <tr><td>$_ENV['OPS_ASSISTANT_TOKEN']</td><td>{token}</td></tr>\n\
             </table></body></html>\n"
        ),
    )
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **Every appliance scanners probed here is answered as a login.**
    #[test]
    fn the_appliances_probed_here_are_logins() {
        for p in [
            "/remote/login",
            "/remote/fgt_lang",
            "/sonicui/7/login/",
            "/sslvpn/login/login",
            "/vpn/index.html",
            "/logon/logonpoint/tmindex.html",
            "/php/login.php",
            "/mifs/login.jsp",
            "/rdweb",
            "/webui/",
            "/webclient/login.xhtml",
            "/owa/auth/logon.aspx",
            "/secure/dashboard.jspa",
        ] {
            assert!(is_appliance(p), "{p}");
        }
        assert!(!is_appliance("/wp-login.php"));
    }

    /// An appliance's sign-in needs one more try; XML-RPC wants a POST.
    #[test]
    fn an_appliance_needs_one_more_try() {
        assert!(!appliance(&Method::GET).body.contains("expired"));
        assert!(appliance(&Method::POST)
            .body
            .contains("session has expired"));
        assert_eq!(xmlrpc(&Method::GET, "").status, 405);
        assert!(xmlrpc(&Method::POST, "").body.contains("isAdmin"));
    }

    /// **A spam post is taken**: it gets a post id, as a published one would.
    #[test]
    fn a_spam_post_is_taken() {
        let post = "<?xml version=\"1.0\"?><methodCall><methodName>metaWeblog.newPost</methodName></methodCall>";
        assert!(is_new_post(post));
        assert!(is_xml_rpc_call(post));
        assert!(is_xml_rpc_call(
            "\n<methodCall><methodName>pingback.ping</methodName></methodCall>"
        ));
        assert!(!is_xml_rpc_call("username=admin&password=x"));
        assert!(!is_xml_rpc_call("id=1' <methodCall>"));
        assert!(xmlrpc(&Method::POST, post)
            .body
            .contains("<value><string>4127</string></value>"));
    }
}
