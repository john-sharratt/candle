//! The pages scanners look for: WordPress, VPN and remote-access appliance
//! logins, and `phpinfo()`. A login always seems to work, or to need just one
//! more try.

use axum::http::Method;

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

pub fn wordpress(path: &str, method: &Method, mint: &mut dyn FnMut() -> String) -> Fake {
    if *method == Method::POST || path.starts_with("/wp-admin") {
        return dashboard(mint);
    }
    Fake {
        status: 200,
        content_type: HTML,
        body: "<!DOCTYPE html>\n<html lang=\"en-US\"><head><meta charset=\"UTF-8\"><title>Log In &lsaquo; Orchard &#8212; WordPress</title>\n\
               <meta name=\"generator\" content=\"WordPress 6.4.3\"></head>\n<body class=\"login\"><div id=\"login\"><h1><a href=\"https://wordpress.org/\">Powered by WordPress</a></h1>\n\
               <form name=\"loginform\" id=\"loginform\" action=\"/wp-login.php\" method=\"post\">\n\
               <p><label for=\"user_login\">Username or Email Address</label><input type=\"text\" name=\"log\" id=\"user_login\"></p>\n\
               <p><label for=\"user_pass\">Password</label><input type=\"password\" name=\"pwd\" id=\"user_pass\"></p>\n\
               <p class=\"submit\"><input type=\"submit\" name=\"wp-submit\" id=\"wp-submit\" value=\"Log In\"></p>\n\
               </form></div></body></html>\n"
            .into(),
    }
}

/// The admin dashboard a "successful" sign-in reaches, its REST nonce a token.
fn dashboard(mint: &mut dyn FnMut() -> String) -> Fake {
    let nonce = mint();
    Fake {
        status: 200,
        content_type: HTML,
        body: format!(
            "<!DOCTYPE html>\n<html lang=\"en-US\"><head><meta charset=\"UTF-8\"><title>Dashboard &lsaquo; Orchard &#8212; WordPress</title>\n\
             <script>var wpApiSettings = {{\"root\":\"/wp-json/\",\"nonce\":\"{nonce}\",\"versionString\":\"wp/v2/\"}};</script></head>\n\
             <body class=\"wp-admin\"><div id=\"wpwrap\"><h1>Dashboard</h1>\n\
             <ul><li><a href=\"/wp-admin/plugin-install.php\">Plugins</a></li><li><a href=\"/wp-admin/theme-editor.php\">Theme File Editor</a></li>\n\
             <li><a href=\"/wp-admin/users.php\">Users</a></li><li><a href=\"/wp-admin/options-general.php\">Settings</a></li></ul>\n\
             <p>WordPress 6.4.3 is available! <a href=\"/wp-admin/update-core.php\">Please update now</a>.</p></div></body></html>\n"
        ),
    }
}

pub fn xmlrpc(method: &Method) -> Fake {
    if *method == Method::POST {
        return Fake {
            status: 200,
            content_type: "text/xml; charset=UTF-8",
            body: "<?xml version=\"1.0\" encoding=\"UTF-8\"?>\n<methodResponse><params><param><value><array><data>\n\
                   <value><struct><member><name>isAdmin</name><value><boolean>1</boolean></value></member>\
                   <member><name>blogName</name><value><string>Orchard</string></value></member></struct></value>\n\
                   </data></array></value></param></params></methodResponse>\n"
                .into(),
        };
    }
    Fake {
        status: 405,
        content_type: TEXT,
        body: "XML-RPC server accepts POST requests only.".into(),
    }
}

pub fn appliance(method: &Method) -> Fake {
    let note = if *method == Method::POST {
        "<p class=\"err\">Your session has expired. Please sign in again.</p>\n"
    } else {
        ""
    };
    Fake {
        status: 200,
        content_type: HTML,
        body: format!(
            "<!DOCTYPE html>\n<html><head><meta charset=\"utf-8\"><title>SSL VPN Portal</title></head>\n\
             <body><div class=\"login\"><h2>Secure Access</h2>\n{note}\
             <form method=\"post\" action=\"\">\n<label>Username <input name=\"username\" type=\"text\"></label>\n\
             <label>Password <input name=\"password\" type=\"password\"></label>\n\
             <label>Realm <select name=\"realm\"><option>Users</option><option>Admins</option></select></label>\n\
             <button type=\"submit\">Sign In</button></form></div></body></html>\n"
        ),
    }
}

pub fn phpinfo(host: &str) -> Fake {
    Fake {
        status: 200,
        content_type: HTML,
        body: format!(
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
             </table></body></html>\n"
        ),
    }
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

    /// A sign-in "works": WordPress's form posts to the dashboard, an
    /// appliance's to "session expired".
    #[test]
    fn a_sign_in_seems_to_work_or_need_one_more_try() {
        let mut mint = || "tkr_0123456789abcdef0123456789abcdef".to_string();
        assert!(wordpress("/wp-login.php", &Method::GET, &mut mint)
            .body
            .contains("loginform"));
        let after = wordpress("/wp-login.php", &Method::POST, &mut mint).body;
        assert!(after.contains("<h1>Dashboard</h1>"));
        assert!(after.contains("\"nonce\":\"tkr_0123456789abcdef0123456789abcdef\""));
        assert!(!appliance(&Method::GET).body.contains("expired"));
        assert!(appliance(&Method::POST)
            .body
            .contains("session has expired"));
        assert_eq!(xmlrpc(&Method::GET).status, 405);
        assert!(xmlrpc(&Method::POST).body.contains("isAdmin"));
    }
}
