//! Where the daemon a capture asks is, and the admin identity its routes are
//! asked under.

/// Where the daemon is: its HTTP listener, the member that answers, and the
/// admin the request states.
pub struct Daemon {
    pub url: String,
    /// The member's 16-hex node: a joined member forwards to its gateway,
    /// which routes by it.
    pub node: String,
    /// A real account's subject (`google:<email>`) and email, given on the
    /// command line — never an invented subject beside a real email, which a
    /// read under it would bind the email to.
    pub admin_sub: String,
    pub admin_email: String,
}

impl Daemon {
    /// The identity headers the member's admin routes read.
    pub fn admin_headers(&self) -> [(&str, &str); 3] {
        [
            ("x-tokera-user", self.admin_sub.as_str()),
            ("x-tokera-provider", "google"),
            ("x-tokera-email", self.admin_email.as_str()),
        ]
    }
}
