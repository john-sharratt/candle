//! Where the daemon a capture asks is, and the identity its routes accept.

/// The admin identity a member's routes accept from the gateway.
pub const ADMIN_HEADERS: [(&str, &str); 3] = [
    ("x-tokera-user", "forged-admin"),
    ("x-tokera-provider", "google"),
    ("x-tokera-email", "johnathan.sharratt@gmail.com"),
];

/// Where the daemon is: its HTTP listener, and the member that answers.
pub struct Daemon {
    pub url: String,
    /// The member's 16-hex node: a joined member forwards to its gateway,
    /// which routes by it.
    pub node: String,
}
