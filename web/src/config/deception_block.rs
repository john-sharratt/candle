//! The `deception:` block of the configuration: how the gateway's deception
//! reaches the model its ops assistant answers with
//! (`docs/gateway_deception.md` §10). Absent, or its key file missing, every
//! lure answers that the assistant is offline.

use super::*;

/// `deception:`.
#[derive(Debug, Deserialize, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct DeceptionConfig {
    pub assistant: AssistantConfig,
}

/// `deception.assistant`: the service key the assistant calls the model with,
/// and the site that serves the model's chat route.
#[derive(Debug, Deserialize, Clone, PartialEq, Eq)]
#[serde(deny_unknown_fields)]
pub struct AssistantConfig {
    /// The key's file, resolved against this config: the same file as the
    /// `deception` entry of `cluster.service_keys`.
    pub key_file: PathBuf,
    /// The site named in `Host`, whose `/v1/chat/completions` is the model's.
    pub host: String,
}
