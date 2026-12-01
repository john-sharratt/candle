//! Windows MIDI Services (§6.1): the "ZenJ" port rekordbox maps as a second
//! controller, made by zenj itself as a loopback while it runs
//! ([`loopback`]), through the API's generated bindings ([`bindings`]) and
//! Microsoft's implementation, kept in zenj's data folder ([`sdk`]).

#[cfg(windows)]
pub mod bindings;
#[cfg(windows)]
pub mod loopback;
pub mod sdk;

use std::path::Path;

/// What the service knows the port as.
pub const UNIQUE: &str = "zenj";
const DESCRIPTION: &str = "ZenJ's hands: rekordbox maps it as a second controller";

/// The port zenj sends into, for the port named `name` that rekordbox maps.
pub fn send_name(name: &str) -> String {
    format!("{name} send")
}

/// The port named `name`, made for as long as the answer is held: the API's
/// implementation put in `state`'s `midi2` folder first if it is not there.
#[cfg(windows)]
pub fn port(state: &Path, name: &str) -> Result<loopback::Loopback, String> {
    let dir = state.join("midi2");
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(sdk::ensure(&dir))?;
    sdk::look_in(&dir)?;
    loopback::Loopback::create(name, UNIQUE, DESCRIPTION)
}

/// Windows MIDI Services is Windows': elsewhere there is no port to make.
#[cfg(not(windows))]
pub fn port(_state: &Path, name: &str) -> Result<(), String> {
    Err(format!(
        "the port `{name}` is made by Windows MIDI Services"
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn zenj_sends_into_its_own_port() {
        assert_eq!(send_name("ZenJ"), "ZenJ send");
    }
}
