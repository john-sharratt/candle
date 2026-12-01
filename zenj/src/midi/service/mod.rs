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

/// Whether both of the port's ends are among the MIDI 1.0 outputs `names`.
pub fn standing(names: &[String], name: &str) -> bool {
    let send = send_name(name);
    names.contains(&send) && names.iter().any(|n| n == name)
}

/// The port named `name`, made for as long as the answer is held — `None`
/// when it stands already: a zenj stopped without removing it leaves it to
/// the service, and it carries what is sent as one just made does. The API's
/// implementation is put in `state`'s `midi2` folder first if it is not
/// there.
#[cfg(windows)]
pub fn port(state: &Path, name: &str) -> Result<Option<loopback::Loopback>, String> {
    let dir = state.join("midi2");
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .map_err(|e| e.to_string())?
        .block_on(sdk::ensure(&dir))?;
    sdk::look_in(&dir)?;
    match loopback::Loopback::create(name, UNIQUE, DESCRIPTION) {
        Ok(made) => Ok(Some(made)),
        Err(why) => match super::ports::output_names() {
            Ok(names) if standing(&names, name) => Ok(None),
            _ => Err(why),
        },
    }
}

/// Windows MIDI Services is Windows': elsewhere there is no port to make.
#[cfg(not(windows))]
pub fn port(_state: &Path, name: &str) -> Result<Option<()>, String> {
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

    #[test]
    fn a_port_stands_when_both_its_ends_do() {
        let names = |n: &[&str]| n.iter().map(|s| s.to_string()).collect::<Vec<_>>();
        assert!(standing(&names(&["GS", "ZenJ send", "ZenJ"]), "ZenJ"));
        assert!(!standing(&names(&["GS", "ZenJ send"]), "ZenJ"));
        assert!(!standing(&names(&["ZenJ"]), "ZenJ"));
    }
}
