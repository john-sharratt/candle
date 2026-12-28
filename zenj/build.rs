//! Rust bindings for the part of Windows MIDI Services' API zenj uses
//! (`midi::service`), generated from the API's metadata in `midi2/`: the
//! loopback transport, which makes the pair of endpoints behind the "ZenJ"
//! port rekordbox maps as a controller — created when zenj starts, removed
//! when it stops.

use std::env;
use std::path::PathBuf;

const METADATA: &str = "midi2/Windows.Devices.Midi2.winmd";
const LOOPBACK: &str = "Windows.Devices.Midi2.Transports.Loopback";

fn main() {
    static_vcruntime::metabuild();
    println!("cargo:rerun-if-changed={METADATA}");
    println!("cargo:rerun-if-changed=build.rs");
    let out = PathBuf::from(env::var("OUT_DIR").expect("cargo sets OUT_DIR")).join("midi2.rs");
    let out = out.to_str().expect("OUT_DIR is UTF-8").to_string();
    // The manager's statics are marked as never failing, and the generated
    // class wrappers for those do not compile against windows-core: only
    // its statics interface is generated, and `midi::service::loopback`
    // names the class and calls it itself.
    let mut filters = vec![format!(
        "{LOOPBACK}.IMidiLoopbackManagerStatics::{{IsTransportAvailable, CreateTransientLoopback, RemoveTransientLoopback}}"
    )];
    // Each class, the members of its own interface zenj reads (a class's
    // members are its interface's, and a whole interface pulls in every
    // type its other members name), and the factory it is made by.
    let classes: [(&str, &str, bool); 5] = [
        ("CreationConfig", "get_AssociationId", true),
        ("EndpointDefinition", "", true),
        (
            "CreationResponse",
            "get_Success, get_ErrorCode, get_ErrorMessage",
            false,
        ),
        ("RemovalConfig", "", true),
        ("RemovalResponse", "get_Success, get_ErrorMessage", false),
    ];
    for (c, members, made) in classes {
        filters.push(format!("{LOOPBACK}.MidiLoopback{c}"));
        filters.push(format!("{LOOPBACK}.IMidiLoopback{c}::{{{members}}}"));
        if made {
            filters.push(format!("{LOOPBACK}.IMidiLoopback{c}Factory"));
        }
    }
    let mut args = vec![
        "--in".to_string(),
        "default".into(),
        "--in".into(),
        METADATA.into(),
        "--out".into(),
        out,
        "--filter".into(),
    ];
    args.extend(filters);
    windows_bindgen::bindgen(args);
}
