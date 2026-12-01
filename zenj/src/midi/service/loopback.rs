//! The "ZenJ" port (§6.1): a Windows MIDI Services loopback — two endpoints,
//! what is sent into the one arriving out of the other — made while zenj
//! runs and removed when it stops. zenj sends into "ZenJ send"; rekordbox
//! maps "ZenJ" as a second controller. The loopback transport is part of
//! Windows; the service shows each endpoint to MIDI 1.0 applications such as
//! rekordbox as a port of its name.
//!
//! The manager's statics are called through their interface directly: the
//! API marks them as never failing, which the generated class wrappers do
//! not compile for (`build.rs`).

use std::ptr::null_mut;

use windows_core::imp::load_factory;
use windows_core::{Interface, RuntimeName, GUID, HSTRING};

use super::bindings::Windows::Devices::Midi2::Transports::Loopback::{
    IMidiLoopbackManagerStatics, MidiLoopbackCreationConfig, MidiLoopbackCreationResponse,
    MidiLoopbackEndpointDefinition, MidiLoopbackRemovalConfig, MidiLoopbackRemovalResponse,
};
use super::send_name;

/// The manager class, by name: what its statics are loaded for.
struct MidiLoopbackManager;

impl RuntimeName for MidiLoopbackManager {
    const NAME: &'static str = "Windows.Devices.Midi2.Transports.Loopback.MidiLoopbackManager";
}

/// A loopback zenj made, removed when dropped.
pub struct Loopback {
    statics: IMidiLoopbackManagerStatics,
    id: GUID,
    /// The port rekordbox maps.
    pub name: String,
    /// The port zenj sends into.
    pub send: String,
}

// SAFETY: the manager's statics and the API's objects are agile.
unsafe impl Send for Loopback {}

fn statics() -> Result<IMidiLoopbackManagerStatics, String> {
    load_factory::<MidiLoopbackManager, IMidiLoopbackManagerStatics>()
        .map_err(|e| format!("Windows MIDI Services' API could not be loaded: {e}"))
}

fn definition(
    name: &str,
    description: &str,
    unique: &str,
) -> Result<MidiLoopbackEndpointDefinition, String> {
    MidiLoopbackEndpointDefinition::CreateInstance3(
        &HSTRING::from(name),
        &HSTRING::from(description),
        &HSTRING::from(unique),
    )
    .map_err(|e| e.to_string())
}

impl Loopback {
    /// A loopback whose port rekordbox maps is `name`, known to the service
    /// by `unique`.
    pub fn create(name: &str, unique: &str, description: &str) -> Result<Loopback, String> {
        let statics = statics()?;
        let mut available = false;
        // SAFETY: a call through the interface's own vtable, with an out
        // pointer to a live bool.
        unsafe { (statics.vtable().IsTransportAvailable)(statics.as_raw(), &mut available).ok() }
            .map_err(|e| format!("Windows MIDI Services' loopback could not be asked for: {e}"))?;
        if !available {
            return Err("Windows MIDI Services' loopback transport is not available".into());
        }
        let send = send_name(name);
        let a = definition(&send, description, &format!("{unique}send"))?;
        let b = definition(name, description, unique)?;
        let config =
            MidiLoopbackCreationConfig::CreateInstance(&a, &b).map_err(|e| e.to_string())?;
        let id = config.AssociationId();
        let mut raw = null_mut();
        // SAFETY: as above; `raw` receives an owned reference or null.
        unsafe {
            (statics.vtable().CreateTransientLoopback)(statics.as_raw(), config.as_raw(), &mut raw)
                .ok()
        }
        .map_err(|e| format!("the loopback `{name}` could not be made: {e}"))?;
        if raw.is_null() {
            return Err(format!(
                "the loopback `{name}` could not be made: no answer"
            ));
        }
        // SAFETY: `raw` is the owned response the call returned.
        let response = unsafe { MidiLoopbackCreationResponse::from_raw(raw) };
        if !response.Success() {
            return Err(format!(
                "the loopback `{name}` could not be made: {} ({:?})",
                response.ErrorMessage().to_string_lossy(),
                response.ErrorCode()
            ));
        }
        Ok(Loopback {
            statics,
            id,
            name: name.to_string(),
            send,
        })
    }

    fn remove(&self) -> Result<(), String> {
        let config =
            MidiLoopbackRemovalConfig::CreateInstance(self.id).map_err(|e| e.to_string())?;
        let mut raw = null_mut();
        // SAFETY: as in `create`.
        unsafe {
            (self.statics.vtable().RemoveTransientLoopback)(
                self.statics.as_raw(),
                config.as_raw(),
                &mut raw,
            )
            .ok()
        }
        .map_err(|e| e.to_string())?;
        if raw.is_null() {
            return Err("no answer".into());
        }
        // SAFETY: `raw` is the owned response the call returned.
        let response = unsafe { MidiLoopbackRemovalResponse::from_raw(raw) };
        match response.Success() {
            true => Ok(()),
            false => Err(response.ErrorMessage().to_string_lossy()),
        }
    }
}

impl Drop for Loopback {
    fn drop(&mut self) {
        if let Err(e) = self.remove() {
            tracing::warn!("the loopback `{}` could not be removed: {e}", self.name);
        }
    }
}
