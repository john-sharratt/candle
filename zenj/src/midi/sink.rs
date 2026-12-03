//! Where the virtual controller's messages go: the MIDI port rekordbox maps
//! (`ports::Out`), or a rekordbox made of code (`sim`) that decodes them with
//! the same map — so the conductor sends the same messages to either.

use super::ports::Out;
use super::wire::Message;

/// What takes the virtual controller's messages.
pub trait Sink: Send {
    fn send(&mut self, messages: &[Message]) -> Result<(), String>;
}

impl Sink for Out {
    fn send(&mut self, messages: &[Message]) -> Result<(), String> {
        Out::send(self, messages)
    }
}
