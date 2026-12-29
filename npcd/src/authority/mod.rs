//! A world's one authority (`docs/replicated_substrate.md` §9.2–§9.6).
//!
//! Every npcd member hosts every world, but one at a time is its authority:
//! the member holding its lease, which runs it and writes its state. The others
//! follow it — its state records as they replicate, its pulses as they arrive —
//! and run the characters lent to them, sending what those characters write to
//! the world to the authority. A member cut off runs a world locally for its own
//! characters and persists nothing of it until it is back. A daemon with no
//! cluster is the authority of every world it hosts and runs every character.
//!
//! | Module | |
//! |---|---|
//! | [`role`] | what this member is to each world |
//! | [`worlds`] | what this member knows of its worlds: roles, what was written, who runs here |
//! | [`written`] | a world's records as last written or applied, with their leases parsed |
//! | [`beat`] | a world's beat, as the role has it, and its restore from records |
//! | [`world_lease`] | asking for, renewing and handing over a world's lease |
//! | [`driver`] | the leases driven, and the moves between roles |
//! | [`npc_lease`] | which member each character runs on |
//! | [`cast`] | the characters run here kept to their leases |
//! | [`ops`] | a write to a world, as it travels |
//! | [`perform`] | a write made where the world runs |
//! | [`house`] | the house's mode, set where the world runs |
//! | [`home_terminals`] | the house's terminals, worked by a person through the MCP |
//! | [`light_show`] | the lights terminal's show, kept in the world and sent to the agent owning the lights |
//! | `light_unheard` | how long the DJ's side has not answered, and when it is taken to be gone |
//! | [`decks`] | the decks' terminal: rekordbox opened and closed through `zenj`, the lights linked to it |
//! | [`decks_seen`] | the decks as `zenj` reads them, said for the decks' terminal |
//! | [`forward`] | an act as the call line it travels as |
//! | [`pulse`] | what the world is doing, as pulses |
//! | [`told`] | what the world tells characters that run elsewhere |
//! | [`follow`] | joining, and the pulses taken in |
//! | [`report`] | the worlds in `COORD` |
//! | [`routes`] | the authority's routes |
//! | [`zen_task`] | a mission's task of Zen's, driven and tended |
//! | [`beyond`] | what a personality reaches beyond the world, performed |

pub mod beat;
pub mod beyond;
pub mod building;
pub mod cast;
mod cloud;
pub mod decks;
pub mod decks_seen;
pub mod driver;
pub mod follow;
pub mod forward;
pub mod home_terminals;
pub mod house;
pub mod house_screens;
pub mod house_tv;
pub mod light_react;
pub mod light_ready;
pub mod light_schedule;
pub mod light_show;
mod light_unheard;
pub mod light_wish;
pub mod looks;
pub mod npc_lease;
pub mod ops;
pub mod perform;
pub mod pulse;
pub mod report;
pub mod role;
pub mod routes;
pub mod terminals;
pub mod told;
pub mod world_lease;
pub mod worlds;
pub mod written;
pub mod zen_task;

pub use role::{Role, Roles};
pub use worlds::Standing;
