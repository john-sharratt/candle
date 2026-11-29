//! A character's requests, each worked on a fork of its trunk
//! (`docs/fork_and_merge.md`): forked from the trunk's last sealed turn as it
//! arrives, worked with every act the character has, answered with `reply`, and
//! merged by reference behind the trunk's head.
//!
//! | Module | |
//! |---|---|
//! | [`acts`] | the acts a fork has in place of the catalog's: `reply` takes the words |
//! | [`ending`] | when a fork's request ends, and its bounds |
//! | [`notice`] | the line a merge leaves at the trunk's head |
//! | [`opening`] | the turn a fork opens with: the request, with its conversation |
//! | [`record`] | what a fork is for, kept on its timeline |
//! | [`registry`] | every request on this member, by thread |
//! | [`run`] | a fork's life, end to end |

pub mod acts;
pub mod ending;
pub mod notice;
pub mod opening;
pub mod record;
pub mod registry;
pub mod run;
