//! A member's side of the cluster (§3.2, §5.4, §5.8): how its link to each
//! app's clusters stands, what its own listener does with a request, the
//! claims it holds, the node it is kept as, which requests skip the wait for
//! the records ahead of them, and [`AppMember`], which runs one app's sockets.

mod app;
mod claims;
mod link;
mod listener;
mod node_file;
mod unordered;

pub use app::{
    AppMember, CapacitySource, ClaimUse, ClusterView, Identity, KeyThroughHook, ReleaseHook,
    UnclaimHook, APPLY_WAIT, BUS_GROUP, CAPACITY_EVERY, GROUP,
};
pub use claims::{Check, MemberClaims, OwnClaim};
pub use link::{Link, Links, START_WAIT};
pub use listener::{
    decide, Arrival, Serve, DUMB_HOP, DUMB_HOP_VALUE, FROM_MEMBER, PREFER_PEER, STATUS_PATH,
};
pub use node_file::kept_node;
pub use unordered::{reads_no_records, stream_target, waits_for_records, UNORDERED_TARGET};
