//! `tokera-agent` (`docs/replicated_substrate.md` §11): a CPU-only member of
//! the `agent` app. It holds a checkout of every repository it advertises and
//! the credentials to push to their origins, and serves the job API over the
//! streams its gateways open — a command run against a conversation's or an
//! operation's store, a push of commits a member built, or a fetch of what
//! origin holds for a member that cannot reach it.
//!
//! | Module | |
//! |---|---|
//! | [`config`] | the agent's file: its checkouts, its job slots, its jobs folder |
//! | [`checkouts`] | each checkout: its repository, sandbox and origin |
//! | [`checks`] | the machine's named, read-only checks, each a file in its `checks/` folder |
//! | [`stale_locks`] | the git locks a job cut short by a restart left in a checkout |
//! | [`wire`] | the job API's bodies |
//! | [`overlay`] | a run's overlay, its chains named by digest |
//! | [`chains`] | the chains an agent has been sent, by digest |
//! | [`jobs`] | running jobs, pushes and fetches, and what each came to; one build at a time, held for a restart |
//! | [`keep`] | calls to this machine's keep: a deploy's trial, the queue's park |
//! | [`setup`] | the commands a repository declares for its checkout's start |
//! | [`setting_up`] | which checkouts are still setting up, holding their runs |
//! | [`switch`] | whether the agent takes jobs: an admin's, kept across restarts |
//! | [`routes`] | the job API's routes |
//! | [`member`] | joining the clusters as an `agent` member |
//! | [`client`] | a member's side: sending its jobs to an agent |
//! | [`able`] | which agent a device call goes to: one declaring what the call needs |
//! | [`lights`] | the house's light show on the one agent owning its lights |
//! | [`pusher`] | a member's pushes, made by an agent |
//! | [`fetcher`] | a member's fetches, made by an agent |
//! | [`install`] | installing a new build of the agent (§3.9) |

pub mod able;
pub mod chains;
pub mod checkouts;
pub mod checks;
pub mod client;
pub mod config;
pub mod fetcher;
pub mod install;
pub mod jobs;
pub mod keep;
pub mod lights;
pub mod member;
pub mod overlay;
pub mod pusher;
pub mod routes;
pub mod setting_up;
pub mod setup;
pub mod stale_locks;
pub mod sweep;
pub mod switch;
pub mod wire;
