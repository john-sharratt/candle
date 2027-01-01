# Hot swaps by day, release builds at night

**Status:** the rule is in force (29 December 2026, and since 2 January 2027 with the hot swaps of §3.2). `service_deploy` builds either profile (§3.2). The profile in a build's identity (§3.1) and §4's nightly run are designed here and not built; until they are, the night's steps are done by hand, in the same order.

The day is for fast turns: a change is built in the dev profile, tested narrowly and tried at once. The night does what takes long: the full regression sweep, the reviews, the fixes they call for, and the release builds and their deploys. It covers everything the clusters run.

## 1. The rule

**The night delays no functional work.** Whatever is being built goes live by day, on a dev build, as soon as it works: a feature, a new world, a move to another machine. Nothing waits for 02:00 except a release build, the long tests and the fixes they lead to. A dev build takes the release build's place in the day, and the night puts a release build back.

**Bugs by day are expected.** The day tests narrowly, so some will get through, and the night finds and fixes them. A bug that stops the work or loses data is fixed at once.

**A dev build runs fast because the code is fast.** Something of ours that is too slow by day is optimised in the code, not by the build settings (§3.3).

| | Day | Night, from 02:00 Sydney time |
|---|---|---|
| Builds | dev profile only (`cargo build`, `cargo test`) | release (`--release`) |
| Tests | the changed module's, not its crate's whole suite | every suite, the slow ones included, and the model gates |
| Format and lint | not run | `cargo fmt` and `cargo clippy`, and what they find fixed |
| Reviews | the author's own | a code review and a security review of everything that landed since the last night |
| Deploys | a hot swap: a dev build of what is finished, live as soon as it works | the release build of a commit that passed |
| Fixes | whatever is being worked on | what failed, what is critical, and what is no-regret (§4.3) |

A release build by day needs the user to ask for it. An emergency is a reason to ask, not an exception to asking.

A test that needs the release profile by its nature, such as a model gate, a throughput measurement or the latency gate, belongs to the night.

## 2. What it covers

| Repository | Services | The night's tests |
|---|---|---|
| `candle` | `motherd`, `web`, `mcp`, `zenj`, `keep` | every crate, the features named (`AGENTS.md`, Build Commands); the model gates; the latency gate |
| `battle-cities` | `battlecities`, and the client players download | `cargo test-server` with its slow tests; the server's own tests; the client's |
| `yenbot` | `yenbot` | its own suite |

A repository added to the deployment is added here and to the run in the same change.

## 3. A build carries its profile

### 3.1 Identity

A build is named by its commit count, its hash and a digest of its local changes (`cluster/src/version/compute.rs`). None of these says how it was compiled, so a dev and a release build of one commit look the same: a member that had taken the day's dev build would never fetch the night's release of the same commit.

The profile becomes part of the identity: `profile`, `dev` or `release`, stamped by `build.rs` from cargo's `PROFILE`, in `BuildInfo` and in every `--build-info`, Battle Cities' server's included. Builds are ordered by commit count first; **at the same commit, release ranks above dev**. A newer commit's dev build still ranks above an older release: it is what the day is trying.

### 3.2 Deploying

- `service_deploy {service, host?, release?}` builds dev when `release` is left out (`zend/src/mcp/tools/service/profile.rs`): `cargo build --profile dev -p <service>`, staged from `target/debug`. `release: true` is the night's: `--release`, staged from `target/release`. By day it needs the user to have asked for a release. A deploy's command always names its profile, so a worker's own `cargo build -p web` is never read as a deploy.
- `zenj` is a release build always: it mixes live audio.
- A release asked for while a dev build of the service is under way replaces it. A dev build asked for while a release of the same commit is under way is answered with that release (`docs/battlecities_app.md` §4.3).
- A dev build goes to whichever machines the work needs, each by its own `service_deploy`, with keep's trial as its only gate. Certification and rollout across the members are for release builds, so no dev build waits for them.
- A deploy on a push (`docs/battlecities_app.md` §4) builds dev. The night releases the same commit with `release: true`, whether or not anything was pushed since.
- keep tries a dev build as it does a release one. Until §3.1 is built no build says its profile, so `service_status` cannot show it, and a member that took the day's dev `motherd` does not fetch the night's release of the same commit: the night deploys it there by name.
- A build with local changes is still refused from the cluster, in either profile.

### 3.3 The dev profile

A dev build is a real dev build. What makes it fast enough is the code:

- **Code we do not own is optimised by the profile.** A third-party dependency is built once and kept, so it may be compiled as a release build compiles it.
- **Our own code is not.** When something of ours is too slow in a dev build, the code is made faster: the wasted work, the copy, the scan or the lock is found by measuring and taken out. Raising our crates' `opt-level` is a release build under another name: it slows every rebuild and hides the slow code.

The crates of ours a dev profile raises already (`[profile.dev.package.*]` in candle's `Cargo.toml`, the game's own in its `Cargo.toml`) are not added to, and an entry goes once its code is fast enough without it.

## 4. The night

One run a night, held by one machine at a time under a cluster lease, so that two machines never release at once.

### 4.1 Order

1. **Fix the commit.** Each repository's `origin/main` at 02:00 is what the night tests. What lands later waits for the next night, except the run's own fixes.
2. **Test.** Every suite of §2. A failure is run again alone before it is believed, and one that passes alone is reported as unsteady, not as passed.
3. **Review.** A code review and a security review of the changes since the last night's released commit.
4. **Fix** by §4.3, and test again what each fix touches.
5. **Release build** (`service_deploy` with `release: true`) of each service whose repository is green and whose commit is not already released.
6. **Deploy**, one service at a time, one machine at a time: a trial, then certification and rollout where the service has them. The next begins only once the last one serves.
7. **Report** (§4.5).

A repository that is not green keeps what it runs, and the others go on without it.

### 4.2 The machines

A test that needs the graphics card and a daemon that holds it do not run together. The card's tests run on one machine, with its daemon stopped, while the others serve; the daemon is started again whatever the tests did. The run never takes the last ready member of an app away. No regression run is started that cannot end before 07:00, and one still going then is stopped and reported.

### 4.3 What the night may change by itself

| | Done at night | Left for the morning |
|---|---|---|
| A failing test | A fix whose cause is understood and which a test proves | One whose cause is not found, or whose fix would change what was designed |
| A review's finding | **Critical**: a crash, lost or corrupted data, a security hole. **No-regret**: plainly right, small, local, with no change anybody would notice or argue with | Everything else, listed with a proposal |

A test is never weakened, skipped or deleted to pass. A fix is a commit of its own, reviewed like any other, so that it can be taken back alone. Past two failed attempts at one fault, the run writes down what it learned and moves on.

### 4.4 What the night may not do

The rule approves the release deploys of commits that passed, and nothing wider. These still wait for the user: accepting a build certification refused (`certify-anyway`), raising an app's floor, a force-push or any rewriting of pushed history, deleting data, changing the machines, their logins or their settings, and anything another rule keeps for the user.

A service or a repository can be **held**: a date and a reason the run reads first. What is held is tested and reported, and not deployed.

A deploy that fails its trial is put back by keep, and the run does not try that commit again that night. A service that was well before the run and is not after it is returned to its last release, before anything else is done.

### 4.5 The morning report

On the run's thread, most important first: what was released and where, with each build; what failed and what became of it; the night's fixes, each with its commit; the reviews' findings left for the user; unsteady tests; what was held or not reached, and why.

## 5. Who builds what

| Part | Where |
|---|---|
| The rule for whoever works here | `AGENTS.md`, here and in `battle-cities` |
| Profile in the identity, `service_deploy`, deploy on push, keep | `cluster/src/version/`, `zend/src/mcp/tools/service/`, `keep/` |
| The nightly run, and the guides `test`, `deploy`, `release` and `overnight` | `mcp/src/guides/`, and the run's own module |
