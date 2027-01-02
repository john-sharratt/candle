# Battle Cities on the cluster

The Battle Cities game server runs on the cluster's machines as the app `battlecities`, behind the gateway that fronts `battlecities.net`, and is built and deployed by the cluster's own engine from the game's repository. This document is the cluster's side of it. The game's side is `docs/project/web-api.md` §16 in the `battle-cities` repository, and is built and tested there.

## 1. Decisions

John's, 17 November 2026.

| Decision | Choice |
|---|---|
| Worlds | One world, on one machine, for now. A second machine's server is a second member with a world of its own until the game shares one. |
| Membership | The game links the `cluster` and `cluster-dial` crates and joins as its own app. It holds no substrate and is no part of a quorum. |
| The world's data | Starts from the copy in git (the game's `data` submodule), copied once to a folder outside the checkout. |
| Players | Reach the game through the gateway, on the LAN and from outside. The gateway spreads their datagrams over the members by the address and port they come from. |
| Deploys | Every push to the game's `main` is built and deployed at once. A newer push replaces a deploy that has not reached its trial. Asking for a deploy of a commit already being deployed, by a push or by hand, answers with that deploy. |
| The push signal | GitHub's webhook, with a watch of origin as the fallback. |
| The supervisor's stop | None: keep ends the game's process as it stands when it switches builds. |
| Who builds this | It is written on the laptop and built, tested, merged and deployed by the BlackWorld session (§7). |

## 2. The app

`battlecities` is one of the cluster's services (`cluster::gateway::SERVICES`), as `keep`, `mcp` and `zenj` are: its members are admitted on whatever build they run, carry no model lock, and are never certified or rolled out. Its build count and hash are the game repository's, stamped by the game's own `build.rs`, and are compared with nothing in this repository.

A member declares every path (`GET`, `HEAD`, `POST`, `PUT`, `DELETE` of `/` and `/*path`) to any member, and serves each stream the gateway opens with the same application its own port 4080 serves. With more than one member a request goes to the least loaded, which is right only while there is one world; routing a player to the member that holds their world is the game's to add when it shares one.

## 3. The service on a machine

keep runs it (`keep/keep.yaml`):

| | |
|---|---|
| Service | `battlecities` |
| Binary | `keep/stable/battle-cities-server.exe`, so the staged file is `battle-cities-server.exe` |
| Working folder | The agent's checkout of the game, `D:/agent/battle-cities`: the server reads `server_assets/`, which its own build writes there |
| The world | `--data D:/battle-cities/data`, seeded once from the checkout's `data` submodule by `--seed-from data` |
| Membership | `--cluster-url`, `--cluster-name`, `--group-key`, `--host`, and `--state D:/battle-cities/state` for its node id |
| Ports | TCP 4080 (the site, the API, the client's updates); UDP for the game and the time on the ports `--game-port` and `--time-port` name (14300 and 14123 beside the gateway, which listens on the game's own 4300 and 4123 and forwards, §5) |
| Proof | `INFO serving` on stderr, once the world is loaded and the ports are bound |
| Build | `--build-info` answers `{"kind":"battlecities",...}`; a build with anything local in it is refused as any is |

The game's `.agent/setup.yaml` checks the `data` submodule out and pulls its LFS files when the agent starts, so the seed and the pictures the server builds in are there before the first build.

The gateway's site `battlecities` (`web/web.yaml`) sends every path to the app, and to `http://127.0.0.1:4080` while no member is joined. Sign-in stays the gateway's; the game believes who a caller is from the `X-Tokera-*` headers, on a gateway's stream and from loopback.

### 3.1 Moving the world

A deploy replaces the server and never the world. `service_world {host, action}` (`zend/src/mcp/tools/service_world.rs`) moves the world, whole, between the one being played and the branches of the world's repository, `battle-cities-data`:

| `action` | What it does | The game is stopped |
|---|---|---|
| `look` | Says which worlds stand on the machine and the branch the played one came from | No |
| `import`, with `branch` | Lays the branch out beside the played world, then puts it in its place | While the two are renamed |
| `reset` | Imports again the commit last imported | The same |
| `export`, with `branch` | Commits the played world and pushes it to the branch: a new one, or on top of one that is there, never forced and never `main` | While it is committed, not while it is pushed |
| `back`, with `name` | Plays again a world an earlier move set aside | While the two are renamed |

The work is the game's: its package `battle-cities-world` (`crates/world/crate.md` in that repository), run by the machine's agent from its checkout at `main` with `cargo run`. The tool only starts that job, on the agent `host` names, so a move is waited on and read with the `job_*` tools and one runs at a time beside no build. The package stops and starts `battlecities` through keep's loopback, so keep's guard refuses it as it refuses any stop, and it starts the server again whatever failed. No world is ever deleted: the one replaced is renamed `data-aside-<seconds>`, and that name is printed.

Everything but `look` interrupts the game and is the user's decision (`confirm`). The tool is a person's, not a worker's.

### 3.2 What goes in with the server

The game is swapped as a set: the server, the client it hands to players, and the packed folders it lists once at its start. In keep that is a general property of a service, its **companions** (`keep/src/companions.rs`, `keep/src/swap.rs`):

```yaml
    companions:
      sets: D:/prog/candle/keep/stage/battlecities
      files:
        - {from: battle-cities.exe, to: D:/prog/candle/keep/stable/battle-cities.exe, required: true}
        - {from: imported_assets, to: D:/agent/battle-cities/imported_assets}
```

- **A set is of one commit and named by it**: `<sets>/<commit>/battle-cities.exe`, `<sets>/<commit>/imported_assets/*.folder`, the commit in seven digits or more. A trial takes the set of the commit its binary's `--build-info` names and no other. A client of another commit therefore never goes in.
- **`required`**: a trial with no such file staged for its commit is refused, with the service running as it did. Without it, the binary goes in beside what is installed.
- **A folder** is each file directly in it, under its own name. A file whose bytes are installed already is left out, so a set may hold only what changed.
- **Together in, together back.** The files go in after the old server has stopped and before the new one starts. A trial that fails or is cancelled, and a file that cannot be put in, brings all of them back before the old server starts again. The swap is recorded in `keep/state/<service>.swap.json`, so a keep stopped in the middle of one is followed by a keep that ends it, back or through.
- `POST /accept` puts a set in the same way and keeps each file it replaced as `<name>.last`.
- A service its launcher starts (`launched_by`) takes none.

A set comes from the machine that builds the client by `keep send` (§3.5). One laid in `sets` by hand goes in as well.

### 3.3 The copy before a switch

```yaml
    copy_first:
      from: D:/battle-cities/data
      only: [accounts, alliances, avatars, inventories, towers, campaign, scripts, chats]
      into: D:/backups
      keep: 5
```

`keep/src/copies.rs`. Before it stops the service, keep copies what is named to `<into>/<service>-<yyyymmdd>-<hhmmss>` (UTC), made as `….part` and renamed once whole, never over one that is there. No copy, no switch. `keep` is how many are kept: past it the oldest whole copies of that naming are removed, and nothing else in the folder is touched. Left out, every copy stays.

The old server serves while the copy is made, so it lengthens the deploy and not the outage. Each file is whole as it was read, but files written meanwhile may be of different moments. Of the world on BlackWorld, `chats` is 189,642 small files and takes about five minutes; all the rest together is about 1,650 files and a second or two (2 January 2027, from a copy by eight hands at once).

### 3.4 What a deploy does not do yet

- **Build the client.** It is built on the laptop by whoever builds it, and sent with one command (§3.5). A push starts the server's build only.
- **Move the files the server reads from its checkout.** The agent lays `main` in `D:/agent/battle-cities` for the length of the build and then puts the checkout back as it was (`zend-vfs/src/checkout/preserve`). On a detached `HEAD`, which a swap by hand leaves, that is the old commit: the new server then reads the old commit's tracked files. On the branch `main` the checkout follows the commit that was built.
- **Lay the newest std programs.** They come from their own repository and lie in `assets/programs` as uncommitted changes. The put-back keeps them, so a deploy leaves the std that was there, not the newest. On the branch `main` a commit that changes one of the same files makes the build's run refuse (`OwnWorkInTheWay`), and while a build runs the folder holds `main`'s std, which a reload of the scripts would then read.

### 3.5 How a set is brought here

The machine that built the client sends the set to the keep of the machine that runs the game. It is one command of the `keep` binary (`keep/src/set/send/`), run on the building machine from PowerShell:

```powershell
keep.exe send --config <a keep config with a cluster block> --to blackworld --service battlecities `
  --commit <the 40 digits> `
  --file battle-cities.exe=<the client> `
  --folder imported_assets=<the folder of packed folders>
```

`--file <name in the set>=<path>` names one file and `--folder <name in the set>=<path>` every file directly in a folder; each may be given more than once. Every file named is read whole to be compared, so whoever knows which folders changed names those alone: `--file imported_assets/shaders.folder=<path>`. In place of `--config`, `--cluster`, `--cluster-name` and `--group-key` name the gateway as they do for an agent. `--plan` says what would be sent and sends nothing.

**The route.** The command joins the cluster for as long as it runs, as a member of the app `keep` under a node of its own and the host name `<machine>-sending`, and opens streams to `group:keep` naming the machine in `x-tokera-host`, as an Admin's operations tools do (`docs/claude_zend_gateway.md` §8.4). The gateway passes each request to that machine's keep over the socket keep already holds. No port, firewall rule or share is added, and the gateway has no code for it.

**Who can send.** What is sent is run by players as the live client, so this is the whole of who can send it: a process that holds the cluster's group key. That is what admits a member, and the same process can already ask keep to try a build or stop a service. keep serves only a request the gateway stamped with the member it came from (`X-Tokera-From-Member`), and the gateway removes that header from every request of a visitor, signed in or not. keep's loopback port has no such route. keep writes to its log which member sent each set.

keep has two routes for it (`keep/src/set/`):

| Route | |
|---|---|
| `POST /v1/keep/set {service, commit, files: [{path, size, sha256}], plan?}` | The set as its sender has it. Answered with what is lacking; with nothing lacking, the set is completed |
| `PUT /v1/keep/set/<service>/<commit>/<sha256>/<at>` | The bytes of one lacking file from byte `at` on, at most 64 MiB a request |

The sender declares, sends what is lacking and declares again, until the answer is that the set is whole. keep holds no session, so a broken connection, a restarted keep and a command run again all go on from the bytes that arrived.

- **What may be in a set** (`names`). The service has companions; the commit is 40 hex digits; each path is the `from` of a configured file, or a plain name directly under the `from` of a configured folder. A name is ASCII letters, digits, `.`, `_`, `-` and spaces, begins with a letter or a digit, and is no device name of Windows. Two names that differ only in case, and a set without a required file, are refused.
- **What is lacking.** A file whose bytes are installed already is not sent; a required one always is, since a trial looks for it in the set. Of the 28 GB of packed folders only those that changed therefore travel. Sizes are compared first and SHA-256 after. Reading that much takes longer than a request should, so keep reads for 20 seconds at most and answers how far it is, and the sender asks again; what was read is remembered by the file's path, size and time of change.
- **Where the bytes go** (`piece`). To `<sets>/<commit>.part/pieces/<sha256>`, which no trial takes for a set. A request that does not begin where the piece ends is refused with where it does, one that would pass the declared size is refused, and so is a file nobody declared. A volume that would be left with less than 5 GB free is not written to.
- **Whole or not there** (`receive`). When every piece has its declared size, keep reads each and compares its SHA-256. A piece that differs is dropped and sent again. Then the set is assembled inside the `.part` folder with its manifest, `set.json`, flushed to disk, and the folder renamed to `<sets>/<commit>`.
- **A set that is there already.** The same files with the same bytes: answered as whole. Anything else for that commit: refused. A set laid by hand is compared in the same way, and given its manifest when it is the same.
- **What was left out is checked again at the trial** (`manifest`). `set.json` names every declared file, also those not sent because they were installed. If one of them has other bytes by the time of the trial, another set having gone in since, the trial is refused as for a missing companion, and sending the set again brings what is then lacking.

**The order of the two does not matter** (`waiting`). When keep refuses a deploy's trial for want of its set, it writes the deploy down in `keep/state/<service>.waiting.json`. Every five seconds it looks whether the set of that commit is whole, by its manifest, and then takes the trial up under the same deploy, so `job_status` on the deploy follows it. It waits while another trial runs or the machine is reserved. Any switch of the service, or a binary of another commit staged in its place, ends the waiting: an older build never goes in over a newer one.

What keep does not check is that the client was built from the commit it is sent for: the client does not say. The sender's word is taken for it. Sets are not removed by keep: one is the size of the client and the folders that changed.

## 4. Deploys

`service_deploy {service: "battlecities"}` builds `cargo build --profile dev -p battle-cities-server` on the agent's checkout of `battle-cities` at `main`, stages `target/debug/battle-cities-server.exe`, and asks keep for the trial, as for every service; with `release: true` it is a release build, the night's (`docs/nightly.md` §3.2). `zend/src/mcp/tools/service/mod.rs` names the repository (`repo_of`) and the package (`package_of`) of each service; a deploy's build job is read back as its service by the package it builds.

### 4.1 The webhook

GitHub is given one webhook on the game's repository: `POST https://tokera.com/gateway/hooks/github`, content type `application/json`, the `push` event only, with a secret. The gateway keeps the secret in `web/secrets/github-hook.key` and believes a delivery only when `X-Hub-Signature-256` is the body's HMAC-SHA256 under it (`web/src/hooks/github.rs`, `signed`). A believed push of a branch (`pushed`) is published on the bus as the pushes Zen makes are:

```json
{"repo": "battle-cities", "branch": "main", "commit": "a744abc8…", "paths": []}
```

on `repo/battle-cities`, and a push of `main` of a repository in `cluster.deploy_on_push` is told to a member (§4.4). A delivery that is not signed, or any delivery to a gateway with no secret, is answered `401` and logged; one that is signed and is no push of a branch (a ping, a tag, a deleted branch) is answered `204`. The route is `web/src/hooks/http.rs`; it is reached with no session, on every host, and the signature is its only credential.

### 4.2 The watch

A webhook can be lost. Every 60 seconds, from its first member socket on, the gateway tells a member of each repository in `cluster.deploy_on_push` with no commit named (`Gateway::watch_pushes`). The member reads origin itself (`Agents::list`, which fetches nothing), so the watch alone deploys a push within a minute, and a gateway with no webhook secret still deploys.

### 4.3 One deploy of a commit

`zend/src/mcp/tools/service/pending.rs`. A request for a deploy first reads what origin's `main` holds, the agent's newest jobs and keep's board, and is answered from them, so any member answers the same:

| What is under way on that machine | The answer |
|---|---|
| A build of the service, of the commit `main` holds | That deploy's handle: nothing is started |
| A build of the service that has not fetched origin yet | That deploy's handle: it will build what origin holds |
| A build of the service, of an older commit | It is cancelled, and a new build starts |
| A dev build of the service, of any commit, where a release is asked for | It is cancelled, and the release build starts; the answer names what it replaced |
| A trial of the service, of the commit `main` holds | That deploy's handle |
| A trial of the service, of an older commit | The trial is left to end; a new build starts and its trial follows |
| A trial of a dev build of the commit `main` holds, where a release is asked for | The trial is left to end; the release build starts and its trial follows |
| Nothing | A new build starts |

A release build under way answers a request for a dev build of its commit: the handle named is the release's.

The agent records, on each run, the commit the run's store is on once it has fetched origin and laid the overlay down (`JobLine::base`, from `VfsStore::base` in `Jobs::start`). That is what a build is "of". It is the store's own base, not the branch resolved apart from it: a fetch moves origin's copy of a branch and never the local one, a store reads origin's copy first, and `rev-parse` of the branch names the local one — recorded that way, a run on `main` after a push named the commit before it (`agent/tests/agents.rs`, `a_run_after_a_push_is_of_the_pushed_commit`). An agent that records none names no commit, and a deploy beside such a build starts as it always did.

This holds for every service and every way of asking: a second `service_deploy` of a commit being deployed answers with the first, whoever started it.

### 4.4 The push driver

The gateway is the one that knows of a push, and it tells one ready `zend` member: `POST /v1/deploys/pushed` over that member's socket, `{"repo", "commit"}` from a webhook or `{"repo", "attempted"}` from the watch (`web/src/hooks/pushes.rs`). The request carries `X-Tokera-Forwarder`, which the gateway removes from every request it passes on and a member's own port removes from any peer that is no gateway, so the member believes it is the gateway's own (`zend/src/api/deploys.rs`). One request reaches one member, so one member acts on each word.

The member reads origin's `main` and does this (`zend/src/mcp/tools/service/on_push.rs`):

| Origin's `main` is | What is done |
|---|---|
| The commit the gateway says it last told of (`attempted`) | Nothing: it was tried, whatever came of it |
| The commit the machine's installed binary was built from, by keep's state | Nothing |
| Anything else | `service_deploy` of each service built from the repository (`battlecities` from `battle-cities`), to the machine the cluster builds on first |

It answers the commit it read, and the gateway remembers it as told (`Told`), which is what keeps a commit whose build fails from being built again every minute. `service_deploy` then answers with the deploy already under way for that commit, or replaces a build of an older one (§4.3), so the word is safe to hear twice, from two gateways or after a gateway restarts.

The deploy acts as nobody. keep answers the member a request came from and the gateway drops a caller's name on the way to it, and what is built is `origin/main` or keep refuses it.

It is a dev build: a push to the game's `main` is the day's hot swap. Once `battlecities` has a required companion (§3.2), a push whose set is not staged yet is built and then refused by keep, and the commit counts as told. keep takes the trial up itself once the set is whole (§3.5); one laid by hand has no manifest, and `service_deploy` asks again for it.

Not on a push: `motherd`, `web` and `mcp`. Their deploys stop models or the gateway and stay a person's decision.

keep ends the old server's process when it switches to the new build, with no request to stop first (John, 17 November 2026): what the game changed since its last save, a few seconds at most, is not kept across a deploy.

## 5. The game's datagrams

The game's client speaks UDP to port 4300 and reads the time from port 4123. The gateway forwards both (`web/src/udp_forward/`, `cluster.udp_forward` in `web.yaml`).

- **A flow** is one client address and port on one of the two ports. The gateway opens one socket of its own for it, connected to the member's port, and copies datagrams both ways. A flow that carries nothing for 60 seconds is closed.
- **The member** a new flow is given to is chosen by a hash of the client's address and port (FNV-1a) over the app's members that serve, in node order, so players spread over them and one player's datagrams always reach the server that holds their session. A flow stays with its member while the member stands; when the member has left, the flow ends at its next announcement and the client's next datagram starts one to a member that serves.
- **Who the client is.** The server sees the gateway's socket, not the client. Before it forwards a flow's first datagram, and every 30 seconds after, the gateway tells the member: `POST /api/v1/flows` on the member's stream, `{"via": "<the flow socket's own address and port>", "client": "<the client's address>"}`, with the header `X-Tokera-Forwarder: 1`. The server then counts its per-address limits and writes its security log by the client. An announcement stands 120 seconds.
- **Trust.** `X-Tokera-Forwarder` and `X-Tokera-Scope` are among the headers the gateway removes from every request it passes on (`proxy::IDENTITY_HEADERS`), so only the gateway itself can say them.
- **Limits.** At most 8,192 flows a port, and 64 from one client address; past either a new flow's datagrams are dropped and counted. A datagram is at most 2,048 bytes, and at most 256 wait for a flow's task.
- **Ports.** Each forwarded port names where the gateway listens and where each member does. On BlackWorld the gateway and the game share a machine, which binds one port once: the gateway listens on 4300 and 4123, and the game is run with `--game-port 14300 --time-port 14123`.

The member's address for a flow is the address its cluster socket came from, which the hub keeps for each socket (`Hub::serving`). A member whose address is not known is not given a flow. The client's server list names the gateway (`battlecities.net`, and the gateway's LAN name).

## 6. Signing in and tokens

**The sign-in domain.** `battlecities.net` signs in on a cookie domain of its own. It is one line in the gateway's `secrets/auth.yaml`, which is not in the repository, beside Yen Bots':

```yaml
domains:
  - {cookie_domain: .battlecities.net, redirect_uri: https://battlecities.net/auth/callback}
```

and that callback registered on the same Google client. No code: `/auth/*` is served on every host, and a site's routes never require sign-in, so every page and public read of the game is reached with none, and who a signed-in visitor is goes to the game on `X-Tokera-*`.

**Tokens for the game's API.** A site may name the scopes a bearer token for its `/api` may be granted (`sites[].api_scopes` in `web.yaml`; the game names `read`, `chat`, `play`, `manage`, `account`, `admin`). For such a site the gateway's authorization server has a second resource beside `/mcp`, `https://<host>/api` (`web/src/auth/mcp/`):

- `GET /.well-known/oauth-protected-resource/api` names the resource, this origin as its authorization server, and the scopes. A site that names none answers `404`.
- `/oauth/authorize` with `resource=https://<host>/api` and `scope=<some of them>` shows the consent for that site and those scopes. A scope the site does not name, or none, is refused. Anyone who signs in may allow it: the role table says who may use Zen, and the game's own accounts say what a person may do in the game.
- The token carries the scopes allowed (`Grant::scopes`), and `/oauth/token` answers them as `scope`. A token for `/mcp` is the bytes it always was.
- On a request under that site's `/api` with no session, the gateway reads the token (`Auth::api_grant`): the person it was granted by is stated upstream as a session's is, and its scopes on `X-Tokera-Scope`, space-separated, less any the site no longer names. The header is always sent for such a token, since the game reads a caller with no scope header as a browser's session, which may do everything. The token itself is not passed on.
- The token is nobody anywhere else: on another path, on another site, as a `/mcp` token, or presented by a backend. A `/mcp` token is nobody on an API.

## 7. Where the work stands

**In the tree, with unit tests** (all of it lives in workspace members of this repository — `cluster`, `zend`, `agent`, `web`, `keep`; whether a given test passes at a given commit is for `cargo test -p <crate>` to say, and this document does not record a result beyond the dated check below):

- The app's name among the services and its build kind (`cluster/src/gateway/hub/constants.rs`, `cluster/src/gateway/admission.rs`, `cluster/src/version/info.rs`).
- The deploy engine's service, repository and package (`zend/src/mcp/tools/service/mod.rs`, `deploy.rs`, `zend/src/mcp/tools/service_control.rs`), with their tests.
- One deploy of a commit (§4.3): `pending.rs` and its tests, its use in `service_deploy`, and the commit an agent records on a run (`agent/src/jobs.rs`, `wire.rs`).
- The webhook's signature and body (§4.1): `web/src/hooks/github.rs` and its tests. The signature test is GitHub's own published example.
- The supervisor's entry and the site's route (`keep/keep.yaml`, `web/web.yaml`), and the two headers added to the list the gateway removes (`web/src/proxy.rs`).

**Checked when it was first built** (BlackWorld, 17 November 2026; the agent, cluster, zend and web suites pass, and clippy and fmt are clean):

- The commit a run records was stale: `Jobs::start` resolved the branch with `Repo::resolve(&Rev::Branch(..))`, which names the local branch, while the fetch moves only origin's copy and the store reads that first. It now records the store's own base (§4.3), and a run on `main` after a push is the test that holds it.
- The agent builds in the checkout itself (`motherd/agent.yaml` names `D:/agent/battle-cities`), and `server_assets/` and `target/` are ignored there, so the service's working folder is that checkout.
- `service_deploy`'s and `service_control`'s descriptions name one more service. The tool calibration reads them, so the next calibration pass after the deploy recalibrates those two tools.
- `web/src/roles.rs`'s assertions of the `battlecities` site hold with its route.

**Written later, also in the tree with unit tests** (the web crate's `hooks/`, `udp_forward/` and `auth/mcp/` carry `#[test]`s; `zend/src/api/deploys.rs` and `zend/src/mcp/tools/service/on_push.rs` carry theirs; no build or test run of this second batch is recorded here, so it is unverified that it compiles and passes at the current commit):

- The webhook's route and the telling of a member, with the watch (§4.1, §4.2, §4.4): `web/src/hooks/http.rs`, `pushes.rs`, `Gateway::watch_pushes`, `cluster.deploy_on_push`; `zend/src/api/deploys.rs` and `zend/src/mcp/tools/service/on_push.rs`.
- The forwarder (§5): `web/src/udp_forward/` (`pick`, `table`, `flow`), `cluster.udp_forward`, the address the hub keeps for each member's socket and `Hub::serving`. `flow.rs`'s tests carry real datagrams over loopback.
- Tokens for a site's API (§6): `sites[].api_scopes`, `Grant::scopes`, `authorize::Api`, `Auth::api` and `Auth::api_grant`, the scope stated upstream in `proxy::forward`.
- Bringing a set and taking up the deploy that waited for it (§3.5): `keep/src/set.rs` and `keep/src/set/`. Its tests send a set through a gateway in the same process, the connection cut in the middle of the client (`cargo test -p keep set::`, 2 January 2027). It has not been run between two machines.
- `web/web.yaml` names the pushes to deploy, the ports to forward and the game's scopes; `keep/keep.yaml` runs the game on ports 14300 and 14123.

**To check when it is first run against a live cluster** (no test covers these; they need two machines or a real socket):

- A service member that joins while another already serves starts as syncing; a service replicates nothing, so it should stop being so at the next receipt tick. `Hub::serving` lists only members that are routable, so a second game member that stayed syncing would be given no flows.
- `transport::send` sends no `Host` header. The game's routes need none; if hyper's client refuses a request without one, the two requests the gateway makes of its own (`/v1/deploys/pushed`, `/api/v1/flows`) need it set.
- The gateway binds UDP 4300 and 4123 on `server.bind`'s address at start, and stops the start if either is taken.
- The first watch tick after the gateway and a member with these changes are both up deploys the game to the machine the cluster builds on first, since nothing is installed there yet.

**What is left to a person:**

- On the gateway's machine: the `domains` line in `secrets/auth.yaml` (§6), and `secrets/github-hook.key` holding the webhook's secret (§4.1).
- John: the webhook in GitHub (§4.1) with that secret, and `https://battlecities.net/auth/callback` registered at Google (§6).

## Related documents

- `docs/replicated_substrate.md` §3.5–§3.11: keep, trials, the proof line
- `docs/jobs.md` §6: `service_deploy` and the jobs it is made of
- `docs/mcp_file_tools.md` §5: the bus, `repo/<repo>` and the gates
- `docs/zenj.md` §3.1: another service that is a cluster member of its own
- `docs/yenbot_app_host.md` §5.5: another service built from its own repository
