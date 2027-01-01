# The `web` gateway

Status: **built.** One crate is the front door for the whole estate: it serves
tokera.com, hosts the two consoles' files, forwards their APIs to the machines
that run them, and owns sign-in for all three. `web/src/`, `web/web.yaml`,
`web/content/`.

---

## 1. What it is

Three ways to run one crate. A route's `upstream` picks between the first two;
a flag picks the third.

| | Embedded | Gateway | `--authoritative` |
|---|---|---|---|
| Who runs it | `npcd`, `zend` — as a library | the DMZ box — the `web` binary | the `web` binary, one flag |
| Content | compiled in (`include_dir!`, `Roots::embedded`) | read from disk — the folders each site's `roots:` names in `web/web.yaml` | read from disk |
| `/v1`, `/ws` | `upstream: local` → the `Router` this process supplied | `upstream: <url>` → forwarded | every upstream forced local → `web::mock` |
| For | one binary that serves its console *and* its API, testable alone | top-level domains land here; daemons live elsewhere | the whole estate on a laptop, no daemons |

Promoting a site from local to remote is one line of YAML. Nothing above the
config knows which is in force, so iterating on a daemon as a single binary and
deploying it behind the gateway are the same build.

## 2. The deployment

```
                         ┌──────────────────────────────┐
   tokera.com     ──────▶│                              │
                         │   web  (DMZ)                 │
                         │   • tokera.com, rendered     │
   bot.tokera.com ──────▶│   • sign-in for the estate   │──▶ cluster members: npcd
   code.tokera.com ─────▶│   • everything else: proxy   │──▶ cluster members: zend
   zenj.tokera.com ─────▶│                              │──▶ cluster member:  zenj
   battlecities.net ────▶│                              │──▶ cluster members: battlecities
                         └──────────────────────────────┘
```

A route names a cluster app (`cluster: zend`, `cluster: npcd`) and the gateway
forwards to a ready member of it over the member's socket; a route's `upstream`
(the standalone daemon's address) serves only while the app has no member
(`docs/deployment.md`, "The cluster").

The gateway renders tokera.com and owns `/auth/*` for every hostname. It also
serves the two consoles' pages, from its own checkout, read per request
(`content/npcd`, `../zend/web` — the directories the daemons embed), and
forwards only their `/v1` and `/ws`; battlecities.net is proxied whole to the
game's members. A page edited on the gateway is ahead of the daemons until they
are rebuilt, and that has a cost: the gateway has twice served an npcd console
built against an API the daemon no longer had, and both times it read as a fault
in the daemon. Each daemon still carries its pages compiled in, for anyone
reaching it directly.

The daemons listen on private addresses. That is not incidental — it is the
trust boundary §5 depends on.

## 3. Routing

```
Host header  ->  site      exact host, then *.wildcard, then the default
path prefix  ->  upstream  longest prefix wins; `exact: true` beats any prefix
otherwise    ->  a file, from that site's roots in order
```

**`roots` is a list, so the framework has no owner.** `content/common` holds the
router, signals, DOM helpers, live-update discipline and the base stylesheet;
`content/npcd` holds that product's pages and palette. `/lib/dom.js` falls
through to common while `/pages/roster.js` does not — one URL tree assembled
from two directories, and a second product gets the framework by naming the
same second root rather than by either depending on the other.

**`exact: true`** exists for tokera.com, whose home page is generated while
`/site.css` is a file. A bare `/` prefix would swallow every asset on the site.

**Extensionless paths fall back; assets do not.** `/npc/42` with no matching
file serves `index.html`, so a hash router owns navigation and a deep link
survives a refresh. Anything with an extension 404s instead — a missing `.js`
served as HTML surfaces as `Unexpected token '<'` a long way from its cause.

**A down daemon is a page, not a stack trace.** Each upstream has its own
backoff — 250 ms doubling to 10 s — and requests inside the window fail fast
rather than queueing behind another connect timeout. A browser gets a
self-contained error page (no stylesheet, no script: the thing that would serve
them is what is down) carrying `<meta http-equiv="refresh">` set to the retry
delay, so recovery looks automatic. An API caller gets the same failure as the
ordinary `{error, detail, field}` object. One probe is released when the window
expires; nobody restarts anything. Reaching the upstream *at all* counts as
success — a 500 from a live daemon is the daemon's answer to pass through, not
a reason to take the route out of service.

**Upgrades are tunnelled.** On a `101` the gateway stops speaking HTTP and joins
the two upgraded connections, so `/ws/logs` and `/ws/events` behave identically
proxied and direct. `Connection` is hop-by-hop and stripped from every other
response, but it is restated on a `101` — a handshake without it is rejected by
the client as malformed, which is a bug that only shows up through the proxy.

## 4. tokera.com

The one site with no daemon behind it. `web` is its backend, because the whole
of it is reading markdown off a disk and wrapping it in a shell; a service to
do that would be a process to deploy and monitor in exchange for nothing.

Everything is **server-rendered**. Papers are long documents people deep-link
into, quote, print and read on bad connections, and a page that must execute a
bundle before it shows a sentence fails all four. The only script on the page is
the few lines that swap "Sign in" for your name.

| Path | What |
|---|---|
| `/` | Home — the engine, Zen Code, Battle Cities |
| `/blog`, `/blog/{slug}` | One markdown file per post in `content/tokera/blog/` |
| `/papers`, `/papers/{slug}` | Rendered from the working documents in `docs/` |

### Papers are not copied

`papers: "../docs"` in the site table names a directory documents are read from
**live**, so a published paper is never a stale duplicate of the real one and
publishing is not a step anyone has to remember.

`content/tokera/papers.yaml` is what makes that safe. Only documents it names
are reachable, so pointing at `docs/` publishes the papers rather than the whole
design directory, and `source` must be a plain file name — a manifest entry
cannot reach out of the directory. The manifest also carries title, authors and
blurb: metadata that has no business inside a document still being edited, and
which means revising a working document's heading cannot rename a published
paper.

A paper's page also carries its citation, from the same manifest: the
`citation_*` tags Google Scholar and reference managers read, and a
`ScholarlyArticle` naming its authors, its DOI and the PDF of record. The
versions of one paper are one entry in the pane, opening the newest, and the
reader's toolbar changes the version; every version keeps its own address and
its own DOI.

`papers:` is deliberately **not** a content root. A root would make every
document in `docs/` fetchable as a raw file.

### Blog posts are their own index

A post is one file with YAML front matter (`title`, `date`, `summary`, `tags`,
`draft`). The index is the directory, so publishing is `git add` and nothing
else — there is no manifest to fall out of step with, and a post cannot be
written and then forgotten because someone missed a second edit. Ordering is by
the front matter's `date`, not mtime: a typo fix should not move a two-year-old
post to the top.

### Markdown

`pulldown-cmark` with tables, footnotes, strikethrough and task lists. Smart
punctuation is **off**: these documents contain code and file paths, where
turning `--` into an en dash silently corrupts the text.

Three transforms on the way past, which is why it is an event walk and not a
call to `push_html`:

- **Headings get ids** and a permalink anchor. A paper's headings are its
  addresses; the slug is a pure function of the heading text so a re-render
  cannot break a shared link.
- **Maths becomes MathML.** The parser hands over `InlineMath`/`DisplayMath`
  events, which is what makes it safe — a `$` inside a code span never reaches
  the converter, because it never becomes a maths event.
- **The leading `# Title` is lifted out**, since the page shell renders it.

**Why MathML and not KaTeX.** KaTeX means a JavaScript bundle and sixty-odd font
files, typesetting in every reader's browser, and a reflow after first paint.
MathML is laid out natively by every current browser, so converting once on the
server costs the reader nothing and the repo no build step — the same reason the
consoles have no bundler.

`latex2mathml` does not know `\mathcal`, and the theorem the site exists to
publish states its bound over `\mathcal{W}`. It is expanded to the Unicode
mathematical script letter first, which is not a workaround but what the command
means. A construct that still will not convert renders as its literal LaTeX
rather than failing the page — a reader can read `\alpha=2.0`. The site's tests
assert **zero** fallbacks across the published papers, so that safety net cannot
quietly become the normal case.

Rendering a 170 KB paper is not free, so results are cached keyed by the file's
mtime: the first reader after an edit pays and touching the file is all it takes
to invalidate.

## 5. Sign-in, and why the gateway owns it

One Google account reaches tokera.com, code.tokera.com, bot.tokera.com and zenj.tokera.com. The
mechanism is deliberately boring:

1. The gateway runs the OIDC authorization-code exchange with PKCE.
2. On success it sets a session cookie **on the parent domain** —
   `Domain=.tokera.com`.
3. The browser presents that cookie to every host under the domain by itself.

That is the whole of the single sign-on. No cross-origin handshake, no token in
a URL fragment, no second login page, and the subsites are not involved in it.

```
GET  /auth/login?next=…   → the provider
GET  /auth/callback       → sets the session cookie, returns to `next`
POST /auth/logout         → ends the session, and clears the cookie
GET  /auth/me             → who the browser is, or that nobody is
```

These are mounted **ahead of site routing**, so a site that proxies `/` —
battlecities.net — cannot swallow them, and every hostname can ask who you are.

### The daemons never authenticate anyone

They read the identity the gateway states, on `X-Tokera-User` / `-Email` /
`-Name` / `-Picture`. The gateway **strips those headers off every inbound
request** before setting its own: anything a client sent under those names is a
forgery attempt by construction, since only the gateway may set them.

The strip runs on ingress in `web` itself, so it protects a daemon that embeds
its API as `upstream: local` just as well as a proxied one. A daemon believes
the headers only from the peers it names with `Builder::trust(Gateways)` —
loopback, its own bind address, and each gateway address it is given
(`--gateway`) — and clears them from every other **socket peer** before any
handler sees the request, so a machine on the LAN that connects directly is
anonymous whatever it sends. `tests/roles.rs` and `host/src/server.rs` pin
both directions.

Loopback is always trusted, so anything on a daemon's own box that relays
remote traffic onto loopback — a tunnel, a proxy pointed at `127.0.0.1` — must
clear the headers itself.

**A trusted address is not enough: a browser there has it too.** A page whose
own name is re-pointed at the daemon (DNS rebinding) is on the daemon's origin
and may set any header a script may, `X-Tokera-*` among them. So a trusted peer
is believed only where no page can be asking (`Gateways::believes`):

- the request carries `Sec-Tokera-Gateway: 1`, which the gateway sets on every
  request to a configured upstream. Browsers let no script set a `Sec-` header.
  A visitor's `Origin` and `Sec-Fetch-Site` arrive on such a request, passed on;
- or its `Host` is the daemon's own — an address, `localhost` or a name under
  it, a name one of its sites is served under — and it carries no `Origin` and
  no `Sec-Fetch-Site`: a program on the machine, not a page.

A request the gateway sends a member over its socket needs neither: the socket
is authenticated. The `mcp` and `zenj` listeners, which nothing but the gateway
calls as a person, take the gateway's mark alone. `--local-signin`, whose whole
use is a browser on the machine, names a request addressed to it by an address
or `localhost`, and none a browser says is another site's.

**The session goes no further than the gateway.** Whoever holds it is that
person on every site, so no upstream is sent it: the gateway takes its own
cookies (`tokera_session`, `tokera_oauth`) off every request it forwards, and
sends a member no cookie at all. An upstream keeps the cookies it set itself.

**There is deliberately no shared signing key.** An earlier design let a daemon
verify `X-Tokera-Assertion` against the gateway's session key. Since that
assertion *is* the session cookie, it gave every daemon a replayable 30-day
token per user and the means to mint sessions for the whole estate — a verifying
credential that doubles as a minting one, so a single compromised daemon became
every hostname. Trusting a header from a peer that cannot be anyone else is the
smaller claim, and it distributes no secret at all.

This supersedes `docs/archived/npc_api_gui_design.md` §8.1's per-daemon OAuth: `npcd` does not
run its own dance, and its `/v1/me` reports the identity it was handed.

**One bearer path: `/mcp`.** A remote MCP client (Claude Code, claude.ai) holds
a token, not a cookie, so the gateway is also an OAuth 2.1 authorization server
for `/mcp` (`web/src/auth/mcp/`, `docs/claude_zend_gateway.md` §12): its
discovery documents, a consent page behind the same sign-in — headed by the host
the client's document comes from, with the name the client gives itself beneath —
and codes and tokens signed like the session, each with a `kind` its reader
requires, the codes and refresh tokens each used once. On `/mcp` alone an access token resolves to an
identity where the cookie does (`Auth::mcp_identity`), and that identity
reaches the member on `X-Tokera-*` like any other. No other path reads a bearer
token, and the members still hold no key.

**A member's caller on the gateway's own routes.** A request a member sends up
its socket is believed for the identity it states, as the site routes believe it
(`MemberOrigin`), and the gateway's own `/gateway/*` routes do the same
(`Gateway::caller`'s `origin`): that is how an Admin's operations tools, served
by a member on `/mcp`, read `status.json` and run the gateway's commands as that
Admin (`docs/claude_zend_gateway.md` §8). A member's stream towards `group:keep`
reaches the keep of the machine it names (`web/src/cluster/keeps.rs`).

### What answers a caller nobody has named

A daemon's route names the role it needs when it is registered (`host::guard::Api`),
and the check runs before its handler: 401 for nobody, 403 for somebody who holds too
little. One router answers on every hostname a process is reached by, so the bar is the
route's, not the site's: what is closed on bot.tokera.com is closed on code.tokera.com
and under a name no site has.

**A route is closed unless `host::open_routes::OPEN` opens it.** The list is the whole
of what a daemon answers without an identity, method by method, each with its reason;
a table that opens anything else refuses the start, and a test of motherd's whole
table refuses it first.

| Open route | Why it may be |
|---|---|
| `GET /v1/status` | a page polls it before anyone signs in, and keep reads it on its own machine. A caller the gateway relays who is no user reads the short form — each tenant's state and load, the build — and not what the process holds (`host/src/endpoints/public_status.rs`) |
| `GET /v1/me` | "signed out" is its answer |
| `/common/*`, `/brand/*` | the assets of the page that offers the sign-in |
| `/v1/mcp`, `/v1/mcp/{memory,model,diaries}`, `/v1/npc/mcp` | an MCP server names its own caller: nobody gets the 401 challenge that starts a client's sign-in, before its message is read |
| `POST /v1/mcp/worker/continue`, `POST /v1/world/:wid/op` | answered for a member of the cluster, over its socket, alone |
| `POST /v1/prompt/authorize` | a member or an admin alone |
| `POST /v1/deploys/pushed` | a gateway of the cluster alone |
| `GET /v1/image/link/:iid`, `PUT /v1/image/upload` | the link carries a signature and an expiry: a picture's reader, and an AI handing one in, hold the link and no session |
| `/v1/local/*` | an effector device's own token |

`POST /v1/host/stop` and `POST /v1/agent/hold` are keep's, outside the table and so
outside every dispatch: they answer a program on the machine itself, asking for itself
(`host::agent_hold::asked_on_this_machine`) — not what the gateway relays, which
carries its mark, nor a page's request, nor one addressed to a site's name.

A site's pages are static files, the same for everyone and public in this repository;
what they show comes from the routes above, so a signed-out visitor gets the page that
offers the sign-in and no data.

### Decisions worth recording

**Sessions prove themselves; only what ended early is kept.** The token carries
the claims and an HMAC over them, so there is no table of sessions. What is kept
is what no longer holds (`web/src/auth/revoked.rs`), in `revoked.json` beside the
session key, read at start and written before a change is in force:

- a session signed out, until it would have expired;
- a person an admin revoked: everything of theirs issued up to that second —
  sessions, codes, access and refresh tokens. `POST
  /gateway/command/revoke-sign-in {"email": …}` (or `{"provider", "sub"}`), an
  admin's by session or by the ops key at a shell, or `gateway_command` from the
  connector. They may sign in again; the role table is what keeps somebody out;
- one line per grant, the turn its next refresh token has, so a code and each
  refresh token are used once.

A session signed before sessions said when they were issued is read as older
than any revocation, and lives its thirty days until one. The file is one
gateway's own: a peer gateway (`cluster.peers`; there is none) would not know
what another ended. Signing everyone out at once is still one operation: change
the key.

**A key per purpose.** The session key signs what a person holds for days — the
session, and a client's access and refresh tokens. A sign-in under way, a
consent and a code are each signed with a key drawn from it for that alone
(`Key::purposed`). The two that share the session key are kept apart by shape,
both ways: a grant names a `kind` its reader requires, and a session names every
field it may carry and refuses any other. They share it so that a gateway put
back on its previous build still reads what the newer one signed.

**No JWT header.** There is one algorithm, and a field naming it is the part of
JWT that has caused the most trouble — `alg: none` is not expressible here.

**No JWKS fetch, no RSA verification.** The `id_token` is read from the token
endpoint over a TLS connection this process opened to the configured host, using
a client secret only this process holds. OIDC Core §3.1.3.7 permits using it
without validating the signature, and the alternative is a JWKS cache and a
key-rotation story to re-derive a fact TLS already established. Its claims are
checked all the same: issued by the provider (`google.issuers`), to this client,
not expired, and with any email in it said to be verified.

**No server-side state between the two requests.** `state`, `nonce` and the PKCE
verifier live in a short-lived signed cookie, so a redirect that returns to a
restarted gateway still completes.

**`Secure` is derived, not configured.** From the redirect URI's scheme: an https
deployment gets secure cookies without anyone remembering to ask, and a local
http provider still works because the same rule says no. A `secure_cookies: bool`
would eventually be deployed as `false`.

**Both secrets are files.** `session_secret_file` and `client_secret_file`, never
inline values, so the site table can be read and committed without carrying a
secret. The process **refuses to start** if either is missing — a gateway that
comes up with broken sign-in and reports it per request is worse than one that
does not come up. They are named in `secrets/auth.yaml` (the site table's
`auth_file`); leave that file absent to run without sign-in; `/auth/me`
then reports `configured: false`, which is distinct from being signed out, and
the UI shows no button rather than one that cannot work.

For local development:

```sh
head -c 48 /dev/urandom | base64 > /path/to/session.key
# client secret from the Google Cloud console, OAuth 2.0 Client ID
# and register the redirect_uri EXACTLY, or Google answers redirect_uri_mismatch
```

### `next` is confined to the estate

An unchecked `next` turns the login endpoint into an open redirect, which is how
a phishing link gets to wear the real domain. Only a same-origin path or a host
at or under the cookie domain is accepted — `https://tokera.com.evil.example/`
is refused.

## 6. Mocks, at two depths

Neither is ever selected automatically. `?mock=1` and `--authoritative` are both
things a person types; a mock must never quietly substitute for a backend that
failed.

| | Replaces | Exercises | Used by |
|---|---|---|---|
| `?mock=1` (`api.mock.js`) | the network | the GUI only | Playwright, offline UI work |
| `web --authoritative` (`web::mock`) | the daemon | routing, error pages, the ws tunnel, real sockets | console development against real HTTP |

The server-side mock lives in `web/src/mock/npcd/`, beside the files it serves,
for the same reason `api.mock.js` does: a console and its fixtures ship
together. `npcd` serves its own API (`npcd/src/api/`) against the same routes
and never falls back to the fixture — a test in `npcd/src/console.rs` refuses
one — so the fixture is `web --authoritative`'s alone.

A site with no mock — zend — says so at startup and returns a `502` naming the
site, rather than serving an empty page that looks like a bug in the GUI.

## 7. Layout

```
web/
  web.yaml                  the site table — the whole deployment
  src/
    config/                 sites, routes, backoff, auth config
    server.rs               host → site → (local | proxy | files); the Builder
    proxy.rs                streaming forward, ws tunnel, identity headers
    health.rs               per-upstream backoff and single-probe recovery
    errors.rs               one failure, rendered as a page or as JSON
    content.rs              layered roots, disk or embedded; path safety
    markdown/               render, maths, front matter, heading slugs, cache
    auth/                   session, OIDC exchange, cookies; mcp/, the /mcp authorization server
    site/tokera/            home, blog, papers, page shell
    mock/npcd/              the console's fixture daemon
    cluster/                the gateway's cluster (`docs/replicated_substrate.md` §3–§5, §12): members' sockets, routing, jobs, keeps, status
    bus/                    the gateway's pub/sub bus (`docs/mcp_file_tools.md` §5)
    acme/, tls/             certificates and the HTTPS entrance
    hooks/                  what other services tell the gateway happened (`docs/battlecities_app.md` §4)
    udp_forward/            the game's datagrams
  content/
    common/                 framework + base.css, shared by every site
    tokera/                 site.css, papers.yaml, blog/*.md
    npcd/                   the NPC console
    battlecities/           the game's site
```

## 8. Open

- **zend has no mock.** `npcd` and `zend` have the same deployment shape; what
  zend still lacks is a fixture daemon, which is why `--authoritative` cannot
  stand in for it and says so at startup.
- **Assets are not content-hashed.** A static file is reused for `cache.short_secs`
  (HTML, JavaScript, CSS; 60 s) or `cache.long_secs` (images, fonts; 900 s) and
  then revalidated by ETag (`web/src/asset.rs`); a longer max-age wants hashed
  names.
