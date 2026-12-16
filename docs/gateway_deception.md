# The gateway's deception

**Status: built (2026-12-16).** A client the gateway is sure is attacking is not
refused: it is answered with what looks like success — the secrets, consoles
and listings it was scanning for — each answer slower than the last, and the
credentials in them traps of their own. The code is `web/src/guard/deception/`.

## 1. Why

Every scanner that reached the gateway on 2026-12-15 and 16 came through
Cloudflare, so the gateway is where they are met. A `403` tells a scanner to
move on at once, to the next site, at full speed. A plausible answer that takes
longer each time keeps it — and an automated or AI-driven scanner spends its
time and its tokens on every page — and a credential it takes away names it
when it comes back.

## 2. Who is deceived

Only a client the gateway is sure of:

| Banned for | Deceived |
|---|---|
| a honeypot path (`honeypot`) | yes |
| going around Cloudflare (`around cloudflare`) | yes |
| a rule-set hit (`rule`) | yes |
| an unfit request (`unfit request`) | yes |
| a block or fingerprint banned by hand | yes |
| its rate (`rate`), too many `403`s or `404`s (`forbidden`, `missing`) | **no**: a person who clicked too fast or followed a dead link is refused plainly, never fed fakes |

The request that trips a honeypot is itself deceived: the scanner's first ask
already looks like a find.

The estate's own traffic — loopback, the LAN, a member — and a signed-in caller
are never banned, so never deceived.

## 3. The ladder

A deceived client's `n`-th deceived request (from 0) takes `2ⁿ` seconds, at most
fifteen minutes: 1 s, 2 s, 4 s … 512 s, then 900 s for every one after.

**Cloudflare's 100 seconds.** Cloudflare gives up on an origin that has not
answered a request's headers within 100 s (a `524`) — and keeps a response open
for as long as its body keeps arriving. So the headers go out after
`min(delay, 60 s)`, and the rest of the delay is spent trickling the body, a
piece at most every 20 s. The whole response still ends at its delay.

The count is kept per client (an IPv4 address or an IPv6 /64, as bans are) and
forgotten after a day without a deceived request.

**Never a smooth curve.** A slowdown that doubles exactly is itself a
signature an automated scanner can learn to bail out on, so the ladder is only
the middle of each wait:

- **Jitter**: each delay is the ladder's times a factor drawn from 0.6 to 1.4,
  still at most fifteen minutes.
- **A quick one now and then**: one deceived request in eight is answered
  within two seconds whatever the ladder says — the scanner is kept believing
  the slowness is load, not a trap. The count still climbs.
- **Ragged pieces**: the body is cut at random places into pieces of random
  sizes, sent at random gaps that still add up to the delay and are each at
  most 20 s.
- **A broken download**: one long response in ten stops partway through its
  body, the connection cut as a flaky server's would be — inviting the retry
  that starts the next, longer wait.

## 4. The caps

A held connection costs a socket and a sleeping task on the gateway's event
loop — never a thread — and the few kilobytes of its fake. A scanner opening
thousands would still cost the machine, so:

- at most **4** deceived responses in flight per client, and
- at most **256** in all.

A request past either cap is refused `403` at once, as before.

**Why not at the TCP level.** The cheapest tarpit of all advertises a zero
receive window or drips a byte at a time below HTTP. It cannot be used here:
nearly every scanner reaches the gateway through Cloudflare, so the TCP
connection the gateway holds is to **Cloudflare's edge**, not to the scanner —
and Cloudflare may carry other visitors' requests over the same connection.
Stalling it would stall Cloudflare, not the bot. The drip is at the HTTP layer,
per response, where only the scanner's own request waits.

## 5. The fakes

Each family a scanner asks for gets an answer shaped like the real thing, chosen
by its path (decoded and lowercased as the honeypot reads it):

| Asked for | Answered with |
|---|---|
| `.env`, `*.env`, `sendgrid.env` | a `.env` of database, mail, cloud and payment settings |
| `.git/config`, `.git/HEAD`, `.git-credentials` | a repository config with a remote carrying a token; `ref: refs/heads/main` |
| `.aws/credentials`, `.aws/config` | an AWS credentials file |
| `wp-login.php` and the rest of WordPress, `xmlrpc.php` | a WordPress login page; a `POST` is answered with the dashboard |
| VPN and appliance logins (`/remote/login`, `/sslvpn`, `/vpn/`, `/global-protect` …) | a login page answering every `POST` "session expired, sign in again" |
| `phpinfo`, `*.php` | a `phpinfo()` page |
| `docker-compose*`, `Dockerfile`, `package.json`, `composer.json`, `next.config.*` | the file, with service passwords |
| anything else | an index listing of further fake entries, each one deeper, and one **canary** of its own (below) |

**A canary per client.** Every listing carries one entry whose name holds a
token minted for that client (`snapshot-tkr_…/`), linked from nothing real.
Fetched again, it is a token come back (§6) — and fetched from **another**
address, the log shows the scanner's harvesting and fetching are different
machines of one operation.

**Fakes never name the estate** but the host the scanner itself asked for —
which a stolen token's "internal API" must name, to come back where it is
caught. No other host, address, person or product appears in one: the other
hosts are private addresses and `*.internal` names, the company ("Orchard") is
nobody's, and every secret is generated.

## 6. Honeytokens

Every secret in a fake is minted for the client it is served to:
`tkr_` and 32 hex characters, an HMAC of the client and a counter under a key
made when the gateway starts. Each issue is logged to the security log
(`web::guard`, `honeytoken issued`) with the client and the path, so the trail
outlives a restart.

**Any request that carries one is an alert.** The door looks for `tkr_` in the
path, the query and the `Authorization` header of every request from outside
the estate; one found is logged `honeytoken used` at `WARN` with the client it
was issued to, the client using it, and where. A token shows up wherever the
attacker took it — tried against the fake service it names, which is this
gateway, or pasted back later from elsewhere.

The fakes also carry credentials shaped like real providers' (AWS key ids, a
Stripe-style key) whose use the gateway cannot see. They are there to be
believed; the `tkr_` tokens are there to be caught.

## 7. What is learned of each client

Every request from outside the estate is logged (`web::access`) with what
fingerprints it and where it comes from — cheap threat intelligence on what is
scanning the estate right now:

| Field | From |
|---|---|
| `ja4` | its TLS ClientHello (on the gateway's own TLS entrance) |
| `ja4h` | its HTTP request (`web/src/guard/ja4h.rs`) |
| `agent` | its user agent |
| `country` | Cloudflare's `CF-IPCountry`, on a request Cloudflare carried |
| `asn`, `as_name` | the client's autonomous system, from the IP-to-ASN table |
| `network` | `hosting` for a cloud, hosting or VPS provider; `isp` for any other — a scanner on an `isp` network is a residential or mobile address, the mark of a residential proxy |

The same fields stand on every `banned` and `honeytoken used` line of the
security log.

**The IP-to-ASN table** is iptoasn.com's `ip2asn-combined.tsv.gz` (public
domain), kept at `web/data/` beside the gateway's config. The gateway fetches
it at start when it has none or it is more than a week old, and again each
week, reloading it in place; a lookup is a binary search in memory, never a
call to anyone. Without one — a first start offline — the fields read `-`.

## 8. What the deception never does

- **Nothing harmful goes back**: text only — no executable, no script that runs,
  no redirect to a third party, nothing that reaches into the client.
- **Never reach back at the source**: no scan, probe or connection to a
  client's address, ever. What is learned of a client is what it sent; the
  only call out the guard makes is the weekly fetch of the IP-to-ASN table.
- **No real data**: every value is made up at the moment it is served.
- **The access log stays true**: a deceived request is logged with its refusal
  reason and `deceived` beside it; its `ms` is the time to its headers.
