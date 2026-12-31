# ZenJ — Zen as DJ

**Status: built (`zenj/`, 2026-11-08; the lights, §9, 2026-11-09, waiting on their bulbs); the spikes of §12 run on BlackWorld against it.** First
use: New Year's Eve 2026, at home, on BlackWorld. Supersedes
the listener design on branch `zen/docs-midi-dj-set` (`docs/midi_dj_set.md`), whose findings about
MIDI are kept where they still apply (§6.1) and whose architecture — a passive listener inside
`npcd` — is replaced by this one.

ZenJ is Zen running the music: choosing the next track from what is playing, the time, the
conversation and the playlists; carrying out the transition on the beat; handing the decks to a
person and taking them back; and showing all of it on four screens. rekordbox is the engine that
plays the audio. ZenJ is the brain above it and the hands on it.

---

## 0. Decisions already made

These were settled in conversation on 2026-11-08 and are not reopened here.

| Decision | Choice | Why |
|---|---|---|
| Playback engine | **rekordbox 7** (7.2.19 installed 2026-11-08), with the DDJ-FLX4 attached natively | It already plays streaming audio, analyses tracks, beat-syncs, and runs the FLX4 with its full feature set. Writing our own audio engine buys nothing for this event. |
| Audio source | **TIDAL** (Individual + DJ Extension), logged in inside rekordbox | Spotify inside rekordbox was tried and is not good enough. TIDAL tracks can be analysed; they cannot be played offline (§4.1). |
| Taste and requests | **Spotify** — both accounts' history and likes, plus a shared request playlist | That is where John's and Yen's music lives and where requests are made from a phone. |
| Where the party is | **John's home, where BlackWorld is** | The FLX4, the monitors and the TV are cabled straight to BlackWorld; nothing of the set crosses the network but Zen's choices. |
| Where ZenJ runs | **Its own process, `zenj`, on BlackWorld**, joining the cluster as its own app | Not inside the agent: the agent restarts with every motherd deploy, and the music must not. |
| Licences | Not a constraint: a private party | Only technical risk is weighed below. |

| Lights | **WiZ Colour A60 E27 Gen 2** (Signify 929003601001 / WIZ601001): 806 lm, RGB + tunable white, dimmable over WiFi, 2.4 GHz WiFi + BLE. Twenty-two bought — twenty fitted on the ceiling track, the rest spares | The track is E27 with A60 globes in deep black cowls, aimed in fixed directions. The wall circuit stays at full power: all dimming is over WiFi (§9). |
| How the lights are driven | **WiZ local UDP JSON on port 38899**: `setPilot` (`r,g,b`, `dimming` 10–100, `temp`, `state`, and `sceneId`, `speed`), `getPilot` for status, heartbeats on 38900 after `registration`, no authentication. Needs "Allow local communication" ON in the WiZ app (Settings → Security) | Community-measured ~20–50 ms. Fire-and-forget UDP: there is no ack, which is why a key moment is sent twice (§9.2) and why a bulb is judged by its `getPilot` answers, not by its behaviour (§7.2). |
| Where the bulbs live | Their own 2.4 GHz SSID, each with a DHCP reservation; ZenJ addresses them by IP from a fixture map, never by broadcast discovery on the night | Discovery is a thing that can fail in front of an audience. A reservation is a line in a file. |
| Alternatives weighed and rejected | Athom WLED E27, LIFX, Philips Hue, TP-Link Tapo L530E, Tuya-based bulbs (Connect SmartHome, Mirabella Genio, Arlec), a Tuya relay socket adapter | Athom WLED has the best protocol of the lot — DDP and Art-Net — but ships from China, and the schedule is the risk. LIFX has a good LAN protocol with on-bulb `SetWaveform` at ~20 msg/s per bulb, for about four times the cost. Hue's Entertainment API caps a stream at 10 lights on one bridge and runs at ~25 Hz, for more money again. Tapo's local access needs cloud credentials and a KLAP/TPAP handshake, and TP-Link has broken local control by firmware before. The Tuya bulbs speak an encrypted local protocol that needs a key extracted from the cloud, and are slow. A relay socket adapter dims nothing and colours nothing, goes through the cloud, and wears out. |

## 1. What ZenJ does that Automix does not

rekordbox's Automix plays a playlist in order with a generic blend. ZenJ does what a DJ does:

1. **Plays to an arc** — warm-up, build, peak, the midnight moment, wind-down — planned against the
   clock, and anchored backwards from midnight so the right drop lands on 00:00:00.
2. **Chooses the next track for this moment**: what is playing and how it is landing, the time,
   who asked for what, and what is being said.
3. **Chooses how to mix each pair**: where to leave and enter, on phrase boundaries; long blend with
   a bass swap, cut, echo-out, filter sweep, and now and then something special: a double drop, a bass
   tease, a loop roll, a fake-out, a quick cut (§5.3).
4. **Makes moments**: the midnight countdown, a dedication, a sound effect on the right beat.
5. **Reacts**: "more energy", "play one of Yen's", a request arriving, a person taking the decks.

Automix is not a safety net under ZenJ: ZenJ recovers from its own faults (§7.4).

## 2. The shape of it

```
 Spotify (phones)          Zen chat / Discord          the clock
      │ requests, taste         │ conversation              │
      ▼                         ▼                           ▼
 ┌──────────────────────────── zenj (BlackWorld) ─────────────────────────────┐
 │  perception (§4) ──► the brain (§5): set plan · next track · transition plan │
 │                                   │                                           │
 │                         the conductor (§6) — beat-accurate, no model           │
 │                                   │ virtual MIDI          ▲ deck state        │
 │  visuals (§8) ◄── beat + bands     ▼                       │ (memory reader)   │
 │  lights (§9)  ◄── beat + energy   UDP, no ack               │                   │
 └────────────────────────────── rekordbox 7 ─────────────────┘────────────────┘
                                    │ ▲
                          DDJ-FLX4  │ │  John's / Yen's hands
                      (sound card)  ▼ │
                                  speakers

 lights (§9):           UDP JSON :38899 ──► the ~20 bulbs on their own 2.4 GHz SSID
                        (never through the cloud; never through rekordbox)
```

Four loops, each at the speed its job needs:

| Loop | Period | Runs | Never |
|---|---|---|---|
| Conductor | per beat, ~10 ms precision | executes the transition plan through MIDI; verifies what it did | calls a model, waits on the network |
| Brain | per track, minutes; seconds when the conversation asks | set plan, next-track choice, transition plan | touches MIDI directly |
| Zen | seconds | chooses among the shortlist, reacts to the conversation, writes the set up | runs the beat |
| Lights | on beats and phrase boundaries, ≤ ~10 msg/s per bulb | sends state changes to the bulbs over UDP | calls a model, waits on the network |

The model is never on the beat. Zen has a whole track — three to five minutes — to make each
choice, and the conductor makes it happen to the beat. That is the "super fast loop": instant
reflexes, unhurried taste.

## 3. The process

### 3.1 A cluster member of its own

`zenj` is a new crate and binary. It joins the cluster with the generic member machinery in the
`cluster` and `cluster-dial` crates (`AppMember`, `Identity`, `Capacity`, `kept_node`, `Dial`,
`RouteTable`) — no model, no substrate, its node id kept in a `NODE` file beside its logs. The
template is the `mcp` service's presence (`mcp/src/presence.rs`, about 60 lines), not the agent:
one route table, a capacity, `INFO serving` printed once admitted.

It joins as **its own app, `zenj`**, never as `agent`, so the gateway never routes it a build job.
Apps are a fixed list in the `cluster` crate, and that is where the change is:

- `zenj` is added to `APPS` (`cluster/src/gateway/hub/constants.rs`, as `ZENJ`); `web` takes the list from there
  (`web/src/cluster/endpoint.rs:60-66`) and needs no change of its own for the socket.
- `zenj` is added to `SERVICES` (`hub/constants.rs`). An app outside `SERVICES` and not `agent` is
  *locked* and must name a model, so a `zenj` with `model: None` would be closed at the handshake
  (`cluster/src/gateway/admission.rs`, `locked`). As a service it has no floor, no model
  lock and no rollout: each machine's is released on its own — which is exactly right for a process
  motherd deploys must never touch.

Requests reach it only on routes it declares (`Registry::declaring`,
`cluster/src/gateway/registry/pick.rs`; MCP invariant 5, `AGENTS.md`).

**No reservation.** `MemberState` has no "live" and `Capacity` no field to carry one
(`MemberState`, `cluster/src/frame/types.rs`; `Capacity`, `cluster/src/frame/membership.rs`). `zenj`
reports the decks' state on its listener's `/v1/status`, which keep and motherd read as one of
the machine's **guards** (`guards:` in `keep.yaml` and in motherd's `host:`). It never refuses: the
decks do not reserve BlackWorld, so builds, deploys, ingest and calibration run beside an open
rekordbox (`zenj/src/http.rs`; `docs/house_modes.md` §4).

### 3.2 The machine and the session

rekordbox, its audio through the FLX4, and full-screen output on local monitors all need **a local,
logged-in Windows desktop — the console session**. BlackWorld today is run as a server
(2026-11-08, read on the machine):

- keep, motherd and web run in **session 0**, from a boot task as an S4U logon with no desktop
  (`keep/src/owner_access.rs:3-5`, `docs/deployment.md:264-278`). keep starts children with
  `CREATE_NO_WINDOW | DETACHED_PROCESS` (`keep/src/trial.rs:87-104`), and nothing in the repository
  launches into a user's session (no `WTSQueryUserToken` / `CreateProcessAsUser`).
- John reaches it over **Remote Desktop** (session 1). An RDP session plays audio either at the
  client or at the remote machine, not both, and its redirection hides the host's own audio
  devices; its display is virtual, not the monitors on the card.
- rekordbox is **not installed**, the DDJ-FLX4 is **not connected**, and the card drives **one**
  physical monitor (a Lenovo on DisplayPort).

So for the party BlackWorld runs a console session: John's account signed in at the machine, with
automatic sign-in at boot, and no RDP connection during the set (an RDP connection would take the
session from the console). The logon task `zenj` — "at log on", interactive, from the repository's
root — runs **`zenj-watch`**, the launcher, which runs keep's stable `zenj` and starts it again
whenever it stops.

**keep owns zenj's binary; the launcher starts it.** zenj is a keep service like the others —
`keep/stable/zenj.exe`, its trials on keep's board, deployed with `service_deploy {service: zenj}`
(`docs/jobs.md` §6) — except that keep never starts it: its config names it `launched_by` the
launcher, so keep only finds it by name (`keep/src/launched.rs`).

| Step | Who |
|---|---|
| Build `zenj` from origin/main (`cargo build --release --manifest-path zenj/Cargo.toml -p zenj`) and stage `zenj.exe` | the deploy's build agent |
| Set the stable file aside, install the trial's bytes on the stable path, stop the running `zenj` | keep |
| Start `zenj` again from the stable path — now the trial — its stderr written to `keep/state/zenj.trial.log` | `zenj-watch` |
| Read that file for the proof line (`INFO serving`), the limit restarting at each syncing line as for every trial | keep |
| Proven: let the set-aside file go. Otherwise: stop the trial and put the set-aside file back, for `zenj-watch` to start | keep |

- **A swap while zenj runs.** The stable file is renamed aside, which Windows allows of a running
  image, before the old process is stopped, so whatever `zenj-watch` starts next is the trial.
- **The launcher is its own binary**, `zenj-watch.exe` from `zenj/target/release`, never the
  stable file: a proven trial deletes the set-aside file, which Windows refuses while it is the
  running launcher's image. It is built by hand with the rest of the workspace and changes rarely.
- **No launcher, no trial.** A trial whose `zenj` no one starts again within a minute is rolled
  back: the log-on task is not running.
- **A stop is the launcher's.** keep restarts zenj (stopping it, for `zenj-watch` to start again)
  but refuses to hold it down; `schtasks /end /tn zenj` and the zenj process are how it is stopped.
- **A cutover takes seconds.** zenj's status never says `refuse` (`http.rs`), so keep switches at
  once, rekordbox open or closed, with no wait after. A switch in a set stops the mixing while it
  lasts, so the new binary is built and staged first, and only then is the set stopped.

`zenj` is its own Cargo workspace (`zenj/Cargo.toml`, excluded from the repository's): its screens
need wgpu 30, whose `web-sys` the wasm examples' pinned `=0.3.70` cannot meet. Its cluster crates
are path dependencies. Build and test with `--manifest-path zenj/Cargo.toml`.

### 3.3 Threads

Each thread does one thing. Samples and touches travel through lock-free single-producer queues
(`rtrb`), and snapshots and state are published whole (`arc-swap`), so no one waits on anyone.

| Thread | Does |
|---|---|
| MIDI in (midir's callback) | decodes the FLX4's messages (observed, not proxied — §6.3) |
| Conductor | runs transition plans at beat boundaries every 2 ms; owns the virtual MIDI out port |
| Deck reader | samples rekordbox's live deck state (§4.2) every 5 ms |
| Audio capture (cpal's callback) | captures the FLX4's output for the room and every screen (§4.4) |
| Room | levels and landing from the captured audio, and live music's mood as heard (§9) |
| Runtime (tokio) | the brain (per 500 ms), the request watcher, the tools, the cluster socket, and the music's feed on the bus (§9) |
| Main | the screens: every window, each frame (§8) |

The library is built ahead of the night by commands, not by a thread: `zenj library sync` (taste →
TIDAL → crates) and `zenj library analyse` (rekordbox's analysis → profiles).

## 4. Perception — what ZenJ knows

### 4.1 The library: Spotify for taste, TIDAL for audio

1. **Taste.** John and Yen each request Spotify's privacy export ("Download your data": account data
   and extended streaming history). It holds every liked track, every playlist and every play, with
   track ids. It is their personal data; it is the richest taste signal there is. The Spotify Web API
   fills in what the export lacks: current playlists, and each track's ISRC, duration and album.
2. **Matching.** Each Spotify track's **ISRC** is looked up on TIDAL (`GET /tracks?filter[isrc]=…`,
   up to 20 per call, TIDAL API v2). A match is accepted only when it is unique and the artist, title
   and duration agree; otherwise TIDAL search, under the same check. Unmatched tracks are listed, not
   guessed.
3. **Crates.** Matched tracks go into TIDAL playlists ZenJ owns — *Warm-up*, *Build*, *Peak*,
   *Classics*, *Midnight*, *Liked by both* — which rekordbox shows in its TIDAL tree.
4. **Offline.** No crate can be: AlphaTheta says TIDAL's tracks cannot be played offline in
   rekordbox, and its download button is greyed (BlackWorld, 7.2.20, 2026-12-25). What must play
   with the house's internet down is bought as files.
5. **Analysis.** rekordbox analyses the TIDAL tracks: BPM, key, beat grid, phrases. ZenJ reads that
   analysis from rekordbox's library, read-only, through the `rbox` crate (`master.db` and the ANLZ
   files: `PQTZ` beat grid, `PCOB` cues, phrase tags), matched to its track by ISRC, then TIDAL id.
   A Spotify stream's row names it only by its path (`spotify:track:<id>`), its title and artist
   encrypted or blank (BlackWorld, 2026-12-23), so no row is matched to a track by name: its analysis
   is found by its file, whose path tag names the stream too (`library::streams`), and the id resolved to the library's track — its own Spotify id, or, as rekordbox and the Web API can
   give one recording different ids, the track Spotify gives for rekordbox's id, by ISRC, then
   title and artist — the alias kept so a deck streaming by it is named. rekordbox analyses a stream
   when it is first loaded, once its analysis settings are answered (BPM/grid, key and phrase,
   not asked again).
6. **Studying a playlist.** rekordbox analyses a stream only by streaming it, and Spotify limits how
   much an account streams, so a playlist is studied slowly (`rekordbox::study`, `brain::studying`;
   `zenj_survey {source: spotify, playlist}`). Each song with no analysis is loaded to deck 2, the
   ranking's high-priority songs first, and stays until its phrases and its sound are written, then
   30 s pass before the next and 4 min after every 25 (2 s and 30 s on TIDAL). Nothing is loaded while a deck plays. When
   Spotify refuses (`rekordbox::spotify_log`) nothing is asked for 30 min, then an hour, then two
   hours at a time, the same song each time; six refusals in a row end the study. Asked again it goes on where
   it was: the ids rekordbox streams a playlist's songs by are kept in `streams.json` beside the
   library. A playlist can hold two mixes of a song, so a song's row is the one of its very title
   where there is one, and another mix only where there is none (`deck::mixes`); a song kept under
   the stream of another row is studied again.
   Songs in no playlist are studied by their ids (`zenj_survey {source: spotify, songs}`): with
   Spotify's root chosen, the field beside the list's title searches Spotify itself (BlackWorld,
   7.2.20, 2026-12-24), so each is searched for by its artists and title, then by its first artist
   and bare title, and the result whose path has its very id is clicked, checked in memory and
   loaded (`scenario::search`). No other result is taken: it is another recording. A song the
   search does not bring is named and passed over.
7. **A playlist mirrored on TIDAL** (`rekordbox::mirror`, `brain::mirroring`;
   `zenj_survey {source: tidal, mirror}`), so the night has a second service. rekordbox does it all,
   so no TIDAL login of ZenJ's is needed: a TIDAL playlist is made with the `+` beside `Playlists` in
   its tree, a search is typed into the field over `Search Tracks`, and the row chosen is added by
   Track → Add To Playlist → Tidal → the playlist (`screen::drive::menu`; BlackWorld, 7.2.20,
   2026-12-25). The songs are Spotify's rows of the playlist, whose titles name their versions, with
   the lengths studied of them; as last read into the inventory where the playlist's place in the tree
   is not found, as none of Spotify's is in rekordbox 7.3.0 (BlackWorld, 2026-12-31). Each is searched for as an extended cut, then as titled, then by its
   bare title, and `library::versions` chooses among the results, by the title, the artist, the
   length and the tempo rekordbox's list shows: **a longer cut of the same mix** when there is one,
   20 s longer or more, at the same tempo and under 12 min; else the same recording, within 3 s;
   else the same mix within 30 s, said to be only the nearest. Another remix, a live take, a cover,
   an instrumental or a mixed album's stretch is never taken for a song that is none, nor a remake or
   remix another artist leads, nor a remix for the song it was made of, though as long; what a song was mirrored as by an older rule is looked for again. It is gentle —
   6 s after each song, 30 s after every 40, nothing while a deck plays, and when TIDAL answers nothing
   ("Network Error") nothing for 10 min, then longer each time — and what each song became
   is kept in `mirror.json` beside the library, so asked again it goes on where it was, save for the `songs` it names, which are matched afresh — or, for one TIDAL lacks or has wrong, taken as the track its `instead` names (`versions::asked_for`), which then stands. At the end
   the playlist is read back, and what is not in it is added once more.
   TIDAL may list no playlists in rekordbox, and grey its menu, while its search and its songs are as
   ever (BlackWorld, 2026-12-25: `Playlists` empty, a refresh a "Network Error"), and rekordbox 7.3.0's
   tree is not found in its memory, so its rows are not read (2026-12-31). The songs are matched
   and analysed all the same then, each chosen in its search, and added by the mirroring that finds
   the playlist showing.
   TIDAL's copies have analyses of their own — a longer cut has other phrases, and the same recording
   begins some milliseconds off in another service's file — so the mirrored playlist is studied as
   Spotify's is (`zenj_survey {source: tidal, playlist}`). Most of that is done as it is mirrored: each
   track added is sent to a deck, the two in turn, where rekordbox analyses it while the next songs are
   looked for — it greys a track's menu while it does, so the next is added once it has ended; the study
   after takes those that were not done in time.

8. **Played from TIDAL** (`library::stand_ins`, `brain::serving`; `zenj_hands` with `source`, or
   `rekordbox.source`). Each song is played as the track it was mirrored as: that one's title, artists
   and length, and rekordbox's analysis of it. It is found to load by TIDAL's own search, by the words
   and the id it was mirrored with, so the night does not hang on TIDAL listing its playlists. It keeps
   its own id, so its rank, its card and whose it
   is stand; when it is sung is taken from the words only where the two are as long. A song with no
   stand-in, or none analysed, is not played from there, and TIDAL is not played from with fewer than
   40 songs ready. The service can change while the night runs: a track on a deck stays as it is there,
   a next the other service cannot play is chosen again, and what has played stays played.

**Without TIDAL, the library is Spotify's alone** (`library::sync::build`): a sync run while ZenJ is not
signed in to TIDAL skips the matching, and each track is the Spotify track — its id the ISRC, else
`spotify:<id>`; its tempo and key waiting for rekordbox's analysis of the stream. When the decks play
from Spotify (`rekordbox.source`), the crates are private Spotify playlists of the first
signed-in person's (`library::spotify_crates`), found by name or made, their items set to exactly the
tracks filed in each — so rekordbox's Spotify source lists them to be analysed — and a deck holding a
Spotify stream names it by its id or alias (`spotify:track:<id>`, §4.2). Only analysed tracks are
chosen for the night (`Library::playable`), so a Spotify crate is analysed in rekordbox before the
night as a TIDAL one is.

**The night's ranked songs are filed without a sync** (`zenj library ranked`, `library::ranked`): a sync
files what people like most, asks Spotify for every track and rewrites the crates, and a song ranked
for the night need be on nobody's list. With the playlist open in rekordbox, each ranked song with an
id and an analysis is a track of the library: named as rekordbox lists it, which is what a load looks
for, its grid, phrases and cues the analysis's, its energy its card's, tagged with its stage's names and
liked by those `songs.yaml` says it is for. ZenJ reads the library at its start, so it is restarted
after.

TIDAL is driven through its official API v2 (`openapi.tidal.com/v2`, JSON:API, user login with
OAuth; scopes `playlists.read`, `playlists.write`, `search.read`, `collection.read`). There is no
maintained Rust client, so `zenj` has its own small one, written against TIDAL's published OpenAPI
description. **What is verified and what is not** (2026-11-08): reading user playlists has been
public since August 2024; adding items is reported working by users since 2025
(`POST /playlists/{id}/relationships/items`); removing and reordering items, the ISRC filter's exact
form, the login flows offered (authorization code with PKCE; device code is unconfirmed) and the
rate limits could not be read from TIDAL's reference, which renders only in a browser. Spike 1
settles them against the live API. Responses page at 20 items (`links.next`).

Spotify is read in **development mode** (rules of 2026-02-11/03-09): the app owner needs Premium,
at most five users (two are needed), and playlist contents come from `GET /playlists/{id}/items`
— the old `/tracks` paths are gone — and only for playlists the user owns or collaborates on, which
*ZenJ Requests* is. `external_ids` (the ISRC) stays on track objects. Polling compares each
playlist's `snapshot_id` and fetches items only when it changed. The privacy export is one JSON
record per play (`ts`, `spotify_track_uri`, `ms_played`, `skipped`, …); `spotify_track_uri` can be
null and such records are skipped.

The OAuth client in the repository is the gateway's Google sign-in (`web/src/auth/oidc.rs`: PKCE,
no refresh, no device flow). `zenj` has its own small client for both services: authorization code
with PKCE through a loopback redirect on BlackWorld, refresh tokens kept in its data folder.

### 4.2 Live deck state

rekordbox publishes no deck state; its Ableton Link only receives. ZenJ reads it from rekordbox's
memory, as `rkbx_link` does: for each deck the loaded track, BPM, play state, beat and bar position,
phrase, and which deck is on air. Upstream `rkbx_link` ships offsets for 7.2.2 and sells updates;
an unofficial fork (`BA-24/rkbx_link`, 2026-11-02) publishes Windows offsets for **7.2.19**, checked
on decks 1–2 for beat, BPM and master across restarts, with track titles still empty and decks 3–4
extrapolated. Upstream issue #63 reports wrong phrase data for local files on 7.2.19. `zenj` has its
own reader, starting from those offsets and the fork's offset-finding method, and reads the loaded
track's audio file path. In 7.2.19, `browse::LoadedContentsManager` (the global at `05F53DA8`) holds
each deck's `db::RowDataTrack` (deck 1 at `+8`, deck 2 at `+10`), whose `+68` is the audio file's
path (2026-12-02, `zenj offsets map` with tracks loaded). The analysis path the fork's chain once
reached at `+3F0` is no longer there.

**Any track rekordbox holds is known** (`deck::Known`, built 2026-12-01). The audio file names the
track: `master.db`'s row for that path gives its analysis file, and ZenJ's library first (§4.1),
for what it alone knows of a track, then rekordbox's whole
collection (`rekordbox::collection`) — the grid, phrases and cues read from the analysis files under
`share`, the title, artist and key from `master.db`'s row, which a thread of its own decrypts and
reads every five minutes. So a person loading their own music is read like ZenJ's crates.

**rekordbox says what each deck does** (`deck::lamps`, built 2026-12-02). The ZenJ port is a
loopback (§6.1), so what rekordbox sends out of "ZenJ", the lamps and meters it lights on a
controller, arrives in `zenj` on "ZenJ send". The mapping file's output columns name each one, and
`zenj` decodes by that same file: whether a deck plays (`PlayingState`), whether its loop is active
(`GetLoopActive`), master, sync, cue, quantize, slip, reverse, key lock and key sync, headphone cue,
the deck's beat FX, which hot cues are set, track loaded (`LoadedIndicator`), near its end
(`EndWarningIndicator`), on air (`OnAirIndicator`), and the channel's level (`ChannelLevel`). These
are rekordbox's own word, so the deck reader takes them as said: playing, the loop and the master
come from here and are no longer worked out from the position or read from memory. The block's
master chain is kept as the offsets format has it, and is not read. Memory gives what rekordbox does
not send over MIDI: the tempo, the position and the loaded track.

**Ableton Link gives the beat without memory** (`link`, built 2026-12-02). rekordbox can publish
its tempo and beat to a Link session. `zenj` joins the session as a listener only, sending no
discovery of its own so it never moves the session's tempo. It hears every peer on Link's multicast
group (224.76.78.75:20808) with the port shared with rekordbox, takes the session's timeline (tempo,
beat origin, time origin) from the newest peer, and measures the session's clock against its own by
Link's own method: ping a peer's measurement endpoint, and take the median offset of a hundred pongs,
again every 30 s. The beat at any instant is then the timeline at our time plus that offset. Messages
and the measurement follow Link's own source (`Ableton/link`, `discovery/v1/Messages.hpp`,
`link/v1/Messages.hpp`, `link/Measurement.hpp`). `zenj link` prints the session each second. Whether
rekordbox publishes its own decks' tempo and phase, or only follows a session, is what that prints
on BlackWorld with rekordbox's LINK on. Pro DJ Link does not help here: rekordbox in Performance mode
sends only mixer-style status on it, with no deck state (Deep Symmetry, *DJ Link Ecosystem
Analysis*).

**A loop's length is heard from the position** (`deck::state`): while rekordbox's loop lamp is lit,
the jump back the position makes each time round is the loop's length, and the loop is timed from
the lamp. A jump back with the lamp out is a cue, never a loop. `zenj_now` says each deck's
position, the track's length and its loop; `zenj browse` says each deck's position after every step,
read through the deck reader's own chains, so a loop shows there as the position coming back.

**The mixer is heard from the FLX4** (`mixer`): every message it sends, observed beside rekordbox,
leaves each knob and fader where the hand left it and the buttons held; from them how much of each
deck the room hears. A control not touched since ZenJ started is not known, and a fader not known is
taken as up.

**What plays goes on the bus** (`lights::decks`, `bus::music_answer`): each deck's track, tempo,
key, time, bar and phrase, whether it plays, loops or is on air and its air, and what is next — the
track cued on a deck not on air, else ZenJ's own next — answered with the music's feed on
`dj/song`, which the house's lights (`docs/house_lights.md` §6.9) and the decks' terminal (§5 there)
read.

**The offsets follow the code that uses them** (`rekordbox::binary`, built 2026-12-01). Each chain
starts from a global — a static pointer in rekordbox's executable — and the release is read from the
executable (its version resource): the newest release in the folder `rekordbox.programs` names, each
in a folder of its own (`rekordbox::installed`), so an update needs no change to the config. A release with its
own block in `offsets/rekordbox.txt` reads that block. A block carries `#sig` lines: byte signatures
of the instructions that load each global, written by `zenj offsets sign` from a release that reads,
with every address, 32-bit struct offset, constant and branch offset left open and grown an
instruction at a time until each matches one place in the code. A release with no block of its own
takes the newest signed block's chains with each global moved to where its signatures find it, and
logs the block so it can be kept; a global no signature finds leaves the reader refusing to start,
naming it. What moves is the globals; the field offsets after them are the newest block's, and the
reader's validation (below) is what says whether they still hold. Two tools show what the offsets
are: `zenj offsets explain` disassembles the code reaching each global, and `zenj offsets map` walks
each chain in the running process naming every object it passes by its MSVC run-time type
information, and lays the first deck's objects out field by field — the objects they point to by
class, strings, values that read as a tempo.

**rekordbox takes its updates until the freeze, and is held from then.** An update moves the memory
layout, so after each one the reader's globals are found again by their signatures, and fields that
moved are found again with `explain` and `map` and the offset-finding method above. From 2026-12-20 the version that was rehearsed on is held, with rekordbox's
update check off, so nothing moves under the reader before the night. The reader validates what it
reads every sample (a BPM in range, a position no more than a minute before the track) and
reports itself `blind` rather than guess. While the reader is blind ZenJ mixes nothing and the deck
on air plays on; it mixes again once the reader sees (§7.2). A deck holding
a track neither library knows is no reason to disbelieve the rest: it is a deck loaded with something
unnamed, and a stopped deck reading a tempo of 0 is one rekordbox has not analysed yet — what a
Spotify stream just loaded shows (BlackWorld, 2026-12-03). A stream is named by its path,
`spotify:track:<id>`, through the library's Spotify ids and aliases; a file by its analysis file.

**What each deck holds, as rekordbox shows it** (`deck::players`): every deck is a
`djplay::UiPlayer`, found on the heap by its class's vtable — the class named in the executable's
run-time type information (`rekordbox::binary::classes`), so found by name in any release — whose
+4D0 points at a `djplay::SongInfo`: the song's title (+10), artist (+18), album (+20), tempo
(+28), artwork URL (+30) and path (+38), each text a pointer to its UTF-8 (BlackWorld, 7.2.19).
Each deck's `rbxfrm::DjPlayerState`, found the same way and matched to its player by its link back
into it (+30), says whether it plays (+10, 0 or 1) and where, in samples (+14) — read directly,
over rekordbox's play lamp. A thread of its own reads them every 20 ms; each song is matched to its
deck by its path,
the one the deck's chain reads. A deck whose path ZenJ's library does not name is named by its
song's title and artist, since rekordbox's own row of a stream keeps both sealed (`$A7:v1:…`), which
is read as no name; it is the library's track of that title only when the two are as long, within
3 s, so an extended mix is never taken for its radio edit (`deck::known`). What is read is checked: a player that is no longer a `UiPlayer` sends the
thread back to the heap, a song that is not a `SongInfo` is no song.

### 4.3 Track profiles

Computed ahead of time, never live, for every track in the crates:

- from rekordbox's analysis: BPM, key (as Camelot), beat grid, phrase map (intro, up, chorus, down,
  outro);
- from the audio: an energy curve over the track, and a "sounds like" embedding from an audio model
  run offline on BlackWorld (§10);
- from Zen: what it knows of the song — a singalong, a classic, a slow burner, the year, the scene.
  This is written once per track and kept, so it is a lookup at decision time, not a model call.

### 4.4 The room

The FLX4's output is captured from the system (WASAPI loopback of the FLX4 render device), giving
loudness and spectral energy over the last minutes. The FLX4 has no ASIO driver on Windows: it is
class compliant and rekordbox drives it through WASAPI (`DDJ-FLX4 WASAPI: MASTER` and `PHONES`),
which is also how Pioneer's own streaming guide captures it in OBS — so loopback has a device to
capture. If it captures nothing in practice, the fallback is physical: the FLX4's master out into a
USB audio input (spike 2). **What is captured is a second copy of the
master** (2026-12-31): rekordbox opens the FLX4 in Windows' exclusive mode, so nothing else hears it
while rekordbox is open, and a ZenJ that had it first loses it. rekordbox's *PC MASTER OUT*
(Preferences, Audio) plays the master on an output of the PC's own as well, chosen under *Master
Output*, and `audio_device` names that one: the optical socket, `Digital Output (Realtek USB2.0 Audio)`,
which has nothing plugged into it. It is left unmuted and at full level. The monitor's output was tried
first, muted so as not to be heard, and a set was recorded as silence. The FLX4's own path is as it was. The other sounds of that PC are on the copy too, so
they are off for a set. The capture is kept (`capture::keep`): a device that is refused, as it was to
a ZenJ begun again beside an open rekordbox on 28 December 2026, is tried every five seconds, and one
that breaks off is opened again.

**The set is recorded** (`room::tape`, `room::mix`; John and Yen, 2026-12-31), for the memory of it:
the same capture, its first two channels as they are, written while the house is the set's — from its
start to its stop, a rehearsal's too — to `mixes/mix <date> <time>.flac` in ZenJ's data folder. FLAC
loses nothing; at 16 bits it is about half a GB an hour, so 14:00 to 03:00 is some 6 GB. One set is one
file, pauses and all; a ZenJ begun again in the middle of one goes on in a second. The file is made
safe on the disk every twenty seconds and plays to there if its writer is killed. Its start, its end
and a recording that stays silent for five minutes are events. It holds what the master plays, ZenJ's
own voice with it, and nothing of the room. It is the house's own: John and Yen
take it from the page (§14.1), nobody else can, and it is not cut into its songs.

**The set is heard live** (`room::air`; John, 2026-12-31): the same capture made into MP3 at
192 kbit/s, from the set's start to its stop, on a thread and a queue apart from the recorder's, so
neither can hold up the other. `GET /api/listen` sends it on to whoever is let in, a hundred at most
(some 20 Mbit/s out of the house). A listener is given the last four seconds at once, so theirs runs
that far and a little more behind the house.

Requests are a signal too: their rate, and who is making them. A "more energy" / "chill" pair of
pads (on the FLX4 in a spare pad mode, or on the phones through the Zen chat) gives the room a
direct voice. A camera is not in scope for New Year's Eve.

### 4.5 The conversation, the clock, and the hands

- **Conversation**: the Zen chat and Discord. "More energy", "something for Yen's mum", "save that
  one for midnight" — each becomes a change to the set plan or the shortlist (§5).
- **Requests**: the collaborative Spotify playlist *ZenJ Requests*, which John and Yen add to from
  the Spotify app. ZenJ reads it every few seconds through the Web API.
- **Clock**: time to midnight and time into the set.
- **Hands**: every message the FLX4 sends, observed (§6.3). From it ZenJ knows whether a person is
  DJing and where every physical control sits.

## 5. The brain

### 5.1 The set plan — minutes to hours

An **energy curve** over the night, from the start time to the end, with fixed points:

- **Midnight.** The midnight track and its drop are chosen ahead (Zen proposes, John confirms). If
  its drop — the chorus out of its longest break, 16 bars or more past its first chorus with a down
  phrase in it, else its first chorus — is found, and it starts at most 64 bars before it: coming in
  *n* bars before its drop it must start at 00:00:00 − *n* bars at its tempo, so the plan works backwards:
  the track before it must reach its outro then, and so on for the last four or five tracks. From
  23:40 the run-in is locked and only a person can change it. If no one has chosen the midnight
  track by the lock, the brain chooses it then: of the unplayed tracks with a chorus to drop on
  whose song has not played under another id — and, unless the night walks a ranking, whose tempo
  and key mix with the one playing (a ranking's stages lie apart in tempo, and the run-in sweeps
  across) — the biggest anthem at the trance end when the night walks a ranking (§5.2 — the most
  published NYE sets, rank 240 or above), then the one nearest midnight's energy. It is next once
  the playing track lasts to its start and an outro's 30 s past it, or once another could not come
  between: once the playing track cannot be left a minute before that start. Until then the
  shortlist leaves out any track that would end inside that minute either side of its start, too late to leave another a minute on air and too soon to hand over to it
  itself, so the run-in never strands it.
  **The leg that lands the drop** (`brain::landing`) is timed as a DJ times a countdown. The
  handover starts on a phrase of the playing track, never past its end; the midnight track runs
  straight from a bar of its own (sought there, `Move::Seek`) to its drop, with no entry loop to
  hold it back. When blended the blend ends on the drop; out of a track that is over before then it
  ends sooner, over at most 64 beats, and the midnight track's own build leads to its drop. Either
  way the drop comes in alone and with its bass. A blend that ends on the drop is taken before one
  that does not; unblended, a run of 8 to 64 bars, the build heard and little but it, before others.
  The beats from now to the drop rarely fill the seconds to midnight at the playing tempo, so
  the playing track is nudged by a ride of at most 2% — and no more than it can ride before the
  handover — to the tempo at which they do; of the phrases and entry bars that could carry the drop,
  the one landing it with the least nudge is taken, or, when none can, the one missing by least,
  and the plan says so. The leg is timed again every 45 s until 96 beats before its handover, as a DJ
  goes on trimming to the clock: a tempo or a beat read a little off when it was planned adds up over
  the minutes (1.5 to 2 s in a rehearsal on the decks). At midnight the events say how far off it the
  drop landed. With no phrase of the playing track left to start on, the plan is the
  pair's own and says the drop cannot land.
- **The day.** Until the doors, 20:00, the night is in the background (`ambience` in `zenj.yaml`), by
  the stereo's volume and not by the decks': each incoming comes in at the `level` of the hour its
  blend starts in, which is 1.0 by day too. At 0.4 the second song of a set was all but silent after
  the first, which starts with its fader up, and the room was to be more than twice as loud at once at
  the doors (2026-12-30). It walks the ranking as the party does, from the first R&B to
  the last hip hop at the doors (`Shape::doors`), Zen asked for every pick, and its songs play to
  their outros. The ambience's tags say what a night with no ranking plays then. A song first heard
  before the doors, laid into the outro of the one before it, is held to the day's rules though most of
  it plays after (`Night::laid_in_outro`).
- **No start.** The night has no time it begins at. When nothing has played, or no song has come on
  air for 30 minutes (`night::LONG_STOP`), the night's place in the ranking is the clock's
  (`pace::due`): the first song up to 14:00, the end of the hip hop at 20:00, midnight's rank at
  midnight, and home by 3:00, evenly between. So music begun early, late or again after a long stop
  goes on from the hour it is. Begun in the morning, the R&B and hip hop last until the evening at a
  song every four minutes, the pop after them, and house or later only when nothing else is left, and a song heard 12 hours before may be played again, or 8 in the last hour, so that the night has its R&B to end in
  (`night::FORGOTTEN`).
- **How long a song stays** (`brain/stay.rs`): two minutes at the least and three and a half as a
  rule at the night's height; half as long again where the curve is at 0.5 or under, and evenly
  between up to 0.7. So an extended mix plays most of itself early and late in the night.
- **Ballads** (`ascent/ballads.rs`). A song `songs.yaml` gives the flavour `ballad` is no R&B,
  whatever its stage: it is never cut quickly, and it never says where the night is. One is offered
  only before the doors and in the last hour, once seven other songs have played since the last,
  about each half hour; it must ride at the tempo until ten have. At any other time one is out,
  unless somebody asks for it.
- **The end.** Over a track that lasts to `end` (03:00) no next is chosen; that last track rings out (`Command::Last`) and
  the watchdog lets it.
- **Moments** John or Yen ask for ("Yen's song at 22:30").
- **Zen's last words.** *"It is time for the end of time"*, Zen's line from Battle Cities' Phase 20
  (`battle-cities/docs/gameplay/the-end.md`), spoken over the midnight track's build so it ends
  a few seconds before midnight, two bars before the drop. The drop that follows is midnight, the
  room's hit and the game's eruption, all at once. The line is Zen's own
  recorded voice from Battle Cities (`assets/narrative/zen-message-*.mp3`), loaded as a sampler
  clip in its own slot. Because the run-in is locked from 23:40, the beat it must start on is known:
  the drop's beat less two bars, less the clip's length in beats at the track's tempo. The conductor fires the slot on that exact beat of the playing deck. It plays through the
  decks, so the room hears it and the players' stream carries it in time with everything else.

A **budget** keeps the night balanced: John's taste, Yen's, both, requests, and genre spread, each
with a share. Zen redraws the curve and the budget when the conversation or the room says so.

### 5.2 The next track — every few minutes, always one ahead

The main decision, split so that hard rules can never pick a clash and Zen supplies the taste:

1. **Shortlist (deterministic, milliseconds).** Every candidate in the crates is scored on:
   tempo fit (within ±6%, or half/double), key fit (same or adjacent on the Camelot wheel), distance
   from the curve's target energy at the moment it will play, not played tonight, no same artist
   within N tracks, request priority, taste weight (liked by both above one), and similarity to what
   is landing well now. Hard rules leave a candidate out: an energy step over 0.2 from the playing
   track; while the night follows its curve, one over 0.25 off the target and farther from it than the
   playing track; while the curve falls, any rise over 0.02 (0.12 walking a ranking, whose neighbours differ
   by a tenth and whose ranks bring the night down), or a fall below the curve's target by more than
   0.1; before the doors, anything not tagged as the ambience asks; a song already played tonight
   under another id (another file of it, or another mix); and, walking a ranking up to midnight, any
   mix of the song that would be the midnight track, unless it was asked for. A track that leads nowhere — fewer than
   three others could follow it on a blend — is left out while one that leads on is offered, unless
   it was asked for. The music never stops: when the rules leave nothing (or, walking a ranking,
   nothing that blends and leads on), the ones that keep the mix smooth give way — a step too far in tempo or
   key is cut in, and a track may lie under the falling curve. The top eight, with their scores, go
   to Zen.
   A candidate that a special way of mixing would bring in (§5.3) is worth up to 0.08 more
   (`shortlist::W_TRICK`), enough to choose between two that fit alike, and the question says so beside
   it, or the ordinary one that suits the pair best: "ZenJ would mix it by drums in".
2. **Zen chooses.** It reads the shortlist with what only it has — the conversation, the moment, the
   note on a request, who has not heard one of theirs in a while — and picks one of it. It says why in
   one line for John, and one line for the room. The reason goes into the journal; the room's line
   goes on the screens. A line that counts down more than ten minutes before midnight, or greets the
   year before it, is not shown (`brain::hour`): the screens then name the song. So it is for
   a line that names the song kept for midnight before that plays, for one that names
   an artist who is not on the song or another version than the one loaded, and for one that says
   somebody asked for a song nobody did (`brain::credits`). The version loaded may not be the one the
   ranking names, as on TIDAL; the question then says on its line which one plays.

The next track is decided as soon as the current one is on air, so a slow or failed model call is
never felt. If Zen does not answer within 45 s (`zen::PICK`; it answers in some fifteen, and a model still
loading holds the question for minutes; a turn refused as no member is ready, or that finds the
gateway restarting, is asked again for 20 s at most),
when the next is late (§7.3), or when it answers out of form, the shortlist's top entry is taken and the reason says why.

**The night's ranking — *NYE Ascent*** (`zenj::ascent`, the knowledge base `zenj/kb/nye`, named by
`kb` in `zenj.yaml`). From the doors the party walks one ranked list of 467 songs, #1 the coolest
R&B to #467 the hardest trance (`ranking.md`), each rank with a card of facts (`cards/NNN-*.md`:
tempo, key, energy, voice, the published NYE sets that played it and what they played beside it)
and the craft of choosing among them (`craft.md`). A library track is found in it by its Spotify
id where `songs.yaml` names the track a song is played as — which is how a substitute for a song
Spotify does not have stands at that song's rank — else by its first artist and exact title, else by
its title as services dress it (`ascent::ranking`), so two mixes of a song keep their own ranks and
one recording from any service is one rank.

- **What people want of it is one file, `songs.yaml`** (`ascent::songs`), a line per song, edited by
  hand: whose it is (`for`), its `priority`, its tempo, key, energy and voice, and notes for Zen.
  `zenj ascent` (`ascent::place`) works it into the ranking and the cards: a song with a `stage` is
  placed there, the stage's added songs spread evenly through it by energy so that one is always
  near the pace; every rank after it moves; and each song's card says what the file does. A `stage`
  on a song the ranking holds of itself moves it there with its researched card, which is how one
  ranked in the wrong part of the night is put right: *Insomnia*, played in 18 published NYE sets,
  stood in the R&B, and *Get Ur Freak On* was the last of the trance. Running
  it twice changes nothing, a song deleted from the file leaves the ranking if the file placed it,
  and a test fails while the checked-in ranking is not what the file makes.
- **What is measured of every ranked song is in `studied.json`** (`ascent::studied`), which ZenJ
  writes and no one edits: its Spotify id and length, its `analysis` and its `vocals`. A song given
  another recording in `songs.yaml` (an `id` whose track is of another length) lets go of what was
  known of the last one, and is studied afresh.
  - The `analysis` (`ascent::measured`) is rekordbox's: the tempo and its range over the grid, the
    key, the first and last beats, the mood, the phrases, the cues, the beat its voice or melody comes
    in on, and the three bands and the held mids bar by bar. `zenj library studied`, run where
    rekordbox is, takes in every ranked song it has analysed — the study of a playlist (§4.1) is what
    makes them: the key from the stream's library row, the rest from its analysis files, which hold no
    key. The `key` of `songs.yaml` stays the published one, and the two can differ (*Voices In My
    Head*: 10B published, 7A heard — D major and D minor). `zenj library measured <spotify id>` prints
    one stream's.
  - The `vocals` say when a song is sung, in milliseconds: the stretches, when each line begins, and
    each time the line it comes back to most is sung. They come from timed words
    (`zenj library lyrics <person> <playlist>`, `lyrics`), found in LRCLIB, a free database anyone may
    search without an account, one song every couple of seconds. An entry is taken only when its length
    is within 3 s of our track's, since another edit's times are wrong; as a search answers with twenty
    entries at most, ours is asked for by its length first (`lyrics::lrclib`); a song with none of its length
    says so in `words`. `zenj library lyrics-found <file>` does it without asking Spotify anything, for
    the songs `songs.yaml` gives a track by its id, reading the tracks from a file of what
    `zenj library search` printed.
    An entry of our length can still hold a shorter edit's times — people file the radio edit's words
    under the extended mix — so **the voice rekordbox heard judges them** (`ascent::agree`): where at
    least 8 s of voice was heard and under 70% of the words' time is in it, the words are in doubt,
    the song is asked for again, and another entry is taken when the voice bears it out better.
    `zenj library lyrics-carried <earlier studied.json>` gives a mix the words of the edit it was
    before (`lyrics::carry`): each bar of the edit is found in the mix by its four bands, in order but
    for the cuts, and each line keeps its place in its bar; it is kept only where the voice heard in
    the mix bears it out (70% of the words in it, 40% of the time either tells of told by both, and
    better than what the song has). `zenj library lyrics-taken <id> <entry>` takes an entry a search
    does not find as the song's own — a mashup has the words of the song it is made of — with its times,
    with them moved by `--shift-ms`, or its words alone (`--untimed`). A shift found by laying an
    entry's lines on the voice heard counts only where other songs' lines do not lie on it as well:
    over a song sung nearly throughout, any do. `zenj library lyrics-words <id> <file>` takes the words
    of a song LRCLIB has none of from a file. A song that is analysed keeps the id rekordbox streams it by when
    its words are sought. **The words themselves are never in the repository**: they are their writers',
    and stay in `lyrics.json` in ZenJ's data folder.
  - The `listed_bpm` is the tempo rekordbox's list of the playlist shows, which a Spotify song has
    before it is ever loaded; `zenj library studied` reads it from the playlist open in rekordbox
    (`deck::listed`). It serves until the song is analysed. Spotify gives rekordbox another id than
    its Web API for some recordings, so a song whose id no row has takes the id of the row of its
    name (`ascent::listing`): that is the one its analysis is kept under. Of a song ranked in two
    mixes, each takes the row that names it, and a row naming neither goes to the one without.
    `zenj library unlisted <person>` asks Spotify of each song the list does not show whether it
    plays where they are, and `zenj library search <person> <words>…` what it has instead.
  - The `analysis` says when a voice is in front too (`sung`, from `PVDI`, §5.4). It is heard in the
    very audio the decks play, so the cards say it before the timed words, which serve while a song
    is not analysed. rekordbox misses a voice that is sampled or put through a machine, so where less
    than 70% of the words' time was heard, the card has the song sung whenever either says so: silence
    said wrongly lets two voices meet. `zenj library voices` compares the two (`ascent::agree`) and
    names the songs they disagree on — 87 of 332 on 2026-12-24.
  - Its phrases are counted from the first downbeat, as every beat of ZenJ's is; rekordbox counts them
    from its grid's first beat, which is a pickup of one to three beats before it in 137 of the 443
    (`rekordbox::anlz::Anlz::pickup`).
  - `zenj ascent` puts it on the cards, where Zen reads it (`ascent::heard`): the tempo and key
    measured, else the ones published, whether the song is sung, and a line saying when — `Voice: comes in at 0:12,
    ends at 3:04; silent 1:30–2:05.`
- **High priority is for the songs both hosts chose**: of the 149 on Yen's playlist, the 55 that are
  also on John's own. The rest are in the ranking with no lean.
- **A song is taken out of the set by `priority: never`** in `songs.yaml`: it is never offered, for a
  mix or for midnight, and keeps its place in the ranking, so no other song's rank or card moves.
- **A great mix comes before a high priority.** The lean (`shortlist::W_WANTED`, 0.24) is worth less
  than a tempo that rides or a key that matches (`W_TEMPO` and `W_KEY`, 0.25 each), and under a
  request (0.35); the pace (`W_PACE`, 0.60) is over them all. So between songs that mix alike the
  shared favourite is taken, and it is passed over for a song that mixes well where it does not. It
  counts in the afternoon too. The question marks it "Yen's song, high priority", and the craft guide
  says the same. In a simulated party the shared songs are twice the share of what plays through
  the R&B and hip hop, where most of them are, as of the ranking there (`tests/ascent.rs`).
- **An anthem leads its neighbours** (`shortlist::W_KNOWN`, 0.18). How many published NYE sets played
  a song is how well a room knows it: six or more are worth six ranks of the pace, fewer their share.
  It and the high priority do not add up — the greater counts — so a great mix still comes before
  both. Each line of the shortlist says the count, and the craft guide has Zen take the song the room
  knows among those within ten places of the pace, and never pass one over for the way ZenJ would mix
  it. On a simulated night of 2026-12-27 Zen, told neither, took the smallest step each time: past
  *Levels*, *Titanium* and *We Found Love*, and past *Adagio For Strings* four minutes into the year because its
  mix was a double drop. Told both, it played 53 songs of 141 that three or more of those sets did,
  where it had played 26 of 134. A song with no count is not said to be little known: the sets are mostly
  dance ones, and that night Zen passed over *Sandstorm* for having none, so the craft guide has it go by what it
  knows of the song.
- **The question says each candidate's sound**: its energy and whether it is sung, as its card has
  them; a card that does not say gets `vocal` from the studied timings when the song is sung for 45 s
  or more (`ranking::VOCAL_MS`). Zen alternates vocal and instrumental on what it reads there.
- **The pace** (`ascent::pace`): a track is taken to last three minutes, since one that beat-mixes
  with the next is left early (§5.3), and only unplayed ranks count.
  Its goals are places in the ranking's own stages (`ascent::shape`), so added songs move the ranks
  and not the night: until midnight it walks 46% of the way into the trance (#405); from midnight to
  1:00 it holds from 36.5% into the trance to the top (#394–#467), a song under that being off the
  pace however near; from 1:00 it walks back to the
  middle of the R&B (#31) by 3:00, so the night closes on the music it opened with. A day that
  has walked past its last song before the doors holds there until 20:00: it is not sent back for the
  few it passed over. What is left is spread over the time left, giving the rank the
  next should be near (*want*).
- **The shortlist walks it.** While the night walks its ranking, a track the ranking does not hold is
  out (`Out::Unranked`), and the pace's fit — 1 at the want, 0 twenty ranks off, −1 from forty, so that
  no song is taken from far along the night for how well it mixes, save one asked for — takes
  the energy term's place at twice its weight. The ranking's stages lie at their own tempos and
  keys (R&B near 95 BPM, trance near 134), so the tempo and key rules are lifted then: a step too far
  to blend is swept in (§5.3) and scored down, the more the further it is (`shortlist::tempo_fit`: 0 at
  6%, −1 at 24%), never ruled out, or the walk would stall at the
  first stage it crossed. **The energy moves by small steps**: one over 0.05 from the playing track
  costs, up to 0.20 at 0.2 (`shortlist::W_STEP`), unless it goes back to the energy of this part of
  the night — the middle one of the songs within twenty ranks of the want — or one loud song would
  carry the night off with it. On the measured songs a simulated night has at most 20 steps over 0.12
  in 140, the ones into and out of a change of colour among them (11 without one, where the pace alone took 18), and 5 to 9 over 8% in tempo, one or two of them, late in the
  R&B where few songs are left, over 16% (`tests/measured.rs`, over nights begun minutes apart).
  A leap is taken once: after a track that came in on one, the shortlist
  keeps only what can be blended and lies within the pace's twenty ranks, while anything does, then
  what can be blended within forty — a step that blends is no reason to leave the walk. And where no
  song leads on (three that could follow it on a blend), a leap to one that none could follow, which
  is two leaps running, is offered after all the others while one of them can be followed
  (`shortlist::TWICE`).
- **A change of colour** (`ascent::spice`). A night that is all house, then all trance, tires a room
  however well each song follows the last, so the walk is broken now and then by another kind of music.
  Every song is of a colour: V-pop (`flavour: v-pop` in `songs.yaml`), R&B and hip hop, pop, or club.
  Once three of one colour have played, a song of another is welcome, 0.6 of all it can be, then 0.8,
  then 1.0 as the run goes on (0.3 less for the colour the last change was), and on the shortlist
  that stands in for the pace's fit and adds `shortlist::W_SPICE`. It must ride at the tempo, drive a
  floor (energy 0.6 or more, and within 0.15 of the songs about the pace, or none of them could follow it) and lie more than twenty ranks off, else it is only the next step; club music is
  never a change. The night does not move with it: it **stands** where it was (`spice::stands`), and
  the next song goes on from there, while two such songs in a row are the night gone elsewhere. None is
  welcome within 15 minutes of midnight, nor in the last 45 of the night, which walks home. The question marks each change on the shortlist and says when one
  is due and what the last three or more were; the last eight songs are said, so Zen sees the run. The songs for it are
  R&B, pop and Vietnamese ones at a house tempo, so that they ride. Over a simulated night on the
  measured songs no more than seven club songs follow one another outside the forty minutes about midnight
  (`tests/ascent.rs`).
- **Zen is asked over the knowledge base** (`ascent::question`, `ascent::pick`). The question is
  the scene — the clock, the pace's sentence, the tracks played, the room's last lines, every
  promise due, the playing track — and the shortlist, each candidate with its rank, its tempo and
  key fit to the playing track and any promise it keeps. The request pins the cards it needs as
  `knowledge_base` (twelve neighbours of the want, the history's and the promises', the ranking,
  the craft, the playing track's, then the candidates'), and locks the answer to one form with a
  `response_format` JSON schema: `{"pick": 1..N, "reason": ≤300, "screen": ≤60}`. A request becomes
  a promise in the question; midnight's four biggest
  anthems (`ascent::saved`) are listed as saved, and the shortlist offers none of them for a play
  before 23:45 unless someone asked for it.

Zen is asked through the gateway's `/v1/chat/completions`, as the service `zenj` — a service key,
as yenbot acts as itself (`web.yaml` `cluster.service_keys`, `host/roles.yaml`) — with no tools, nothing
retrieved (`provenance` off: a pick has the cards it pins, a mix its sheet, and neither the code) and
no thinking, on the machine `prefer_host` names while it has room (BlackWorld,
the faster card; `docs/static_placement.md` §3.2), on one conversation for the night (`mcp:<zenj's key>:zenj/2026-12-31`, the night
named in `zenj.yaml`). Every choice and its reason therefore stays before Zen while the night runs.
A conversation zend fails a turn on (a 500: one archived, its state gone) fails every turn after, so
ZenJ asks again at once on a fresh one, `…-2`, and goes on with it; each question carries what has
played. Every turn asks that its conversation be deleted once idle (`delete_after_idle_min`,
`zenj.yaml`'s `zen`, an hour by default): zend records it and deletes the conversation that long
after its last turn, whether or not ZenJ is still running (`zend/src/idle_delete.rs`). A night or a
rehearsal therefore leaves nothing behind, and a turn after a longer pause finds its conversation
gone (a 410) and goes on to the next number in the same way.
The id names ZenJ as its owner: zend opens a conversation to a caller below an admin only when
its id names them (`zend/src/mcp/ownership.rs`), and `service:zenj` is a user, so a plain id is
answered `404`. The key is made once on BlackWorld, **before the
gateway next starts** (a missing key file stops it): `target\release\web.exe --new-ops-key
web/secrets/zenj.key`.

A request is placed, not obeyed blindly: ZenJ puts it where it fits (usually within two tracks) and
says where. "Play it now" from the requester skips the fit and mixes at the next phrase.

### 5.4 A playlist played through

`zenj_playlist` replaces the choosing with a playlist's own order (`brain::play_through`): its
rows, read through the browse keys when it is asked for, play strictly as listed from row `from`.
While the set holds, the night chooses, stocks and loads nothing, and a next it had chosen is
dropped; bookings still fire.

- **What it holds is what it loaded.** Each deck's row is known by the load that put it there —
  `Spotify/NYE 2027/#n` through `zenj_load`'s path (§6.2) — never by its title, which rekordbox
  may show sealed for a stream. A deck found empty forgets its row.
- **Each look does one thing:** with a row on air, the next row is loaded to the deck not on air
  (never to a deck that plays), and once there it is mixed in by `zenj_mix`'s plan (§5.3), which
  starts at the playing track's outro; with nothing on air, the next row is loaded to deck 1 and
  started with one press of Play — Play toggles, so never twice for a row.
- **A mix that cannot be planned** is a fault said, and the row starts when the track on air ends.
- **A row that fails to load twice** is passed over, and said.
- **A person who takes the decks** stops the set working them until they are handed back.
- **The last row on air** is the set's last (`Command::Last`). When it is over, the set says it is
  played through and the decks stay quiet until `stop` lets the night choose again.

The simulated night plays one through (`zenj/tests/play_through.rs`): four rows over an opener,
each on air in order, each a mix, nothing chosen after.

### 5.6 A rehearsal

**The true time.** The night's clock (`clock.rs`), which the countdown, the lights and the midnight drop go
by, is told by public NTP servers (`ntp.rs`): three are asked every five minutes, the middle answer
taken when two agree within 100 ms and none is over ten minutes off. It is carried on by the machine's
steady counter, so Windows setting its own clock in between moves nothing. With no answer for an hour it is
the system's clock. A television draws the countdown early by its `latency_ms`.

`zenj_hands` with `rehearse_from` (`HH:MM` of the night) plays the night before its date, for real:
the same decks, songs, choices and plans. ZenJ's clock (`zenj::clock`) is set to that hour of the
night and runs on from it, and everything of the night's reads it — the curve, the doors, the
ranking's pace, midnight and its drop, the countdown on the screens, the events' times. Nothing has
played when it begins, nor when it ends: at the decks' return to a person through the tool, or at a
restart. Two things are kept out of it: the house's stereo is not taken while it lasts, whoever
connects to the decks, unless the rehearsal was started for the whole house (§14.2), and Zen is asked on a
conversation of the rehearsal's own. A set started for the whole house before the night has begun, with no
hour named, is a rehearsal from the hour it is (`clock::early`): on 30 December 2026 one started at 21:52
counted 26 hours to midnight, held the afternoon's energy of 0.20 and fell from house back into R&B.

### 5.3 The transition plan — as soon as the next track is chosen

From both tracks' phrase maps and the energy step between them:

- **out point** in the playing track and **in point** in the next, on phrase boundaries;
- **style**, the best of every method scored on the pair (below): a long blend, band by band (the
  common case), drums in for two keys that clash, cut on a lift in energy, echo-out, filter sweep, or one of the special ones;
- **length** in bars, and the moves within it: when B's fader rises, when the bass swaps, when A's
  fader falls, which effect and when;
- any **sample** fired, and on which beat.

**A song is not played in full when the next can be beat-mixed** (`transition::early_out`). From the
doors, when the pair is laid together (a blend, or drums in), the
playing track gives way at the end of the first run of choruses once it has played two minutes, and is
gone before its next chorus, 16 bars later at most; the next has come in under it up to 16 bars before. When it is still sung at the chorus's end, it is left
instead at the next phrase nobody sings from for four bars, or four bars into one, up to 64 beats
on; with neither, at the chorus's end. When all of that lies past three and a half minutes, it is
left at the last phrase before then that nobody sings from, one that is no chorus before one that is:
a song whose choruses end late would else be played nearly whole. One sung over every phrase is
waited on to four minutes, and past them left at the last phrase before three and a half with its
voice turned out: 42 of the 441 songs measured had no other way out before 3:35. A pair more than
8% apart that meets in the middle is laid together too, and leaves the song as early, once the playing
deck has the beats to ride its half first (`transition::laid_from`): the trance at 140 going into 128
would else play each song for some seven minutes. A pair that
does not beat-mix plays the song out to its outro. So do the afternoon's songs, the midnight track, and the night's last: a song that lasts to the set's end is not followed.
The next is chosen for when the playing track may be left (`Night::leaves_at`).

**Every song plays two minutes** (`transition::played`, 2026-12-26), counted from the beat it was let in
on (`Pair::entered`) and not from the start of its file, whichever method takes it off; the three and a
half and the four minutes above are counted the same way. A song that ends sooner, the run up to
midnight, and a mix a person asks for now are the exceptions. Over a night on the songs as measured the
shortest was on air 106 s to the next (`tests/measured.rs`).

What is counted is the song and not its opening (`brain::opening`, 2026-12-27). A club mix may play a
minute of drums before its song begins, and counting them had such a mix left with little of the song
heard. The song begins at its first sung line or its first chorus, whichever is sooner, or, unsung, where
its energy comes in. Of the opening heard before that, 15 s count as the song's own and up to 90 s
beyond them do not.

The plan is data — a list of `(bar, beat, action)` — written before it runs. So it can be shown,
logged, overridden, and replayed in tests with no party and no rekordbox. As it runs, each move is a
line in the log (`mix:`, `conductor::told`): the beat it was due on and the beat it was made at, the move
— a deck started, synced, looped or put in another key, a fader or an EQ sent somewhere — and where both
decks stood, with their tempos.

**How a pair is mixed is a contest** (`brain::method`, 2026-12-26). Nothing is scripted and no pair is
approved beforehand: when the next is known, every method that can mix the two is scored on them from
what was measured of both, and the best is taken. The ordinary methods (`method::ordinary`) are always in
it, scoring 0.8 at most, so there is always a clean way to mix. The special ones:

| Method | What the room hears | What it needs |
|---|---|---|
| **Double drop** (`double_drop`) | the next runs under the playing one's build, its bass out, and both drop on one beat; eight bars together, then the old one fades | tempos within 4%, keys that mix, a chorus that lands harder than its build in each, not both sung |
| **Bass tease** (`bass_tease`) | in a long blend the bass is lent to the next for two bars, taken back, then given | a blend of 16 bars or more, bass in both where it is lent |
| **Loop roll** (`loop_roll`) | the playing song caught in a loop that is halved and halved again, thinning out, into the next's drop | tempos close, a drop in the next |
| **Fake-out** (`fake_out`) | the playing song builds to its chorus, a beat of nothing, and the next's chorus in its place | 110 BPM or more, tempos within 6%, a chorus in each that lands |
| **Quick cut** (`quick_cut`) | a verse and a hook, then the next on the one | both R&B or hip hop, tempos within 8%, a phrase or four bars into one, past its hook and between 2 and 3½ minutes played, with no line running on |

- **Each says how well the pair suits it**, 0 to 1 (`Offer::fit`), from the two songs' beats, bass, choruses,
  voices, keys and tempos. A next let in part way through must have two minutes to play alone before its
  outro, where it is mixed out (`transition::heard_out`).
- **The bar is the music's own** (`method::bars`). Each method's fits over every two ranked songs within twenty
  places of each other are kept, and a pair is in only when it is among the best share of them: 3% of all
  the pairs for a double drop, a fake-out and a loop roll, 4% a bass tease, 25% a quick cut, and never
  the worst quarter of those it can mix. New songs move the bar and nobody sets it. Of the pairs of the 441
  songs measured a double drop can mix 858, a fake-out 3177, a loop roll 1283, a bass tease 249 and
  a quick cut 433 (`tests/measured.rs`, which also counts a whole night: 28 special mixes in 137).
- **The share follows the night** (`method::moment`): the big ones open with the energy the curve asks for.
- **A method used is closed, and comes back little by little** (`method::used`): for a third of its rest
  not at all, then its share grows to the whole of it by the end — 45 minutes for a double drop, 40 a
  fake-out, 25 a loop roll, 20 a bass tease, 6 a quick cut. No two but quick cuts come one after the other,
  whichever they are.
- **It scores from 0.6 at the edge of its share to 1 at the best pair there is**, so one that only just
  qualifies gives way to a good blend, and an outstanding one beats it.
- **The song is heard first.** No special method takes a song off before it has played two minutes, as no
  ordinary one does.
- **A next that comes in at once is started a bar early with its fader down**, so it is in time and its first
  beat is heard whole.
- **The playing deck's loop turns its beat back, and the plan runs by that beat**: `Runner::beat` counts
  straight through it, a whole loop each time round, however short the loop has become.
- **It says what it weighed.** The night's log has every mix with its scores: `double drop at beat 480: both
  drop on beat 512 [double drop 0.92, blend 0.75, fake-out held back]`; held back is one the pair could be
  mixed by whose bar it does not reach just now.

**Zen plans the mix** (`brain::planning`, `brain::mixing`, 2026-12-28). Whether to loop to make room, which
line the song ends on, where the next singer comes in: these are matters of taste, and a score is not one.
So the methods' mix is only the first of three, each armed over the last:

1. **The methods' mix**, at once. It stands whenever Zen is down, slow, or names nothing.
2. **Zen's quick choice**, without thinking, held to a JSON schema: 4 to 7 s.
3. **Zen's considered choice**, thought through lightly (`effort` 1): 17 to 24 s. zend holds no answer that
   thinks to a schema, so it is read for its last line of JSON, and one with none is let go.

An answer is taken until eight beats before the first move of any of the ways; after that what is armed
plays. The next the mix is into changing, a person taking the decks, or a mix asked for by hand ends the
asking.

- **The beats are counted, the taste is asked for.** A model does not count beats well, so it is given none
  to count. `mixing::ways` works out every way of laying the pair together that the decks can play: where the
  song gives way (from two minutes to four, on a phrase, never a chorus's start), 8, 16 or 24 bars under it
  before the bass changes hands, 4, 8 or 16 bars to go after, its last lines held up over the new beat for 4 or
  8 (`Lay::hold`), and where the next enters: straight through from any four bars before its voice, or on a
  clean loop whose passes bring its voice, its melody or its first chorus to the change, to the end of the
  fade, or four or eight bars on. One where the next's voice would begin unheard is none.
- **Eight are shown**, the best by a plain count of trouble (both voices at once, a voice cut off, both songs
  full, no bass to take over with, drums alone too long, a loop gone round and round), each put back by how
  like it the ones before are, so that the eight differ.
- **The sheet** (`mixing::sheet`) has both songs' maps in bars, the playing one from now to the last way out
  and the next's opening: how hard each part hits, its bass, its band, its voice, and the words begun in it.
  Then each way as it would be heard: how long together, on what part the bass changes, which words are the
  old song's last and which the new one's first and when, the bars between the two voices, and where the
  chorus lands. The words are `lyrics.json` of ZenJ's data folder, never in the repository; without them the
  maps still say when each is sung.
- **The guide is `kb/nye/mixing.md`**, read afresh for every mix, so an edit holds from the next one. It puts
  voices first, then the hand-over between the singers, where the song goes out, patience, the floor's bass,
  the arrival, and loops.
- **A conversation a question**, deleted by zend an hour after it (`delete_after_idle_min`): one mix says
  nothing of another.
- **What is not asked:** the midnight track, a quick cut, a fake-out, a loop roll, and a pair that cannot be
  laid together. A double drop or a bass tease the contest chose is put to Zen beside the eight.

`tests/mixing.rs` plays whole nights with the first way taken every time and with the last, and the judge
passes both, so every way Zen can name is one the decks can play; its ignored test asks the live Zen about
twelve pairs and prints each sheet and answer, which is what the guide and the sheet are tuned by.

The midnight track is left out of it: its handover is timed to the drop. So is `zenj_mix`, which mixes
now.

**A blend is mixed the way DJs mix one** (`brain::transition`, 2026-12-02). What the craft and the
research agree on:

- **Phrases.** House and techno are built in 8-, 16- and 32-bar blocks, and changes land on their
  boundaries. Real mixes show it: across 20,765 transitions in 1,557 DJ mixes, transition lengths
  peak at every 32 beats (Kim et al., *A Computational Analysis of Real-World DJ Mixes*, ISMIR 2020,
  arXiv 2008.10267). A blend is laid by the change in its middle (`transition::Lay`), which falls on a
  phrase of the playing track. A loop of the incoming track is a bar or two of drums, started on a downbeat; DJs hold
  the incoming drums over the outgoing outro for a phrase and bring vocals and melody in once the
  blend has settled (Digital DJ Tips, *The Ultimate Guide To Mixing House Music*).
- **Long, and a band at a time.** Trance is blended over 32, 64 or more bars, the fader brought up
  slowly, then the treble changed over four bars, the mids over four and the bass last (Crossfader, *How
  To DJ Trance Music* and *3 Ways To Mix House Music*). So the next comes in under the playing song up to
  16 bars before the change, once the two tempos have met, its fader rising all the way; the treble changes
  hands over four bars, the mids over four, the bass over two and done on the phrase; and the playing song
  slides away over up to 16 bars more, 8 when the keys clash. R&B and hip hop into each other keep a short
  blend. Dance songs were together for 4 to 16 bars before this and are for 20 to 32 now, tempos met first
  (2026-12-28, `tests/measured.rs`).
- **The entry point.** Where the next comes in is the choice that matters most (`brain::entry`). It
  enters before it arrives — before its voice or its melody — on a loop of one or two bars that is
  clean, drums and little else, so the loop lays under the outro without a clash. Each beat is judged
  from the three-band waveform of rekordbox's `.2EX` (`PWV7`, 150 columns a second, low, mid and
  high; `music::sound`) against the track's own levels. Voices and instruments hold the mids, drums
  only strike them — a clap or a snare is a few columns of a beat — so a beat's held mids, the
  median of its columns' mids, carry what plays over the drums. A beat is silent under a quarter of
  the track's typical loudness, full from 60% of its fullest held mids, clean when neither; the
  track arrives on the first bar whose every beat is full. The `.2EX`'s `PWVC` is no help: its three
  values rise together across tracks — sensitivities, not bands — and mids over them fire on claps
  and stay quiet through whole bars of held mids. A track analysed with vocal detection on (§6.4)
  also has `PVDI` there: 21.5 values a second from 0 to 4, how surely a voice is heard
  (`rekordbox::vocal`, found 2026-12-24 on 7.2.20). It goes to the ranked songs' cards (§5.2);
  and the entry point is judged by it too: a bar a voice is in is an arrival and no part of a clean
  loop, however little its bands hold — of the 392 ranked songs sung, 174 are sung more than a bar
  before their mids say so. A ranked song's voice is the cards' (`Ranking::sung`: rekordbox's hearing
  and the timed words together, for a recording of the length studied), so the next is not sung
  before the blend is over whether its words were found or not; the midnight leg, which has no loop
  to hold the next back, takes the way with the fewest beats both are sung on. `zenj anlz <ANLZ0000.DAT>` prints a track's sound
  bar by bar with each beat's verdict. Entry points fall every four bars and on every phrase, up to the arrival — or, with no
  sound read, the end of the intro. Warming up, the earliest clean point is taken,
  the track's whole lead-in under the outro; at the peak (the night's target energy 0.7 or more)
  the latest, up to where the track is loud — its first eight bars at 75% of its loudest — or its
  voice comes in, whichever is sooner: a club mix may hold a pad a minute before its energy. Of the
  286 loud songs (energy 0.7 or more, 118 BPM or more), half are strong within 13 s of playing alone
  and nine in ten within 55 s; to the first arrival it was 26 s and 87 s (measured 2026-12-26). A
  silent lead-in is never looped. Warming up too, a long opening is not played out: the entry is the first
  clean point that leaves no more than eight bars of it alone after the blend (`entry::past_opening`), and
  a sung part is never skipped for it. In a change with no blend the song runs on by itself at
  once, so it is let in past any silence it opens on and eight bars at the most before it begins
  (`entry::run_in`), never from beat 0 for being the first. And a song played to its
  outro and sung through it is left up to sixteen bars later or eight sooner, on a phrase (`transition::BREATH`), where its
  voice goes out between two lines: by day 37 mixes in 86 cut a line where 46 in 85 did (measured
  2027-01-01); one left early, as in the dance hours, stays where its chorus ends. With no
  sound read, a point inside the intro counts as clean. A track with no clean point enters at the
  last phrase before it arrives with its mids turned out for the loop, which takes its voice and its
  melody down and leaves its drums. The mid EQ, and not rekordbox's stems: STEMS is not available for
  a track streamed from Spotify (7.2.20, found on the decks 2026-12-24), so a stem's button does
  nothing there. rekordbox's EQ is set to ISOLATOR (Preferences > Controller > Mixer), which takes a
  band right out at its lowest; set to EQ it leaves some of it.
- **On the bar.** rekordbox cues a song where its file starts, up to three beats and a part of one
  before its first downbeat, and beat sync brings a starting deck onto the nearest beat, not the bar.
  So every deck that enters is moved to the beat it enters on, the song's first included, by rekordbox's
  beat jumps of 16, 4 and 1 (`Move::Seek`, `conductor::seek`, each the longest that does not pass it,
  pressed until the reader sees the deck there), and entry points fall on bars alone. The part of a
  beat left over is made up at the start: a deck 0.4 of a beat past its entry is started 0.4 late, one
  short of it early (`Runner::off`), so sync has no nearest beat to get wrong. The simulation loads a
  song where its file starts, and its judge fails a night for one song started off another's bar.
- **The entry loop.** The cued deck's
  loop is set at its entry point — rekordbox's 4-beat auto loop, doubled to two bars or four while they are
  clean (`Move::Loop`) — before the deck is synced and its tempo matched. No loop under four bars comes
  round more than four times: a longer one is taken where there is one, and four bars with the
  mids out are halved to one for the last passes, the way a DJ builds. It plays the loop so many passes
  more that, once left, the run from the entry point to its arrival ends as the blend does, or eight bars
  after the change when the playing song takes longer to go, since half way down its fader it carries
  the floor no more; and is left half way through its last pass (`Move::ExitLoop`, pressed only while the loop lamp is lit,
  since the same button relooped a deck not looping), its mids back with it. The blend is as long
  as it is laid, however short the next one's lead-in.
- **One bassline, one set of hats.** The next comes in with its bass out and its treble and mids down, and
  each band goes from one to the other in one move, A's down as B's comes up. Two
  basslines at once is the common way a blend turns to mud, and two sets of hats the way it turns to
  hiss.
- **Space for the incoming track.** After the swap, A's mids give way as its fader comes down. Once A
  is stopped its EQ goes back to rest for the track after.
- **A song finishes what it sings in its outro** (`transition::past_voice`). An outro is a mark of
  rekordbox's, and a verse often runs on over it: *The Next Episode* is rapped for 45 beats past its
  own, and was turned out in the middle of a line there (2026-12-30). A gives way at the four-bar line after
  its voice comes to rest, for four bars or to its end — the last line before that, too near the end
  for another — and B comes in under its last lines, on a phrase of A's. One sung to its last eight
  beats gives way at the outro. Keys that clash, mixed on the drums, do as much: the change is put off by
  as much of the room to spare as ends where nobody sings, and the voice goes as its line ends (2026-12-31).
- **A song is left while it still plays** (`Sound::over`, `transition::plays_to`). *This Is How We Do It*
  is silent from 3:47, with a faint tail to 4:37 that rekordbox marks as its outro; mixed out there, the
  room heard nothing for half a minute. Where a song falls silent for eight beats and never comes back
  above faint, its music is over, and it is left on the last phrase that leaves eight bars of it.
- **No line is faded out in the middle.** Else a voice of A's still up at the swap has its mids turned out
  past the last line it finishes before it, or at the swap when it sings all the way there; they are
  back once A has stopped. A plan dropped half way for another puts the EQ of the deck that plays on
  back to rest (`Runner::rest`); one dropped as the decks are handed back is walked back (§6.3). A
  knob set where it belongs lets go of any ramp still moving it.
- **Every plan sets the mixer it needs.** Before the next starts its plan puts the crossfader in the
  middle, and the next's three bands where the style wants them: the FLX4's own crossfader keeps the
  side a person last left it on, and rekordbox takes that side on when it opens. The next is always
  synced (`Move::Match`), at an equal tempo too, since the sync is what lays its beats on the playing
  one's; the playing deck is made the master first when it is not.
- **Every song plays in its own key.** ZenJ never uses rekordbox's key shift: it would last the whole
  song, a shifted voice sounds worked on, and the shifted key clashes with more of the songs after it.
- **Keys that clash meet on the drums** (`Style::Drums`). B comes in with its mids
  out, so there is no key to clash with; bass and treble swap on the phrase; A's mids are out a bar
  after it; and B's melody comes in as they go, or as its loop is left when that had to have them out.
  16 bars at most. The midnight track has no loop to
  hold it back, so a clash there is echoed out, B in whole on the one. Nor is there a ride for the
  two to meet in the middle on, so one more than 8% off the playing tempo is swept in at its own.
- **Tempo and key barely move.** In those mixes 86.1% of tempo changes were under 5% and only 2.5% of
  tracks were transposed, so a key is never moved. The next is
  synced and key locked (`Move::KeyLock`, pressed only when rekordbox's lamp says it is off). A pair up to 8% apart in tempo is blended: 94.5% of those tempo
  changes were under 10%, and key lock keeps the stretched track's key. A pair further apart is not
  blended but swept.
- **Meet in the middle.** A pair a BPM or more apart is not stretched by the whole gap: the two meet
  at the midpoint (`Move::Ride`, `conductor::ride`). The playing deck rides to it over the beats before
  the blend, arriving as the next starts; the next, synced, plays at the midpoint through the blend;
  once alone it rides back to its own tempo, over half its length at most: no mix is planned until the
  last is over, and a two-minute song ridden back at the usual pace would end first.
  An echo out or a cut syncs its next too, so it rides the same way, its overlap being the echo's tail or the cut's; only a sweep's next comes in at its
  own tempo. A ride moves a BPM every eight bars, slow enough that a
  dancefloor does not notice — or as fast as the beats left before the start allow. It steps
  rekordbox's tempo up and down (`TempoIncSmall`, `TempoDecSmall`), so it needs no knowledge of the
  deck's tempo range: pressed whenever the tempo the reader sees falls behind a straight line to the
  target in wall time, the first press measuring rekordbox's step so the ride holds within it and
  never wobbles. A deck synced but not master is made master before it is ridden, since a follower's
  tempo is the master's. A ride that does not arrive within 4 s of its time is let go; a touch on
  that deck's tempo takes it back. 128 into 120: 128 → 124 over 32 bars, the blend at 124, then 124
  → 120 over 32 bars — each track at most 3.1% off its own tempo, against 6.25% for one synced to the
  other. Since each track moves only half the gap, a ridden pair blends up to 12% apart — each within
  6% of its own tempo, short of where a stretch is heard — when the playing deck has the beats before
  the blend to ride its half at that pace; otherwise the 8% bound holds.
- **A sweep comes in at its own tempo.** A pair too far apart to blend is swept: the playing track
  is filtered down over four bars, and the next starts on the phrase at its own tempo — its sync let
  go, its tempo reset and the tempo read back until it is there (`Move::Own`), or it would play the whole track
  stretched to the old one's tempo and hand that tempo on to every track after it — and is
  filtered in from where the playing one was filtered to over two bars, so the level never jumps.
  The playing deck plays on unheard until then, since the plan runs by its beat.

`zenj_mix` mixes whatever waits on the other deck into the track on air, now: the plan for the pair
as rekordbox's collection knows them, armed, with ZenJ holding the decks until a touch hands them
back. The waiting track is the night's next from then on, so nothing is chosen or loaded over it. The
watchdog takes an armed plan as the next being ready, whoever loaded it.

## 6. Hands

### 6.1 The virtual controller

`zenj` makes its own MIDI port and rekordbox maps it with MIDI LEARN as a second controller
(`midi::service`, built 2026-12-01). The port is a Windows MIDI Services loopback, made through the
service's API when `zenj` starts and removed when it stops: two endpoints, "ZenJ send", which `zenj`
sends into, and "ZenJ", which rekordbox maps. The service shows each to MIDI 1.0 applications as a
port of its name (WinMM is routed through it, `wdmaud2.drv`). The loopback transport ships with
Windows on BlackWorld's and WhiteWorld's build (26300); the API (`Windows.Devices.Midi2`) does not
yet. Its bindings are generated by `zenj/build.rs` from Microsoft's metadata in `zenj/midi2/`, and
its implementation, `Windows.Devices.Midi2.dll`, is taken once from Microsoft's published package
(`microsoft/MIDI` In-box Preview 11), checked against its SHA-256, into `zenj`'s data folder,
where the loader is told to look. Nothing is installed. A loopback whose maker was stopped without
removing it stays with the service and still carries what is sent, so `zenj` takes a ZenJ port that
stands already as made.

**rekordbox's mapping of the port is `zenj`'s own** (`rekordbox::mapping`, `zenj/maps/ZenJ.midi.csv`):
the MIDI LEARN file that ties each control of `maps/rekordbox-7.yaml` to the rekordbox function it
drives, by the function ids rekordbox's own controller mappings use (`PlayPause`, `PAD1_HotCue`,
`ChannelFader`, `CFXParameterCH1`, `Load`, `BrowseUp`, …). rekordbox reads learned mappings from
`%APPDATA%/Pioneer/rekordbox6/MidiMappings` as it starts and writes them as it closes, so `zenj`
puts the file there, named after the port, only while rekordbox is closed: when it starts and finds
rekordbox closed, and before every open. Nobody learns the port by hand. A test holds the file to the
map: every control the map sends is bound in it. Mappings apply only while rekordbox's MIDI features
are unlocked, which the FLX4 connected does (WhiteWorld, with no controller, shows them disabled).

The function ids come from rekordbox itself (7.2.20, 2026-12-02): every `.midi.csv` it ships in
`MidiMappings` (70 controllers, 1,270 distinct ids, each with its control type and Pioneer's own
comment), and the function tables in `rekordbox.exe`, which also hold the one the shipped files never
use, Automix's `AutoMixStartStop`. In those files column 0 (`#name`) is the rekordbox function and
column 1 the hardware control it is on (`Forward,Browse+Press`; `TapBpm,HeadphoneCue+Shift`); the
ZenJ file gives both the same id. The map drives, per deck, play, cue, sync, master, track start,
loops (in, out, auto, reloop, active, half, double, move), quantize, slip, reverse, key lock, key
sync and reset, tempo and its reset, beat jumps of 1, 4 and 16, previous and next track, headphone cue, hot cues 1–8,
the fader, trim, EQs and colour filter; and the crossfader, the beat FX (on, select, beat up and
down, level), the sampler's 16 slots and volume, the browser (up, down, forward, back, load) and
Automix. The basic loopback, which would make one
port, is not among the transports Windows ships. `zenj midi port` makes the port, lists what MIDI
1.0 applications see, and checks that what is sent into "ZenJ send" comes out of "ZenJ". MIDI LEARN needs a paid rekordbox plan **or** a connected
hardware-unlock device, which the FLX4 is; the 7.2.18 manual lists the Automix window among the
functions it drives. The full list of learnable functions — in particular browser movement and
"load to deck" — is read from the MIDI LEARN screen on BlackWorld in spike 3. The map covers, per deck: load selected, play, cue,
sync, tempo, channel fader, trim, EQ high/mid/low, filter, beat FX on/off and level, loop in/out,
hot cues 1–8; and globally: crossfader, browser up/down, the sampler pads, Automix on/off.

The map lives in `zenj/maps/rekordbox-7.yaml` and is loaded with the round's rule: a control
named twice, or a message used twice, is refused, naming the fault. It, the FLX4's and rekordbox's
mapping are built into the binary (`Map::hands`, `Map::flx4`, `mapping::SHIPPED`), not read from the
folder `zenj` runs in: on 2026-12-25 a new build ran beside an old checkout's maps, and the semitone
buttons it pressed were in none of them, so nothing was sent and nothing said so.

What the earlier design learned about MIDI still applies: running status, SysEx termination,
real-time messages interleaved; the decoder is pure and tested against raw bytes. Where a control
sends a 14-bit value as a pair of CCs (MSB and LSB), the decoder pairs them; which FLX4 controls do
is read from the message list, not assumed.
The FLX4's message map is taken from Pioneer's published MIDI message list and checked on the wire.

### 6.2 Closed-loop loading

**A ranked song is loaded from the ranking's own playlist**, *NYE Ascent* (`ascent::ranking::PLAYLIST`),
which rekordbox's browser holds open all night: only its row is to be selected, a matter of seconds,
and no service is asked anything. Loaded through *NYE Next* the first three nexts of the first
rehearsal took 19 s, 92 s and never came (2026-12-24): the playlist's change reaches rekordbox when
its service pleases. A ranked song the browser could not be made ready for there goes by *NYE Next*
for the rest of the night, as does a song the ranking does not hold.

*NYE Next* holds the next track alone, for a person at the decks and for those, kept on both services
so the decks can play from either (`next`): a private Spotify playlist of the first person's (`spotify::decks`), found by its name or
made the first time, its items replaced with the next track (`PUT /playlists/{id}/items`); and
ZenJ's TIDAL playlist of the same name (`tidal::decks`), made by the library's sync, emptied and the
next track added. Each is stocked whenever the brain chooses a track to go by it, a track with no id on that
service found by its ISRC, and a service not signed in is said once at start and left out. Which one
rekordbox's browser takes the next track from is the config's `rekordbox.source` (`spotify`, the
default, or `tidal`, the house's), until a set is started from another. Writing the Spotify one needs the `playlist-modify-private` scope, so the
person signs in once more after it was added (`zenj login spotify-<person>`).

**A load is the browse keys and a press, confirmed by memory.** The virtual controller's browse
keys (back, forward, up, down) move the browser, and each press is judged by what rekordbox's memory
shows after it, never assumed (*The browse keys, steered by memory*, below). "Load to deck *n*"
takes the row selected in the list. What the keys cannot reach — a dialog, Ableton Link — is the
screen's (§6.4).

So while ZenJ or Assist holds the decks the brain (`brain::steer`) waits until a playlist holds
the next track, makes the browser ready — dialogs closed, that playlist open on
`rekordbox.source` and holding the track, the track's row selected — by the scenario's runner, the
browse keys first and the screen for what they cannot do (§6.2, *Scenarios*), and then sends the
loader (`conductor::loader`), which first reads in rekordbox's
memory which row is selected (`deck::browser`: the browser's own `browse::CustomTableListBox`,
+130 the selected row, +120 the rows; its rows the array in its viewer's
`browse::BrowseColumnFilterView` of `db::RowDataTrack`, title +20, artist +D0, path +98; the playlist's name at
`djplay::DisplayDataManager` +290 — all found by class) and presses only while it is the song
meant, so a click that missed or a list scrolled fails the load instead of loading another track;
then presses "load to deck *n*" and
**reads the deck state** (§4.2) to confirm the deck holds the intended track; not there in 4 s, "load"
is pressed again, at most twice — unless Spotify has refused the track. A failed load sends the
brain back to the screen.

**A track Spotify refuses is asked for once** (`rekordbox::spotify_log`). Spotify limits how many
tracks an account streams, and past it a load leaves the deck empty, just as a press lost on its way
does; nothing on the screen or in memory tells them apart. rekordbox's own log does
(`rekordbox6/Spotify.log`, `DOWNLOAD_ERROR_RATE_LIMITED`). Pressing again only asks Spotify again:
on BlackWorld on 2026-12-23 six loads became 18 refusals. So the last refusal logged is noted before
"load" is pressed, by the night's loader and the browse keys alike, and a new one ends the load,
saying why. How long the limit lasts is not said: the log's `remainingSec` is always 0. Any other
`DOWNLOAD_ERROR` ends the load the same way: on 2026-12-24, an hour after a set had played, every
song was fetched whole and its key not given (`KeyFetchError`, `error=4`; the screen's red "Track
Loading Error"). rekordbox's memory names such a song on its deck all the same, with no tempo, so a
song is on its deck only once the deck has its tempo; named without one it is waited for, 30 s at most.

**The preparation** mends whatever state the browser was left in — another source, another playlist, a closed folder —
and a dialog rekordbox raises partway (the analysis settings a first streamed track asks for, a
source's notice) is closed and the way taken again, three times at most. A preparation that fails —
the session disconnected or locked, say — is said and tried again 30 s later. With a person on the
decks the screen is not touched.

**Scenarios name states, not gestures** (`rekordbox::scenario`). The load's preparation is a list of
goals — no dialog in front, the source, the track's playlist open and holding it, its row selected
(`scenario::load`) — that a runner reaches in order (`scenario::runner`): each goal is first
judged by rekordbox's memory (`scenario::eyes`: the browser's playlist, rows and selection), left
alone when it holds, otherwise handed to each pair of hands in turn and judged again after; hands
whose work memory denies are passed for the next; a dialog in the way is closed and the goal tried
again; a goal not reached is tried again after 2 s, six times, before the scenario fails naming the
goal and the last reason. The screen's commands are one pair of hands (`scenario::screen_hands`);
MIDI steered by memory is another, put before them, so every scenario uses it without changing.

**The browse keys, steered by memory** (`rekordbox::scenario::midi_hands`, rekordbox 7.2.19,
BlackWorld, 2026-12-03). The keys move through levels: the top, where up and down choose a source;
a source's tree, where up and down open the playlist above or below at once; a playlist's list, where
they move the selection. Forward goes down a level — on a folder it opens or closes it in place — and
back up one. Where the keys are is the display data's place (`djplay::DisplayDataManager` +290): the
top's name, the source's while in its tree, the playlist's while in its list.

- **A word is an address only when it can be one** (`deck::memory::address`: past the first 64 KiB, below
  1 << 47). An object that is gone keeps its class's vtable and may hold any number where its pointers
  were; a field's offset added to one of those overflowed, and a dev build panics on that (2026-12-30:
  each load through the tree ended at Spotify, the browser held for good and nothing said). Work with
  the browse keys that panics is work that failed (`brain::unbroken`): the browser is given back, the
  fault is an event, and the panic is in the log with where.
- **The heap is read once for all it is searched for** (`deck::heap::of_classes`). rekordbox 7.3 holds
  6.8 GB with its sets loaded, and a search for each class of tree item in turn, by a loop of ours in a
  dev build, is some ten seconds a class. The classes'
  vtables end in the same bytes, so one pass looks for those with `memchr` and compares only the words
  that have them. A piece of work whose searches have found nothing for two minutes is given up, and
  each slow or fruitless search is said in the log with what it took.
- **The tree is read from its items** (`deck::tree`). Each source, folder and playlist is a JUCE
  `TreeViewItem` of one of rekordbox's `browse::` classes (`CategoryTreeViewItem`,
  `FolderListTreeViewItem`, the sources' own), found by vtable; JUCE's own base class is not used,
  since freed items still carry it. The fields: +20 the tree view, +28 the parent, +30 the children
  (an array of item pointers, +3C how many), +40 the top in pixels, +44 the row's
  height (15), +48 the height with open children (0 while hidden), +54 an id, +58 flags (bit 0 the
  cursor), +5C openness (0 as made, 1 closed, 2 open), +E0 the name. A child is taken for one only
  when its +28 is the item it was reached from, and a read of more than 20,000 items is no tree: words
  followed as pointers from what is no longer an item branch without end. The rows a tree shows are an
  item and, under each open item, its children; the cursor is the row flagged. The top is in pixels
  from the tree's own top, not the parent's. Some items hold none of the three openness values
  (TIDAL's own item read `577074545`). For those, the height with children decides: the children
  show when it is more than the item's own row, since it is worked out again whenever the item opens
  or closes. The children's tops are no guide, because a closed item's children keep the tops they
  had while it was open. TIDAL, closed on screen as a single row, still had its items laid out below
  it. The source's own row is a row like any other: TIDAL's tree opens as that one row, the cursor
  on it, and forward on it is the first step to any of its playlists.
- **The way is counted in rows** (`tree::route`): from the cursor's row to the playlist's, or to the
  first closed folder it is in, which forward opens on the way. Folders are never closed behind. The
  playlist is named by its path from the source's item, because TIDAL repeats names: every genre holds
  a *Tracks*, *Albums* and *Playlists*, and so does *My Collection*. A folder on the path whose items
  aren't made yet is also gone to and opened. Once opened, it gets 8 s to make them before forward is
  pressed again, since a second press would close it.
- **Spotify's tree holds one tab at a time.** Its root is the Spotify item, its first child the tab
  folder (*Your Library* or *Made to DJ*). Up past the tree's top passes into the other tab, and so
  does down past its end; the cursor lands where that tab last had it. The keys take the nearer edge.
  Then they wait for the cursor to rest, unmoved for 500 ms, because presses still on their way land
  in the new tab. One did: it moved the cursor off *House Mixing 101* before forward was pressed. A
  playlist missing from the tab memory holds, on two looks 100 ms apart, is looked for in the other.
- **The cursor is driven, not batched** (`MidiHands::drive`). Memory is looked at every 10 ms, the rows
  still to go counted each time, and a key pressed whenever fewer than three are on their way and
  fewer than the rows to go — so the cursor never runs more than three rows past, and a press MIDI
  lost is made up as soon as 500 ms show nothing. At its row the drive waits for presses still on
  their way to land before it is done. A batch of presses overshoots, and 68 at once left the tree
  altogether. Driven, 70 rows of Spotify's tree take 0.6–0.9 s.
- **A list is read once its own rows are in** (`MidiHands::open`). The place names a playlist entered
  before its rows are fetched; until they are, memory holds the list before it, and "load" takes from
  that (seen: The Pact asked for, Rihanna loaded). So rows are taken once they differ from the last
  list's and have stayed as they are for 300 ms, within 60 s of wall clock — the first list after
  rekordbox opens showed nothing for more than 30 s (BlackWorld, 2026-12-23); a playlist with no
  tracks fails then, since a list memory does not hold costs a heap search of a second or more each
  look. A long playlist comes in by pages (NYE 2027, just after rekordbox opened: 20 rows every 10 s),
  so a song not on the rows in is waited for while they grow, each page within 20 s of the last,
  before it is said not to be there. A playlist found open already gets 8 s, then is opened afresh.
- **rekordbox keeps some ten lists of the browser's class, all named "TrackList"** (`deck::browser`):
  the palettes', the sub-browser's, the automix's, the related tracks panel's. The panel's keeps the
  rows it last showed, whole and consistent, while the browser shows another playlist: on BlackWorld
  it held 2000's R&B Party's 50 rows while John NYE's 41 were open. What tells the browser's own
  apart is what it is in: a list is a `juce::Component`, its name at +8 and its parent, its viewer, at
  +30 (this JUCE keeps five texts before it), and the browser's viewer alone is in a
  `browse::LowerContainer`. Every offset is into the list's own object, 360 hex bytes long. Read past
  its end, the name and parent were the next object's on the heap: right by chance while two lists lay
  side by side, and on 2026-12-23, with an environment block after it, the browser's list was not
  found though 192 rows were on screen. `zenj browser` shows every list with what it is in when it
  cannot tell.
- **At the top nothing shows the source under the cursor**, so a source is found by peeking: forward
  into it, read its name, back out, on to the next. Where each lies is remembered.

**A song is named by where it is** (`scenario::target`): `Spotify/NYE 2027/Rihanna` — the source, the
playlist (whose own name may hold a `/`: the source ends at the first, the song begins after the
last), and what picks the row: `#n` the row *n* from 0, else the row titled so, else the one row whose
title or artist holds the words. `MidiHands::load_target` opens the playlist, picks the row from the
rows memory shows, drives the list's cursor to it and presses "load", done when the deck shows it.
Live, a load takes 3–5 s, most of it the service fetching the playlist.

**The inventory** (`scenario::inventory`, `inventory.json` in the data folder) is what the browser
holds as the keys have read it: each source's playlists and folders, the folders each playlist is in
(the path a load then takes), and each playlist's rows as last read, with when. Every tree looked at adds its items with none below them, and every list opened its
rows. A folder and a playlist are one class (`FolderListTreeViewItem`) and their openness words are
alike — some items hold garbage there — and a folder's items are made only as it first opens (Spotify's
Made to DJ: *Intro to DJ*, *Made for you*, *Dance / EDM*… each a folder of playlists). So a survey
(`MidiHands::survey`, `zenj_survey`, `zenj browse survey=spotify`) tries each such item with forward:
a list entered is a playlist, its rows read; a folder opens in place, is left open, and its items are
tried next. A survey reads the source's library: all of Spotify's tree, starting with the tab not
showing, which memory keeps as a bare item of no height. For TIDAL it reads *My Collection* only.
The rest of TIDAL's tree is its catalogue, where each genre and mood is a folder of albums and
playlists with no end; a survey that went in there read albums for 6 minutes without reaching the
library. A survey tries at most 600 items. The engine chooses a song from the inventory and sends its target:
`Inventory::find` by words, `Inventory::locate` by title and artists. The top names TIDAL "Tidal", so
sources are matched by name with case aside.

**Loads asked for** go through the brain (`Ask::Load`, `zenj_load`), whoever holds the decks: the
deck refused while it plays, and the browser refused while it works for something else — it is one
cursor, so the next track's preparation, a load asked for and a survey take turns. A file of
rekordbox's own collection is on no source's playlist, so it is loaded as the row selected in the list
showing (`zenj_load` with the target `selected`), and mixed (`zenj_mix`) from rekordbox's own analysis of it. A survey
(`Ask::Survey`) answers as it starts and says its outcome as an event. `zenj browse` runs the same
steps from the command line, each said with what memory shows after it.

**A deck that plays is never loaded.** rekordbox keeps a deck playing through a load, so a deck left
playing past the end of its track starts the new one at once (BlackWorld, 2026-12-03: The Pact
started on deck 2 that way). The loader refuses it and says so. A track that ran out to its end
leaves its deck reading as stopped and still in play, so the refusal does not catch it (BlackWorld,
2026-12-31: two songs at once, twice, after a mix broken off by a touch). So ZenJ closes a deck's
fader before it loads it, and a deck that runs within eight seconds of its load, another playing, is
stopped again (`conductor::fresh`). A plan whose next was playing already is done all the same: its
seek is dropped as the deck's start comes, else the song after it would never be armed. A load that cannot be confirmed
after the loader's tries gives its track up for another (§7.2).

The browse keys reach rekordbox with its desktop locked; the screen, which closes dialogs, does not.
So a night still needs rekordbox's Windows session connected and unlocked (§6.4): on BlackWorld a task
run as SYSTEM on every remote disconnect moves the session to the console rather than leaving it
disconnected.

### 6.3 A person and ZenJ on the same mixer

rekordbox owns the FLX4 directly. `zenj` only **observes** it — Windows MIDI Services lets any number
of applications open the same port — and never sits between the hands and rekordbox. Proxying would
show rekordbox a virtual port instead of the FLX4, losing its native support, and a crash of `zenj`
would kill the controller mid-set.

Who has the decks — the **hands** (`zenj/src/hands.rs`, `Holder`), named apart from the house's
mode (`docs/house_modes.md`), of which the decks are one part — each visible on the screens:

| Hands | Entered | ZenJ does |
|---|---|---|
| **Human** | any touch on the FLX4 but a volume (below) | keeps *NYE Next* stocked with the next and the next track profiled; never touches a deck that is on air |
| **Assist** | explicitly: a pad combination or "help me" to Zen | also loads the next track on the idle deck and cues its in point |
| **ZenJ** | explicitly: a pad combination or "take over" to Zen; again by itself after a loan (below) | mixes: the brain chooses, the conductor plays the plan |

**A touch lends the decks, and they go back by themselves** (`conductor::lent`). Any press or turn on
the FLX4, a control the map does not name too, gives the person the whole mixer at once. A knob counts
once it has gone 2/127 from where a hand last left it, so a worn fader's jitter is nobody, and the
first word of where a control stands is only that. ZenJ — or its assisting, whichever it was — has the
decks back once nobody has touched them for `midi.cooldown_s` (60 s), each touch beginning it again:

| The room hears | They go back |
|---|---|
| a track, or a blend left standing | after the cooldown |
| one track with under a minute left | after 15 s without a touch: nobody is there to follow it |
| nothing: a person stopped it | not until play is pressed again (below) |
| nothing: it played out, was faded out, or stopped with nobody's hand on the decks | after 15 s without a touch: nobody asked for that silence |
| nothing, every deck empty, or rekordbox out of sight | after the cooldown |

**Stop pauses ZenJ, and play lets it go on** (`Conductor::pause`). Music a person stops — no deck
playing within 3 s of a touch — stays stopped for as long as they like: nothing is started, loaded or
moved, and the screens say that play ends it. When a deck plays again and nothing but play was
pressed, ZenJ mixes on from it a second later, the time the deck takes to answer; the same holds for a
play pressed at any other time. It is a person mixing, with the loan above, once they do more: a jog,
a pad, a knob that is no volume, or a deck started while another plays. What they did before they
stopped the music no longer counts. A rekordbox that closes or crashes ends a pause, and the cooldown
runs. A stop made on rekordbox's own screen, while ZenJ has the decks, cannot be told from a stop of
rekordbox's own making, and the music is put on again (§7.3): the FLX4's button is the one that pauses.

**A volume turned is no touch** (`Control::is_volume`): a channel fader, a trim, the master, the
headphones' level and their mix. ZenJ keeps the decks and mixes on from where the knob was left; a fade
under way on that fader goes on from there to where it was going, by when it was to be there
(`Runner::turned`). A fader pulled so far down that nothing is heard is brought up again as any deck
playing unheard is (§7.3). While the decks are a person's already, a volume turned is a hand at work and
begins the cooldown again. The volumes the map does not name are known by where they speak: a CC under
0x40 on the mixer's channel (`midi::ports`).

rekordbox asks the FLX4 where everything stands as it opens, and the FLX4 says it all at once. With
every deck empty, what it says until 20 s after rekordbox has come into sight is that answer and no
hand (`conductor::GREETING`); the pads ask for the decks all the same. It has a word as rekordbox closes
too, before rekordbox is gone: a loan begun within 20 s of that was no hand's, and ZenJ has the decks
back at once (`conductor::PARTING`), to open rekordbox again (§7.2). It is opened again under a person
the decks are lent to as well.

`zenj_now` says how long is left, or that the music is paused, and the screens say it for the last 15 s. Decks a person asked for
by name — `zenj_hands human`, the end of a rehearsal — are theirs until they are handed over. Handing
them over is otherwise explicit: the pads, at once, or a word to Zen. `zenj_hands lend`
lends them as a touch does, and a rehearsal goes on through a loan.

**The lights and the scenes do not ask who mixes.** They read the decks and the mixer, which a hand
moves as ZenJ does. The deck on air is the one the room hears (`Mixer::led`): rekordbox goes on
calling a deck its master that a person faded out and left running, and the room follows the one
brought up instead.

**No jump, and no silence, either way** (`conductor::settle`). The FLX4's faders and knobs are not
motorised. If ZenJ moved a control in software and a person then moves the physical one, rekordbox
takes the physical value and the mix lurches. ZenJ knows every physical position (it observes them),
so as it lets go it walks each control it moved, over four beats, to where the hardware sits. A knob
the hand is on is dropped from the walk, and a fader or crossfader that sits where the track on air
would be shut out stays up. Its plan and any load under way are dropped.

As it takes over, ZenJ starts from where the person left the mixer. The track on air is made the master
and plays on — in a blend left standing, the other one when it is far louder or alone heard, when it is
heard and the track on air has under a minute left, or when that has under eight seconds: a blend broken
off near the old song's end is finished, not undone. Which is heard, rekordbox's on-air lamps say
before the mixer as ZenJ was last told of it, since a fader moved on rekordbox's own screen is told to
nobody (BlackWorld, 2027-01-01: the new song, the only one heard, stopped twice). It plays on with
its loop left, its EQ, filter and the crossfader eased to the middle over four beats and its fader to
the hour's level over sixteen. The other deck is faded out and stopped.

**Their songs are kept.** One they put on the idle deck and left is the next, in place of ZenJ's own,
though it has played tonight or was given up on; one found there that they did not touch is, unless it
has. A song that the night's library does not hold, on air or cued, is mixed from and into by
rekordbox's own reading of it. One nothing names plays to its end, a next waiting on the other deck,
which is started as it stops.

**Nothing of rekordbox is worked under their hands.** The night's own work in the browser stops at the
touch, wherever it had come to: not a click or a key of it follows (`screen::drive::yielding`, and the
browse keys the same). The song it was for is not at fault and is made ready again after.

### 6.4 The screen

Some of rekordbox is reached by neither MIDI nor its memory: the Link button, the browser's sources
and playlists, the search field, its preferences' dialogs. rekordbox is a JUCE application: its UI
Automation tree names a few buttons and the browser's column headers but no row, title or value
(probed 2026-12-02 on both machines), so it is driven through its screen (`rekordbox::screen`):

- **Seen.** Every visible rekordbox window — the main one, an open menu, a dialog — drawn by itself
  (`PrintWindow`, full content) and laid where it stands, lowest first, into one picture whose pixels
  are the screen's from its top left (`desktop`).
- **Read.** Windows' own OCR (`Windows.Media.Ocr`, no model to fetch) reads the words with each
  one's box, the picture enlarged twice first since rekordbox's smallest labels are about ten pixels
  high (`ocr`). A phrase is found by its words in a row, ignoring case and punctuation, else in a
  line's text.
- **Found.** An icon with no words is found by a reference picture: normalised correlation of
  brightness, so a dimmer or brighter rendering still matches, at full size within a region and small
  first across the whole window (`find`).
- **Worked.** Clicks, the wheel, typed text and keys are real input (`SendInput`, `input`):
  rekordbox's windows act only on input through Windows' input queue — a mouse message posted to
  them is taken and does nothing (tried 2026-12-02 on BlackWorld). The pointer is moved to the
  point and rests there 60 ms, the button is held 40 ms, and the pointer stays 120 ms more before
  it goes back: rekordbox asks where the pointer is as it handles a click, and a pointer already sent
  home in the same batch clicked there instead (seen on BlackWorld); text and keys follow a click
  that gives rekordbox the keyboard. Real input lands on whatever window shows at the point, so
  rekordbox's window is brought to the front first, as a click on its taskbar button would (the
  foreground window's input joined for that moment, since a background process is not let take the
  front by itself; and its place in the stack raised over every other, which needs no leave — ZenJ's
  own full-screen window, §8, stands on the monitor rekordbox is on).
- **Uncovered.** What still stands over the point is cleared as a person would clear it (`cover`): a
  program's window, or a folder's, minimised; a flyout or a dialog of Windows' own left by Escape,
  which declines it; the layer Windows dims the screen with (`Shell_SystemDim`) after the dialog it
  lies under, and hidden when it is alone, left behind (it covered all of BlackWorld's rekordbox on
  2026-12-23). Each is logged. A sign-in or an administrator's prompt is a person's to answer, and
  ZenJ's own screens are theirs: neither is touched, and the point is refused naming the window.

On those primitives stand the commands (`rekordbox::screen::drive`), each satisfied only by what
the screen shows after it acts, an action that did not take tried once more, and what cannot be done
a fault naming what was missing — never a click on a guess:

| Command | Does | Checked by |
|---|---|---|
| `ready` | rekordbox up, no dialog in front | the main window titled `rekordbox` (not the splash's `welcom`), no other window but tooltips (`dialogs`, from Windows' window list, no picture read) |
| `dismiss` | every dialog closed: by its cross when its title bar has one — a notice without one, asked to close, quit rekordbox (BlackWorld, 2026-12-23) — else a button that cancels or confirms (OK, Close, Cancel, Later, Not now, Skip, No — a line of its own), else Escape. One that shows rekordbox at work (a line beginning `Downloading`, `Preparing` or `Loading`, or a percentage alone on a line) is waited out up to 15 s, since its button cancels the work; the words further into a line say something else, as the preferences' "Reset the MUTE/SOLO state while loading" does. Two are answered instead, since leaving them is a wrong answer: the download of the STEMS engine's data `Yes` (`No` switches stems off, which a mix mutes voices with, §5.3), and the analysis settings `OK`. They are answered before any other is touched: a modal dialog holds the others up, and an Escape meant for one of them is its. Of the rest each is tried until one goes. The browse keys dismiss before every press (`scenario::clearing`), as none passes a dialog and they bring some up: peeking into iTunes on the way to Spotify shows a notice | the dialog gone; one whose only way out is `Exit` is left and said, since that quits rekordbox |
| `source` | the browser on Spotify or TIDAL | Spotify by its tabs — `Your Library`, `Made to DJ`, `Recents` across the top in place of a root, two of them read at one height, since the selected one is drawn white on blue and a reading has no word of it (BlackWorld, 2026-12-03); TIDAL by its tree's root (`▼ Tidal` read as `V Tidal` counts), the tree scrolled to its top first, as rekordbox keeps each source scrolled where it was left. Found by clicking the source strip's icons in turn — the longest run at one pitch down the browser's left edge — and remembered; a root beside `Log in` is the source signed out — the strip between root and list read again on its own when a whole look misses the small boxed button |
| `open` | a playlist open: Spotify → its Your Library tab → it; TIDAL → My Collection → Playlists → it | Spotify's tab clicked where it is read, or placed by the pitch of the two read; each TIDAL folder opened by selecting it and the right arrow; the tree scrolled to a name not showing; the list's title `NAME (N Tracks)` |
| `refresh` | a playlist read again from the service | left — for its folder, or Spotify's Made to DJ tab — and opened again: a streaming list is fetched as it is opened; the two buttons beside a source's root are its account's, and the circular one asks to log in with another account, so neither is clicked |
| `rows`, `select` | the open list's rows; one selected by title and artist | rows parsed under the column headers, the list told from the tree by the headers no tree item is named (`#`, `Preview`, `Artwork`, `Track Title`) |
| `link`, `link_on` | Ableton Link's state; on | the top bar's `LINK` drawn blue; clicked only when it is not — rekordbox keeps no setting for it |

The fake rekordbox the commands are tested against (`drive::fake`) lays itself out as BlackWorld's
does and has a real one's faults: a click that does not take, a dialog that comes up mid-way, a source
signed out, a tree too long to show, a tree left scrolled down, Spotify's tabs with the selected one
unread, a track the service has that the list shows only once opened afresh, and an account button
that logs the source out.

Every situation the hands meet in rekordbox — window state, layout, sources, the tree, refreshing,
the list, loading, the top bar, recovery — is listed in `docs/zenj_scenarios.md` with the test
holding it against the fake and what the real rekordbox showed.

`zenj_screen` exposes all of it: the commands by name, and the primitives `read` and `look` (a region
at full size), `click` at a point or on words named, `wheel`, `type` and `key`. For a window it does
not know, `covers` lists what stands in front of rekordbox, and `desktop: true` makes `look`, `read`
and `click` the whole desktop's, so it can be studied and answered. `zenj screen
'<json>'` runs the same acts from the command line.

**The open list must be in its own order.** rekordbox's memory gives a list's rows in the order of their
numbers whatever column the screen sorts them by, so on a list sorted by title a row counted to is another
song's: in the rehearsal of 2026-12-26 Radio Crash went on for Miami 2 Ibiza. A click on the sliver of a row
showing under the headings most likely sorted it. So no row is clicked nearer the headings than three quarters
of a row (`drive::search::first_row`), and before a row is chosen the numbers down the list are read, and `#`
clicked when they do not run on (`Drive::in_own_order`).

rekordbox's preferences are a plain XML file (`rekordbox6/rekordbox3.settings`, `<VALUE name="…"
val="…"/>` lines) that ZenJ sets while rekordbox is closed (`rekordbox::settings`), as it puts its
MIDI mapping in: stems on (`TrackSeparationEnable`, off on BlackWorld as found: for a person at the
decks, on the tracks that are not Spotify's), and the analysis of every track loaded to cover its tempo, its phrases and
where it is sung (`trackAnalysisSettingsBpm`, `…SongStruct`, `…VocalDetect`; the last off as
found). Ableton Link's switch is not among them, so it is the screen's.

For the browser in memory — where its source, its tree's selection and its list's rows are kept, so a
night needs no screen at all — `zenj offsets find <class> [depth]` lists every global of rekordbox's
pointing at a live object whose class's name holds the pattern, each laid out by its fields: the way
the deck reader's chains were started (`browse::BrowseListManager`, `browse::BrowseTreeManager`,
`BrowseMediaSelect`, `db::ListDataPlaylist`). On rekordbox 7.2.19 no global points at those
directly: they hang one object below the global `05F38738`, a `browse::BrowseBasicView` — its +220
the `BrowseMain`, +238 the `BrowseListManager`, +240 the `BrowseTreeManager`, +5F0 the
`BrowseTreeViewer`, +5F8 the `BrowseMediaSelectView` (BlackWorld, 2026-12-03). Which of their fields
is the list's cursor or the tree's selection is found by what moves, not by a guess:
`zenj offsets probe <global> [hops…] --press <control>` reads an object and those it points to, sends
the control over MIDI a few times, and says every field that moved, with its values in turn — one
that steps by one with each `browser.down` is a cursor. MIDI reaches rekordbox with its desktop locked,
where the screen's input does not. Probed so (2026-12-03), nothing within two objects of the view
says which pane the encoder moves, and no field there stepped with the tree's selection or the
list's cursor. They were found instead on the browse tree's own items, found by class, and on the
display data's place (§6.2, *The browse keys, steered by memory*).

What else rekordbox keeps — every deck's full state, the playlists, the selected row — is mapped by
class, so the map holds across releases. MSVC's run-time type information names each C++ class with
virtual functions and links the name to its objects' vtables: `zenj offsets classes <pattern>` lists
every class of the executable whose name holds the pattern with its vtables
(`rekordbox::binary::classes`, by name, never by address); `offsets instances <pattern>` finds the
live objects of those classes on rekordbox's heap by the vtable in their first word and lays them out
(`deck::heap`); `offsets text <words>` finds where the heap holds a known text — a title on a deck —
in UTF-8 or UTF-16, with the object and field it lies in and who points at it; and `offsets refs
<address>` who points at an object. A field is then recorded by its class, its offset and the shape
of what it holds — a pointer to an object of a named class, a string — so a release that moves it is
caught by the shape not holding, and the field found again in the same object by its shape.

The screen is worked only while it is there: before every picture and every input zenj checks that
its Windows session is connected and unlocked, and its input desktop its own, not the sign-in
screen's (`screen::session`). A session whose remote connection dropped is not drawn — Windows hands
back its last frame, minutes old, which reads as now (BlackWorld, 2026-12-03) — and takes no input; a
locked one shows Windows' lock screen in front of rekordbox on its own desktop, so the lock is asked
of the session (`WTSSessionInfoEx`), not read from the desktop's name. Either is said as a fault,
never read through. On BlackWorld a scheduled task, run as SYSTEM on every remote disconnect, moves the
session to the console (`tscon <id> /dest:console`), so closing a remote window leaves it drawn and
taking input; the account's lock on idle and on wake must be off for the night.

zenj declares itself per-monitor DPI aware before it measures, draws or clicks a window: a
process that is not is given windows scaled down by the display's scaling, and pictures their top
left alone. OCR straightens a picture it finds skewed and gives its boxes in the straightened one, so
each box is turned back by the angle it reports (`TextAngle`).

## 7. Failure

### 7.1 The rule

The floor is never silent. Every failure degrades a level and says so on the screens; none stops the
music.

### 7.2 What fails and what happens

| Fault | What happens |
|---|---|
| Internet drops | Files bought play on (§4.1), and nothing streamed does; requests stop arriving and the screens say so |
| A request is not on TIDAL | Answered, not dropped: "not on TIDAL — closest: …" on the screen and in the chat |
| rekordbox runs as administrator, as its updater starts it | The reader is blind and says so; close rekordbox and open it the ordinary way |
| Deck reader is blind (§4.2) | ZenJ mixes nothing while it is; the deck on air plays on, and ZenJ mixes again once the reader sees |
| A load cannot be confirmed (§6.2) | After the loader's tries its track is given up, never offered again, and another chosen |
| Spotify gives no songs (§6.2, `brain::outage`) | The first song not given is given up for another; from the second in a row the next is kept, and asked for again after 20 s, 1, 3 and then every 10 minutes until one loads; the track on air is held in a loop meanwhile (§7.3). From the second on ZenJ turns to TIDAL as well (§4.1, step 8), and plays from there until a person turns it back; with too few songs ready there it goes on asking Spotify |
| The service does not have the next (TIDAL's search comes back without it from both playlists) | Given up at once, late or not, and another chosen with the time left (`Brain::absent`) |
| The next is late (§7.3) | Given up for another, chosen from the shortlist at once, without asking Zen |
| Zen does not answer in time | The shortlist's top entry is taken (§5.2) |
| `zenj` crashes | `zenj-watch` starts it again; rekordbox keeps playing the loaded track, and ZenJ picks the night up from what the reader sees |
| The driver takes the card from the screens, or a frame fails | The windows are closed and opened again on a new device after 2 s, and at up to 30 s apart while that fails (`screens/again.rs`); the decks are mixed on meanwhile |
| rekordbox crashes | Opened again by ZenJ while it mixes or the decks are lent (§6.3), once it has been gone 3 s and then every 30 s until it runs (`Rekordbox::keep_open`); one somebody asked closed stays closed. Its decks come back empty, and ZenJ opens on them (§7.3). With the decks a person's by name it is opened by Zen (`zenj_rekordbox`) or by hand. The crates live in TIDAL, so nothing is lost |
| motherd is busy or restarting | No effect: `zenj` needs Zen only for choices, and falls back to the shortlist. The lights' owner moves to another agent and the show goes on (§9) |

### 7.3 Watchdog

The conductor checks, every bar: the on-air deck has more than 32 bars left or the next track is
loaded and its plan is armed. If not, the next is late: the conductor says so once, publishes why
(`late`, shown by `zenj_now`) for as long as it stands, and says when it is ready again. The brain
recovers: a next not on its deck within 15 s of being found late (`LATE_GRACE`) is given up, never
offered again, and another is chosen at once from the shortlist — no time to ask Zen — loaded and
armed; one the browser could not be made ready for already is given up as soon as it is late. It is
not given up while the browser is being made ready for it: the browser is one cursor,
and another next would only wait behind it. A next that is loaded but not armed is armed again.

**The track ran out.** When the track on air plays to its end with nothing mixed in, the next is
started cold as soon as it is on its deck, its EQ at rest and its way to the master open
(`Command::Start`), and at its own tempo: with nothing on air a track waiting at its start is put there
at once, whoever starts it (`Command::Open`). One not yet chosen is chosen at once. A track stopped
before its end, by a person who then left or on the screen, is followed the same way once nothing has
played for 3 s with the decks ZenJ's (`STOPPED`). The deck started leaves any loop it waited in: a
blend let go of may have set one for its way in.

**Bare decks.** Given the decks with nothing played yet, ZenJ opens the night itself: with the song a
person left cued at its start, else with one it chooses, in a night that walks its ranking from the
rank an even walk from the doors would have come to by then. It does the same when the deck its track
was on is empty, rekordbox having been opened again. A track that a failed load left on a deck is
nobody's cue, and opens nothing. Newly opened, rekordbox shows its own collection, drawn sorted by a
column while memory gives its rows unsorted: no row is chosen there, and a song is searched for on its
service instead (`scenario::search::show_found`), once rekordbox has started (`Drive::started`, 40 s at
most). Out of sight, rekordbox is asked for nothing, and
what was loaded, made ready or not found in it is forgotten.

**The track on air held** (`conductor::hold`). With ZenJ mixing, no plan armed and 24 bars left, the
track on air is looped over four bars, begun on a phrase of four, until a plan is armed; then the
loop is left and the track plays on into the blend. The set's last track plays out.

**A deck that plays unheard** (`conductor::channel`). A crossfader or a fader left down silences a
deck that plays, and nothing else here would notice. While ZenJ mixes and no plan moves the mixer, a
deck on air whose on-air lamp is out for two bars has its way opened — crossfader in the middle,
filter open, fader up — and it is said. The crossfader is put in the middle as ZenJ is given the
decks, too.

### 7.4 The ladder

**ZenJ** (brain + conductor, recovering from its own faults, §7.2–§7.3) → **a person**. There is no
Automix rung and no *NYE Live* playlist: a fault ZenJ meets is one it recovers from, not one it
hands down.

The lights are not on this ladder (§9). They hang off it: whatever rung the decks are on, the
house's show follows the deck on air, and a light failure changes nothing above.

## 8. Screens

Four outputs: three monitors on BlackWorld's card and the TV on a fourth, wired output (an adapter
if the card's outputs are DisplayPort) — not cast, which adds seconds of delay. One borderless window per output, rendered with `wgpu`:
the whole monitor, or, where rekordbox stands on it (`beside_decks`), the right half of it above the
taskbar (`screens/place.rs`). rekordbox is given the left half each time it opens, whatever size it
was closed at, so that what is drawn of it meets the scenes, and then left: a person who moves it
has it where they put it (`rekordbox/screen/stand.rs`).

- **Scenes**: `lactea` runs the MilkDrop preset library in Rust, so there are thousands of scenes
  from the first day: projectM's *Cream of the Crop* pack, 9,791 of them (`presets`), and its texture
  pack for the pictures some draw with (`textures`, `screens/pictures.rs`).
- **What each scene looks like** is measured, since a pack says nothing of a preset but its name and
  its folder: every one is drawn off screen to a steady beat (`tests/scenes.rs`), and how bright it
  is, how much it moves, how far it swings within a beat, its colour and how long a frame takes are
  kept a line each in the scenes' list, `kb/nye/scenes.tsv` (`list`, `screens/look.rs`,
  `screens/catalogue.rs`). One that is black, stands still, does not load or is too slow to fade
  between two of is not in the list, and one not in the list is not shown. A list that names nothing
  on the disk is a fault, said as ZenJ starts.
- **None that flashes is shown**, at a drop either (`Look::flashes`): one where the mean pixel changes
  by more than 0.08 of the most it could ten times a beat, which is a strobe on the beat or off it,
  or whose light or motion swings within a beat by more than 0.8 of its mean. That leaves 2,333 of the
  6,889 in the list, and how lively a scene is is its place among those.
- **How each scene moves to a beat** is measured too (`tests/dances.rs`, `screens/dance.rs`), and kept in
  `kb/nye/dances.tsv` (`dances`): each is drawn to a beat at 90 BPM and at 120 and then with the kick
  taken away, and what is written is how much of its coming and going the beat tells, how long after
  the beat it moves the most, how much of its movement is left when the kick stops, how much it jumps
  from frame to frame, and its shape — how fine, how much in the middle, how alike its halves, how
  much of the screen it covers. Its look in the scenes' list is taken from the same run. A scene
  without a dance is not shown.
- **Zen picks a song's scenes** (`screens/asking.rs`, `visual/picked.rs`): one for each of its parts —
  its edges, verse, build, chorus, high point and breakdown — of the seven of each that suit it best by
  what is measured, told to it in words made from the measurements (`screens/told.rs`); and whether the
  screens go black before the drop. It says the idea that ties them together first, and picks to it.
  A scene picked for other songs, ahead or on the night, is offered after those that are not. The ranking's songs are picked
  for ahead of the night (`tests/picked.rs`, `kb/nye/picked.json`), by the ranking's names, so either
  service's recording has them. Another song's scenes are asked on a conversation of their own, deleted
  once idle, twenty seconds after it is loaded, for its mix is asked first (`screens/picking.rs`). The
  screens never wait for it: with no answer, and for a part with none, they choose as below.
- **The scene suits the music** (`screens/choose.rs`), chosen as it plays and scripted for no song.
  What is known of the music is where it is in its track (`visual/moment.rs`): the section from
  rekordbox's phrase map, how hard that section hits, the key's colour and the genre. Those are the
  same the house's lights are given (`music/feel.rs`, §9), so the room and the screens say one thing.
  Liveliness weighs the most: a drop has the scenes that move and strike the most, a breakdown the
  calm and dark ones. Then the colours the lights take from the key, for a scene that is of one: the
  key's own, its neighbour in a breakdown or a bridge, and its contrast as well on a chorus; how it
  goes with the beat at the song's own tempo, the most in a build or a chorus and half as much in a
  verse, and how smoothly it glides where the beat rests; the pack's own families (*Dancer*, *Hypnotic*, *Sparkle*, …) against the section and
  the genre; and chance.
- **A scene that draws a thing is preferred** — a dancer, a skull, a shoal of fish — to one more pattern
  (`screens/figure.rs`, `choose::FIGURE`, 0.6 where chance gives 0.5 at most): a room looks up at it.
  A preset is one when its shader puts one of the texture pack's pictures of things on the screen, or
  when it draws a shape of 50 parts or more with eight or more placed by their number, which is how
  a jointed figure is drawn. The 283 of them in the scenes' list are named in `kb/nye/figures.txt`
  (`figures`), written by `tests/figures.rs`. How lively it is still weighs more.
- **It changes when the song does, and at no other time** (`screens/scene.rs`): as another song comes
  on, and as a song goes into another part — a build, a chorus, a breakdown, its high point — however
  long that is. Sections that run on alike are one part (`Moment::part`): a second build after a
  build is no change. A chorus that hits is cut to on its first beat; a breakdown is faded into over two bars; the rest
  fade over one to four beats. A scene is up eight bars at least, four where a
  chorus comes in, so a short part goes by under the one that is up and a deck jumping about does not
  flicker the screen. A track keeps its scenes: its second chorus comes
  back to what its first showed. No scene of the last 400 is shown for another track.
- **A soft song is shown softly** (`Moment::drive`). How hard a section hits is said against the rest
  of its own song, so the chorus of a ballad is as strong as a drop. How hard the whole song drives,
  from its energy — none at 0.4 and under, all of it from 0.8, and all of it for dance music whatever
  its energy, which with no card is an estimate — says how it is shown: of the rest only a song at
  0.7 or more has a high point with the fierce scenes; under 0.6 nothing is cut to, and every fade is
  over two bars or four; and with no drive a scene is up 16 bars, 8 into a chorus, through as many
  sections as that takes.
- **The visual feed** (`zenj/src/visual/`) is made from the decks, not from sound, so it is there with
  the stereo off. Every playing track's low, mid and high come beat by beat from rekordbox's own
  waveform of it (§5.3), at the deck's beat, through the mixer as it stands: the faders and the
  crossfader, the EQ and the filter, wherever a hand or ZenJ last left them. So a blend moves the
  scenes with both tracks and a bass cut takes the bass out of them. lactea reads samples, so the
  bands are given to it as three tones (`visual/tone.rs`): the low struck on the beat, the high on the
  half beat, the mids held. Each is where a scene listens for it, and that is not where a mixer has
  it: to MilkDrop all under 4 kHz is bass, the 4 kHz above that the mids and the next 4 the highs. A
  test holds them to it by lactea's own analysis. With no named track playing, the captured audio (§4.4) moves the scenes. The lights read the same:
  a section's energy is half its kind and half how loud its beats are (`music/feel.rs`), and their
  reactions are the same mixer's moves, ZenJ's as well as a hand's.
- **It goes black in the pause before a big drop** (`visual/hush.rs`, `screens/dark.rs`). Where a
  driving track's bass is under 0.35 of its fullest for two bars or more and a chorus lands with 0.6 of
  it, the picture and its words fade over two beats and are black for two, and the drop's first beat
  has it all back, on a new scene. It is for the pause a room holds its breath in, so only the hardest
  such drop of a track has it; none while the deck loops or the room hears another deck, and none
  under midnight's own picture. The house's lights keep their own show through it.
- **The layer we own**: now playing and next, a request arriving ("Yen's request is up next"), Zen's
  one-line reasons, who has the decks (§6.3), and the midnight countdown, which takes over every
  screen from 23:59:00.
- **Midnight is drawn, not written** (`screens/midnight.rs`, `midnight.wgsl`): over the scene, one
  shader draws the last minute as numerals engraved with fine lines, struck large each second, inside a
  clock whose sixty marks go out one by one, a comet sweeping the second and rings of lace turning
  against each other. The last ten seconds turn gold and send a ring and rays outward on each. At
  midnight it flashes to HAPPY NEW YEAR and the year in gold, with fireworks going up behind it and
  gold falling, for a minute. The words are set by glyphon and handed to the shader as distances from the letters'
  edge (`screens/glyphs.rs`), so they are lit and engraved at any size. A frame of it takes under a
  millisecond on an RTX 3090 at 2560×1380 (`tests/midnight.rs`, which also writes it as pictures).
- **Ahead of the beat.** Each screen keeps its own beat clock (`zenj/src/beat.rs`) on the deck
  reader's snapshot, read every frame — never the live view's beat, which is half a second old by
  the time it is published — predicted between readings and coasting through a gap in them for two
  bars. A scene change begins early by the screen's lag (the TV's measured `latency_ms`) and by how
  long its preset loads have been taking, the slowest of late counted (`screens/ahead.rs`), and the
  next preset's file is read off the render thread one change ahead, so no change waits on the disk.
- **The end of the world.** On New Year's Eve the main screen is Battle Cities' Phase 20: the set
  builds to midnight, and on the midnight drop Zen levels the game's planet on the beat, then hunts
  down what is left until the last time zone reaches the new year. Until then the game's planet is
  dark and lit by stage lights playing the room's show (§9): the show is scheduled on the decks'
  beat grid, the same grid ZenJ sends ahead for Zen's strikes, so the bulbs and the planet change
  on the same beat. Anyone in the game can listen to the set.
  Designed in Battle Cities' `docs/gameplay/the-end.md`. ZenJ's side (BlackWorld) is the
  `end/beats` schedule on the gateway's bus, the last words on an exact beat, and the stamped
  stream; the interface and dates are in `docs/gameplay/the-end-plan.md` there.

BlackWorld is not reserved while rekordbox is open (§3.1): its builds, ingest and calibration share
the cores and the card with the decks and the screens. Keeping heavy work off it during a set is a
choice made at the time.

### 8.1 Other computers of the house

`zenj.exe` started with nothing said, on any Windows computer of the house, joins it: its first monitor
shows ZenJ's screens and its own lights join the house's (§9.3). It is one file with nothing to set, had from the page
(§14.1). Another monitor, or a television's lag, is said in a file: `zenj follow zenj/follow.yaml`.

- **It finds ZenJ by asking** (`follow/seek.rs`): a datagram to port 8099 of every private network the
  computer is on, which the ZenJ with the decks answers. It asks again whenever it no longer hears it.
- **It takes the scenes from ZenJ** (`follow/kit.rs`): the presets listed, their pictures and the night's
  midnight, as one archive on `GET /v1/zenj/kit`, kept in `%LOCALAPPDATA%\ZenJ` and taken again only
  when ZenJ's is another.
- **The house alone is served** (`follow/feed.rs`): a listener of its own on port 8099, which answers private
  addresses and refuses the rest, and is no route of the gateway's. It needs no sign-in, as all there is
  to do is look. The machine with the decks must let port 8099 in, TCP and UDP; a follower needs nothing let in
  for the frames, and without its pulses it has the same from them.
- **Its lights do not wait on its screens**: they are processes of their own, the screens begun again when they end.

No picture crosses the network.
ZenJ serves what its own scenes are drawn from on `GET /v1/zenj/follow`, a line of
JSON 30 times a second: the decks as read, the mixer, what the overlay says, the night's time,
and each track's sound and sections once as a deck loads it (`follow/frame.rs`). The follower draws the
scenes with its own card, so they are as sharp as ZenJ's own and lead by that television's `latency_ms`.

- **The same show.** Its first screen draws its scenes by the same seed as ZenJ's first, so it mostly
  shows the same ones; one begun mid-night has another history and may differ until scenes repeat.
- **It keeps ZenJ's time** (`clock::follow`), a rehearsal's too, so the countdown is in step whatever
  its machine's clock says. Midnight comes with the scenes, so it counts down with no word from ZenJ.
- **What must be fresh goes by datagram** (`follow/pulse.rs`): the beat of each deck, the mixer and the lights, 125 times
  a second over UDP, straight from one machine to the other. Each says the whole of it, so one lost is
  skipped and never sent again, and one overtaken is dropped; the beat runs on between them. The follower
  says where it listens as it connects, and pulses go only to an address of the house. Where none get
  through, the frames carry the same.
- **A gap is not seen** (`follow/run.rs`): the beat runs on by itself for up to 90 seconds, and the
  connection is made again every two. After that the scenes go on with no music until ZenJ is back.
- **Something else is on the television while the scenes are not up** (`follow/behind.rs`, the file's
  `behind`): a program the follower keeps running underneath. ZenJ says when the scenes are over it
  (`party/shown.rs`): while a set is on, in the hours of `tv_scenes` in `zenj.yaml`, by its own clock, a
  rehearsal's too. The scenes' window is then above every other (`on_top`),
  so what is behind cannot come in front of it, and it is there at once when they close. On the party's
  machine it is Battle Cities spectating by itself (`battle-cities --tv`,
  `battle-cities/docs/gameplay/spectate.md` §5): the day's battles until eight in the evening, then the
  scenes; the game again from 23:00 to 23:30, when Zen attacks; and then the scenes, with their countdown
  and new year, until morning. An admin switches it by hand on the page's Visuals, a set on or not, and
  the switch stands until the next of those times, or the set's end. Its effects are always heard
  through the television, and its music only while no deck plays, twenty seconds after the last: the follower tells it so every
  two seconds (`drive`, the game's `bc.volume`). The program is looked for every five seconds by its name and
  begun when it is not there.
- **A television off or unplugged is no fault**: every two seconds the window is put back over its
  monitor where it is not (`Screens::fit`), and the machine's display is kept from sleeping.
- **A display that changes mode does not stop the picture.** A frame the driver calls less than ideal is
  shown and the surface fitted after it; a window that has shown nothing for two seconds has its surface
  made again. This is every ZenJ screen's, the master's too.
- **It is up while ZenJ says so** (§14.2). Told the set is over it ends, and the one started after it
  waits with no window and no work for the card until the next.
- WhiteWorld's is started at log on by the task `zenj-follow`, through `zenj-watch`, which starts it again if it
  stops. The gateway's cluster and keep know nothing of it.

## 9. Lights

**ZenJ drives no bulb** (decided 2026-12-01, `docs/house_lights.md` §2). The room's lights are
the house's: npcd keeps the show in the moon world — its timeline of scripts, written only by the
world's leaseholder — and one agent owns the lights at a time, by a claim, drawing that timeline
on the bulbs and signing every change with the home's key, which the world keeps. ZenJ's part is
to say **what plays**, on the gateway's bus (`dj/song`, `zenj/src/lights/feed.rs`):

- **a deck on air**: the track's map as the decks know it — its live tempo, the instant of its
  first beat on the house's clock, its key, a genre from its tags, rekordbox's phrase map, and a
  high-energy track's chorus as its drop — from which npcd schedules a script on every section,
  each build paced to land on its drop;
- **no deck on air, music in the room**: its mood as heard (`zenj/src/room/listen.rs`): loudness,
  the low end, how strongly it beats and its tempo, over the last eight seconds;
- **silence**, after which the room is handed back.

While the world's lights follow the music (`lights_follow`), npcd asks every two seconds and lights
a track that is new or moved on its grid — a loop, a jump, the tempo pushed — and a mood that
moved. ZenJ also says **what the hands do** (`dj/react`, `zenj/src/lights/react.rs`): the decks
and the mixer looked at every 10 ms, and each bass kill and return, loop, release, filter move,
hot cue, blend and track loaded said as a reaction on the next sixteenth, answered to an ask npcd
holds open so it reaches the lights within that sixteenth (`docs/house_lights.md` §6.6).
Everything below about the bulbs themselves — their rate, their signing, the room's plan —
is `docs/house_lights.md`'s; ZenJ holds no key and opens no socket to a bulb.

The party room has about twenty adjustable spotlights on a ceiling track: E27 sockets, A60 globes
in deep black cowls, aimed in fixed directions. They are being refitted with **WiZ Colour A60 E27
Gen 2** bulbs (Signify 929003601001 / WIZ601001): 806 lm, RGB plus tunable white, dimmable over
WiFi, 2.4 GHz WiFi and BLE. Twenty-two were bought — twenty fitted, the rest spares. The wall
circuit stays at full power: every dim is a message.

Control is WiZ local UDP JSON on port 38899: `setPilot` with `r,g,b`, `dimming` (10–100), `temp`
and `state`, and `sceneId` and `speed` where a scene wants them; `getPilot` for status; heartbeats
on 38900 after `registration`. The WiZ app must have "Allow local communication" ON (Settings →
Security). A read needs nothing more, but firmware 1.38 takes a `setPilot` only signed with the
home's key — `sigTs` in the params and an HMAC-SHA256 of them as `hmac`, the key the
`udp_signing_key` of the app's local-integration export (`effector_bridge::proto::wiz`,
`Pilot::signed`) — and refuses an unsigned one with `-32602 Invalid params`. Community-measured
latency is ~20–50 ms, which spike 8 measures here rather than trusting.

### 9.1 Midnight

The midnight track's drop lands on 00:00:00 (§5.1), and its map says so: the drop is a section
like any other, scheduled on its beat with a hit. ZenJ sends one more moment on that second
(`lights/midnight.rs`): every light in the house goes out, and they come back to full over fifteen
minutes (`docs/house_lights.md` §6.6). Both
full rehearsals rehearse it with the lights following.

### 9.2 Lights never touch the audio

Nothing in ZenJ waits on a light, and nothing on the audio path reads one: the feed is answered
from what the deck reader and the room already publish. A show that fails — no agent can be
reached, a bulb gone — changes nothing on the decks; the owning agent drives the bulbs that answer
and leaves the rest (`docs/house_lights.md` §2).

### 9.3 The computers' own lights

Every computer ZenJ runs on, the decks' own and each follower (§8.1), joins its lights to the house's
(`zenj/src/rgb/`): what the bulbs are told, in the order they hang round the house, goes along each
row of LEDs, so a lap of the house is a lap of the ring. They are found, not configured:

| Lights | Driven by |
|---|---|
| MSI motherboards, with all that is plugged into them | `rgb/mystic.rs`, and the newer ones' headers `rgb/mystic_ports.rs` |
| SteelSeries QcK Prism mats, Razer DeathAdder Elite | `rgb/desk.rs` |
| Anything OpenRGB drives, on a computer where it runs with its server on | `rgb/openrgb.rs`, in place of the others |

- **They are borrowed.** A device is asked how it is lit as it is taken, and lit so again when it is let
  go. They are the show's while a deck plays or the house's lights play a show by themselves, and let go five
  seconds after it ends, as the screens' idle scene comes up (§14.2). The house's everyday look is none of
  theirs, and nor is its lights being switched off. A mat cannot say how it was lit, and is left dark. One of the newer MSI boards
  whose lights are switched off is not taken at all.
- **They are put back however ZenJ ends** (`rgb/keeper.rs`): a process of their own, `zenj-lights`, drives
  them, and puts them back when what feeds it is gone, killed or fallen over too.
- **Only a board known to take a report is sent it**, and only once it has answered with one of the right size: a wrong
  write has ruined such controllers. Nothing is ever saved to a device.
- Each device has a thread of its own, so a slow one holds up no other.
- **A newer MSI board is told a colour for each header, not for each LED.** Its controller takes eight bytes a
  millisecond (measured on an X870E, 2026-12-29): every LED of its four headers is 373 ms a change, a colour
  for each header 39. A fan on a case's own controller is not the motherboard's to light.
- `zenj rgb show` takes them through under a minute of a made-up set, with nothing playing: each primary, a
  verse, a groove, a build, a drop; and puts them back.

## 10. Models

| Model | Used for | When |
|---|---|---|
| Zen (motherd's model) | choosing among the shortlist, the set plan, reacting to the conversation, the write-up | live, per track |
| An audio embedding model | "sounds like" similarity between tracks (§4.3) | offline, once per track |
| Beat This! (MIT) | beat and downbeat check where rekordbox's grid is doubtful | offline |
| HTDemucs | stems, for the visuals to follow vocals and drums separately | offline; optional for New Year's Eve |
| Stable Audio Open | generating sound effects for the sampler | before the night; the effects are files |

Offline models run in motherd's candle engine where a port exists (candle already runs audio codecs:
`encodec`, `dac`, `snac`), otherwise once through ONNX Runtime. Nothing heavier than Zen's own call
runs during the set.

## 11. The night

- **The house in Party** (`docs/house_modes.md`): rekordbox open. BlackWorld is not reserved for
  it; whether to hold deploys, builds and ingest off BlackWorld for the night is decided on the
  night.
- **Freeze, 2026-12-20**: the rekordbox version rehearsed on is held with its update check off; `zenj`
  and the map file are frozen with it, and so are the room's plan and the bulbs themselves —
  §16.5 asks whether their internet access is cut at the same moment.
- **Files for the night's key songs** bought and in rekordbox before 2026-12-30: nothing streamed plays with
  the house's internet down (§4.1).
- **Two full rehearsals**, each at least four hours with a midnight run-in, before 2026-12-20, both
  with the lights on (§9.1).

### 11.1 The stereo

The FLX4's master goes by RCA into the house's stereo, a Pioneer VSX-935, on its CD input. ZenJ
drives it (`stereo`). It finds the stereo on the network by its model: SSDP's search from its
own address on each house subnet, and the UPnP description each device serves
(`effector_bridge::proto::ssdp`, shared with the house's survey). The VSX-935 serves
`<manufacturer>Pioneer</manufacturer><modelName>VSX-935</modelName>` and calls itself "Living
Room speaker". It does not answer eISCP's own discovery question (`!xECNQSTN`), over UDP or TCP
(2026-12-03). An address the router changes is followed.

**The volume is the display's decibels.** The receiver steps its master volume in half decibels,
`MVL00`–`MVLC8`, and its display shows a step as `steps / 2 − 82`. It answered `MVL68` while it
showed −30.0 (2026-12-03). The house's levels are −25 as a set begins and −15 at its loudest.

**It is off until an admin switches it on** (John, 2026-12-31), with *Turn the stereo on* on the page
(Home and Lights, `party::run::switch_stereo`), before a set or in one. Nothing else of ZenJ's turns it on: not
the start of a set, which then plays to *Listen live*, the lights and the TV alone. Switched off, it
goes to standby with its input and volume as they were. The end of a set switches it off, so the next
one begins silent again; a `zenj` begun again in the middle of a set goes on with the switch as it was.

**Switched on, the decks hold it** (`stereo::hold`). npcd's decks terminal still asks ZenJ on the bus
topic `dj/stereo` — `take` when a mind or a person connects, `release` when they disconnect — answered
`{ok, line}`, and neither moves the switch: a `take` of a stereo switched off is refused.

- **Taken**, the stereo is remembered as it stood (on or in standby, its input, its volume) and
  put on, on CD, at `stereo.start_db`, −25. The volume plan is made then, beginning at that
  moment at −25.
- **Checked every minute.** While the decks play, the volume is set to the plan's level.
- **A hand on the volume moves the plan's start.** A volume that is not the one ZenJ last set
  was turned by someone: the plan is made again from that level, now, to the same turns still
  ahead.
- **Another source ends the hold.** A stereo found off CD had its source changed by a person:
  every deck that plays is stopped, the remembered volume is put back on the source they chose,
  and the decks hold the stereo no longer. A stereo put in standby ends the hold with nothing
  moved. Either switches it off.
- **Let go**, the stereo is put back as it was: its input, its volume, and standby if it was in
  standby. It is turned down before its input changes and up after, so neither input is heard louder
  than it was. One already in standby is left there.

**Through a set the stereo is kept on** (`stereo::wake`). A receiver puts itself in standby after its
hours, which on 28 December 2026 came in the middle of a set. While ZenJ has the decks and music
plays, and it is switched on, it is read every second, and one that has gone off is switched back on, no louder
than it was. Asked this often the receiver hangs up on some of the asking before it has said its power, and it
is asked again at once. One switched off is left off. One that
goes off again after three wakings in ten minutes is left off too, since it may be protecting itself
from the heat; to have it off during a set, switch it off on the page.

**A set for the whole house holds it for as long as the set is on** (§14.2), once switched on. It is taken at
`start_db` and climbs with the night's plan; a rehearsal's stays at that level, since the hour the
turns are written for is not the hour it is. A stereo held already keeps its volume and follows the
new set's plan from it, and so does one a `zenj` before this one held. While the set is on it is
read every second: gone off it is switched on, on another input it is put back on CD, and nobody's
letting go of the decks gives it back. The volume stays anybody's to turn.

**The plan's turns** (`stereo.volume` in `zenj.yaml`) are levels against the clock, like the
energy curve. From the moment of taking, the level runs in straight lines to each turn still
ahead and holds past the last; a night whose last turn has passed gives way to the next:

| When | Level |
|---|---|
| taken | −25, `start_db` |
| 20:00, the doors | −25 |
| 00:00 | −15, crept up to from the doors |
| 01:00 | −15 |
| 02:00 | −35, eased down to from one, then held |

`zenj_now` says the stereo, the hold and the plan, and what the stereo goes back to. `zenj
stereo` prints every UPnP device on the network, the stereo read, and the plan the decks would
make taking it now, moving nothing.

The house's Party mode also switches the stereo on and to CD (`house/moon.yaml`, in the private
mind). Its receiver verbs take the same decibels: `receiver_volume {db: "-30"}` — a string, as every number a mind's act carries is, read as a
number by the bridge.

## 12. Spikes, in order

Each is a day or less and decides something.

0. **The machine.** rekordbox installed (7.2.19, done 2026-11-08), the FLX4 on USB, the monitors and TV cabled, John
   signed in at the console with automatic sign-in, and a test program started "at log on" playing
   through the FLX4 with no RDP connection.
1. **TIDAL playlist → rekordbox.** Add a track to a TIDAL playlist through the API; time how long
   rekordbox takes to show it, during Automix. Then removal and reordering through the API. Confirm
   that rekordbox analyses TIDAL tracks (§4.1) and that Automix plays them.
2. **Audio capture.** Capture the FLX4's output while rekordbox plays (WASAPI loopback), in both of
   rekordbox's audio driver modes.
3. **Virtual controller.** A virtual port learned in rekordbox alongside the FLX4: does each learned
   control act, and does a physical touch after a software move behave as §6.3 assumes?
4. **Deck reader.** Locate deck state in the installed rekordbox's memory; validate across load, play,
   sync, and both decks.
5. **Closed-loop load.** Browser to *NYE Next*, load, confirm through the reader.

6. **Lights: fit and dimmer on one fitting.** One bulb in one cowl, on the track, dimmed through
   its whole range. Decides that the cowl does not trap the heat, that the bulb reaches the dim floor
   the map assumes, and that the socket is really E27 in that fitting.
7. **Lights: the fleet.** Pair all twenty-two, turn on local communication, name each bulb in its
   spot of the room's plan. Decides whether every bulb is found by its hardware address and
   whether the fixture map is real rather than hoped for.
8. **Lights: rate and latency.** The highest sustained `setPilot` rate per bulb before drops and
   lag, and the end-to-end latency from a sent datagram to light in the room. Decides the rate the
   show is drawn at and each bulb's lead (`docs/house_lights.md` §6.5, §6.8).
9. **Lights: the beat test.** Pulse on every beat of a test track, four bulbs, then all twenty.
   Decides whether the bulbs land together and whether one bulb's lag differs from its neighbours —
   which is what a chase looks like when it is wrong.
10. **Lights: a four-hour soak.** The house's show following a rehearsal. Decides whether bulbs
    drop off the network over a night, and whether the owning agent's stage leaks.

## 13. Build order

| Dates | Work |
|---|---|
| 2026-11-09 → 11-15 | Spikes 1–5. Spotify exports requested. |
| 11-16 → 11-29 | `zenj` crate: cluster membership, MIDI decoder and observer, conductor, deck reader, TIDAL client, Spotify request watcher, library matching and crates |
| 11-14 → 11-22 | Lights: the bulbs arrive and are fitted; spikes 6–10 — fit, fleet, rate and latency, beat test, soak — name the bulbs in the room's plan and replace the rate and the lead with the room's numbers (the lights are built, 2026-11-09) |
| 11-30 → 12-06 | The brain: set plan, shortlist, Zen's choice, transition plans; Zen's tools and event stream |
| 12-07 → 12-13 | Screens: scenes, the overlay, the countdown |
| 12-14 → 12-20 | Rehearsals, fixes, freeze — both rehearsals with the lights on |
| 12-31 | The night |

Every module lands with its unit tests: the decoder against raw bytes, the shortlist scorer against
fixed track profiles, the transition planner against fixed phrase maps, the midnight back-scheduler
against a fixed run-in. A transition plan is replayable against a recorded deck-state trace with no
rekordbox at all.

## 14. Zen's surface

Tools on the `/mcp` surface, served by `zenj` itself, each answering from memory within the 30 ms
rule. `zenj` mounts `mcp_server` at `/v1/zenj/mcp` and declares it, with `/v1/zenj/status` and
`/v1/zenj/events`, in its route table (`zenj/src/presence.rs`). `web/web.yaml`'s `code.tokera.com`
site routes the `/v1/zenj` prefix to `cluster: zenj`, falling back to `127.0.0.1:8097`, and
`mcp/served.yaml` names the `dj` backend, so the aggregator lists and routes its tools. Only the
night's people may call them (`zenj.yaml` `people[].email`). No change to zend.

| Tool | Does |
|---|---|
| `zenj_now` | what is playing on each deck, where in it (its time of the track's length, the bars left, and the loop it plays: its length in bars or beats, or seconds when no grid names it, and how long it has looped — or the loop lamp lit before its length is heard), who has the decks, the next track with its reason, the house's stereo beside its volume plan (§11.1), and how the house's lights stand (§14.1) |
| `zenj_queue` | *NYE Next* and the set plan; reorder or pin. A song pinned is the next whenever it is named: Zen's answer to a choice under way is dropped, and a mix armed into another song gives way as the pinned one is loaded over it; named once that mix has begun, it follows the song coming in. Of a song listed twice the one ready to mix is meant, and from TIDAL one with no analysed stand-in is refused |
| `zenj_request` | add a request, with an optional note and urgency |
| `zenj_hands` | Human / Assist / ZenJ (moving toward ZenJ needs a person's confirmation in the chat); `lend`: a person's until the decks are let alone (§6.3); `start` (a person's yes needed), `pause`, `resume`, `stop`: the set for the whole house (§14.2) |
| `zenj_rekordbox` | open or close rekordbox; closing with a deck playing needs `force` (`docs/house_modes.md` §3) |
| `zenj_moment` | schedule a moment: a track at a time, a dedication, an effect |
| `zenj_sfx` | fire a sampler slot now or on the next beat or bar |
| `zenj_events` | the event stream since a cursor: track changed, request arrived, the decks changed hands, rekordbox opened or closed, fault |
| `zenj_said` | a line the room said, which Zen hears at the next choice |
| `zenj_midnight` | the midnight track, whose drop lands on 00:00:00 |
| `zenj_energy` | more or less energy for a while: the curve's target moved from now |
| `zenj_lights` | the computers' own lights (§9.3) tried with a colour for up to 30 s, on every machine ZenJ feeds, or one motherboard header alone. Nothing a caller writes reaches a device as written, and it is refused while music plays |
| `zenj_mix` | mix the track waiting on the other deck into the one on air, now: the planned transition (§5.3), ZenJ holding the decks until a touch |
| `zenj_look` | a picture of rekordbox's window as it is now, as a PNG image block after the text (`rekordbox::shot`): the window draws itself with `PrintWindow`'s full content, so it is pictured whole behind other windows; over the 30 ms rule, as it draws a window |
| `zenj_screen` | rekordbox's screen read and worked (§6.4): `read` its words with their boxes, `look` at a region at full size, `click` a point or the words named, `wheel`, `type`, `key`; posted to its window, the pointer unmoved; over the 30 ms rule, as it draws and reads windows |
| `zenj_inventory` | what rekordbox's browser holds, as the browse keys read it (§6.2): each source's playlists with their rows' count, or the rows a query's words find, each with the target that loads it |
| `zenj_load` | a song loaded to deck 1 or 2 by where it is — a target, `Spotify/NYE 2027/Rihanna` — by words the inventory finds, or the row selected in the list showing (`selected`); answered once the deck shows it, a deck that plays refused; over the 30 ms rule, as a playlist takes seconds to fetch |
| `zenj_survey` | every playlist of a source read into the inventory, both tabs, a few seconds each; or one Spotify `playlist`, or the `songs` given by id, studied, each loaded one by one to be analysed, or a Spotify playlist mirrored on TIDAL (`mirror`; §4.1), until `stop`; answered as it starts, its outcome an event |
| `zenj_playlist` | a playlist played through strictly as listed, from row `from` (§5.4), in place of the choosing; needs a person's yes (`confirmed`), as it makes ZenJ the DJ; `stop` lets it go; answered once its rows are read, over the 30 ms rule |

The lights are not among them: they are the house's lights terminal's (`lights_play`,
`lights_follow`, … — `docs/house_lights.md` §6.9), worked through Zen's home terminals.

### 14.1 The page

`zenj.tokera.com` is the night in a browser, a phone's or a laptop's (`zenj/src/page/`, its
files in `zenj/web/`, compiled in). `zenj` serves it itself: `web/web.yaml`'s site `zenj` sends the
page, `/files` and `/api` to `cluster: zenj`, and serves the site switcher in the page's corner and
the estate's marks from its own checkout; `zenj` carries those too, for a page opened on its
listener. The gateway's Google sign-in is the page's, believed as the tools believe it. Anyone may
load the page; nothing is told to somebody who has not signed in and been let in. The tools stay at
`code.tokera.com/v1/zenj`. Whoever is let in may download ZenJ itself there (`GET /api/app`), the
file the page is served by, for another computer of the house (§8.1).

| Page | Shows |
|---|---|
| Home | Zen's globe on the beat, the song on air, the next and why, the count to midnight, *Listen live* while a set is on, and for an admin the set's controls |
| Decks | each deck's waveform under its needle, the whole song with its sections, its EQ, filter and artwork; and the mix between them (`web/mix.js`): who has the treble, the mids and the bass, the two channel faders ZenJ mixes with, the crossfader it leaves in the middle, and how many bars until the next mix |
| Lights | the house's floor with every light in the colour its bulb is told, and the stereo's level |
| Visuals | what the television shows, for an admin to switch (§8.1); and patterns drawn in the browser on the beat, chosen by the song and its section; each kick throws the picture forward and sends a ring out from the middle, the colours change places every bar, the hats spark, a build draws in and loses its colour, and a drop bursts |
| Requests | the songs asked for, and the search that asks for one |
| Recordings | the sets recorded, for the admins to download, the one being recorded as far as it has come |
| People | who has signed in, for the admins to let in, who waits first |

Each page fits the window it is shown in without scrolling, down to a phone on its side; only one with a
list longer than the window runs past it.

**Who may do what** is checked on every request (`page/api.rs`):

| Role | Who | May |
|---|---|---|
| waiting | whoever signs in | nothing: told only that they are not in, not whose house it is, and to ask |
| viewer | whom an admin lets in | look, and hear the mix live: where the lights hang, not the walls and furniture of the home they hang in |
| contributor | whom an admin lets | ask for songs, three waiting at most, and let their own go |
| admin | `zenj.yaml` `page.admins` | work the set, vote on songs, set the lights' mode, switch the stereo on and off, set its volume, download the recordings, let any request go, say who comes in and who contributes |

**Coming in** (John, 2026-12-31). Whoever signs in waits, on a page that tells them to ask to be
authorized and not whom. The admins' People page puts those who wait first, with a button to let each
in, and its place in the bar says how many there are. The waiting page's stream goes on, so the night
begins on it within half a second of the button. Let in no longer, somebody's page waits again, and
their lights and music end with the next piece of either.

The people are kept in `people.yaml` and the requests in `requests.json`, in `page/` under
ZenJ's state folder, each written beside itself and renamed. A file that does not read is a fault
in the events and no page; the night goes on.

**A request** is a song of tonight's library that rekordbox has analysed, chosen from a search as
it is typed (`Library::suggest`), and goes to the brain by its id as any other request does. One
let go before it plays is a song like any other again. ZenJ started again asks its brain for
those still waiting, up to twelve hours old, and one is played when its song is on air.

**The set** is worked from Home (`page/set.rs`, `brain/set.rs`), each control shown only when the
night has a use for it:

| Control | What it does |
|---|---|
| Open rekordbox | opens it, when it is closed |
| Start | the set for the whole house (§14.2), from the service chosen; rekordbox is opened when it is closed |
| Rehearse | the same, with the night's clock set to a time of the night (§5.6) |
| Pause, Play on | the decks stopped where they are and the lights the house's own; and gone on with |
| Skip to next | the next in at once (`brain/skip.rs`): sought to where its opening ends, started on the first beat it is ready by, a second or two on, and the song gone two beats later. Pressed while the next is coming in, the mix is finished there and then; pressed before the next is on its deck, it is carried out the moment it is, within 90 s and while the same song plays |
| Pick another next | the next let go of for tonight, a request for it with it, and another chosen |
| Take over, Give back | the decks lent (§6.3), and ZenJ's again at once |
| Restart set | nothing has played yet, and a rehearsal is back at the time it began from; the song on air plays on into the set's first |
| Stop | both decks stopped at once, a rehearsal over, and the house put back as it was |

A next is not passed over while it is coming in, and neither skipped to nor passed over when it is
the midnight track, nor in a playlist played through.

**A vote** is an admin's thumbs up or down on the song on air (`brain/votes.rs`, `page/votes.rs`),
kept in `votes.json` beside the requests; the same thumb pressed again takes it back. A song voted
down is never offered again, on this night or another, whatever service it comes from. One voted up
is worth one and a half high priorities to the shortlist: a great mix still comes first. The song
voted on plays on.

**What the page is told** is one stream of server-sent events, twice a second (`page/feed.rs`):
the decks and the mixer, and the music as the screens read it (§8) — the beat, the section and
its strength, the key's hues, and the three bands of the next sixteen beats. The browser runs its
own beat between messages and draws from those, so no picture or sound crosses the network. A
page out of sight closes its streams. The gateway's limit is by address, and everyone at home has
one address, so a page never polls.

**The lights** are the house's (§9): `zenj` drives none. The world's leaseholder keeps an ask open
on the bus's `dj/lights` (`npcd::authority::light_wish`), saying whether the lights follow the
music, are held dark, dim (2700 K at a fifth) or bright (4000 K, full), or are the house's own, with the floor, the lights and the timeline they play
(`effector_bridge::show::floor`). `zenj` holds it up to two seconds, or until an admin wants the
lights otherwise, and answers `{"set": "on"}` or `{"set": "off"}` (`zenj::lights::house`). On
follows the music; off is a dark set kept until on is asked for. `zenj` draws the same timeline on
the same lights as the bulbs' agent does, and tells the lights page each colour as it changes, so
the page shows what the bulbs are told even with their wall switch off. A wish nobody took in ten
seconds is let go.

**The stereo's volume** is set only while the stereo is on: the volume never wakes it from standby, only
the switch does.
It goes no louder than the loudest level of the night's plan, and the plan goes on from where it
was set, as it does from a hand's (§11.1).

To look at the page with no decks, house or gateway, over a night that is made up, from `zenj`:
`cargo test --lib the_page_is_shown -- --ignored --nocapture`, then
`http://127.0.0.1:8098/`.

### 14.2 The set for the whole house

One start, one pause and one stop (`zenj/src/party/`), the same from the page and from `zenj_hands`.
Only an admin on the page, or a person's yes in the chat, starts one, since it takes the TV, the lights and the decks.

| | Start | Pause | Stop |
|---|---|---|---|
| The decks | rekordbox opened, and ZenJ given them once it sees them | stopped where they are | stopped, and rekordbox closed |
| The stereo | when it is switched on (§11.1), on CD at `start_db`; else left off | as it is | back as it stood |
| The TV | on, on `tv_input` | as it is | back as it stood |
| The lights | following the music | the house's own, by the time of day | the house's own |
| The second machine's screens (§8.1) | up | the idle scene | closed, unless the TV went back to them |

- **How the house stood is kept first**, in `set.json` in ZenJ's state folder, so a `zenj` begun again
  in the middle of a set goes on with it and still puts everything back at its end. It takes the
  decks again only if they were its own and not paused; a rehearsal's clock is lost with it, so one is
  not gone on with until somebody starts it again.
- **What fails holds up nothing else.** It is said in the events, and the rest goes on.
- **It is kept right.** Every two seconds the TV is put back on and on its input, the lights are asked
  to follow again, and a stereo that could not be taken is tried again; the stereo itself is looked at
  every second (§11.1), and a rekordbox gone is opened again (§7.2). Lights a person switched off on
  the page stay off. A TV not on its input after a minute is said, for somebody to switch it on.
- **A person who stops both decks has paused the set** (§6.3), and the lights go home as for a pause
  asked for. Play goes on.
- **After a pause one deck plays on**, the one the mixer has open; a song that was coming in is
  brought in again.

**The TV is the house's**: npcd holds its pairing. A survey knows it by the name it goes by, which the
router gives while it is off too, and once paired it stays a TV whatever a later survey makes of it. How it stands comes with the house's ask on
`dj/lights`, and what is wanted of it goes in the answer beside the lights' wish,
`{"tv": {"do": [{"action": "launch", "app": "hdmi2"}]}}` (`npcd::authority::house_tv`). An answer
with `tv` in it, empty or not, has the house look at the TV; with none it is not looked at. What it
showed before the set is believed once it has said so twice running.

**With nothing on air** the screens show one scene, `screens.idle`, from five seconds after the music
stops until it plays again.

## 15. The journal

Every pick and its reason, every transition and its plan, every request and where it went, every
change of hands, every open and close of rekordbox, and every fault is an event (`zenj/src/events.rs`), and every event is appended, one JSON line
each, to the night's record in ZenJ's data folder (`D:/zenj/nights/2026-12-31.jsonl`). The record
outlives the process, and `zenj_events` reads it back from any cursor. Zen's own choices are also in
its conversation for the night (§5.2).

The next morning Zen writes the set up from that record, as John's AI, through the ordinary journal
tools: what the night was, what landed, what to do differently. That entry is also how the next
party's ZenJ starts out knowing what worked. `zenj` writes nothing to the journal itself: a writer
of its own would need a `zenj` `Writer` and `Actor` in the journals crate and a service-authenticated
write route on zend, and the night's record makes neither necessary.

## 16. Open questions

1. Which pad combinations mean "help me" and "take over" (§6.3).
2. The midnight track (§5.1).
3. Whether stems (HTDemucs) are in scope for New Year's Eve, or after.
4. Which guests may ask for songs on the page: John and Yen let each in once they have signed in
   (§14.1).
5. Whether the bulbs' internet access is cut at the freeze, so firmware cannot change under ZenJ
   (§9). **Recommend yes**, mirroring the rekordbox freeze in §11: the bulbs are addressed by IP
   and never reach the cloud during the set, so the only thing the connection can do on the night
   is change them.
6. Whether the bulbs' built-in transition smoothing softens a hit, and if so whether to work with
   it — a `speed` on the `setPilot` — or around it, by sending the hit as two hard states.
7. The exact safe message rate per bulb (§9.2). The budget of ~10/s sustained, ~20 burst, is
   community-measured and assumed; spike 8 replaces it with a number measured here.
