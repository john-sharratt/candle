# The house's modes

**Status: built (2026-11-09).** The family live in the front room, so the house has **one mode at a
time**, set by Zen. A mode says what the room's devices are doing and whether rekordbox is open. ZenJ (`docs/zenj.md`) is the Party mode's DJ; the TV and
the stereo are the moon world's bridges (`docs/zen_moon_mind.md` §13–§15).

## 1. Mode, not mood

A **mode** is what the house is set up for: which devices are on and showing what, and whether
rekordbox is open. How loud or how lively it is within that is not
a mode — dinner with friends is the stereo on its music at a quieter volume, which is a step of
*listening*, not a mode of its own. The test: two set-ups that differ only in volume or energy are
one mode. Within a party, how lively it is over the night is ZenJ's energy curve.

"Mood" is already the word for a character's feeling in npcd (`mind/moods/`), and ZenJ's own
"who has the decks" is its **hands** (Human, Assist, ZenJ — `zenj/src/hands.rs`), so in the code
*mode* means only the house's.

## 2. The modes

| Mode | For | rekordbox |
|---|---|---|
| **away** | nobody home | closed |
| **asleep** | home, asleep: nothing makes a sound | closed |
| **home** | somebody in, nothing on | closed |
| **listening** | music in the background | closed |
| **watching** | the television: a film, a show, a game | closed |
| **party** | Zen at the decks | **open** |

BlackWorld runs its builds, deploys and ingest in every mode (§4).

What each mode does to the room's devices is the house's table (§3.1). Only a party opens
rekordbox; every other mode closes it (`npcd/src/house/mode.rs`).

## 3. Setting a mode

**One act, `house_mode {mode}`** (`npcd/src/house/acts.rs`). It is offered to a body that takes no
orders — Zen — standing (its attention) in the room the house's devices stand in, with `mode`
bound to the six modes; anywhere else, and to anybody else, it is not in the grammar
(`Choices::HouseModes` in `engine/tools/choices.rs`, filled by `engine/build/within.rs`). Zen sets it when the family ask for it or
plainly want it.

A switch (`npcd/src/house/switch.rs`), in order:

1. **The decks.** rekordbox is asked to open (party) or close (anything else) over the gateway's
   bus (§3.2).
   - **Leaving a party while a deck plays is refused, before anything is touched.** The music stops
     at the decks, never because the stereo went to standby under it.
   - **Nothing listening is said, not waited for.** With `zenj` not running, nothing is subscribed,
     and the gateway answers at once. The switch goes on and the answer says the DJ was not there.
2. **Each device step** of the mode, through the device's own bridge act, exactly as Zen's act on
   that part would run (`bridge::enact`). A device that does not answer, or a part not linked to a
   device, is a line in the answer. The rest still happen.
3. **The mode**, kept with the world (`sim/house.rs`: the mode, when, by whom) and replicated with
   it. The room's reading says it to Zen from then on: "The house, in party: Zen is at the decks,
   set by Zen."

The answer is one line for the mode, then one line per part: what the decks and each device said.

### 3.1 The table

One file of the mind, `house/<world>.yaml` (`npcd/src/house/table.rs`), read afresh by every
member on the mission generator's tick:

```yaml
room: sharratt-apartment/front-room
modes:
  away:
    - {device: stereo, act: off}
    - {device: Sonos speaker, act: pause}
    - {device: Chromecast, act: stop}
  watching:
    - {device: stereo, act: off}
  party:
    - {device: stereo, act: on}
```

- **A step names its device and its act.** The device is a part by the name the room calls it. The
  act is the bridge's own (`on`, `off`, `input`, `volume` for a receiver; `pause` for a Sonos;
  `stop` for a Cast device; `on`, `off`, `dim`, `colour`, `white` for a WiZ bulb), with that act's
  arguments beside it (`source: tv`, `volume: 30`).
- **Or every device of a kind**: `every: cast` works every part of the room linked to a Cast
  device. The answer counts them, and names any that did not take it.
- **The lights are not the table's.** Each mode names a look (`docs/house_lights.md` §4.5): the
  mind's `house/looks.yaml`, kept on the lights by the world's leaseholder and played by the one
  agent that owns them, and a show while the music is followed. A step for every WiZ bulb
  (`every: wiz`) is refused, so two never drive the bulbs at once. The switch's answer says the
  lights take the mode's look.
- **A mode the file leaves out has no device steps.** It still opens or closes the decks.
- **The file is refused whole for one fault:**
  - a room that is not `area/node`
  - a mode that does not exist
  - a step with no device or no act
  - a step for every WiZ bulb

### 3.2 The decks, over the bus

- **The ask.** The switch asks `dj/rekordbox` with `{id, act}` and waits on
  `dj/rekordbox/result/<id>` for `{ok, line}` (`host/src/cluster/bus.rs`, the member's ask that
  zend's repository gate also uses).
- **Who answers.** `zenj` subscribes to the topic as the service `zenj`, with its service key, over
  the gateway's `/gateway/events` socket (`zenj/src/bus.rs`; the key's topics are in
  `web/web.yaml`).
- **What the answer runs.** It goes to the same call as Zen's `zenj_rekordbox` tool
  (`zenj/src/rekordbox/control.rs`).
- **How rekordbox opens and closes.**
  - Opening starts rekordbox's executable (`zenj.yaml` `rekordbox.program`) in the console session
    `zenj` runs in, the only one with the desktop.
  - Closing asks its windows to close, so it saves its library first. It is never killed
    (`zenj/src/rekordbox/process.rs`). Its windows go first and its process some half a minute later,
    so a close waited out says it is closing, and an open waits for the old one to go.
  - Each wait ends inside the bus's 30 s.

### 3.3 The television follows the stereo

The stereo's source says what the family are at, so the television takes the picture that goes with
it (decided 2026-12-28). The table's `screens` names the input for each source, and whether the
source is something watched:

```yaml
screens:
  stream-box: {input: hdmi1, watching: true}   # the Google TV
  cd: {input: hdmi2}                           # the decks, and their visuals
  standby: {input: hdmi2}                      # the stereo off: the visuals' idle screen
```

The world's leaseholder reads the stereo every four seconds, and the television while the source is
one the table names (`npcd/src/authority/house_screens.rs`, decided in `npcd/src/house/screens.rs`):

- **The input is changed once**, when the source changes or the television comes on. A picture then
  picked with the remote is kept until the source changes. A change the television did not take is
  asked again.
- **The stereo going off** puts a television that is on to the `standby` input, once (decided
  2026-12-29): the visuals' idle screen in place of a picture with no sound. One turned on while the
  stereo is off is left alone, and so is one in the watching mode, which turns the stereo off itself.
  The stereo back on brings its source's picture back.
- **Neither device is turned on or off.** A daemon starting leaves the house as it finds it.
- **The television is watched** while it is on and the source is a `watching` one. It is kept with the
  world beside the mode, which it does not move, and the lights round the screen are dimmed for it
  (`docs/house_lights.md` §4.4). One reading missed changes nothing: the television is off after
  three.
- A source not there, or an input that is not `hdmi1` to `hdmi4`, refuses the file. A table with no
  `screens` leaves both devices alone.

## 4. BlackWorld is not reserved for the decks

The decks hold nothing back on BlackWorld (decided 2026-12-02). Builds, deploys, trials, ingest and
calibration run there whether rekordbox is open or a deck is playing. `zenj`'s status, which keep
and motherd read as one of the machine's guards, carries the decks' state and never refuses
(`zenj/src/http.rs`).

**The machinery stays, with nothing to refuse.** keep and motherd still read the guards — keep's
`keep.yaml` `guards:`, motherd's `host:` `guards:` — every second (`cluster/src/reserve/`). A guard
that refuses still reserves the machine, as follows, but none of the house's guards refuses.

| Part | While a guard refuses |
|---|---|
| keep (`keep/src/guard.rs`, `keep/src/main.rs`) | every switch, accept, restart, stop and trial is refused unless forced (`X-Keep-Force`). A start is not refused. |
| the member (`host/src/cluster/reserve.rs`, `cluster::reserve::step_aside`) | drains while another member is ready for every app it serves, and undrains the moment an app has nobody else. |
| the agent (`agent/src/jobs.rs`, `member.rs`) | no builds or tests (`JobError::Reserved`, answered as `no_agent`). |
| the tenants (`zend/src/ingest_lease.rs`) | read, calibrate and seal nothing. |

A reservation ends ten minutes after its guard last refused (`RELEASE`).

**What a party now shares the machine with.** A build on BlackWorld can commit more memory than the
machine has, and motherd's inference shares the card with the screens. Both can now coincide with
a set. Keeping a build or a deploy off BlackWorld during one is a choice made at the time, not a
rule the machine enforces.

## 5. Nothing waits on a house that is not there

Every piece fails open. A machine with no `zenj`, or a `zenj` that is not running, is a machine
whose house runs on without it:

| Absent | What happens |
|---|---|
| `zenj` not running | keep's guard reads nothing; a status that does not answer within 3 s refuses nothing |
| `zenj` not running, a switch | the bus has no subscriber and says so at once; the devices are still set |
| `zenj` not running, its tools | the gateway's `/v1/zenj` route falls back to `127.0.0.1:8097`, which refuses at once; the aggregator lists the `dj` backend's tools as last seen |
| the zenj service key's file, on a machine | that gateway admits no zenj, warns, and starts (`web/src/cluster/service_key.rs` `load_present`); a file present and malformed still stops it |
| no `house/<world>.yaml` | the world has no house: `house_mode` is in nobody's grammar |
| a device not linked, or not answering | its line says so; the switch goes on |

The cluster sees `zenj` as a service app (`cluster/src/gateway/hub/constants.rs` `SERVICES`): never certified,
rolled out or floored, so a missing `zenj` member blocks no rollout.

## 6. Limits, as built

- **The house's table is the house's facts.** Which input of the stereo the FLX4's master out is
  cabled to, and which input of the television BlackWorld's fourth output feeds, are steps of
  `party` that only the house can say. Until they are written into `house/moon.yaml`, a party opens
  the decks and switches the stereo on, and the inputs are set by hand.
- **A mode is what Zen last set.** A device changed by hand — the television turned on with its
  remote — does not move the mode, though a television watched is lit for (§3.3).
- **Zen reads the mode where it sets it.** The front room's reading (`engine/survey.rs`) carries the
  house's line — the mode, what it is for, who set it — for the body that takes no orders, and for
  no other.
