# The house's lights

**Status: design (2026-11-30). Nothing below is built unless it says so.** It joins three things
that exist — the house's modes (`docs/house_modes.md`), ZenJ's lights (`docs/zenj.md` §9) and the
house's terminals (`docs/zen_everywhere.md` §5) — into one service that drives the front room's
lights all day: a **look** for every mode and time of day, and a **show** when the lights follow
the decks.

## 1. What it is for

| When | What the room should look like |
|---|---|
| Day | The balcony glass lights the room. The lights fill what it does not reach: the far side of the room, never the side by the glass, and cooler when the day is |
| Evening | Warm, low, pooled: the table, the sofas, the desks; nothing aimed into eyes |
| Night | From midnight: the house asleep but for the kitchen |
| Watching | The television is the brightest thing in the room: soft light behind the watchers, nothing on the screen or reflecting in it |
| Party | The best show the room can put on, driven by the decks |

Two kinds of thing, then, and they want different machinery:

- A **look** is slow: a target per light that changes with the time of day, the sun, and the mode,
  and fades between targets over seconds. A command a minute is plenty.
- A **show** is fast: beat-locked, planned bars ahead, ten or more commands a second to each light,
  sent ahead of the beat by each light's lag.

## 2. One owner for the bulbs

**Exactly one process sends to the bulbs: the lights service.** Today two do — the house's table
switches them through the bridge agents (`every: wiz`), and ZenJ drives them while rekordbox is
open — and they take turns by rule (`docs/zenj.md` §9.8). Two senders mean two rate budgets, two
signing paths, two health views, and a hand-over that has to be got right in both. The service
replaces both with one:

- **It runs in `zenj`**, on BlackWorld, the machine at the decks. That is where the deck feed is read (the
  memory reader cannot be anywhere else), and `zenj` already runs all day under `zenj watch`. Its
  lights module (`zenj/src/lights/`) becomes the service: it draws a look when nothing is playing
  and a show when the decks are linked (§5), through the one gate, one wire and one health view it
  already has.
- **npcd tells it what the house wants**, it does not drive bulbs. Setting a mode publishes the
  mode's look on the bus (`lights/look`, the way `dj/rekordbox` is asked today,
  `docs/house_modes.md` §3.2); the service answers with what it drew.
- **The terminal's single acts stay** (`wiz_on`, `wiz_colour`, …): a person or Zen setting one light
  by hand. They go to the service too (`lights/set`), so a hand-set light is a hold the service
  keeps until the look or show next owns that light — never a second sender racing the first.
- **The service is the fallback's absence, not the other way round.** With `zenj` not running, the
  bus has no subscriber, the switch says so, and the lights stay as they were. The terminal's
  single acts fall back to the bridge agents, so a light can still be switched off by hand.

## 3. The room, once

The front room's plan is the mind's `house/front-room/room.json` (written 2026-11-30 from John's
light map and photos): walls, glass, doors, every piece of furniture, the light tracks, and every
spot — where it is in centimetres, which way it points (a bearing, or the thing it aims at), which
bulb is in it. It is the only description of the room; nothing below keeps its own copy.

The service loads it as its **fixture map** in place of `zenj/lights.yaml`, and derives from it
what the looks and the show need:

| Derived | From | Used for |
|---|---|---|
| **loop order** | each spot's place around the room's middle | rotations, comets, counter-rotation (§6.3) |
| **north–south order** | distance from the glass | waves, tides, daylight fill (§4.2) |
| **runs** | the tracks | call and response between the two tracks |
| **targets** | `aim_target`, or what lies along a bearing | roles: the table, the pillar, the TV, the desks, the decks |
| **glare** | a bearing that crosses the TV or a seat | what a look must leave off (§4.4) |
| **daylight reach** | distance from the glass | how much a light must fill by day |

A bulb is reached by its **hardware address**, from the plan's `bulb` (`wiz_d422c8` is
`98:77:d5:d4:22:c8`); its network address is learned by WiZ's own broadcast question
(`npcd/src/bridge/discover/wiz.rs`) when the service starts and whenever a bulb stops answering —
never on a beat. A plan spot with no `bulb` (a plain bulb today: the kitchen's and the entrance's)
is in the room but not driven; the moment it is fitted with a WiZ bulb and the plan names it, it is.

## 4. Looks

### 4.1 A look is a target per light, and a fade

A look is data, in the mind (`house/looks.yaml`, read like the house's table): for each light, or
each role, the colour or white it should show and how bright, as a function of the time of day.
The service evaluates the look every few seconds, and steps each light toward its target over the
look's fade (a minute by day, a few seconds on a mode change) — the bulbs have no fade of their
own over the local protocol, so the service makes it, in steps small enough not to be seen.

### 4.2 Day: the glass first

The room faces the sun across the balcony, so by day it is brightest by the glass and darkest at
its far side — the dining end, the pillar, the walkway to the corridor. The day look **fills the
gradient the daylight leaves**:

- a light's brightness rises with its distance from the glass, and with how low the sun is;
- the lights by the glass stay off while the sun is up;
- the white follows the daylight's: cooler at midday, warmer toward evening, so the filled side
  never looks a different colour from the side the window lights.

How bright the day is comes from the **sun's elevation**, computed from the house's latitude,
longitude and the clock — no sensor and no network call. Where the house is is the mind's
(`house/looks.yaml` `place: {lat, lon, tz}`), never this repository's. The house is south of the
equator and its glass faces north, so the sun stands in the glass all day: the fill is lowest at
noon, and the summer's long evenings start the evening look late. A dull day is the one thing elevation
cannot see; Zen (or anyone, through the terminal) can say "it's dark today" (`lights_day
{brighter|normal}`), which lifts the fill until the evening.

### 4.3 Evening and night

- **Evening** starts at the sun's setting and runs to the night's hour: warm white (2200–2700 K),
  pools rather than a wash — the table (spot 4), the walkway to the pillar (8), the desks (5–7)
  low — and nothing aimed into a seat.
- **Night** starts at **midnight**, every night — the hour the house goes to bed — and is the
  kitchen alone: its three spots low and warm (the bench, the cooktop, the way to the fridge), so a
  glass of water at three is lit and nothing else is. Every other light is off; the entrance's
  pair comes up to a dim warm glow for a minute when the front door is used, if the house has a way
  to know (not designed here).
- **Evening's accents.** The entrance pair (9, 10) light the terrarium bench from sunset to
  midnight — the tanks are the room's one display, and the two spots already aim at the bench's
  centre. The kitchen trio is the kitchen's working light in the evening: full and neutral while
  someone cooks (a hold, §2), warm and low otherwise.

The kitchen's and the entrance's spots are plain bulbs today and are to be WiZ bulbs. The design is
for them as WiZ bulbs: they are in every look and the show from the moment the plan names their
bulbs, and until then a look's step for them is skipped and said, never an error.

### 4.4 Watching

The television is the room's light. Nothing may land on the screen or reflect in it, and nothing
may sit in a watcher's eye:

- a light whose bearing crosses the TV wall (spot 2 at 70°) is **off**;
- the lights behind the watchers (the desk track behind sofa 1) are a low warm backlight, which
  cuts eye strain without touching the screen;
- the dining end keeps a low pool, so a walk to the kitchen is not in the dark.

These rules are computed from the plan's bearings, so a spot re-aimed or added is handled without
a new look being written.

### 4.5 The modes and their looks

The house keeps its modes (`docs/house_modes.md` §2); each names a look, and a look may follow the
time of day:

| Mode | Look |
|---|---|
| away | off |
| asleep | night |
| home | day → evening (at sunset) → night (at midnight), by the clock and the sun |
| listening | as home, a step warmer and lower |
| watching | watching |
| party | the show (§5–§6); its look when the decks are idle is the evening |

A look's name in a mode replaces today's `every: wiz` steps in `house/moon.yaml`. A mode's other
devices — the stereo, the Sonos, the TV — stay steps of the table, through the bridge agents.

## 5. The decks, linked

**A terminal can be linked to another: the lights follow the decks.** It is real state — what the
lights are doing is the same for everyone in the house — so the link is the world's
(`sim::terminals`), not a session's:

- **The decks are a terminal** (`Kind::Decks`): what is playing on which deck, the tempo, the
  phrase it is in, who has the hands. Connected, its verbs read it (`decks_status`, from
  `zenj_now`). It is listed while `zenj` answers.
- **The lights terminal gains `lights_follow {source}`**: `the decks`, or `the house` (the mode's
  look). Following the decks, the service draws the show; following the house, the look.
- **A party links them by itself**, and leaving the party unlinks them. Linking by hand is for a
  listening evening with the decks open but no party.

## 6. The show

What the decks give the service, all already read by `zenj` (§4.2, §5 of `docs/zenj.md`):

- **the beat clock**: tempo, position, the bar's downbeat, from the master deck and its grid;
- **the phrase map**: rekordbox's analysis of every track — Intro, Up, Down, Chorus, Bridge,
  Verse, Outro, each with its first beat — so the next phrase change is known **bars ahead**, not
  heard as it happens;
- **the key and the energy** of each track (`library/energy.rs`), and the set's energy curve;
- **the transition plan**: the coming mix, its style and its cues (`plan.rs`);
- **the hands**: who is mixing (§9.6 of `docs/zenj.md`).

### 6.1 Three layers

The show is drawn in three layers, top wins:

1. **Moments** — a few planned events: the drop, the blackout before it, a midnight, a cue of the
   transition plan. Rare, and given everything.
2. **The phrase** — the shape of the current section and the anticipation of the next.
3. **The groove** — the beat-locked pattern of the phrase, its colour from the key and the energy.

### 6.2 Phrases

| Phrase | The room |
|---|---|
| Intro | one slow beam circling the loop, a bar a turn; cool and dim |
| Verse / Bridge | the two tracks answer each other on the bar; a polyrhythm in the bridge (three against four round the loop) |
| Up (the build) | the beam speeds up bar by bar, the palette narrows to one colour, brightness climbs; **the last bar is black** |
| Chorus (the drop) | everything: the hit on the downbeat, counter-rotating beams in the key's colour and its complement, a white strobe on the first bar's sixteenths, then a kick-locked chase |
| Down (the breakdown) | light taken away: one wide, slow, dim drift; most of the room dark |
| Outro | the room handed back, step by step, to the evening look |

Because the phrase map is known ahead, **the build is planned from its first bar**: the service
knows how many bars until the drop and paces the acceleration to land on it.

### 6.3 Patterns, from the room

Every pattern is drawn on the room's own geometry (§3):

- **Rotation** round the loop, continuous rather than spot to spot: each light shows the sum of
  every beam near it on the loop, so beams fade in and pass on, and blend where they cross. A turn
  is a musical length — a bar, two bars, half a bar — never a speed in degrees.
- **Counter-rotation**, two beams each way in a colour and its complement, crossing twice a turn.
- **Polyrhythm**, beams each way at speeds three to four.
- **Tides**, a crest running from the glass to the table and back, on the bar.
- **Call and response** between the desk track and the lounge track.
- **Targets**: the table, the pillar, the decks lit on their own (the DJ's hands are under spots 5
  and 6).
- **The whole room**, once the kitchen and entrance are WiZ bulbs: thirteen lights, the loop
  widened through the kitchen and past the bench, so a beam crosses the room instead of circling
  half of it; the kitchen trio and the bench pair are a third and fourth run for call and response,
  and the kitchen is where a breakdown's last light lingers.

### 6.4 Colour

The key gives the hue: rekordbox's Camelot key, round the colour wheel, so a harmonic mix — a key
one step away — moves the room's colour one step, and a key change is seen as well as heard. The
energy gives saturation and temperature: deep and cool when the set is low, hot and white at the
peak (`palette.rs` today). During a blend the outgoing track's colour holds one track and the
incoming's the other, and they swap across the blend.

### 6.5 Strobe and hits

Measured in the room on 2026-11-30, with the bulbs' fades set to zero in the WiZ app:

- a bulb takes about 17 changes a second without falling behind;
- a strobe is a **flip between full white and black with the bulb left on** (`r,g,b = 0`), not on
  and off;
- the bulbs' own `pulse` (`{"method":"pulse","params":{"delta","duration"}}`) dims and returns in
  one message, which is a kick's accent for one datagram a beat (to be measured before it is used).

So the gate's budget (`gate.rs`, 10 a second today) becomes the measured 17, a burst of 20; a strobe
is allowed for a bar at a time, on sixteenths at up to 140 BPM; and `hit` stops being the only
flash the hardware is trusted with.

### 6.6 Timing

A WiZ bulb acts when a message arrives; it cannot be told "at". So every send leaves early by the
bulb's lag (`lead.rs`): the network's share is measured from its answers, and the bulb's own share
— the time from arrival to light — is the one number only the room can give. There is no camera
for it: **John sets it by eye**, with the terminal's `lights_offset {earlier|later}`, which moves
every light's lead by 10 ms while a steady beat plays, until the flash sits on the kick. It is kept
with the plan.

## 7. Modules

```
zenj/src/lights/          the service (exists; grows)
  plan.rs                 the room's plan → fixtures, loop order, runs, targets, glare, reach
  discover.rs             bulb hardware address → network address, by WiZ's broadcast
  look/                   looks: the table, time of day, the sun, fades
    table.rs              house/looks.yaml, refused whole for one fault
    sun.rs                the sun's elevation from latitude, longitude, clock
    day.rs evening.rs night.rs watching.rs
  show/                   the show (director.rs, scene.rs and palette.rs today, split by layer)
    moment.rs phrase.rs groove.rs
    pattern/              rotation, counter, polyrhythm, tide, call, target — each pure:
                          beat in, every light's state out
    colour.rs             key → hue, energy → saturation and white
  link.rs                 what the lights follow: the decks or the house
  bus.rs                  lights/look and lights/set, answered
  gate.rs lead.rs health.rs wire.rs timeline.rs run.rs   (exist)

npcd/src/house/           the mode publishes its look; its light steps go
npcd/src/engine/terminal/ Kind::Decks; lights_follow, lights_day, lights_offset
npcd/src/sim/terminals.rs the link, kept with the world
effector-bridge           the wire's signing (built), pulse
battle-mind house/        front-room/room.json (built), looks.yaml
```

Every pattern, look and the colour rule is a pure function of the plan, the clock and the feed,
tested without a socket, as `director.rs` is today.

## 8. Before it is built

- **BlackWorld's agent signs.** A WiZ change through an agent on an older build is refused; the
  single acts' fallback needs every agent current.
- **Spot 4's bulb** drops answers more than the rest; its Wi-Fi is the weakest in the room.
- **The kitchen and entrance spots** are plain bulbs until they are swapped for WiZ bulbs; each is
  driven from the moment the plan names its bulb (§4.3).
- **The house's place** (`house/looks.yaml` `place`) is written into the mind.
- **Measured, not trusted:** the bulb's own lag (§6.6, by eye) and `pulse` on these bulbs.
