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
| Watching | The television is the brightest thing in the room: soft light behind the watchers, the lights nearest the screen lowest |
| Party | The best show the room can put on, driven by the decks |

Two kinds of thing, then, and they want different machinery:

- A **look** is slow: a target per light that changes with the time of day, the sun, and the mode,
  and fades between targets over seconds. A command a minute is plenty.
- A **show** is fast: beat-locked, planned bars ahead, ten or more commands a second to each light,
  sent ahead of the beat by each light's lag.

## 2. One owner for the bulbs

**Exactly one process sends a show to the bulbs: the agent that owns the lights.** Two senders mean
two rate budgets, two signing paths and two drivers fighting over the same bulb. So the show is
split between the one place that decides and the one place that draws (decided 2026-12-01):

- **The show is the world's** (`npcd::sim::terminals`, `Show`). What the room is to do — the
  timeline of scripts, each with its start on the Unix clock, and what every bulb showed before
  the show began — is world state, written only by the world's leaseholder
  (`npcd/src/authority/world_lease.rs`) and replicated with the world. A restart of npcd, or the
  world moving to another member, loses nothing: the next holder reads the show and carries on.
  Where the show stands needs no keeping, because every cue's start is an instant: the room at any
  moment is a function of the timeline and the clock.
- **One agent owns the lights, by claim.** Every show call is keyed `lights/<world>`
  (`agent::lights`); the agent serving it claims the key (`AppMember::claim`) and holds it while
  the show lives. A call travels the gateway's job stream with the key as its lineage, so the
  gateway gives it to the holder while the holder is free. Two agents can never both play: a call
  reaching an agent that does not hold the key is answered `409` naming the holder, and the member
  sends it again to that agent by node; the claim's epoch fences an owner that comes back after
  another took over. The owner draws the timeline every 60 ms and sends each bulb only its changes; a light come to rest
  is told its last one again after half a second and two, so a datagram lost as a show ends is not a
  bulb left in its colours. From then on it is asked every second what it shows
  (`effector_bridge::show::stage`), and one astray is told again: a bulb that missed its change. One
  that leaves four questions unanswered, 0.4 s apart, is off at the wall: it is told what to show
  with every question from then on, so within half a second of being back on the network it leaves
  its own power-on colour for the house's. One flicked off and on too fast to be missed is known by
  its answer: `sigTs`, the time of the last signed change it took, is 0 from its power-on to its
  first change. One that was showing its value and is
  then changed while it answers was set by hand, and is left so. One that stops answering is looked
  for on the network again, under the house's own look as under a show.
- **The owner is replaceable.** npcd sends the whole timeline, its version and the before-reading
  with every change and every two seconds while the show lives. An owner that dies — an agent
  restarts with every motherd deploy — loses its claim; the next call is claimed by another able
  agent, which takes the timeline and goes on at the same instant on the same grid. The bulbs hold
  their last change in the gap. An agent asked to stop hands the lights back first: it stops
  sending, without putting the room back, and lets its claim go, so the next owner takes over
  within a beat rather than after a lapsed claim.
- **The lights are tried before a show counts on them** (`npcd::authority::light_ready`): turning
  following on looks for the lights the room's plan has and the network did not, and asks each to
  show again what it shows, signed. Those that are silent and those that refuse are kept with the
  show as its trouble and said, on the terminal and on `dj/lights`; while any is missing it is looked
  for again every five minutes. A key given while a show plays is handed to the show at once, and
  every bulb sent its colour again under it.
- **The signing key is the world's** (`house_creds`, as `lights_key` keeps it), in the clear: the
  key can do no more than switch the house's bulbs from inside its network. It goes to the owner
  when it takes the lights, not with every call; an owner without it answers that it needs it.
- **The room is put back from the world's reading**, by whichever agent owns the lights when the
  timeline runs out or is stopped, so a restore never depends on the agent that took the reading.
- **`zenj` drives no bulb.** It says what plays — the deck on air or the room's mood, on the bus's
  `dj/song` — and npcd turns that into the show (§6.9). It holds no key.
- **The terminal's single acts stay** (`wiz_on`, `wiz_colour`, …): a person or Zen setting one light
  by hand, through any able agent. A single act during a show is overdrawn by the show's next
  change.

## 3. The room, once

The front room's plan is the mind's `house/front-room/room.json` (written 2026-11-30 from John's
light map and photos): walls, glass, doors, every piece of furniture, the light tracks, and every
spot — where it is in centimetres, which way it points (a bearing, or the thing it aims at), which
bulb is in it. It is the only description of the room; nothing below keeps its own copy.

The service loads it as its **fixture map** (`effector_bridge::show::plan`), and derives from it
what the looks and the show need:

| Derived | From | Used for |
|---|---|---|
| **loop order** | each spot's place around the room's middle | rotations, comets, counter-rotation (§6.3) |
| **north–south order** | distance from the glass | waves, tides, daylight fill (§4.2) |
| **runs** | the tracks | call and response between the two tracks |
| **targets** | `aim_target`, or what lies along a bearing | roles: the table, the pillar, the TV, the desks, the decks |
| **daylight reach** | distance from the glass | how much a light must fill by day |

A bulb is reached by its **hardware address**, from the plan's `bulb` (`wiz_d422c8` is
`98:77:d5:d4:22:c8`); its network address is learned by WiZ's own broadcast question
(`npcd/src/bridge/discover/wiz.rs`) when the service starts and whenever a bulb stops answering —
never on a beat. A plan spot with no `bulb` (a plain bulb today: the kitchen's and the entrance's)
is in the room but not driven; the moment it is fitted with a WiZ bulb and the plan names it, it is.

**A bulb whose own white LEDs flicker is marked `"rgb_only": true`** on its spot in the plan. Its
whites are then made of red, green and blue, each temperature as its colour at the same dimming
(`effector_bridge::show::rgb`). This is done last, by the two things that send to a bulb — the stage
and a direct act on the agent — so looks, shows and the page ask for white as they do of any other.
It is dimmer than the white LEDs. One of the bulb's own scenes is made inside it, and is not changed.

## 4. Looks

**Status: built (2026-12-18)** — `npcd/src/house/looks/`, kept by `npcd/src/authority/looks.rs`.

### 4.1 A look is a target per light, and a fade

A look is data, in the mind (`house/looks.yaml`, read like the house's table and refused whole for
one fault): for each role, the bulb's own white it should show and how bright. A role is what the
room's plan calls a light — its bulb, its spot's id, the item it is aimed at (`aim_target`), or its
track — and where two roles name one light the narrower wins (spot, then item, then track). A light
a written look does not name is off. `evening`, `night` and `watching` must be written — the modes
and the schedule's first entries name them — and any other look may be, by a name of lower case
letters, digits and dashes, for the schedule to name (§4.7). `day` is drawn from the sun (§4.2) and
`off` is every light off; neither is written:

```yaml
place: {lat: <latitude>, lon: <longitude>, tz: <Area/City>}
night_at: "00:00"      # the house's bedtime: the schedule's `night`
faces: [desk]          # lights that fall on a face: never warmer than 4000 K
brightness: 1.0        # optional, 0.2–2: every look's brightness, scaled
warmth: 0              # optional, −2000–2000: kelvin taken off every white
fades: {day: 60, change: 4}   # optional, seconds (1–600, 0–60)
day:                   # optional: what the day takes from the house (§4.2)
  windows: [<bearing>, …]     # the way each window the sun shines in through faces, from true north
  keep:                       # lights held at a white of their own all day
    kitchen: {white: 4000, level: 0.2}
looks:
  evening:
    desk: {white: 4000, level: 0.35}
    dining-table: {white: 2700, level: 0.5}
    pillar: {white: 2700, level: 0.4}
    entrance: {white: 2700, level: 0.35}
    kitchen: {white: 2700, level: 0.3}
  night:
    kitchen: {white: 2700, level: 0.12}
  watching:
    desk: {white: 4000, level: 0.15}   # the backlight behind sofa 1
    dining-table: {white: 2700, level: 0.15}
```

A role in `faces` written warmer than 4000 K is refused, as is a look named `day` or `off` or not
written as a name, a missing `evening`, `night` or `watching`, a white outside 2200–6500 K, a
brightness outside 0–1, a zone that is not `Area/City`, a `night_at` that is not `HH:MM`, or a
default outside its range. `brightness`, `warmth` and `fades` are the defaults the world's
settings override (§4.7).

**A look is drawn as a score** of the show's dialect — one `white <kelvin> @<level> on <light>`
layer a light, held, at a beat a second — and asked on the world's timeline like any show, so the
one agent that owns the lights plays it (§2). A `white` layer is the bulb's own white
(`setPilot` with `temp`), not a colour made of red, green and blue, but for a bulb marked `rgb_only`
(§3); a white at nothing switches the
bulb off, where a show's black leaves it on for its next flash. Two whites fade in white,
temperature and brightness both running; a white meeting a colour fades as the colour of its
temperature. The bulbs have no fade of their own over the local protocol, so the conductor makes
it, frame by frame.

The world's leaseholder draws the look every two seconds (with the show's keeping) and asks it
only when it has moved enough to see — a light on or off, 3 points of brightness, 200 K — so a
steady look is no write to the world. It fades in over the day fade (a minute unless set) as the
day or the schedule moves it while the mode holds, over the change fade (four seconds unless set)
when the mode changed or it first takes the room, and over ten seconds when the day is said dull.

### 4.2 Day: the glass first

By day the house does not need all its lights (decided 2026-12-29). The room is brightest by the
glass and darkest at its far side — the dining end, the pillar, the walkway to the corridor. The day
look **fills what the daylight leaves**, gently:

- a light's brightness rises with its distance from the glass, with how low the sun is and with how
  much cloud there is;
- the lights by the glass stay off while the sun is up;
- while the sun itself shines in through a window under a clear sky, the fill is out;
- the lights the house writes as kept (`day.keep`: the kitchen) hold their own low white all day;
- the white follows the daylight's: cooler at midday, warmer toward evening, so the filled side
  never looks a different colour from the side the window lights.

As built (`looks/day.rs`): a light nearer the glass than a quarter of the room's depth is off
while the sun is up; beyond it, the fill is `reach × (0.10 + 0.40 × (1 − d)) × (1 − s)`, and under a
tenth it is off. `reach` runs 0 → 1 from there to the far side. `d` is the daylight: the sun's height
as a share of 50°, less up to six tenths of it for cloud. `s` is the sun shining in: while it stands
within 60° of the way a window faces and under 65° high (`day.windows`), 1 with under three tenths of
cloud, falling to 0 at seven. The white runs from 2700 K with the sun on the horizon to 5000 K at 50°
and above. The day's levels are the daylight's to set, so the settings' `brightness` does not scale
them; `warmth` shifts them as any look's.

**Where the sun stands** — its height and its bearing — is computed from the house's latitude,
longitude and the clock. Where the house is and the way its windows face are the mind's
(`house/looks.yaml`), never this repository's.

**The cloud** is read from [Open-Meteo](https://open-meteo.com/)'s forecast, free and without an
account (`looks/cloud.rs`, `authority/cloud.rs`), by the world's leaseholder alone, for a house whose
day names a window. The service is asked gently: once a quarter of an hour, its own step, and only
while the sun is up and no show has the room; after a refusal or a silence the wait doubles from half
an hour to six hours, or is as long as the refusal asks. When the next reading is due is kept with the
world and written before one is asked for, so a restart asks no sooner. It is told the place to a
tenth of a degree and nothing else. A reading holds for two hours; with none, the sky is taken as half
clouded. `lights_settings`, given nothing, says the sky the day is drawn under.

Zen (or anyone, through the terminal) can still say "it's dark today" (`lights_day
{brighter|normal}`): the day is then drawn overcast and a quarter brighter until the next sunset, kept
with the world.

### 4.3 Evening and night

- **Evening** is whole at the sun's setting, having come in over the hour before it (§4.8, decided
  2027-01-02), and runs to the night's hour: pools rather than a wash —
  the table (spot 4), the walkway to the pillar (8), the desks (5–7) low — and nothing aimed into a
  seat. **No light that falls on a face is warmer than neutral**: at 2700 K, beside the screens and
  the last of the daylight, the desk spots put a red tint on John's face (2026-11-30), so the
  workstation's lights stay at 4000 K whatever the hour, and only lights that fall on surfaces —
  the table, the pillar, the bench — go warm (2700 K).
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

The lights round the screen are dimmed and the rest of the house is left as it was (decided
2026-12-28). It is lit so in the watching mode, and by itself while the television is on and the
stereo is on a source that is something watched (`docs/house_modes.md` §3.3), in a house otherwise
on its schedule: one asleep, away or at a party stays as it is.

- The look is the schedule's, at the settings' brightness. The `watching` look is written over it:
  a light it names is **no brighter than it writes**, whatever the brightness setting, and one it
  does not name is as the schedule has it. Nothing the schedule leaves off is lit.
- **No light is put out for the television** (decided 2026-12-29): one bulb off among lit ones looks
  broken. The two spots nearest the screen (1 and 2) are written lowest, by their ids.
- the lights behind the watchers (the desk track behind sofa 1), which shine back off the screen,
  are a low backlight; the dining table, the kitchen and the entrance stay bright.

### 4.5 The modes and their looks

The house keeps its modes (`docs/house_modes.md` §2); each names a look, and a look may follow the
time of day:

| Mode | Look |
|---|---|
| away | off |
| asleep | night |
| home | the schedule's (§4.7): first day → evening (over the hour before sunset, whole at it) → night (at bedtime) |
| listening | the schedule's, a step warmer and lower |
| watching | the schedule's, dimmed round the screen (§4.4) |
| party | the show (§5–§6); its look when the decks are idle is the evening |

A mode's look replaces the table's light steps: the house's table refuses an `every: wiz` step
(`house/table.rs`), so the lights have one owner. A mode's other devices — the stereo, the Sonos,
the TV — stay steps of the table, through the bridge agents. A mode never set follows the schedule
as home does. "A step warmer and lower" is 300 K warmer and three quarters as bright. In every look
the world's settings tune the brightness and the white, and a light that falls on a face (`faces`)
is held at 4000 K or cooler.

### 4.6 The look and the show

Decided 2026-12-18: **the look never fights the show, and a show hands the room back to the look.**

- They share one timeline and one owner. A look's script is named `look: <name>`; anything else
  on the timeline is a show.
- While a show plays — the music followed, a script asked — the look is drawn but not asked,
  however the hour or the mode moves. A mode change during a party is taken up when the music
  stops.
- A show that ends, is stopped, or whose music falls silent hands the room to the look in force
  (`authority::light_show::hand_back`), faded by the stop's own transition and held — never to
  the bulbs' reading from before the show, which would be a stale look. The before-reading is
  only the room's when the mind writes no looks. What the DJ's hands had put over the show, its
  overlays and its trim, ends with it: neither rides on the look. The leaseholder looks for them
  each time it keeps the look, and puts the look up again without them however they came to be
  there (`authority::looks::wanted`), since a bulb showing them shows what it was told.
- A show asked over a look fades out of it by its own transition, as it would out of any script.
- A mind that stops writing looks lets the look go: the room is handed back to the bulbs' own.

### 4.7 The schedule and the settings

**Status: built (2026-12-18)** — `npcd/src/house/looks/{schedule,settings}.rs`, kept by
`npcd/src/authority/looks.rs`, changed through `npcd/src/authority/light_schedule.rs`.

The lights do their thing every day from a **schedule**, and a mind or a person changes it through
the lights terminal — no file to edit, no deploy. It is world state with the rest of the lights
(`sim::light_show`), written only by the world's leaseholder and replicated with the world.

**An entry** fires at a time on its days and does one thing:

| Field | Takes |
|---|---|
| `id` | its name: up to 32 lower case letters, digits, `-` and `_`; an entry set with an id already there replaces it |
| `at` | `HH:MM`; `sunrise` or `sunset`, `+N` or `-N` minutes from it (up to 12 hours); or `night`, the house's bedtime |
| `days` | `every` (the default), `weekdays`, `weekends`, or days by name: `mon,wed,fri` |
| `look` | the look from then on: `day`, `off`, or one `looks.yaml` writes |
| `over` | with a look: the minutes before `at` it comes in over, whole at `at` (§4.8): 0 (the default) to 180 |
| `script` + `minutes` | a library script played for 1–480 minutes, the look in force after |

Times are the house's own clock (`place.tz`), summer time and all; a minute a clock change skips is
the hour after. A sunrise or sunset is that day's, from `sun.rs`.

**What is in force** is the latest look entry fired before now over the past week, so a weekday's
morning entry reaches back to Friday's on a Monday before dawn. An entry naming a look the file no
longer writes is passed over; an empty schedule, or one with nothing fired, is every light off.

**A scheduled script** is played over the look when it fires, for its minutes, and the room is
handed back to the look in force when they run out (§4.6). It is named `scheduled: <id>: <script>`
on the timeline, so it is told from a show somebody asked for. It begins only over a look or
nothing — never over a show — and only while the mode follows the schedule; a firing is begun once
(the world keeps `fired`: its entry, start and end), so a show that takes the room from it is not
followed by it again when the show ends. A mode that stops following ends it.

**The modes**, decided 2026-12-18: home, listening and a mode never set follow the schedule —
listening a step warmer and lower; away, asleep and a party override it with their own look (§4.5)
until the mode changes. Watching takes the schedule's look dimmed round the screen (§4.4). A
scheduled script neither begins nor plays on in any of the four.

**The first schedule is today's lights.** A world with no schedule is given one from the file when
its look is first kept — `day` at `sunrise`, `evening` at `sunset` over 60 minutes, `night` at
`night` — and it
is the world's from then on. The look the hour calls for is the schedule's alone: there is no
second, hard-coded day for home.

**The settings** override `looks.yaml`'s defaults; a setting not set is the file's:

| Setting | Range | |
|---|---|---|
| `brightness` | 0.2–2 | every look's brightness but the day's (§4.2) scaled — a light on never scaled off |
| `warmth` | −2000–2000 K | taken off every white: more is warmer |
| `fade_day` | 1–600 s | a look's fade as the day or the schedule moves it |
| `fade_change` | 0–60 s | a look's fade when the mode changes or it first takes the room, and a scheduled script's in and out |
| `night_at` | `HH:MM` | the house's bedtime: when `night` fires |

A face is still never warmer than 4000 K, whatever the warmth.

**On the lights terminal**, registered like `lights_day`, so a mind's terminal act and a person's
`home_terminal_act` both reach them:

| Verb | |
|---|---|
| `lights_schedule` | the entries, each with its time today; the look in force and the entry that set it; the look coming in, since when and whole when; the script playing and until when; what fires next; whether the mode follows the schedule |
| `lights_schedule_set {id, at, days?, look + over? \| script + minutes}` | add an entry, or replace the one with its id; refused whole, naming the fault |
| `lights_schedule_remove {id}` | take one out; an id not there is refused, naming the ids there are |
| `lights_settings {brightness?, warmth?, fade_day?, fade_change?, night_at?}` | given nothing, list them, the world's and the file's; given any, set them (`default` puts one back to the file's), refused whole when one is wrong |

Each change is written to the world and says what it changed; the look's keeping takes it up at
its next tick, within two seconds.

### 4.8 A look coming in

**Status: built (2027-01-02)** — `npcd/src/house/looks/ramp.rs`, kept by
`npcd/src/authority/looks.rs`.

Decided 2027-01-02: the evening does not wait for the sun to be down and then come on. It begins an
hour before the sunset, rises evenly, and is at its full level as the sun sets. Any entry that sets
a look can come in so, over its `over` minutes.

- **Each light goes evenly** from its white in the look in force to its white in the entry's, both
  tuned by the settings and the mode. A light off in one of them is lit all the way between in the
  other's white, from the faintest a bulb glows (10%), so every evening light comes on together at
  the start, at that faintest. The day it comes from is the day as the sun and the sky had it when
  it began, and the cloud is not read meanwhile.
- **Where it stands is the clock's alone**, so a restart, or a show that had the room, goes on from
  where it should be, faded to within a minute.
- **It is asked a minute at a time**: each step is the room as it should be at the step's end, faded
  to until then, and is asked only once the one before has faded in. The steps join, and the last
  ends at the firing. The look is then put up under its own name.
- **A person comes first.** A look entry that fires after the coming in began holds until the one
  coming in fires. Away, asleep and a party keep their own looks; a show has the room until it ends.
  **A light set by hand is left as it was set until the firing**, as the day look would have left
  it: a step's cue `yields` (`effector_bridge::show::timeline`), and the stage changes no light it
  has found set by hand while one plays. At the firing the evening has every light, those too. A
  hand within about two seconds of a light's last change can go unseen, and is overdrawn.

## 5. The decks, linked

**A terminal can be linked to another: the lights follow the decks.** It is real state — what the
lights are doing is the same for everyone in the house — so the link is the world's
(`sim::terminals`), not a session's:

- **The decks are a terminal** (`Kind::Decks`, `the decks`, `npcd::authority::decks`, built):
  connecting to it, a mind's `terminal_connect` and a person's `home_terminal_connect` alike, has
  `zenj` open rekordbox, so the decks are up for whoever connected, and take the house's stereo
  (`dj/stereo`, `docs/zenj.md` §11.1), and says how that went; disconnecting, or connecting to
  another terminal, has `zenj` put the stereo back as it was; `dj_start` has `zenj` open rekordbox (the bus's `dj/rekordbox`) and links the lights to the
  decks; `dj_stop` unlinks them, hands the room back and has `zenj` close rekordbox — which it
  refuses while a deck plays; `dj_status` reads what plays now from the music's feed
  (`dj/song`) and the decks' view `zenj` sends with it (`docs/zenj.md` §4.2): each deck's track,
  tempo and key, its time, bar and phrase, whether it plays, loops or is on air, how much the room
  hears it, and what is cued next (`npcd::authority::decks_seen`). It is listed on a member that
  is on the cluster, the bus `zenj` answers on.
- **The link is the world's; the feed is not.** What the link decides — the lights follow the
  decks — is shared state; the beat, the phrases and the mixer flow from the deck reader and the
  controller to the lights inside `zenj`, never through the world, so a fader moved is in the
  lights within milliseconds (§6.6).
- **The lights terminal gains `lights_follow {source}`**: `the music`, or `the house` (the mode's
  look). Following the music, the service draws the show from the decks when they are live and
  from the room's sound when they are not (§6.7), and says which; following the house, the look.
- **A party links them by itself**, and leaving the party unlinks them. Following the music by
  hand is for a listening evening: Spotify on the stereo, or the decks open with no party.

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
| Up (the build) | everything runs inward and twice as fast each time, the colour going to white, brightness climbing; **its end is black** |
| Chorus (the drop) | the house bright in the song's colour, travelling sooner; the track's biggest drop alone opens on one white burst (§6.9) |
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
- **Laps** (`orbit`, `fill`): comets running light to light round the house, placed by the distance
  between the lights on the floor. The desk track points away from the middle, so its four lights
  share a bearing and a beam lights them together; a comet runs down them one by one, crosses to the
  lounge, and comes back through the entrance and the kitchen.
- **Halves** (`half`): one side of the house lit and the other dark. The line between them lies in
  the widest gap between lights that leaves a third of them on each side, so it parts the kitchen and
  the entrance from the desks and the lounge and cuts no track; the halves change over, or the line
  turns round the house.
- **Waves** (`wave`, `ripple`): a front crossing the floor along any bearing, and a ring opening
  from the middle or closing on it, dark before and behind.
- **Down the lines** (`chase`, `alternate`, `show::pattern::line`): every track is a line of its own,
  counted from the west and each from the north, and all of them take the same time end to end
  whatever their number of lights. A light runs down each, with a tail or without; bounces off the
  ends; opens from the middle or closes on it; fills the line; or is a dark one down a lit line.
  Neighbouring lines run together, against each other or a step behind one another; neighbours on a
  line take turns in two colours.
- **Lights by themselves** (`twinkle`, `breathe`), for music with no beat to hit.
- **The whole room**, once the kitchen and entrance are WiZ bulbs: thirteen lights, the loop
  widened through the kitchen and past the bench, so a beam crosses the room instead of circling
  half of it; the kitchen trio and the bench pair are a third and fourth run for call and response,
  and the kitchen is where a breakdown's last light lingers.

**The speed limit.** The room is drawn on the sixteenths and a bulb takes 17 changes a second, so
what goes round the house takes two beats at least and what crosses it one; faster, it skips the
lights it should be seen passing. What must go faster runs down the lines, a light to a sixteenth.
`library::tests::nothing_outruns_the_room` holds every script to it. A turn in two beats is intense to
stand in, so only a track's biggest drop has one; any other look that holds takes a bar or more.

### 6.4 Colour

The key gives the hue: rekordbox's Camelot key, round the colour wheel, so a harmonic mix — a key
one step away — moves the room's colour one step, and a key change is seen as well as heard. The
energy gives saturation and temperature: deep and cool when the set is low, hot and white at the
peak (`show::palette`). **The genre keeps to a part of the wheel** (`palette::of_track`): R&B between
rose and amber with its colours close together, disco pink to gold, house warm against its
complement, techno within a step of red against steel, trance blue to violet, hip hop two colours
opposite; pop and dance take all of it. The key still moves the hue, by a smaller step where the
genre's part is narrower.

### 6.5 Strobe and hits

Measured in the room on 2026-11-30, with the bulbs' fades set to zero in the WiZ app:

- a bulb takes about 17 changes a second without falling behind;
- a strobe is a **flip between full white and black with the bulb left on** (`r,g,b = 0`), not on
  and off;
- the bulbs' own `pulse` (`{"method":"pulse","params":{"delta","duration"}}`) dims and returns in
  one message, which is a kick's accent for one datagram a beat (to be measured before it is used).

So the room is drawn and sent every 60 ms (`show::stage`, `TICK`), under the measured 17 a second; a
strobe is allowed for a bar at a time; and `hit` stops being the only flash the hardware is trusted
with. **No strobe flashes more than four times a second** (`render::FLASHES`), the most that strobes
are run at in public for the sake of those sensitive to them: a strobe on the sixteenths stays dark a
sixteenth longer above 120 BPM. No library script flashes the room faster by any other means either.

### 6.6 Live mixing: the lights follow the hands

When John mixes live (`docs/zenj.md` §9.6, the hands a person's), the show follows **what he does
at the controller as he does it**, not a plan imagined for him. Everything it needs is read inside
`zenj`; a control moved goes to npcd as an ask placed on the next sixteenth (below), and reaches
the owning agent in tens of milliseconds — inside the sixteenth it is placed on.

| Feed | Read by | What it gives the lights |
|---|---|---|
| **The mixer** | the FLX4 observer (`midi/`, `maps/ddj-flx4.yaml`) | each deck's fader, the crossfader, each deck's EQ (low, mid, high) and trim, the filter, play and cue, sync, the hot cues, the loop buttons (in, out, auto) — at MIDI's rate |
| **The decks** | the deck reader (`deck/`) | what each deck has loaded, where it is in it, its tempo |
| **The tracks** | rekordbox's analysis (`rekordbox/anlz.rs`) | each loaded track's beat grid, phrase map and key, read the moment it is loaded |

From these the lights keep a **mixer state**: each deck's **air** — how much of it the room hears,
from its fader, the crossfader's curve and its EQ — whether it loops and how long the loop is, and
what is loaded but not yet up.

| The DJ does | The room does |
|---|---|
| Engages a loop | The room at rest in the song's two colours, its swell twice as fast for a loop of under 4 beats: never a steady white |
| Lets the loop go | The track's own show from where it is, faded in over a bar: ZenJ loops and swaps the bass in every mix, so neither is ever a flash |
| Kills the bass on the deck on air | The room eases down to rest, in the song's two colours, over a bar, and what the track had scheduled is let go |
| Brings the bass back | The track's own show from where it is, faded in over a bar |
| Sweeps the filter | The room is trimmed: a low-pass takes up to 40% of the brightness away, a high-pass draws every light up to 85% of the way to white at its own brightness |
| Fires a hot cue | An accent of white on that deck's side, falling away over two beats |
| Stops a deck on air | The room follows the deck on air now at once, or, none left playing, is handed back |

A blend itself puts nothing on the room: the outgoing track's look plays until the incoming one is on
air, since a second colour over a wave breaks its one colour (John, 2026-12-30).

A deck's **side** is one of the room's tracks: decks 1 and 3 the first by name, decks 2 and 4 the
second, as the crossfader puts them left and right. A room of one track has no sides, and each
deck's side is the whole room.

**What rides on the track's show.** The track's arrangement stays the timeline's cues; what the
hands add rides on them (`effector_bridge::show::overlay`), so a hand never ends a section:

- an **overlay** is a script added over whatever cue plays, in a named **slot** —
  `cue<deck>` — the newest in a slot the one shown, so a cue fired again replaces
  its overlay rather than piling on it; one with no script clears its slot;
- the **trim** is the filter's hand on the whole room, its brightness and how far towards white,
  from an instant until the next.

Both are kept in the world with the timeline and drawn by the owning agent like everything else.
Neither keeps a show alive nor shows over a room handed back, and a stop clears both.

**How the hands reach the lights.** `zenj` looks at the deck reader's snapshot and the mixer
every 10 ms (`zenj::lights::watch`) and says each change as a **reaction** at the next sixteenth
on the deck's grid (`zenj::lights::react`): `bass_out`, `bass_in`, `loop {beats}`, `loop_out`,
`filter {amount}`, `hot_cue`. While a world's lights
follow the music, its leaseholder keeps an ask open on the bus's `dj/react`
(`npcd::authority::light_react`); `zenj` holds it — up to ten seconds — until a reaction comes,
and answers with every reaction waiting and the music's feed as it stands then. npcd lights the
feed's track first when it is new, so a reaction always lands on the track on air now, then
changes the world's show by each reaction (`effector_bridge::show::react`) and sends it to the
owning agent. One hop of the bus each way: the reaction is in the lights within the sixteenth it is
placed on. A reaction the lights did not take within two seconds of its instant is let go, so
lights that stop following are never sent a stale reaction when they follow again. With no show
playing — the music not lit — the hands light nothing.

The tempo, the loops and the loaded tracks change the beat clock and the phrase map the planner
works from (§6.1), so the phrase layer re-plans from the new state at once; a mixer move is a
reaction.

**A reaction lands on the grid.** A beat-locked change is sent early by each bulb's lag and lands
on the beat; a hand on a fader cannot be foreseen, so a reaction would land a bulb's lag (about a
tenth of a second) after the move — just off the music. So a reaction is placed on the **next
sixteenth note** and sent early by the lag like everything else: at club tempos a sixteenth is
about the bulb's lag, so a bass brought back on the downbeat is answered on the downbeat, and no
reaction waits more than a sixteenth.

**Midnight** (`show::rise`, `zenj::lights::midnight`): as the new year drops every light goes out,
whatever plays, and the room comes back to the brightness its script draws over fifteen minutes,
slowly at first. `zenj` says it a second ahead, for the stroke itself, so it lands with the drop. It
goes by the night's clock, so a rehearsal has it too; stopping the show ends it.

### 6.7 Where the music comes from

Following the music has two sources, and the service always knows which it has:

| Source | When | What it gives |
|---|---|---|
| **The decks** | the mixer is live: rekordbox open, the FLX4 answering, a deck on air | everything above — the beat grid, the phrase map known bars ahead, the key, the loops, every control (§6.1–§6.6). The best show the room can have |
| **The room's sound** | the decks are not live, and music is playing in the room — Spotify on the stereo, the Sonos, the TV | what can be heard: the beat and the bar, the kick, the energy, the drops and breakdowns as they happen (below) |
| **Nothing** | the decks are not live and the room is quiet | the mode's look (§4) |

The choice is made every second by the rule in that order — a live deck wins over the room's
sound, the room's sound over the look — with a few seconds' hold so a track change's silence does
not drop the show. **The lights terminal says which it is following** — "the decks: deck 2 on
air, 126 BPM, in the chorus", "the room's sound: 122 BPM", "the house: evening" — in its listing
and its `decks_status`, and the view the tools read (`zenj_now`) carries it.

**The room's sound** is a microphone on the machine at the decks (`audio.room`), read beside the
decks' own output (`room/capture.rs`, which hears only the FLX4). From it, live
(`zenj/src/room/listen.rs`):

- **the beat**: onsets in three bands — the kick in the low end, the snare in the mids, the hats in
  the top — and the tempo from how they repeat; a beat clock locked to them predicts the next
  beats, so the lights are still sent early by each bulb's lag and land on the beat;
- **the bar**: the strongest kick of every four is the downbeat, where a pattern's turn begins;
- **the energy**: loudness and the low end's share, which sets brightness and palette as the decks'
  energy does;
- **the sections, as they happen**: a sudden rise in the low end after a quiet stretch is a drop
  (the hit, then the full show); the low end gone for a bar is a breakdown; a rising top and
  density over several bars is a build.

Heard rather than read, the room's show has no phrase map and so no foresight: the build is not
paced to land on its drop, and the drop's hit lands a moment after it is heard rather than on it.
It is still the same patterns, on the beat. The decks are the much better experience; the room's
sound means any music in the house gets a show.

### 6.8 Timing

A WiZ bulb acts when a message arrives; it cannot be told "at". So every send leaves early by the
bulb's lag (`lead.rs`): the network's share is measured from its answers, and the bulb's own share
— the time from arrival to light — is the one number only the room can give. There is no camera
for it: **John sets it by eye**, with the terminal's `lights_offset {earlier|later}`, which moves
every light's lead by 10 ms while a steady beat plays, until the flash sits on the kick. It is kept
with the plan.

### 6.9 Shows: the score, the library and the conductor

A show is written in the show's dialect (`effector_bridge::show::score`): a phrase a line — its
length, a colon, and layers joined by `+` (`beam`, `counter`, `tide`, `call`, `meet`, `orbit`,
`half`, `wave`, `ripple`, `chase`, `alternate`, `twinkle`, `fill`, `breathe`, `spectrum`, `strobe`, `wash`, `black`, `hit`, `handback`, and `white <kelvin>`, the bulb's own white the looks
are drawn with), each with its brightness, what of the beat it is full on (`kick` every beat, `snare`
the second and fourth, `hat` the half beats), and the track it alone draws on: by name (`on
lounge`), or by its place among the room's (`zone 2`, counted round again where there are fewer),
which is how a library script written for no one room gives each part of it its own. A score marked
`turned` goes the other way round, its openings and closings as they were. It is
compact enough to write in one go and carries no geometry: the house knows where every light
stands (the mind's `house/<room>/room.json`, read by `npcd::house::rooms`), so a score says only
what happens. A show changes without a deploy: the score travels in the request.

**The library** (`show::library`) is the set of scores the house plays without being written
one: each a named script for a section of a song — `intro`, `verse`, `pre`, `chorus`, `build`,
`drop`, `breakdown`, `bridge`, `outro`, `ambient`, `vocal`, `acapella`, `still`, `dark` — or for a
moment of one, `peak`, `impact` and `fill` (below), with the energies and genres it suits, its
length in bars and whether it loops. A script's colours are the palette's (`{a}`, `{b}`, `{c}`),
filled from the track's key round the colour wheel and its energy, so one script serves every
key. The rules it is written to, from how lighting designers light a set:

- **Each section its own look**, and the look changes on the section, not on every beat;
  flashing on every drum hit is what makes every song look the same.
- **Hold back, then release**: the build narrows and speeds; the bar before a drop is dark; the
  drop is the hit and everything. Verses build, choruses open, breakdowns take light away.
- **Breathers**: a calm look after a peak makes the next peak land.
- **Ballads and slow R&B fade**: wide, warm, slow movement a phrase long; no strobe.
- **Chases are beat counts with an offset per light**, round the room's loop.
- **Dark is a colour**: a room lit all over all the time has nowhere to go. The library's zone
  looks leave a quarter of it or more dark, taken over the look: one part lit at a time, a pattern
  of its own on each track, the room going out a part at a time before a drop, and a kick that falls
  to near black between its beats.
- **The zones cross** (`meet`): two zones of colour slide track to track through each other, add
  where they lie over each other and turn white there, so the crossing is the bright moment of the
  look and what neither is on stays dark.
- **Each moment its own light**: a voice over the beat has one part of the house or one half; a
  voice alone a single warm part and black round it; instruments with no beat glints, breaths and
  slow fronts, never a flash; a drop that is all bass deep red or blue slamming in a black house.
- **Each genre its own scenes**: hip hop's second and fourth beats and its stops, disco's mirror
  ball and lit floor, techno's red and white in a mostly dark house, trance's long slow breakdown and
  its opening, dance's build, dark and burst, R&B's warm wide rooms.

**Following music, the house plays a plan of slices** (`show::looks`; decided 2026-12-30, and no model
is asked). The rules above are the library's, which is played only when a script is asked for by name.
A song is lit with ten looks John chose by eye in the room, each with the fastest he accepted
(`looks::speed`); `zenj/kb/nye/lights.md` describes them: the base, the rolling wave, the bouncing wave,
the bar flash, the strobe, the pulse, the spotlight, the dark, the drop and the flood.

1. **The song is broken into phases** (`looks::phases`). rekordbox calls nearly everything that is no
   chorus an `Up`, so a phase is named by what is heard in it as well (`zenj::lights::feed`): how much of
   it has the bass, how much is sung, how busy it is, and how long it is all but silent at its end. The
   phases are the way in, calm, verse, the beat alone, no beat, build, chorus, drop and the way out. One
   shorter than eight bars joins its neighbour, unless it is a build, the way in or out, or a bare moment
   before something loud. Only the last bars before something loud are a build: sixteen at most, eight in
   pop, and none in R&B, hip hop, disco, afro and latin, where a verse runs into its chorus as it is.
2. **The song is given its looks** (`looks::cast`), from its genre, its sound and its name, and keeps them,
   so its chorus looks the same each time it comes. **It has two colours at most, beside white and the
   dark** (John, 2026-12-31): one of the pairs he matched by eye for the pulse. Every wave and flood is one
   of the two, or white; what the decks do in a mix is answered in white.

   | The song | Its two colours |
   |---|---|
   | most | blue and pink, cyan and pink, blue and orange, or white and blue, by its name |
   | trance | blue and pink, or cyan and pink |
   | its biggest drop is bass alone | red and blue |
   | techno, dubstep, drum and bass at their hardest | red and purple |

3. **Each phase is laid out in slices** (`looks::slices`), one after another with no gap, each cut on a
   phrase line of the song. A look lasts about sixteen bars; between two stretches of movement the room
   rests for four. A long build floods, full on its last beat; a shorter one climbs by
   waves twice as fast each time.
4. **The settings are fitted to the beat** (`looks::look`): each look's movement takes a whole number of
   beats, the fewest that keep it inside John's speed at the song's tempo, and starts again on each
   slice's first beat.

| Phase | Look |
|---|---|
| the way in, the way out, a rest | rest: one of the song's colours low, at 15%, and a wide soft swell of the other through it at 40%, 4 beats each way, the kitchen at a third; at a song's ends the two trade places every eight bars |
| calm | bouncing wave, white, 8 beats each way; R&B in the song's first colour, or with orange the rolling wave |
| verse | bouncing wave, white, 4 beats each way; R&B in the song's first colour, 8 |
| the beat alone | bar flash at its slow step or the spotlight, one to a song; R&B as when calm |
| no beat | bouncing wave in pink, the rolling wave in orange, else the song's colour, 8 beats each way; dark for its last bars where it leads into something loud |
| build | bouncing wave, or the flood, in cyan, else blue, else white |
| chorus | the pulse in the song's two colours |
| drop | the pulse or the bar flash; the wave in red in a song of red and blue; it falls as the biggest does when it comes out of the dark |

**A track's biggest drop is bigger than the rest** (`show::chain`). With more than one, the first is held
back unless it is hardest by a margin; of the rest as hard as each other the earliest is the big one, so
a track mixed out early has still had it. Before it comes the strobe, two or four bars, or the dark where the
music falls silent, never both; on its first beat the drop falls from warm white to a low glow, red in
a song that has it, and the peak follows: the wave in blue, else cyan, or a red song's pulse. **Music with no builds is never struck**: it has neither drop nor strobe, and in R&B nothing
flashes at all.

`zenj library lights <words of its name>` prints a song's plan, from the metadata ZenJ holds.

Tempos and phrase lengths the arrangements expect, by genre: house and tech house 120–128 BPM,
techno 125–140, trance 136–140, drum and bass 170–175, dubstep and halftime 140 (felt at 70),
hip-hop 85–100, R&B 60–100, afrobeats and amapiano 100–115, reggaeton 90–100, pop 100–125; dance
phrases run 8 bars to a section of 16 or 32, R&B verses 16 bars and choruses 8.

**The conductor** (`show::conductor`) plays scripts on a timeline it keeps for the house:

| Ask | What it does |
|---|---|
| `now` | the script begins at once, over the one playing, with the transition given |
| `interrupt` | as `now`, and everything queued after is let go |
| `queue` | the script begins when the one before it ends — a looping one at its next bar |
| `at` | the script begins at a time given, on the music's clock |
| `stop` | the room goes back to how it was, with the transition given |

A script plays **once** or **repeats** until something follows it. **The transition is a
parameter** of every ask: `cut`, `fade N` (beats), `black N` (a dip to dark), `hit` (a white
flash, then the new look) or `sweep N` (the new look crossing the floor from the west over the old).
Frames are drawn on the sixteenth of the playing script's tempo; a
transition blends the outgoing glow into the incoming one light by light. When the timeline runs
out the room is put back as it was before the first script, bulb by bulb.

**Two feeds** turn music into asks (`show::arrange`):

- **The DJ set** gives the track ahead of time — its tempo, the instant of its first beat and its
  phrase map from rekordbox (each section's kind, first beat and energy, the energy half its kind's
  and half how loud the waveform finds its beats) — and the arrangement
  plans it in slices and schedules each `at` its first beat. A new track,
  a loop or a jump replaces what is scheduled from that point.
- **Live music**, heard rather than known (the room's microphone), gives only its mood now —
  tempo, energy and genre when it can tell. The mood plays one repeating script `now`, faded in;
  when the mood moves to another band, the script is interrupted for the next one at once.

On the lights terminal: `lights_play` (a score or a library script by name, with its ask,
transition and repeat), `lights_stop`, `lights_song` (a DJ track's map), `lights_mood` (live
music's mood), `lights_follow`, `lights_library` and `lights_scenario`.

**Scenarios** (`show::scenario`, `lights_scenario`) are how the show is judged by eye with no music
playing: a dozen named stretches of half a minute to a minute and a half, each one idea — the lines,
the spins, the builds, a big drop, two drops, each genre, one song handing over to the next — with
what it stands for and what to watch for. One plays in place of any show, on a beat of its own, once
or round and round until it is stopped (half an hour at most), and gives the room back when it ends;
none plays while the lights follow the music.

**The timeline is the world's** (§2). An ask is resolved where it is made: npcd works out when it
begins — `queue` from the length of the script before it, which its score alone gives — and writes
the timeline (`show::timeline`: each cue's score, start, repeat and transition) into the world
with a version one above the last. Only then is it sent to the agent owning the lights, which
draws it (`show::conductor`, the timeline rendered on the room) and refuses any version older than
the one it plays. A stop is a cue like any other — the room handed back from an instant, by a
transition — so it reaches whichever agent owns the lights then. Cues the room can no longer see
are pruned from the world's timeline as they pass; once the timeline has run out, the show is
cleared from the world. What the room was lit to (a mood, a track) and whether the lights follow
the music are kept with the show, so following carries on across a restart too.

**Following the music** (`lights_follow`): while it is on, npcd asks `zenj` on the bus's
`dj/song` every two seconds what plays (`npcd::authority::light_show::follow`), and `zenj`
answers at once with the music's feed (`zenj::lights::feed`): the track on air, whoever mixes, which
is the one the room hears when a person fades the master out and leaves it running — its live tempo,
its first beat on the house's clock, its key, its genre — filed by name for the songs whose stage of
the night holds two kinds of music (`zenj/kb/nye/genres.yaml`), else from its tags — its phrase map, a
high-energy track's chorus as its drop, and each phrase cut into its moments (`zenj::lights::moments`), four bars at a time, where a voice
comes in or the bass goes from under it — or, with no deck on air, the room's mood as heard
(`zenj::room::listen`: loudness, low end and how strongly it beats over eight seconds, its tempo
from the low end's onsets), or silence. Any track rekordbox holds is lit, ZenJ's library or not
(`docs/zenj.md` §4.2). A track is arranged when it is new or has moved on its grid — a jump, the
tempo pushed — and only then (`show::follow`). While a blend eases its tempo the look playing goes on
from where its section began, with no second transition, and what the hands put over it stands; another
track or a jump begins its section on the beat playing, another track's crossing the floor over the
one before unless it lands in a drop. A mood plays when it moves; silence after music hands the room back,
and so does a ZenJ that has not answered for twenty seconds (`npcd::authority::light_unheard`): one that ended said nothing.
**A loop is one section, held** (`zenj::lights::feed::held`): while the deck on air loops, the map
is the phrase it loops in alone, from the instant the loop began and open-ended, under the track's
name marked as a loop, so it is arranged once however many times round it goes; let go, the
track's own map comes back and is lit from where it is, faded in. The room
is heard through `zenj`'s capture of the room's sound: the FLX4's output today, the microphone once
it is in.

**Tested as the house is**: the conductor, the arrangement and the library are pure and tested
on their own; the player is tested end to end against simulated bulbs over real UDP
(`proto::wiz_sim`) with the bulbs' latency and losses and some of them switched off at the wall,
and every library script is rendered on the real room's plan and held to the bulbs' rate.

## 7. Modules

```
zenj/src/lights/          the music's feed and the hands: zenj drives no bulb (§2)
  feed.rs                 the deck on air or the room's mood, answered on `dj/song` (built)
  react.rs                the decks and the mixer read for the lights, each change a
                          reaction on the next sixteenth (§6.6, built)
  reactions.rs            the reactions waiting, taken by the ask held open on `dj/react` (built)
  house.rs                the house's lights as ZenJ's page draws and switches them, heard on
                          `dj/lights` (`docs/zenj.md` §14.1, built)
  watch.rs                the decks and the mixer looked at every 10 ms (built)
zenj/src/mixer.rs         the mixer state: each knob where the hands left it, each deck's air (built)
zenj/src/room/listen.rs   live music's mood as heard (built)

npcd/src/house/looks/     looks: the table, time of day, the sun — each drawn as a timeline (built)
  table.rs                house/looks.yaml, refused whole for one fault
  sun.rs                  the sun's height and bearing from latitude, longitude, clock; a day's
                          sunrise and sunset; the next sunset
  cloud.rs                the cloud over the house: its readings, and when the next is due
  target.rs               one light's white and brightness, and when a change is worth sending
  roles.rs                what a look's role names in the room's plan
  day.rs                  the day's fill
  schedule.rs             the world's schedule: entries, their instants on the house's clock,
                          the look in force, the script playing, what fires next (§4.7)
  ramp.rs                 a look coming in over the minutes before its entry fires (§4.8)
  settings.rs             the world's settings over the file's defaults (§4.7)
  draw.rs                 the mode's look over the schedule's, tuned, drawn on the room, as a score
npcd/src/authority/cloud.rs the cloud read, off the lights' keeping (built)
npcd/src/authority/looks.rs the look and the scheduled scripts kept on the timeline, never over a
                          show; the schedule begun from the file; lights_day (built)
npcd/src/authority/light_schedule.rs lights_schedule, lights_schedule_set,
                          lights_schedule_remove, lights_settings (built)
npcd/src/sim/light_show.rs the look in force, the schedule, the settings, the script last begun
                          (built)

npcd/src/house/           the mode publishes its look; its light steps go
npcd/src/engine/terminal/ Kind::Decks; lights_follow, lights_day, lights_schedule*,
                          lights_settings, lights_offset
npcd/src/sim/terminals.rs the link, kept with the world
effector-bridge           the wire's signing (built), pulse
  show/                   the show (built): score (the dialect), library (+ catalog), palette,
                          pattern/, render, transition, timeline (the show as data),
                          overlay (what rides on it), react (the hands as changes of it),
                          conductor (a timeline rendered), arrange (DJ map, mood, feed),
                          looks/ (John's looks, and a song planned in them, §6.9),
                          chain (the big drop), scenario (short shows to judge),
                          stage (the live show on the owning agent), player, plan, light, colour,
                          follow (a track kept on the timeline as it plays),
                          floor (a room with its show, as a page draws it)
agent/src/lights.rs       `POST /v1/lights`, sticky on `lights/<world>`: the owner's claim,
                          held while the show lives, handed back on a stop (built)
npcd/src/sim/terminals.rs the show: timeline, version, before-reading, mood, following (built)
npcd/src/authority/       light_show.rs: the show's verbs, the world's timeline kept and sent
                          to the owner, following the music (built); light_react.rs: the ask
                          held open on `dj/react` and each reaction lit (§6.6, built);
                          light_wish.rs: the ask held open on `dj/lights`, which shows ZenJ's
                          page the floor and its show and takes its switch
                          (`docs/zenj.md` §14.1, built)
npcd/src/house/rooms.rs   the mind's room plans read for their lights (built)
npcd/src/house/bulbs.rs   the bulbs the plan marks `rgb_only`, said with every call that works one (built)
battle-mind house/        front-room/room.json (built), looks.yaml
```

Every pattern, look and the colour rule is a pure function of the plan, the clock and the feed,
tested without a socket.

## 8. Before it is built

- **BlackWorld's agent signs.** A WiZ change through an agent on an older build is refused; the
  single acts' fallback needs every agent current.
- **Spot 4's bulb** drops answers more than the rest; its Wi-Fi is the weakest in the room.
- **The kitchen and entrance spots** are plain bulbs until they are swapped for WiZ bulbs; each is
  driven from the moment the plan names its bulb (§4.3).
- **The house's looks** (`house/looks.yaml`: `place`, `night_at`, `faces`, the optional
  defaults, and at least the three needed looks, §4.1) are written into the mind, and the light
  steps taken out of
  `house/moon.yaml` — its table is refused while it still has them.
- **A microphone** on the machine at the decks, for the room's sound (§6.7): which device it is
  goes in `zenj.yaml` `audio.room`.
- **Measured, not trusted:** the bulb's own lag (§6.8, by eye) and `pulse` on these bulbs.
