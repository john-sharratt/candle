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
  another took over. The owner draws the timeline every 60 ms and sends each bulb only its changes.
- **The owner is replaceable.** npcd sends the whole timeline, its version and the before-reading
  with every change and every two seconds while the show lives. An owner that dies — an agent
  restarts with every motherd deploy — loses its claim; the next call is claimed by another able
  agent, which takes the timeline and goes on at the same instant on the same grid. The bulbs hold
  their last change in the gap. An agent asked to stop hands the lights back first: it stops
  sending, without putting the room back, and lets its claim go, so the next owner takes over
  within a beat rather than after a lapsed claim.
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

- **Evening** starts at the sun's setting and runs to the night's hour: pools rather than a wash —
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
| Brings a deck up across a blend | The room splits by air: the incoming deck's colour (its key) and pattern rise on one track as the outgoing's fall on the other, until the room is the new track's |
| Loads the next track | Its colour appears faintly where its deck will play — a hint of the key to come — and its phrase map is ready before its fader moves |
| Engages a loop | The pattern locks to the loop's length; each halving of the loop doubles the pattern's speed and lifts the brightness — the loop is played as a build |
| Lets the loop go | The hit, on the beat it is released on |
| Kills the bass on the deck on air | The room falls to the breakdown: dark, one slow beam |
| Brings the bass back | The drop: the hit and the full show |
| Sweeps the filter | Brightness and saturation follow it: a high-pass climbing is the room whitening |
| Fires a hot cue | An accent on that deck's side |
| Stops a deck on air | Its side of the room goes dark |

The tempo, the loops and the loaded tracks change the beat clock and the phrase map the planner
works from (§6.1), so the phrase layer re-plans from the new state at once; a mixer move is a
reaction.

**A reaction lands on the grid.** A beat-locked change is sent early by each bulb's lag and lands
on the beat; a hand on a fader cannot be foreseen, so a reaction would land a bulb's lag (about a
tenth of a second) after the move — just off the music. So a reaction is placed on the **next
sixteenth note** and sent early by the lag like everything else: at club tempos a sixteenth is
about the bulb's lag, so a bass brought back on the downbeat lands its hit on the downbeat, and no
reaction waits more than a sixteenth.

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
(`show/listen.rs`):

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
length, a colon, and layers joined by `+` (`beam`, `counter`, `tide`, `call`, `spectrum`,
`strobe`, `wash`, `black`, `hit`, `handback`), each with its brightness, kick and track. It is
compact enough to write in one go and carries no geometry: the house knows where every light
stands (the mind's `house/<room>/room.json`, read by `npcd::house::rooms`), so a score says only
what happens. A show changes without a deploy: the score travels in the request.

**The library** (`show::library`) is the set of scores the house plays without being written
one: each a named script for a section of a song — `intro`, `verse`, `pre`, `chorus`, `build`,
`drop`, `breakdown`, `bridge`, `outro`, `ambient` — with the energies and genres it suits, its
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
parameter** of every ask: `cut`, `fade N` (beats), `black N` (a dip to dark) or `hit` (a white
flash, then the new look). Frames are drawn on the sixteenth of the playing script's tempo; a
transition blends the outgoing glow into the incoming one light by light. When the timeline runs
out the room is put back as it was before the first script, bulb by bulb.

**Two feeds** turn music into asks (`show::arrange`):

- **The DJ set** gives the track ahead of time — its tempo, the instant of its first beat and its
  phrase map from rekordbox (each section's kind, first beat and energy) — and the arrangement
  schedules a script `at` every section boundary, each with the transition the boundary calls for
  (a black bar and a hit into a drop, a fade into a breakdown, a cut on a chorus). A new track,
  a loop or a jump replaces what is scheduled from that point.
- **Live music**, heard rather than known (the room's microphone), gives only its mood now —
  tempo, energy and genre when it can tell. The mood plays one repeating script `now`, faded in;
  when the mood moves to another band, the script is interrupted for the next one at once.

On the lights terminal: `lights_play` (a score or a library script by name, with its ask,
transition and repeat), `lights_stop`, `lights_song` (a DJ track's map), `lights_mood` (live
music's mood), `lights_follow` and `lights_library`.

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
answers at once with the music's feed (`zenj::lights::feed`): the track on air — its live tempo,
its first beat on the house's clock, its key, a genre from its tags, its phrase map, a
high-energy track's chorus as its drop — or, with no deck on air, the room's mood as heard
(`zenj::room::listen`: loudness, low end and how strongly it beats over eight seconds, its tempo
from the low end's onsets), or silence. Any track rekordbox holds is lit, ZenJ's library or not
(`docs/zenj.md` §4.2). A track is arranged when it is new or has moved on its grid — a jump, the
tempo pushed — and only then; a mood plays when it moves; silence after music hands the room back.
**A loop is one section, held** (`zenj::lights::feed::held`): while the deck on air loops, the map
is the phrase it loops in alone, from the instant the loop began and open-ended, under the track's
name marked as a loop, so it is arranged once however many times round it goes; let go, the
track's own map comes back and is lit from where it is — into a drop with the drop's hit. The room
is heard through `zenj`'s capture of the room's sound: the FLX4's output today, the microphone once
it is in.

**Tested as the house is**: the conductor, the arrangement and the library are pure and tested
on their own; the player is tested end to end against simulated bulbs over real UDP
(`proto::wiz_sim`) with the bulbs' latency and losses and some of them switched off at the wall,
and every library script is rendered on the real room's plan and held to the bulbs' rate.

## 7. Modules

```
zenj/src/lights/          the music's feed only: zenj drives no bulb (§2)
  feed.rs                 the deck on air or the room's mood, answered on `dj/song` (built)
  mixer.rs                the mixer state: each deck's air, its loop, what is loaded (§6.6)
  react.rs                a control's reaction, sent as an ask on the next sixteenth
zenj/src/room/listen.rs   live music's mood as heard (built)

npcd/src/house/looks/     looks: the table, time of day, the sun — each drawn as a timeline
  table.rs                house/looks.yaml, refused whole for one fault
  sun.rs                  the sun's elevation from latitude, longitude, clock

npcd/src/house/           the mode publishes its look; its light steps go
npcd/src/engine/terminal/ Kind::Decks; lights_follow, lights_day, lights_offset
npcd/src/sim/terminals.rs the link, kept with the world
effector-bridge           the wire's signing (built), pulse
  show/                   the show (built): score (the dialect), library (+ catalog), palette,
                          pattern/, render, transition, timeline (the show as data),
                          conductor (a timeline rendered), arrange (DJ map, mood, feed),
                          stage (the live show on the owning agent), player, plan, light, colour
agent/src/lights.rs       `POST /v1/lights`, sticky on `lights/<world>`: the owner's claim,
                          held while the show lives, handed back on a stop (built)
npcd/src/sim/terminals.rs the show: timeline, version, before-reading, mood, following (built)
npcd/src/authority/       light_show.rs: the show's verbs, the world's timeline kept and sent
                          to the owner, following the music (built)
npcd/src/house/rooms.rs   the mind's room plans read for their lights (built)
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
- **The house's place** (`house/looks.yaml` `place`) is written into the mind.
- **A microphone** on the machine at the decks, for the room's sound (§6.7): which device it is
  goes in `zenj.yaml` `audio.room`.
- **Measured, not trusted:** the bulb's own lag (§6.8, by eye) and `pulse` on these bulbs.
