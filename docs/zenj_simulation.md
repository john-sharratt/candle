# ZenJ's night, simulated

A whole night — twelve hours of choosing, stocking, loading, mixing — run against a rekordbox made of
code, in virtual time, as one integration test: minutes of wall time for the night, the same code that
runs against the real rekordbox, and an outcome that can be compared with the real one's.

## 1. What it proves

The night's machinery end to end: the brain choosing each next track from the library by the energy
curve and the room, *NYE Next* stocked with it, the load scenario reaching its goals, the conductor
pressing "load" and confirming it, the transition planned from both tracks' grids and phrases and run
beat by beat through the virtual controller, the tempo ridden, the hand-back of the mixer, midnight's
track landing on the beat. What a night must never do, the test refuses:

| Outcome | Held to |
|---|---|
| Music | something audible from the first track to the end, but for a gap of at most one beat |
| Transitions | every one completed by its plan, both decks' tempos within the plan's bound through the blend, beats in phase |
| Loads | every load confirmed on an idle deck; never a playing deck loaded |
| The set | no track twice; the energy within the curve's tolerance, hour by hour |
| Midnight | the midnight track's drop on midnight's beat |
| Faults | none; Automix never taken over |

A run's **outcome** is its timeline: each track's start, its deck, the transition into it (style, start
beat, length) and why it was chosen. The same choices against the real rekordbox give the same
timeline, in real time, when the mapping holds and nothing faults — which is the point: the simulated
night is the night's specification, and a real night is checked against it.

## 2. The seams

Everything the night does to the world goes through one of five seams. Each has its real side and its
simulated side; the night's code is the same on both.

| Seam | Real | Simulated |
|---|---|---|
| **Time** (`clock::Clock`) | the wall clock; loops sleep | a virtual clock the run advances; nothing sleeps |
| **The decks** (what the reader publishes) | `deck::reader` over rekordbox's memory | `sim::Rekordbox`'s decks, published each step |
| **The virtual controller** (`midi::Sink`) | the MIDI port | `sim::Rekordbox`, which decodes each message with the same map and acts on it |
| **The browser** (eyes and hands of `rekordbox::scenario`) | memory as eyes, the screen and MIDI as hands | the simulated browser as both |
| **The services** (*NYE Next* stocked; Zen asked) | Spotify's API; Zen | the simulated playlist; the shortlist's best, as when Zen is late |

**Loops become steps.** The conductor and the brain each keep their state in a struct and do one look
per `tick(now)`; the real loops call `tick` on their schedule (every 2 ms, every 500 ms) with the wall
clock's `now`, the simulation calls it with the virtual clock's. Effects that run beside the brain —
stocking, the load scenario — go through an `Effects` trait: the real one spawns them on the runtime,
the simulated one does them at once.

## 3. The simulated rekordbox (`sim`)

Four decks, each holding a library track: its position advancing with the virtual clock at its tempo
while it plays, its grid giving its beat; the master deck; the mixer — each channel's fader, trim, EQ
and filter, the crossfader — from the controls the conductor sends; sync, which sets a deck's tempo to
the master's; the tempo buttons a ride presses, each a step; "load to deck *n*", which puts the
browser's selected row on a stopped deck and refuses a playing one as rekordbox would play it at once.
Its browser holds the playlists — *NYE Next* among them, fed by the simulated service — with a
selection the hands set. What is heard each instant is the decks that play, weighed by their channel's
fader and the crossfader: the measure of the "music" outcome.

## 4. The run

A night runs from its start to its end on a fixed step (5 ms virtual): the simulated rekordbox
advances, publishes its decks and browser, the conductor ticks, and every 500 ms the brain ticks. A
person's hands are a script of touches at given times, so Assist, the hand-back and the walk back are
exercised too. The library is real profiles — the night's own when one is given, else a seeded
synthetic library of grids, phrases, keys and energies — so a run is deterministic: one seed, one
timeline.

`cargo test -p zenj --test night` runs a twelve-hour night and asserts §1's outcomes; `zenj simulate`
runs one and writes its timeline. Against rekordbox the same harness runs in real time with the real
seams, and its timeline is compared with the simulated one.
