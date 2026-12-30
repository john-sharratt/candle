# ZenJ's night, simulated

A whole night — twelve hours of choosing, stocking, loading, mixing — run against a rekordbox made of
code, in virtual time, as one integration test: minutes of wall time for the night, the same code that
runs against the real rekordbox, and an outcome that can be compared with the real one's.

## 1. What it proves

The night's machinery end to end: the brain choosing each next track from the library by the energy
curve and the room, *NYE Next* stocked with it, the load scenario reaching its goals, the conductor
pressing "load" and confirming it, the transition planned from both tracks' grids and phrases and run
beat by beat through the virtual controller, the tempo ridden, the hand-back of the mixer, midnight's
track landing on the beat. What a night must never do, the judge (§5) refuses:

| Outcome | Held to |
|---|---|
| Music | something audible from the first track to the end, but for a gap of at most one beat; never too loud, never a murmur through the party, never a jump in level |
| Transitions | never more than two decks heard; two only in tempo and in phase, in the same time or half or double it; never both basslines up, never two clashing keys; each start on the outgoing's bar and phrase; no blend past 64 bars |
| Decks | never a track run out with nothing ready behind it; never a loop held for 64 bars; nothing after the set's end |
| The set | no track twice, nor the same song under another id; no artist again within three; the energy near the curve, stepping by moods and tempos; nothing peak-time before the doors; never rising through the wind-down. A night walking a ranking: along it, rising no more than 0.15 into a song of the wind-down, never more than 20 ranks the wrong way, its stages' tempo leaps cut in, never two in a row |
| The afternoon | R&B only, at the background's level, until the doors |
| Midnight | the midnight track's drop on midnight's beat |
| Faults | none said by ZenJ; Automix never taken over |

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
| **The services** (*NYE Next* stocked; Zen asked) | Spotify's API; Zen | the simulated playlist; the shortlist's best, as when Zen is late — or the real Zen (`SimZen`), its answer reaching the brain after the wall time it took, in virtual time |

**Loops become steps.** The conductor and the brain each keep their state in a struct and do one look
per `tick(now)`; the real loops call `tick` on their schedule (every 2 ms, every 500 ms) with the wall
clock's `now`, the simulation calls it with the virtual clock's. Effects that run beside the brain —
stocking, the load scenario — go through an `Effects` trait: the real one spawns them on the runtime,
the simulated one does each when the virtual clock reaches the time the real one takes.

**The brain does not cheat.** It is given only what it has live: the clock, the decks as the reader
publishes them every 20 ms, the browser, the library. Nothing it does is instant: stocking *NYE Next*
takes 2.5 s, the load scenario 6 s, a load 2 s to land on the deck.

## 3. The simulated rekordbox (`sim`)

Four decks, each holding a library track: its position advancing with the virtual clock at its tempo
while it plays, its grid giving its beat; the master deck; the mixer — each channel's fader, trim, EQ
and filter, the crossfader — from the controls the conductor sends; sync, which sets a deck's tempo to
the master's — in half or double time when that is nearer the deck's own, as an R&B track at 62 BPM
syncs to house at 124, that octave held while it stays synced however the master rides — and the master handed to the first playing deck when the master stops; the
tempo buttons a ride presses, each a step; "load to deck *n*", which puts the browser's selected row
on a stopped deck 2 s later and refuses a playing one as rekordbox would play it at once, and is
refused while a dialog is open. Its browser holds the playlists — *NYE Next* among them, fed by the
simulated service, and on a night walking a ranking the ranking's own with every ranked track — with a
selection the hands set. It has no stems, as rekordbox has none for a streamed track.

What is heard of each deck is its level: fader × its crossfader side (full to the middle) × its EQ,
the bands weighted as a mix's energy lies (low 0.5, mid 0.3, high 0.2, each at rest 1.0) × the filter's
openness. The master is the sum. A deck's bass is its low band's share alone.

## 4. The run

A night runs from its start to its stop on a fixed step (5 ms virtual): due effects run, due mishaps
befall, the simulated rekordbox advances and every 20 ms publishes its decks and browser, the judge
sees the moment, the conductor ticks, and every 500 ms the brain ticks. A person's hands are touches
through the conductor's touch ring: the night opens as a person opens it, the first track playing on
deck 1 at the hour's level, the fader touched there, the decks handed to ZenJ. The library is real
profiles — the night's own when one is given, else a seeded synthetic library of house and R&B (30%,
low in energy, in half time of house's tempos) with grids, phrases, keys and energies — so a run is
deterministic: one seed, one timeline.

**The ranking as a library** (`sim::ascent`). A night may walk the knowledge base's ranking
(`Setup::ranking`, `docs/zenj.md` §5.2): its library is then one analysed track per ranked mix
(`nye{rank}`), its tempo, key and energy from its card, and what a card does not know its stage's —
R&B and hip hop at 95 BPM, pop at 115, house 122, dance 126, trance 134 — its length and first beat
from the seed. A night given a live Zen (`Setup::zen`, a `SimZen` over the real client) asks it
every pick through the gateway, blocking the step for the call and delivering the answer after its
wall time; `Outcome::zen` holds each call — when, how long, the question, the answer.

**The afternoon.** From 14:00 until the doors at 20:00 the night is R&B at the ambience's level
(`ambience` in `zenj.yaml`: the tags, the level 0.4, until when). The brain's shortlist keeps to the
tags; each incoming comes in at the level of the hour it comes in at, so the blend that opens the party
brings it in at full while the afternoon's last track plays out under it.

The set ends at `end` (03:00): no next is chosen after it, and the last track rings out to its end
(`Command::Last`), the watchdog letting it.

## 5. The judge (`sim::judge`)

An independent listener on the master: it reads the simulated rekordbox each step, never ZenJ's state,
so what it finds is what a room would hear. The night is in one of four phases — **before the party**
(until the doors), **the party**, **the wind-down** (from 01:30), **the end** (from the set's end) — and
each failure carries its time and phase.

Each rule is a `Check` in a file of its own: `sound` (silence, too loud, too quiet, volume jump),
`tempo` (pitched off the track's own tempo, a tempo lurch), `herd` (more than two decks, trainwreck,
bass clash, key clash — a deck with its mids out is in no key), `idle` (ran out, unready, stuck
loop, a band of the EQ left turned on the deck alone on air for eight bars, after the end), `choices` (repeat, same
song, same artist, off the curve, mood swing, tempo leap, wrong way, early peak, wind-down rise; on a
night walking a ranking a ranked track is judged by its step along it, not by the curve), `blend` (off the
bar — or the loop the other goes round, when shorter — off the phrase, judged where it is first heard when
it was let in unheard, long blend), `midnight`, `ambience` (genre, over the background). A condition that
must last to be a fault — a silence of a beat, a trainwreck of a beat, two basslines for two bars — is
an `Episode`, told once from when it began with its length. Every fault ZenJ says, and Automix taken
over, is a failure too.

`Verdict::assert_clean` panics with every failure in time order — `HH:MM:SS.mmm [phase] rule: what` —
and the night tests print, under each, what ZenJ said in the half minute before it.

## 6. Mishaps (`sim::mishap`)

What goes wrong on a real night, befalling the simulated rekordbox at a given time: a load lost, a
dialog in the way, the tempo knocked, the fader pulled down, the deck on air stopped, the deck on air put at its track's end, sync turned off,
*NYE Next* gone, a track started by hand, Automix taken, a next that will not load, a next the service
never lists, Spotify giving no song for some minutes, rekordbox gone and opened again with its decks empty. Each is a test (`tests/mishaps.rs`): those ZenJ recovers from leave the night clean;
those no DJ can undo are caught by the rule that names them. The two nexts are given up for others
(`docs/zenj.md` §7.2–§7.3): the music never stops, and the only failures are the faults ZenJ said
while it recovered.

A night may also carry the streamed playlists rekordbox's browser shows (`Setup::playlists`) and what
the tools ask of the brain at given times (`Setup::asks`, each an `Asked`): the ask is made as a tool
makes it, and its answer is written in the night's log. And it may carry a person's hands on the FLX4
(`Setup::touches`, each a `Touched`): rekordbox acts on each and ZenJ observes it, as on the real one.
`tests/touch.rs` takes the decks by hand — a knob part way through a blend, a jog worked for minutes, a
deck faded out and left running, a track let run to its end — and ZenJ has them back when
`docs/zenj.md` §6.3 says, with nothing wrong heard from half a minute after.

`tests/person.rs` has a person play: a song of their own blended in, one the night's library does not
hold (`Mishap::Dragged`), one nothing names (`Mishap::Unnamed`), one cued and left; a blend finished or
turned back by hand; the music stopped by them and played again, or never; stopped by nobody at the
decks; a second deck started over the first; a fader or a trim
turned with ZenJ mixing on; the tempo, a loop, the EQ and the
crossfader left odd; rekordbox gone while they have the decks; and a touch every five seconds of a song
and both its blends. Every control ZenJ moves is kept with its time (`Outcome::moved`): while the decks
are theirs it presses nothing, and moves no knob but in the four beats it walks its own back.

`cargo test -p zenj --test night` runs the afternoon into the doors, an hour of the party, and New
Year's Eve from 14:00 to 03:20, each clean; `--test mishaps` runs the mishaps; `--test play_through`
plays a playlist through as listed (`docs/zenj.md` §5.4); `--test pinned` has a person name the next at
every moment of a choice, a load and a mix; `--test ascent` walks the ranking from
the doors past midnight and New Year's Eve from 14:00 to 03:20 on the ranking, each clean, and —
`-- --ignored`, with the gateway (`ZENJ_GATEWAY`) and ZenJ's key — the same nights with every pick
asked of the real Zen, each answer in the schema's form, a request kept; `--test measured` runs
the party on the ranking's songs as rekordbox measured them — their own grids, keys and phrases
(`docs/zenj.md` §5.2). A simulated night is run
by these tests alone, each holding its `Outcome`. **Not built:** a `zenj simulate` command that
writes a night's timeline, and the harness run in real time against rekordbox whose timeline is
compared with the simulated one.
