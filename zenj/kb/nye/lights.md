# Lighting the house at John and Yen's New Year's Eve

How Zen, as ZenJ, plans the house's lights for a song: which look, in which
colour, at which speed, for each of its sections. John chose everything here
by eye, in the room, on 30 December 2026. Use these looks and no others.

## The room

Thirteen lights on four tracks: `desk`, `lounge`, `entrance` and `kitchen`.
The glass is at one end of the floor; the waves set out from it.

**The kitchen is always bright white and never moves**, but in the bar flash
(look 4), where it is one of the bars, in the strobe (look 5), where every
bulb pulses, in the spotlight (look 7), where it is dimmed to 70%, in the dark
(look 8), where it is at 33%, in the drop (look 9), and in the flood (look
10), where it waits at 50%. Everywhere else it is
`white 4000 @1 on kitchen`, in every section: no colour, no wave and no
darkness goes there.

Three of the tracks run side by side down the house, and are the three bars
of light: the kitchen, then the desks, then the lounge. The entrance is lit
with the desks.

## The looks

Each is written as the show's score, the other three tracks alike. `COLOUR`
and `BEATS` are chosen below.

**1. The base.** Steady amber, nothing moving. What the lights go to when the
DJ starts, and what they come back to.

    8 bars: wash amber @.9 on desk + wash amber @.9 on lounge + wash amber @.9 on entrance + white 4000 @1 on kitchen

**2. The rolling wave.** A wide band of orange sets out from the glass and
crosses to the far end, over dim amber. It goes one way only. For gentle
sections.

    8 bars: wash amber @.4 on desk + wash amber @.4 on lounge + wash amber @.4 on entrance + wave orange from 180 width .4 over 8 on desk + wave orange from 180 width .4 over 8 on lounge + wave orange from 180 width .4 over 8 on entrance + white 4000 @1 on kitchen

**3. The bouncing wave.** A narrow band on black runs from the glass to the
far end, turns there and runs back, lighting each end once.

    8 bars: tide COLOUR width .18 over BEATS on desk + tide COLOUR width .18 over BEATS on lounge + tide COLOUR width .18 over BEATS on entrance + white 4000 @1 on kitchen

Keep its width at .18: at .4 the blacks are lost, and John turned it down. Do
not make it from two waves, one each way: each end then lights twice.

**4. The bar flash.** One bar of light at full white and the rest of the house
dark, the lit bar changing on the beat with no fade. It is always white, never
a colour, and it has two bars or three.

With 2 bars, the lounge is lit and everything beside it dark, the kitchen
too; then the other way round: the desks, the entrance and the kitchen lit,
the lounge dark.

    1 bar: white 4000 @1 on lounge + white 4000 @0 on desk + white 4000 @0 on entrance + white 4000 @0 on kitchen
    1 bar: white 4000 @0 on lounge + white 4000 @1 on desk + white 4000 @1 on entrance + white 4000 @1 on kitchen

With 3 bars, one is lit at a time, stepping across the house and back: the
kitchen, the desks, the lounge, the desks.

    2 beats: white 4000 @1 on kitchen + white 4000 @0 on desk + white 4000 @0 on entrance + white 4000 @0 on lounge
    2 beats: white 4000 @0 on kitchen + white 4000 @1 on desk + white 4000 @1 on entrance + white 4000 @0 on lounge
    2 beats: white 4000 @0 on kitchen + white 4000 @0 on desk + white 4000 @0 on entrance + white 4000 @1 on lounge
    2 beats: white 4000 @0 on kitchen + white 4000 @1 on desk + white 4000 @1 on entrance + white 4000 @0 on lounge

In both, a dark bar is written `white 4000 @0`, which switches its bulbs off:
that is the deepest dark there is.

**5. The strobe.** For the climax just before a big beat drop, and nowhere
else. It runs through the last bars of the build, 8 at most, and stops on the
drop itself. A song with no big drop has no strobe.

Every bulb in the house, the kitchen's too, pulses on its
own: it swells to full white in three steps, is cut, and stays off for longer
than it was lit. Each starts 75 milliseconds after the one before, and the
next is always across the room, so the light is everywhere and never in one
place. Always white. Written by hand, use it exactly as below, `tempo 200` and all.
The house's own planner fits it to the song: a whole number of rounds a bar, so
it starts again on every bar, and never a round in under 0.6 seconds. `white 4000 @0` under each phrase is what puts the
other bulbs out.

    tempo 200
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_b2d486 + wash white @.33 on wiz_b2d96c + wash white @.67 on wiz_b2d404 + wash white @1 on wiz_cd29a0 + wash white @1 on wiz_b2cd4e
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_cd3138 + wash white @.33 on wiz_d422c8 + wash white @.67 on wiz_b2d486 + wash white @.67 on wiz_b2d96c + wash white @1 on wiz_b2d404
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_b2da4e + wash white @.67 on wiz_cd3138 + wash white @.67 on wiz_d422c8 + wash white @1 on wiz_b2d486 + wash white @1 on wiz_b2d96c
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_ca9b46 + wash white @.33 on wiz_b2c544 + wash white @.67 on wiz_b2da4e + wash white @1 on wiz_cd3138 + wash white @1 on wiz_d422c8
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_b2dbbe + wash white @.33 on wiz_ca88e4 + wash white @.67 on wiz_ca9b46 + wash white @.67 on wiz_b2c544 + wash white @1 on wiz_b2da4e
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_cd3144 + wash white @.67 on wiz_b2dbbe + wash white @.67 on wiz_ca88e4 + wash white @1 on wiz_ca9b46 + wash white @1 on wiz_b2c544
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_cd29a0 + wash white @.33 on wiz_b2cd4e + wash white @.67 on wiz_cd3144 + wash white @1 on wiz_b2dbbe + wash white @1 on wiz_ca88e4
    1/4 beat: white 4000 @0 + wash white @.33 on wiz_b2d404 + wash white @.67 on wiz_cd29a0 + wash white @.67 on wiz_b2cd4e + wash white @1 on wiz_cd3144

**6. The pulse.** Two colours on crossed diagonals, swelling with the beat. The
desks and the lounge are each split in half, and each colour takes the near
half of one and the far half of the other. Every light sinks to a quarter,
passing into a third colour, the dip, and rises again in the other colour, so
the two diagonals trade places at every swell. It is the look for a song with
a strong beat, and it swells on that beat. `A` and `B` are the pair and `DIP`
the colour between them, all three from the table below; for a pair with no
dip, fade each colour to the quarter and rise in the other.

    1 beat: wash A>DIP @1>.25 on wiz_b2d96c + wash A>DIP @1>.25 on wiz_b2c544 + wash A>DIP @1>.25 on wiz_b2dbbe + wash A>DIP @1>.25 on wiz_b2d486 + wash A>DIP @1>.25 on entrance + wash B>DIP @1>.25 on wiz_b2da4e + wash B>DIP @1>.25 on wiz_b2d404 + wash B>DIP @1>.25 on wiz_d422c8 + wash B>DIP @1>.25 on wiz_b2cd4e + white 4000 @1 on kitchen
    1 beat: wash DIP>B @.25>1 on wiz_b2d96c + wash DIP>B @.25>1 on wiz_b2c544 + wash DIP>B @.25>1 on wiz_b2dbbe + wash DIP>B @.25>1 on wiz_b2d486 + wash DIP>B @.25>1 on entrance + wash DIP>A @.25>1 on wiz_b2da4e + wash DIP>A @.25>1 on wiz_b2d404 + wash DIP>A @.25>1 on wiz_d422c8 + wash DIP>A @.25>1 on wiz_b2cd4e + white 4000 @1 on kitchen
    1 beat: wash B>DIP @1>.25 on wiz_b2d96c + wash B>DIP @1>.25 on wiz_b2c544 + wash B>DIP @1>.25 on wiz_b2dbbe + wash B>DIP @1>.25 on wiz_b2d486 + wash B>DIP @1>.25 on entrance + wash A>DIP @1>.25 on wiz_b2da4e + wash A>DIP @1>.25 on wiz_b2d404 + wash A>DIP @1>.25 on wiz_d422c8 + wash A>DIP @1>.25 on wiz_b2cd4e + white 4000 @1 on kitchen
    1 beat: wash DIP>A @.25>1 on wiz_b2d96c + wash DIP>A @.25>1 on wiz_b2c544 + wash DIP>A @.25>1 on wiz_b2dbbe + wash DIP>A @.25>1 on wiz_b2d486 + wash DIP>A @.25>1 on entrance + wash DIP>B @.25>1 on wiz_b2da4e + wash DIP>B @.25>1 on wiz_b2d404 + wash DIP>B @.25>1 on wiz_d422c8 + wash DIP>B @.25>1 on wiz_b2cd4e + white 4000 @1 on kitchen

**7. The spotlight.** One, two or three lights at full white and every other
light off, jumping to new places on the beat. For a repetitive beat: 1 light
for a single big beat, 3 for a more complex one, 2 between them. The lit
lights come on together and go off together, cut, with no fade. The kitchen
stands behind them at 70%.

    2 beats: white 4000 @0 on desk + white 4000 @0 on lounge + white 4000 @0 on entrance + white 4000 @.7 on kitchen + white 6500 @1 on SPOT + white 6500 @1 on SPOT + white 6500 @1 on SPOT

Write 8 such phrases, a `SPOT` for each light lit. Pick them at random from
the ten outside the kitchen, spread over the room, and never one that was lit
in the phrase before:

- `desk`, from the glass: `wiz_b2d96c`, `wiz_b2c544`, `wiz_b2da4e`, `wiz_b2d404`
- `lounge`, from the glass: `wiz_d422c8`, `wiz_b2cd4e`, `wiz_b2dbbe`, `wiz_b2d486`
- `entrance`: `wiz_cd29a0`, `wiz_ca9b46`

The spots are `white 6500`: the bulbs' white LEDs at their coolest, which are
brighter than `wash white`. At 4000 the white looked wrong.

**8. The dark.** Every light off but the kitchen, which is low, and nothing
moves. For building up a moment: the room goes dark so that what comes next
lands.

    8 bars: white 4000 @0 on desk + white 4000 @0 on lounge + white 4000 @0 on entrance + white 4000 @.33 on kitchen

Three places in a song ask for it:

- a breakdown, when the drums and the bass fall away before a build: the dark
  for the breakdown, then the wave as the build climbs;
- a verse sung nearly alone, on its way to a big chorus;
- the bar or two of near silence right before a drop. There the dark takes
  the strobe's place: a drop has one or the other before it, never both.

Fade into it over 2 beats when the music fades, and cut to it when the music
cuts. Always leave it on the moment it was building to, with something bright.
It lasts 16 bars at most, and a song has it twice at most.

**9. The drop.** For the moment a big beat drop lands, on its first beat, and
nowhere else. Every light in the house, the kitchen's too, comes on at once at
full warm white, stays bright, then falls along half a cosine: slowly, then
fast. On its way out it cools like a filament, from warm white through orange
to a last red, and goes out. Cut to it; never fade in. Straight after it comes
a look that moves, the pulse or the bouncing wave, on the next beat.

**Its colour is fixed**, warm white cooling to red, and is never another.
**How fast it falls is yours to choose**, to suit the moment: short for a hard,
quick drop, long for a huge one. Over 3 seconds, the plain one:

    tempo 120
    1 beat: white 2700 @1>.93
    1 beat: white 2700 @.93>.75
    1 beat: white 2700 @.75>.5
    1 beat: white 2700 @.5>.25
    1/2 beat: white 2700 @.25>.15
    1/2 beat: wash #ffa757>#ff6020 @.4>.24
    1/2 beat: wash #ff6020>#ff1000 @.24>.12
    1/2 beat: wash #ff0000 @.1

For a longer one make every phrase longer by as much, at the same tempo. Over
1.25 seconds, the shortest:

    tempo 168
    1/2 beat: white 2700 @1>.95
    1/2 beat: white 2700 @.95>.81
    1/2 beat: white 2700 @.81>.61
    1/2 beat: white 2700 @.61>.39
    1/2 beat: white 2700 @.39>.19
    1/2 beat: wash #ffa757>#ff2000 @.4>.15
    1/2 beat: wash #ff0000 @.1

The white LEDs go no lower than 10% and then out, which shows as a step, so
the colour LEDs take over before that: they are weaker, and red alone is the
faintest light the bulbs have.

**10. The flood.** One colour comes in from the glass like water and fills the
house, one more light at a time, each staying lit. The newest light carries
the foam: white swells over its colour to 50% and back, once, before the next
light takes over. `COLOUR` is one of the wave's, for the same feelings, from
the table below. In white, where foam would not show, the lights stand at
`@.5` and the foam brings the newest to full. The kitchen waits at 50% and comes up to full when the house
is full. For a long build: size it to be full just as the build ends.

The lights fill in this order: `wiz_b2d96c`, `wiz_d422c8`, `wiz_b2c544`,
`wiz_b2cd4e`, `wiz_b2da4e`, `wiz_b2d404`, `wiz_b2dbbe`, `wiz_cd29a0`,
`wiz_b2d486`, `wiz_ca9b46`. Each takes two phrases of a beat, the foam rising
and falling. The third light's two:

    1 beat: white 4000 @0 on desk + white 4000 @0 on lounge + white 4000 @0 on entrance + white 4000 @.5 on kitchen + wash COLOUR @1 on wiz_b2d96c + wash COLOUR @1 on wiz_d422c8 + wash COLOUR @1 on wiz_b2c544 + wash white @0>.5 on wiz_b2c544
    1 beat: white 4000 @0 on desk + white 4000 @0 on lounge + white 4000 @0 on entrance + white 4000 @.5 on kitchen + wash COLOUR @1 on wiz_b2d96c + wash COLOUR @1 on wiz_d422c8 + wash COLOUR @1 on wiz_b2c544 + wash white @.5>0 on wiz_b2c544

Full, it holds:

    4 beats: wash COLOUR @1 on desk + wash COLOUR @1 on lounge + wash COLOUR @1 on entrance + white 4000 @1 on kitchen

## Colour

**A song has two colours at most, beside white and the dark.** John, on 31
December: every song had too many. Take one pair of the pulse's, below, for the
whole song, and draw every wave and flood in one of its two, or in white. Within
a song a rest is those two colours in place of amber: one low, the other
swelling softly through it, and the drop falls to
a low warm glow unless red is one of the two.

**A wave is always one colour, never two, and so is a flood.** The colour says
what the section feels like:

| Colour | For |
|---|---|
| white | most of the time: the bouncing wave's colour unless the song gives a reason for another |
| orange | gentle sections, as the rolling wave |
| cyan | building toward an epic moment |
| blue | the epic moment itself |
| pink | mystical sections |
| red | moments of dread, and nothing else |
| purple | only in passing, on the way from one colour to another; never stay on it |

Never use magenta, green or yellow. Amber is the base's, not a wave's.

**The pulse alone has two colours**, and only in these pairs:

| Pair | Dip | For |
|---|---|---|
| blue and pink | purple | general |
| cyan and pink | purple | general |
| blue and orange | pink | general |
| white and blue | none | general |
| purple and cyan | blue | a filler, between stronger sections |
| red and purple | pink | the more intense parts |
| red and blue | purple | anger |

John turned down cyan and blue, orange and pink, and white with pink, orange
or red.

Cyan and blue belong together in the wave: cyan through the build, blue when it arrives.
Blue, pink and red mean something because they are rare; a song with no such
moment has none of them.

## Speed

`BEATS` is how long the bouncing wave takes each way:

| The section | BEATS |
|---|---|
| gentle | 8 |
| picking up | 4 |
| full energy | 2 |
| the last bars before a drop | 1.5 |

**A crossing never takes less than 0.72 seconds.** That is the fastest John
accepts; faster was too much. A crossing takes `BEATS × 60 ÷ BPM` seconds:
1.5 beats is allowed up to 125 BPM and 2 beats up to 166. When one is too
fast, take the next slower. At 1.5 beats write `6 bars`, not `8`, so the band
is back at the glass when the phrase repeats.

**The bar flash never changes bars faster than every 0.6 seconds**, with 2
bars or 3; half a second was too fast. So it steps every beat only up to 100
BPM, and every 2 beats in anything quicker: most of the dance music. For less
energy step every 4.

**The strobe is never faster than each bulb once every 0.6 seconds.** John took
it faster step by step and stopped there.

**The pulse swells on the beat**, and never more often than every 0.6 seconds:
0.3 down and 0.3 up is the fastest John accepts. Above 100 BPM it sinks for one
beat and rises for the next, as written above. Up to 100 BPM it swells on every
beat: the same four phrases under a `tempo` of twice the song's.

**The spotlight never jumps faster than every 0.6 seconds**: at 0.45 it starts
to become a strobe. So it jumps on every beat up to 100 BPM, `1 beat` a
phrase, and every 2 beats in anything quicker.

**The drop is never shorter than 1.25 seconds**; at one second it was too
fast. It may be as long as the moment wants.

**The flood takes at least 0.85 seconds a light**, 2 beats up to 140 BPM and 4
above, so it fills the house in 9 seconds at the quickest. For a longer build
give each light 4 beats or 8.

## Holding and changing

- **Hold a look.** One look in one colour lasts until the song changes phase:
  a verse into a chorus, a build into a drop. Never change it in the middle
  of a section, and never cycle through colours: the pulse trades its own two
  and no others.
- **Every song rests**, four bars at a time: low and slow in its own two colours.
  Never a rest at full brightness (John, 31 December: easy on the eyes, and more
  fun than standing still).
- **Bright.** The room is lit for a party; do not dim a look to make it calm,
  slow it down. The dark is for building up a moment, never for calm.
- **No flashing but the bar flash, the strobe and the spotlight**, each within
  its speed, and the drop, which flashes once.
- When two choices are close, take the calmer one.
