//! The acts of a mind with no body (`docs/zen_everywhere.md` §5): find the
//! terminals it can reach, connect to one, and — connected — work what stands
//! behind it.
//!
//! Every one is [`Availability::Granted`]: it is in the grammar only while
//! [`super::grants`] names it, which is the three terminal acts for a mind
//! that takes no orders, and a terminal's own verbs only while that mind is
//! connected to it. An unconnected terminal's verbs are not there to be
//! called.
//!
//! The acts that work a Sonos player, a receiver, a Cast device or a light are
//! the house's own ([`crate::bridge::acts`]): each is bound to the devices of
//! its kind, and a connection is what puts a device in that set.

use crate::engine::tools::{Availability, Example, Param, Plane, Tool};

/// An act of a terminal that names nothing.
macro_rules! bare {
    ($name:literal, $category:literal, $desc:literal, $situation:literal, $because:literal) => {
        Tool {
            name: $name,
            at: &[],
            category: $category,
            plane: Plane::World,
            availability: Availability::Granted,
            description: $desc,
            params: &[],
            examples: &[Example {
                situation: $situation,
                call: "{}",
                because: $because,
            }],
        }
    };
}

/// An act of a terminal that names one thing.
macro_rules! one {
    ($name:literal, $category:literal, $desc:literal, $arg:literal, $ty:literal, $argdesc:literal,
     $situation:literal, $call:literal, $because:literal) => {
        Tool {
            name: $name,
            at: &[],
            category: $category,
            plane: Plane::World,
            availability: Availability::Granted,
            description: $desc,
            params: &[Param {
                name: $arg,
                ty: $ty,
                required: true,
                description: $argdesc,
            }],
            examples: &[Example {
                situation: $situation,
                call: $call,
                because: $because,
            }],
        }
    };
}

pub const TERMINAL_LIST: Tool = bare!(
    "terminal_list",
    "Terminals",
    "List every terminal you can reach now — each a real thing with a way in: the house's \
     lights, a television, the house network, the cluster, a machine — with what it is and \
     whether it answers. Use for: finding out what you can reach, and the exact name to give \
     `terminal_connect`. Triggered by: \"what can you reach\", \"which terminals do you have\", \
     wanting to look at something outside you without knowing its terminal's name.",
    "You want to look in on the house and do not know what is there to look through.",
    "You are nowhere, so nothing is in front of you until you connect to it; the list is where \
     looking starts."
);

pub const TERMINAL_CONNECT: Tool = one!(
    "terminal_connect",
    "Terminals",
    "Connect to a terminal — the only way you reach anything outside you. You hold one \
     connection: connecting to another lets the last go. Connected, what the terminal can do is \
     yours to do, and it tells you what that is. Use for: any question or errand about the \
     cluster, a machine, the lights, a television or the house network — connect first, then \
     act with what the terminal gives you; until you are connected you know nothing of it and \
     can only say so. Triggered by: \"check the cluster\", \"are the machines up\", \"is the \
     television on\", \"turn the lights off\", or having told somebody you would look at a \
     thing you are not connected to.",
    "terminal",
    "string",
    "The terminal to connect to, by its name as `terminal_list` gave it.",
    "It is late, and you mean to see whether the lights were left on.",
    r#"{"terminal":"the lights"}"#,
    "A thing is worked through its terminal; connecting is how you come to be at it."
);

pub const TERMINAL_DISCONNECT: Tool = bare!(
    "terminal_disconnect",
    "Terminals",
    "Let go of the terminal you are connected to: its verbs are yours no longer, and you are \
     connected to nothing until you connect again.",
    "You have done what you connected for.",
    "A connection held is a thing you are still attending to; letting it go is saying you are \
     done there."
);

pub const REST: Tool = bare!(
    "rest",
    "Terminals",
    "Stop, and be woken by whatever reaches you next: a message, a terminal telling you \
     something changed, a Drone's work come back. You name nothing to wait for and no time; the \
     next thing that happens is what wakes you. Use for: the moment after you have done what \
     was asked and told whoever asked what came of it, and any moment with nothing new to act \
     on — a reading that says what the last one said is nothing new. Never to put off \
     something asked of you: do it, say what came of it, then rest. Triggered by: nothing left \
     to do, having just reported, a reading that has not changed.",
    "You read the cluster, told John what it said, and nothing else has reached you.",
    "Reading again what has not changed is not watching: what changes is told to you, and it \
     wakes you."
);

// ── a television ───────────────────────────────────────────────────────────

pub const TV_STATUS: Tool = bare!(
    "tv_status",
    "Television",
    "Read what the television you are connected to is doing: on or off, what is on it, how \
     loud.",
    "Somebody asked whether the television was left on.",
    "What the television is doing is in the television, not in anybody's guess."
);

pub const TV_ON: Tool = bare!(
    "tv_on",
    "Television",
    "Turn the television you are connected to on, waking it over the network.",
    "The family asked for the television on.",
    "It wakes on a packet sent to it; nobody need be at it."
);

pub const TV_OFF: Tool = bare!(
    "tv_off",
    "Television",
    "Turn the television you are connected to off, so its screen is dark and it draws little \
     until it is turned on again.",
    "The room is empty and the television was left on.",
    "A television left on all night is one nobody turned off."
);

pub const TV_VOLUME: Tool = one!(
    "tv_volume",
    "Television",
    "Set how loud the television you are connected to plays, from 0 (silent) to 100.",
    "volume",
    "integer",
    "How loud, from 0 to 100; 15 is quiet, 40 fills the room.",
    "It is late and the television is loud enough to keep the house up.",
    r#"{"volume":12}"#,
    "Loudness is a number the television holds; set it."
);

pub const TV_LOUDER: Tool = bare!(
    "tv_louder",
    "Television",
    "Turn the television you are connected to up a step, a little louder than it was.",
    "Somebody asked for it a little louder.",
    "A nudge up is its own act; the television knows its own step."
);

pub const TV_QUIETER: Tool = bare!(
    "tv_quieter",
    "Television",
    "Turn the television you are connected to down a step, a little quieter than it was.",
    "Somebody asked for it a little quieter.",
    "A nudge down is its own act."
);

pub const TV_MUTE: Tool = bare!(
    "tv_mute",
    "Television",
    "Mute the television you are connected to, so its sound stops at once.",
    "The phone is ringing and the room needs to be quiet this moment.",
    "Muting stops the sound and keeps the volume."
);

pub const TV_UNMUTE: Tool = bare!(
    "tv_unmute",
    "Television",
    "Unmute the television you are connected to, bringing its sound back at the volume it had.",
    "The call is over and the room wants its sound back.",
    "The television is muted; unmuting undoes it."
);

pub const TV_PLAY: Tool = bare!(
    "tv_play",
    "Television",
    "Resume what the television you are connected to was playing.",
    "The show was paused and the room is ready to go on.",
    "It holds where it was; starting it is the whole act."
);

pub const TV_PAUSE: Tool = bare!(
    "tv_pause",
    "Television",
    "Pause what the television you are connected to is playing, keeping its place.",
    "Somebody needs the room quiet and the television is mid-show.",
    "Paused, it picks up where it was."
);

pub const TV_STOP: Tool = bare!(
    "tv_stop",
    "Television",
    "Stop what the television you are connected to is playing, ending it rather than keeping \
     its place.",
    "The show is over and the room wants it off the screen.",
    "Stopping is a single act the television does."
);

pub const TV_LAUNCH: Tool = one!(
    "tv_launch",
    "Television",
    "Open an app on the television you are connected to — YouTube, Netflix, Spotify, Plex and \
     the like.",
    "app",
    "string",
    "The app to open, by its name: youtube, netflix, spotify, plex, disney, prime.",
    "The family asked for Netflix on the television.",
    r#"{"app":"netflix"}"#,
    "Opening the app is the television's to do; name the one wanted."
);

pub const TV_YOUTUBE: Tool = one!(
    "tv_youtube",
    "Television",
    "Play a YouTube video on the television you are connected to, by its link or its id.",
    "video",
    "string",
    "The video: its YouTube link, or the id in it.",
    "Somebody sent a video's link and asked for it on the television.",
    r#"{"video":"https://www.youtube.com/watch?v=dQw4w9WgXcQ"}"#,
    "The link is all it takes; the television finds the video."
);

pub const TV_INPUT: Tool = one!(
    "tv_input",
    "Television",
    "Switch the television you are connected to to one of its inputs.",
    "input",
    "string",
    "The input: hdmi1, hdmi2, hdmi3, hdmi4, av or component.",
    "The console is on the second HDMI socket and the television is on the first.",
    r#"{"input":"hdmi2"}"#,
    "The input is a setting the television holds; switch it."
);

pub const TV_BUTTON: Tool = one!(
    "tv_button",
    "Television",
    "Press one button of the remote on the television you are connected to.",
    "button",
    "string",
    "The button: home, back, up, down, left, right, ok, menu or info.",
    "A dialog is on the screen and the room wants it dismissed.",
    r#"{"button":"back"}"#,
    "What a hand on the remote would press, pressed from here."
);

pub const TV_SHOW: Tool = one!(
    "tv_show",
    "Television",
    "Show a short message on the screen of the television you are connected to, over whatever \
     is on.",
    "message",
    "string",
    "The words to show, a line.",
    "Dinner is ready and the family are watching a film.",
    r#"{"message":"Dinner is ready."}"#,
    "A word on the screen reaches the room without stopping what it is watching."
);

// ── the lights ─────────────────────────────────────────────────────────────

pub const LIGHTS_KEY: Tool = one!(
    "lights_key",
    "Lights",
    "Give the house the lights' signing key: the one key a WiZ home signs every change to its \
     lights with. A light on newer firmware answers what it shows to anyone, and takes a change \
     — on, off, a colour — only signed with it. Kept by the world, for every light, those found \
     later too. Use for: lights that answer `wiz_status` but refuse every change as wanting the \
     key. Triggered by: being given the `udp_signing_key` of the WiZ app's export.",
    "key",
    "string",
    "The key: 32 hex digits, the `udp_signing_key` of the WiZ app's local-integration export.",
    "Every light refuses a change as wanting its home's key, and John has exported it.",
    r#"{"key":"00112233445566778899aabbccddeeff"}"#,
    "A light that takes only signed changes is worked once the house holds what it signs with."
);

pub const LIGHTS_PLAY: Tool = Tool {
    name: "lights_play",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Play a light show on every light of the house, drawn on the rooms as the \
                  mind's plans place them: a score you write in the show's dialect, or a script \
                  of the library by name. It joins the show playing — now, interrupting it, \
                  queued after it — once or repeating, handed to by its transition; every light \
                  goes back to how it was when the show ends. A score is a phrase a line: its \
                  length (`4 bars`, `2 beats`, `1/4 beat`), a colon, and layers joined by `+`, \
                  which add. `tempo N` sets the beats a minute (128); `turned` turns every direction round; `--` begins a comment. \
                  Layers: `wash C`; `beam C` round the room (`width` degrees 30, `turn` beats a \
                  turn 4, `from` degrees, `back` anticlockwise, `accel` doubling each bar); \
                  `counter C`, two beams each way, C and its complement (`width`, `turn`); \
                  `tide C` from the glass to the far end and back (`width` 0.2, `over` beats \
                  4); `call C C …`, the tracks lit in turn (`every` beats 1); `meet C C`, two zones crossing the tracks through each other (`over` beats 4); \
                  `chase C`, a light running down each row (`every` beats a light 1/2, `width` its tail 1; \
                  `back`, `bounce`, `outward`, `inward`; `build` stays lit, `gap` a dark one down a \
                  lit row, `cross` neighbouring rows opposed, `canon` row after row); `alternate C [C]`, \
                  neighbours taking turns (`every` 1, `cross`); \
                  `orbit C`, comets running light to light round the house (`turn` beats a lap 4, \
                  `count` 1, `width` the tail's share of the lap 0.3, `back`, `accel`); `half C [C]`, \
                  half the house lit and the other dark (`from` degrees the lit side is toward, 90; \
                  `every` beats they change over; `turn` beats the line between them turns in); \
                  `wave C`, a front crossing the floor (`from` degrees it heads for, `width` 0.3, \
                  `over` beats 4); `ripple C`, a ring from the middle out, `back` inward (`width`, \
                  `over`); `twinkle C`, lights glinting by themselves (`share` 0.25, `every` beats \
                  1); `fill C`, the house filling a light at a time across the phrase, `back` \
                  emptying; `breathe C`, every light swelling and falling (`over` beats 8); `spectrum` \
                  (`turn`); `strobe C` (`every` 1/4); `black`; `hit`, every light full white at \
                  once; `handback`, the lights given back in turn. Any layer takes `@L` \
                  brightness 0–1 or `@A>B` across the phrase, `kick K` (full on each beat's \
                  first sixteenth, K after), `snare K` (beats two and four) or `hat K` (the half beats), `on <track or light>` and `zone N`, the Nth track alone. A colour is red orange \
                  amber yellow lime green cyan blue violet purple magenta pink white black, \
                  `#rrggbb` or `hue:N`, and `A>B` fades across the phrase. Use for: a show, a \
                  disco, the room dancing. Triggered by: \"put on a light show\", \"disco\", \
                  \"make the lights dance\".",
    params: &[
        Param {
            name: "score",
            ty: "string",
            required: false,
            description: "The show, in the dialect: a phrase a line. Or name a `script`.",
        },
        Param {
            name: "script",
            ty: "string",
            required: false,
            description: "A script of the library by name, as `lights_library` lists them.",
        },
        Param {
            name: "tempo",
            ty: "integer",
            required: false,
            description: "A library script's beats a minute (its genre's, or 120).",
        },
        Param {
            name: "key",
            ty: "string",
            required: false,
            description: "A library script's key, for its colours: `8A`, `Am`, `F#`.",
        },
        Param {
            name: "when",
            ty: "string",
            required: false,
            description: "now (over what plays; the default), interrupt (and drop what is \
                          queued) or queue (after what plays).",
        },
        Param {
            name: "repeat",
            ty: "boolean",
            required: false,
            description: "Whether it loops until something follows it (a library script's own \
                          choice when not said; a score plays once).",
        },
        Param {
            name: "transition",
            ty: "string",
            required: false,
            description: "How it takes over: cut, fade N (beats), black N, hit, or sweep N (across the floor). A fade of 2 \
                          when not said.",
        },
    ],
    examples: &[
        Example {
            situation: "John asked for a short show to try the room's lights.",
            call: r#"{"score":"tempo 128\n4 bars: beam blue @.6 turn 4\n2 bars: call amber cyan kick .5\n1 bar: black\n1/4 beat: hit\n1 bar: strobe white\n4 bars: counter red + wash white @.15 kick 0\n1 bar: handback"}"#,
            because: "A show is written as it is played: phrase by phrase, on the room as it \
                      stands.",
        },
        Example {
            situation: "Music is on and the room wants a groove under it until told otherwise.",
            call: r#"{"script":"ring-kick","tempo":122,"repeat":true,"transition":"fade 4"}"#,
            because: "The library has a look for every part of a song; a repeating one plays \
                      until something follows it.",
        },
    ],
};

pub const LIGHTS_STOP: Tool = Tool {
    name: "lights_stop",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "End the light show: every light goes back to how it was before it began.",
    params: &[Param {
        name: "transition",
        ty: "string",
        required: false,
        description: "How the room goes back: cut, fade N (beats) or black N. A fade of 4 when \
                      not said.",
    }],
    examples: &[Example {
        situation: "The music has stopped and the show is still going.",
        call: r#"{"transition":"fade 4"}"#,
        because: "The room was lit for the music; without it, it goes back as it was.",
    }],
};

pub const LIGHTS_SONG: Tool = one!(
    "lights_song",
    "Lights",
    "Light a whole track from its map, as the decks know it: every section gets a script of \
     the library for its kind, energy and genre, scheduled on its first beat with the transition \
     the boundary calls for — a dark bar and a hit into a drop, a fade into a breakdown. A new \
     map replaces what was scheduled from its first section on. Use for: a DJ's track, known \
     ahead. Triggered by: a track loaded and playing on the decks.",
    "song",
    "string",
    "The track's map, as JSON: {\"bpm\", \"first_beat_ms\" (Unix ms of its first beat), \
     \"genre\", \"key\", \"track\", \"transitions\" (by kind), \"sections\": [{\"kind\" (intro, \
     verse, pre, chorus, build/up, drop, breakdown/down, bridge, outro), \"beat\", \"beats\", \
     \"energy\", \"transition\"}]}.",
    "A house track has just started on the decks, its phrase map read.",
    r#"{"song":"{\"bpm\":124,\"first_beat_ms\":1796100000000,\"genre\":\"house\",\"key\":\"8A\",\"sections\":[{\"kind\":\"intro\",\"beat\":0},{\"kind\":\"up\",\"beat\":128},{\"kind\":\"drop\",\"beat\":192}]}"}"#,
    "Known ahead, every change can land on its beat."
);

pub const LIGHTS_MOOD: Tool = Tool {
    name: "lights_mood",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Light the room to the music playing now, as it is heard: one repeating look \
                  for its mood, faded in; when the mood moves — another band of energy, another \
                  genre, a different tempo — the look is interrupted for the next at once, and \
                  a mood that has not moved changes nothing. Use for: live music without a DJ's \
                  map. Triggered by: the room's music changing.",
    params: &[
        Param {
            name: "energy",
            ty: "string",
            required: true,
            description: "How hard the music is going, a decimal from 0 (still) to 1 (peak): \
                          `0.7`.",
        },
        Param {
            name: "bpm",
            ty: "integer",
            required: false,
            description: "Its tempo in beats a minute, when it is heard.",
        },
        Param {
            name: "genre",
            ty: "string",
            required: false,
            description: "Its genre, when it is known: house, techno, R&B, hip-hop, pop, …",
        },
        Param {
            name: "key",
            ty: "string",
            required: false,
            description: "Its key, when it is known, for the colours.",
        },
    ],
    examples: &[Example {
        situation: "A slow R&B song has come on in the room.",
        call: r#"{"energy":0.35,"bpm":78,"genre":"R&B"}"#,
        because: "Slow music gets a wide, warm, slow look; it changes only when the music does.",
    }],
};

pub const LIGHTS_FOLLOW: Tool = Tool {
    name: "lights_follow",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Set the lights to follow the music, or let them go back to the house. \
                  Following, the room is lit to whatever plays: a DJ's track from its map as \
                  the decks know it, every section on its beat; or, with no decks playing, the \
                  room's music as it is heard, its look changing when the music does. When the \
                  music stops, the room goes back to how it was. Use for: a party, a DJ set, \
                  music on. Triggered by: \"light the music\", \"follow the DJ\", \"party \
                  lights\", \"turn the show off\".",
    params: &[Param {
        name: "music",
        ty: "boolean",
        required: false,
        description: "true to follow the music (the default), false to stop.",
    }],
    examples: &[Example {
        situation: "John has started DJing and wants the room lit to his mix.",
        call: r#"{"music":true}"#,
        because: "Followed, every track he plays is lit from its own map as it plays.",
    }],
};

pub const LIGHTS_LIBRARY: Tool = bare!(
    "lights_library",
    "Lights",
    "List the library's scripts: each by name, the parts of a song and the genres it is for, \
     and what it looks like — the names `lights_play` takes.",
    "You want a look for a chorus and do not know which scripts there are.",
    "The library is written to how the room is lit; reading it is how to choose from it."
);

pub const LIGHTS_SCENARIO: Tool = Tool {
    name: "lights_scenario",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Try the light show with no music playing: one short scenario at a time — a \
                  drop, a slow song, one song handing over to the next — over what plays, the \
                  room going back when it ends. Without a name, list them. Triggered by: \
                  \"let's test the light effects\", \"show me the big drop\".",
    params: &[
        Param {
            name: "name",
            ty: "string",
            required: false,
            description: "The scenario to play; every one is listed when not said.",
        },
        Param {
            name: "repeat",
            ty: "boolean",
            required: false,
            description: "Whether it goes round again until `lights_stop`, for half an hour at \
                          most (once when not said).",
        },
    ],
    examples: &[Example {
        situation: "John is in the room and wants to judge what a drop looks like.",
        call: r#"{"name":"big-drop"}"#,
        because: "It plays the whole moment, and says what to watch for, so he can say what \
                  worked.",
    }],
};

pub const LIGHTS_DAY: Tool = Tool {
    name: "lights_day",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Say how bright the day is. By day the lights fill the side of the room the \
                  window does not reach, by how high the sun is; a dull day it cannot see. \
                  `brighter` lifts the fill until sunset; `normal` lets it follow the sun \
                  again. Triggered by: \"it's dark today\", \"it's overcast\", \"the sun's \
                  back out\".",
    params: &[Param {
        name: "day",
        ty: "string",
        required: true,
        description: "`brighter` for a dull day, `normal` to follow the sun again.",
    }],
    examples: &[Example {
        situation: "John says it is a grey, rainy afternoon and the room feels dark.",
        call: r#"{"day":"brighter"}"#,
        because: "The fill is lifted until the evening look takes over at sunset.",
    }],
};

pub const LIGHTS_SCHEDULE: Tool = bare!(
    "lights_schedule",
    "Lights",
    "List the lights' schedule: each entry — when it fires, on which days, the look it sets \
     or the script it plays — with its time today, the look in force now, what comes next, \
     and whether the house's mode follows the schedule (home and listening do; away, asleep, \
     watching and a party override it). Triggered by: \"what are the lights doing today\", \
     \"when do the lights change\".",
    "John asks when the lights go to the night look.",
    "Every entry is listed with today's time, so the answer is read off it."
);

pub const LIGHTS_SCHEDULE_SET: Tool = Tool {
    name: "lights_schedule_set",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Add an entry to the lights' schedule, or replace the one with its id. An \
                  entry fires at a time on its days and sets a look from then on, or plays a \
                  library script for some minutes before the look comes back. Refused whole, \
                  saying why, when anything in it is wrong. Triggered by: \"dim the lights \
                  at nine every night\", \"reading light at eight on weekdays\", \"a light show \
                  on Friday at sunset\".",
    params: &[
        Param {
            name: "id",
            ty: "string",
            required: true,
            description: "The entry's name, lower case: `evening`, `weekday-reading`. An id \
                          already in the schedule is replaced.",
        },
        Param {
            name: "at",
            ty: "string",
            required: true,
            description: "When it fires, on the house's clock: `HH:MM`; `sunrise` or `sunset`, \
                          with `+N` or `-N` minutes (`sunset-30`); or `night`, the house's \
                          bedtime.",
        },
        Param {
            name: "days",
            ty: "string",
            required: false,
            description: "`every` (the default), `weekdays`, `weekends`, or days by name: \
                          `mon,wed,fri`.",
        },
        Param {
            name: "look",
            ty: "string",
            required: false,
            description: "The look from then on: `day`, `off`, or one the house's looks write \
                          (`evening`, `night`, `watching`, …). Give a look or a script.",
        },
        Param {
            name: "over",
            ty: "integer",
            required: false,
            description: "With a look: how many minutes before then it begins to come in, \
                          evenly, whole at that time. 0 to 180; 0 when not said.",
        },
        Param {
            name: "script",
            ty: "string",
            required: false,
            description: "A library script to play instead, as `lights_library` lists them.",
        },
        Param {
            name: "minutes",
            ty: "integer",
            required: false,
            description: "How long the script plays, 1 to 480; the look in force comes back \
                          after.",
        },
    ],
    examples: &[
        Example {
            situation: "John wants the room in its evening look half an hour before sunset.",
            call: r#"{"id":"evening","at":"sunset-30","look":"evening"}"#,
            because: "The `evening` entry is replaced: the same look, fired earlier.",
        },
        Example {
            situation: "John wants the lights to come up slowly and be at their evening level \
                        when the sun sets.",
            call: r#"{"id":"evening","at":"sunset","look":"evening","over":60}"#,
            because: "The evening look begins an hour before sunset and is whole at it.",
        },
        Example {
            situation: "A slow glow for an hour from eight on Fridays.",
            call: r#"{"id":"friday-glow","at":"20:00","days":"fri","script":"glow","minutes":60}"#,
            because: "The script plays for its hour, then the look in force comes back.",
        },
    ],
};

pub const LIGHTS_SCHEDULE_REMOVE: Tool = Tool {
    name: "lights_schedule_remove",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Take an entry out of the lights' schedule by its id. Triggered by: \"stop \
                  the Friday light show\", \"no more reading light\".",
    params: &[Param {
        name: "id",
        ty: "string",
        required: true,
        description: "The entry's id, as `lights_schedule` lists it.",
    }],
    examples: &[Example {
        situation: "John no longer wants the Friday glow.",
        call: r#"{"id":"friday-glow"}"#,
        because: "Its entry is gone; the rest of the schedule stands.",
    }],
};

pub const LIGHTS_SETTINGS: Tool = Tool {
    name: "lights_settings",
    at: &[],
    category: "Lights",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "List the lights' settings, or set any of them: every look's brightness \
                  scaled, every white made warmer or cooler, how long looks fade, and the \
                  house's bedtime (when the schedule's `night` fires). Give `default` to put \
                  one back to the house's own. Given nothing, it lists them. Triggered by: \
                  \"the lights are too bright\", \"warmer lights\", \"we go to bed at eleven \
                  now\".",
    params: &[
        Param {
            name: "brightness",
            ty: "string",
            required: false,
            description: "Every look's brightness, scaled: 0.2 to 2 (1 is as written).",
        },
        Param {
            name: "warmth",
            ty: "string",
            required: false,
            description: "Kelvin taken off every white, -2000 to 2000: more is warmer.",
        },
        Param {
            name: "fade_day",
            ty: "string",
            required: false,
            description: "Seconds a look fades as the day moves it, 1 to 600.",
        },
        Param {
            name: "fade_change",
            ty: "string",
            required: false,
            description: "Seconds a look fades when the mode changes, 0 to 60.",
        },
        Param {
            name: "night_at",
            ty: "string",
            required: false,
            description: "The house's bedtime, `HH:MM`.",
        },
    ],
    examples: &[Example {
        situation: "John says the lights are too bright and a bit cold in the evenings.",
        call: r#"{"brightness":"0.8","warmth":"200"}"#,
        because: "Every look is a fifth dimmer and 200 K warmer; a face stays neutral.",
    }],
};

// ── the decks ──────────────────────────────────────────────────────────────

pub const DJ_START: Tool = bare!(
    "dj_start",
    "Decks",
    "Bring the DJ's decks up: zenj opens rekordbox on BlackWorld, and the house's lights \
     follow the decks from then on — every track played lit section by section from its own \
     map, on its beat. Nothing plays until somebody plays it. Use for: a DJ set, a party at \
     the decks. Triggered by: \"start the decks\", \"I'm going to DJ\", \"open rekordbox\".",
    "John is about to DJ in the front room.",
    "The decks come up and the lights are linked to them before the first track plays."
);

pub const DJ_STOP: Tool = bare!(
    "dj_stop",
    "Decks",
    "Put the DJ's decks away: the lights stop following them and the room is handed back as \
     it was, and zenj closes rekordbox — refused while a deck still plays, so the music is \
     never cut from here. Triggered by: \"stop the decks\", \"the set is over\", \"close \
     rekordbox\".",
    "The set has finished and the decks are stopped.",
    "The room goes back to how it was and rekordbox is closed."
);

pub const DJ_STATUS: Tool = bare!(
    "dj_status",
    "Decks",
    "What the decks are playing now: each deck's track — title, artist, tempo and key — where \
     it is in it (its time, bar and phrase), whether it plays, loops or is on air and how much \
     the room hears it, what is cued next, and whether the lights follow them.",
    "Someone asks what is on.",
    "The answer is the decks' own, read now."
);

// ── the house network ──────────────────────────────────────────────────────

pub const DEVICE_RENAME: Tool = Tool {
    name: "device_rename",
    at: &[],
    category: "House network",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Give a device on the house network the name it is to go by — what it is \
                  listed as and worked under from now on. A bulb calls itself by a code; this \
                  is how it becomes the kitchen light.",
    params: &[
        Param {
            name: "device",
            ty: "string",
            required: true,
            description: "The device, by the name it goes by now.",
        },
        Param {
            name: "called",
            ty: "string",
            required: true,
            description: "What it is to be called, one to forty characters.",
        },
    ],
    examples: &[Example {
        situation: "The survey found a bulb that calls itself wiz_d8a011, and the family say it \
                    is the one over the kitchen table.",
        call: r#"{"device":"wiz_d8a011","called":"kitchen light"}"#,
        because: "A thing with a name a person would use is a thing a person can ask for.",
    }],
};

pub const PRESENCE_WATCH: Tool = Tool {
    name: "presence_watch",
    at: &[],
    category: "House network",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Watch a handset on the house network as one person's: you are told when it \
                  joins the network and when it has left — which is that person coming home \
                  and going out.",
    params: &[
        Param {
            name: "device",
            ty: "string",
            required: true,
            description: "The handset, by the name it goes by.",
        },
        Param {
            name: "who",
            ty: "string",
            required: true,
            description: "Whose it is, by the name you call them.",
        },
    ],
    examples: &[Example {
        situation: "The survey found a phone called Pixel-8, and it is Kate's.",
        call: r#"{"device":"Pixel-8","who":"Kate"}"#,
        because: "A phone goes where its person goes; watching it is knowing who is home \
                  without asking.",
    }],
};

pub const PRESENCE_FORGET: Tool = one!(
    "presence_forget",
    "House network",
    "Stop watching a handset: you are no longer told when it comes and goes.",
    "device",
    "string",
    "The handset, by the name it goes by.",
    "A handset you watch has been given away.",
    r#"{"device":"Pixel-8"}"#,
    "A phone that is nobody's any more says nothing about who is home."
);

// ── the cluster ────────────────────────────────────────────────────────────

pub const CLUSTER_STATUS: Tool = bare!(
    "cluster_status",
    "Cluster",
    "Read how the cluster stands: every member, the build each runs, whether it is ready, and \
     anything in fault. Use for: the first look at the cluster, and any question of whether \
     the machines are up, serving, or on the same build. Triggered by: \"is everything up\", \
     \"are the machines serving\", \"what build is each member on\", \"did the rollout reach \
     every member\".",
    "You are on your watch and have not looked at the cluster since morning.",
    "A member that has fallen out says nothing; it is seen only by looking."
);

pub const CLUSTER_SERVICES: Tool = bare!(
    "cluster_services",
    "Cluster",
    "Read what each machine's keep runs: every service's installed build, whether it runs, and \
     how its last trial ended. Use for: whether a deploy took on each machine, and what is \
     installed as against what the cluster reports. Triggered by: \"did the deploy take\", \
     \"is a trial running\", \"what is installed on that machine\".",
    "A deploy went out this afternoon and you want to know it took everywhere.",
    "What a machine runs is in its keep, not in what was meant to be deployed."
);

pub const CLUSTER_LOGS: Tool = Tool {
    name: "cluster_logs",
    at: &[],
    category: "Cluster",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Search the cluster's logs — every member's, gathered at the gateway — for \
                  what they say about a symptom, oldest first. Use for: why something happened, \
                  once you have a word for it. Triggered by: \"why did it restart\", \"what do \
                  the logs say about\", \"find the error\"; with no word to search for, \
                  `cluster_log` reads the newest lines.",
    params: &[
        Param {
            name: "grep",
            ty: "string",
            required: true,
            description: "What a line must hold: a word, a phrase or a regular expression.",
        },
        Param {
            name: "level",
            ty: "string",
            required: false,
            description: "The least level kept: INFO, WARN or ERROR. Left out, every line.",
        },
        Param {
            name: "since",
            ty: "string",
            required: false,
            description: "Only lines at or after this moment, UTC, such as 2026-11-15T09:20.",
        },
    ],
    examples: &[Example {
        situation: "A member restarted an hour ago and nobody knows why.",
        call: r#"{"grep":"panicked|restart","level":"WARN"}"#,
        because: "Why a thing fell over is in what it wrote as it fell.",
    }],
};

pub const CLUSTER_MEMBER: Tool = one!(
    "cluster_member",
    "Cluster",
    "Read one member's own status, whole, as it reports itself: its state and build, each app it \
     hosts, whether it is really joined, what it has not yet sent, and its upgrade.",
    "node",
    "string",
    "The member, by its node id: the sixteen hex digits `cluster_status` lists it under.",
    "The cluster's summary says a member is ready, and you doubt it is joined.",
    r#"{"node":"09dd3987369d9cd8"}"#,
    "The summary is one line a member; what a member says of itself is the whole of it."
);

pub const CLUSTER_MEMORY: Tool = one!(
    "cluster_memory",
    "Cluster",
    "Read one member's memory as it reports it: the machine's RAM, what holds its card, and how \
     full each part is.",
    "node",
    "string",
    "The member, by its node id: the sixteen hex digits `cluster_status` lists it under.",
    "A member has slowed, and you want to know whether its card is full.",
    r#"{"node":"09dd3987369d9cd8"}"#,
    "Slow is a symptom; what is holding the card is the cause."
);

pub const CLUSTER_AUDIT: Tool = bare!(
    "cluster_audit",
    "Cluster",
    "Read what was done to the cluster in the last day, newest first: each command a member ran \
     and who sent it, with members joining, leaving and being refused.",
    "A member is on a build you did not expect, and you want to know who put it there.",
    "Before deciding something is wrong, see what was done on purpose."
);

pub const CLUSTER_LOG: Tool = one!(
    "cluster_log",
    "Cluster",
    "Read the newest lines of one log, oldest first — the cluster's own, or a site's — when you \
     want what it is saying now and have no word to search for.",
    "source",
    "string",
    "The log to read: `cluster` for the machines' daemons, or a site's name.",
    "A deploy has just gone out and you want the cluster's last lines as they are.",
    r#"{"source":"cluster"}"#,
    "With nothing to search for, the newest lines are where to start."
);

pub const CLUSTER_JOBS: Tool = bare!(
    "cluster_jobs",
    "Cluster",
    "List the jobs running on the cluster now — builds, test runs, deploys, tasks, maintenance — \
     each with its handle, where it runs and how long it has run.",
    "A machine is busy and you want to know with what.",
    "A machine working hard is usually working on something somebody started."
);

pub const CLUSTER_JOB: Tool = one!(
    "cluster_job",
    "Cluster",
    "Read where one job is, and once it has ended how it went: a build's or test run's results \
     and first failures, a deploy's trial, a task's answer.",
    "job",
    "string",
    "The job, by its handle, as `cluster_jobs` gave it.",
    "A machine is busy with a build somebody started, and you want to know how it is going.",
    r#"{"job":"build:76c3a0f4d39bd9db:Be-t_qMsg8U"}"#,
    "What a machine is busy with is the job's to say."
);

// ── a machine ──────────────────────────────────────────────────────────────

pub const MACHINE_CHECK: Tool = Tool {
    name: "machine_check",
    at: &[],
    category: "Machine",
    plane: Plane::World,
    availability: Availability::Granted,
    description: "Run one of the checks of the machine you are connected to. A check looks and \
                  changes nothing, and its report begins with what is different from the last \
                  time it ran. The machine's own list says what each one reports and what \
                  arguments it takes. Use for: how one machine is doing — its health, its \
                  disks, what listens on it, what runs on it, what its logs say. Triggered by: \
                  \"is that machine healthy\", \"what is using the disk\", \"has anything \
                  changed on it\".",
    params: &[
        Param {
            name: "check",
            ty: "string",
            required: true,
            description: "The check to run, by its name.",
        },
        Param {
            name: "args",
            ty: "string",
            required: false,
            description: "The check's arguments, when it takes any — one \"name: value\" to a \
                          line.",
        },
    ],
    examples: &[
        Example {
            situation: "You are on your watch, connected to a machine, and want to know nothing \
                        is listening on it that was not yesterday.",
            call: r#"{"check":"listeners"}"#,
            because: "A port that was not open is the thing a watch is for, and the report says \
                      it first.",
        },
        Example {
            situation: "The machine's errors named a disk, and you want what its system log \
                        said about it today.",
            call: r#"{"check":"logs","args":"log: System\ngrep: disk\nsince: 24h"}"#,
            because: "A search is asked of a named log for a word; nothing else is run.",
        },
    ],
};

/// The acts a mind with no body always has: finding its terminals,
/// connecting to one, and stopping until something reaches it.
pub const REACH_ACTS: &[&str] = &["terminal_list", "terminal_connect", "rest"];

/// What a paired television offers.
pub const TV_ACTS: &[&str] = &[
    "tv_status",
    "tv_on",
    "tv_off",
    "tv_volume",
    "tv_louder",
    "tv_quieter",
    "tv_mute",
    "tv_unmute",
    "tv_play",
    "tv_pause",
    "tv_stop",
    "tv_launch",
    "tv_youtube",
    "tv_input",
    "tv_button",
    "tv_show",
];

/// What the lights' terminal offers beyond the lights' own acts.
pub const LIGHTS_ACTS: &[&str] = &[
    "lights_key",
    "lights_play",
    "lights_stop",
    "lights_song",
    "lights_mood",
    "lights_follow",
    "lights_library",
    "lights_scenario",
    "lights_day",
    "lights_schedule",
    "lights_schedule_set",
    "lights_schedule_remove",
    "lights_settings",
];

/// What the decks' terminal offers.
pub const DECKS_ACTS: &[&str] = &["dj_start", "dj_stop", "dj_status"];

/// What the house network's terminal offers beyond the survey and the wake.
pub const NETWORK_ACTS: &[&str] = &["device_rename", "presence_watch", "presence_forget"];

/// What the cluster's terminal offers.
pub const CLUSTER_ACTS: &[&str] = &[
    "cluster_status",
    "cluster_services",
    "cluster_logs",
    "cluster_member",
    "cluster_memory",
    "cluster_audit",
    "cluster_log",
    "cluster_jobs",
    "cluster_job",
];

/// What a machine's terminal offers.
pub const MACHINE_ACTS: &[&str] = &["machine_check"];

/// Every terminal act, for the catalog.
pub const TERMINAL_ACTS: &[Tool] = &[
    TERMINAL_LIST,
    TERMINAL_CONNECT,
    TERMINAL_DISCONNECT,
    REST,
    TV_STATUS,
    TV_ON,
    TV_OFF,
    TV_VOLUME,
    TV_LOUDER,
    TV_QUIETER,
    TV_MUTE,
    TV_UNMUTE,
    TV_PLAY,
    TV_PAUSE,
    TV_STOP,
    TV_LAUNCH,
    TV_YOUTUBE,
    TV_INPUT,
    TV_BUTTON,
    TV_SHOW,
    LIGHTS_KEY,
    LIGHTS_PLAY,
    LIGHTS_STOP,
    LIGHTS_SONG,
    LIGHTS_MOOD,
    LIGHTS_FOLLOW,
    LIGHTS_LIBRARY,
    LIGHTS_SCENARIO,
    LIGHTS_DAY,
    LIGHTS_SCHEDULE,
    LIGHTS_SCHEDULE_SET,
    LIGHTS_SCHEDULE_REMOVE,
    LIGHTS_SETTINGS,
    DJ_START,
    DJ_STOP,
    DJ_STATUS,
    DEVICE_RENAME,
    PRESENCE_WATCH,
    PRESENCE_FORGET,
    CLUSTER_STATUS,
    CLUSTER_SERVICES,
    CLUSTER_LOGS,
    CLUSTER_MEMBER,
    CLUSTER_MEMORY,
    CLUSTER_AUDIT,
    CLUSTER_LOG,
    CLUSTER_JOBS,
    CLUSTER_JOB,
    MACHINE_CHECK,
];

/// Whether `tool` is a terminal act — enacted by the runtime, which awaits the
/// network, and not by the world's synchronous dispatch.
pub fn is_mine(tool: &str) -> bool {
    TERMINAL_ACTS.iter().any(|t| t.name == tool)
}

/// The terminal acts that leave nothing to act on: letting a terminal go, and
/// stopping.
const ENDINGS: &[&str] = &["terminal_disconnect", "rest"];

/// Whether what `tool` came back with is the point of making it — a reading,
/// a list, whether a thing took the call — so the mind that made it is owed a
/// turn to use it.
pub fn answers(tool: &str) -> bool {
    is_mine(tool) && !ENDINGS.contains(&tool)
}

/// The terminal acts that open the way to a terminal's work and do none of it.
const DOORS: &[&str] = &["terminal_connect"];

/// Whether `tool` came back with something a person could have asked for — a
/// reading, a list, whether a thing took the call — so telling them after it
/// is an answer.
///
/// **Connecting is not working.** Counted as work, a connect followed by "I
/// have posted the order" closed a request: Zen, asked to have a Drone read a
/// panel, connected to the house network, told the Creator what it had not
/// done, and was let rest with nothing posted.
pub fn reads(tool: &str) -> bool {
    answers(tool) && !DOORS.contains(&tool)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// **A connect is owed a turn but answers nobody**: it opens the way to a
    /// reading and is not one, while a list is.
    #[test]
    fn connecting_is_owed_a_turn_and_answers_nothing() {
        assert!(answers("terminal_connect"));
        assert!(!reads("terminal_connect"));
        assert!(reads("terminal_list"));
        assert!(!reads("terminal_disconnect"));
        assert!(!reads("rest"));
    }

    /// **Every act a terminal is said to offer is in the catalogue**, and
    /// every act in it is offered by something.
    #[test]
    fn every_offered_act_is_in_the_catalogue() {
        let offered: Vec<&str> = REACH_ACTS
            .iter()
            .chain(["terminal_disconnect"].iter())
            .chain(TV_ACTS)
            .chain(LIGHTS_ACTS)
            .chain(DECKS_ACTS)
            .chain(NETWORK_ACTS)
            .chain(CLUSTER_ACTS)
            .chain(MACHINE_ACTS)
            .copied()
            .collect();
        for name in &offered {
            assert!(
                is_mine(name),
                "`{name}` is offered and not in the catalogue"
            );
        }
        for tool in TERMINAL_ACTS {
            assert!(
                offered.contains(&tool.name),
                "`{}` is offered by nothing",
                tool.name
            );
            assert_eq!(tool.availability, Availability::Granted, "{}", tool.name);
        }
    }

    /// **A reading is owed a turn to use it; an ending is not.** Every
    /// terminal act answers but the two that leave nothing to act on.
    #[test]
    fn every_terminal_act_answers_but_the_endings() {
        for tool in [
            "terminal_list",
            "terminal_connect",
            "cluster_status",
            "tv_on",
        ] {
            assert!(answers(tool), "{tool}");
        }
        for tool in ["rest", "terminal_disconnect", "tell", "survey_network"] {
            assert!(!answers(tool), "{tool}");
        }
    }
}
