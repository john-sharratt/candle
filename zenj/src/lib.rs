//! ZenJ — Zen as DJ (`docs/zenj.md`): the brain and hands above rekordbox.
//!
//! | Module | What |
//! |---|---|
//! | [`music`] | A track: its key on the Camelot wheel, its profile |
//! | [`ascent`] | The night's ranking, its pace, and the question Zen picks the next track from |
//! | [`control`] | Every control a mixer has, by one name |
//! | [`plan`] | A transition plan: moves at beats |
//! | [`beat`] | The beat as a clock: predicted, coasting, and when it jumps |
//! | [`clock`] | The night's clock: the wall's, or a rehearsal's |
//! | [`brain`] | The set plan, the shortlist, Zen's choice, transition plans |
//! | [`conductor`] | The per-beat loop: plans run, loads confirmed, the watchdog |
//! | [`hands`] | A person and ZenJ on one mixer: who holds it, taking back, the walk back |
//! | [`events`] | What happened, in order |
//! | [`midi`] | The wire, controller maps, the ports |
//! | [`mixer`] | The mixer as the FLX4's hands left it, and how much of each deck the room hears |
//! | [`deck`] | rekordbox's live deck state, read from its memory, and the tracks it can name |
//! | [`rekordbox`] | rekordbox's library and analysis files, its collection; opening and closing it |
//! | [`bus`] | The house's asks of rekordbox and of the music, over the gateway's bus |
//! | [`lights`] | What plays, for the house's lights: the music's feed and the decks' view |
//! | [`rgb`] | The lights inside the computer, joined to the house's |
//! | [`room`] | The FLX4's output captured, its levels, how it is landing |
//! | [`stereo`] | The house's stereo the FLX4 plays through: on, its input, its volume ridden through the night |
//! | [`oauth`] | Signing in to Spotify and TIDAL |
//! | [`spotify`] | Taste and requests |
//! | [`tidal`] | The audio's catalogue and ZenJ's playlists |
//! | [`next`] | *NYE Next*, the next track, on Spotify and TIDAL |
//! | [`library`] | The tracks ZenJ plays from, built ahead of the night |
//! | [`lyrics`] | A song's words and when each line is sung |
//! | [`live`] | What the night looks like now, for the tools and screens |
//! | [`tools`] | The tools on the `/mcp` surface |
//! | [`http`] | The routes: tools, status, events, keep's guard |
//! | [`presence`] | The cluster socket, as the app `zenj` |
//! | [`screens`] | The scenes and ZenJ's layer on every output |
//! | [`config`] | The machine's file |
//! | [`launcher`] | `zenj-watch`: keep's stable `zenj` run in the console session, and run again |
//! | [`zen`] | Asking Zen, through the gateway, as the service `zenj` |

pub mod ascent;
pub mod beat;
pub mod brain;
pub mod bus;
pub mod clock;
pub mod conductor;
pub mod config;
pub mod control;
pub mod deck;
pub mod events;
pub mod follow;
pub mod hands;
pub mod http;
pub mod launcher;
pub mod library;
pub mod lights;
pub mod link;
pub mod live;
pub mod lyrics;
pub mod midi;
pub mod mixer;
pub mod music;
pub mod next;
pub mod ntp;
pub mod oauth;
pub mod page;
pub mod party;
pub mod plan;
pub mod presence;
pub mod rekordbox;
pub mod rgb;
pub mod room;
pub mod screens;
pub mod sim;
pub mod spotify;
pub mod stereo;
pub mod tidal;
pub mod tools;
pub mod visual;
pub mod zen;
