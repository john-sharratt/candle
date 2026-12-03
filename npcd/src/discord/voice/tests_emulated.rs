//! A call fed by the emulated Discord feed, end to end on the CPU: a
//! LibriSpeech utterance in 20 ms packets, heard as a line on the call's
//! thread in the character's world; the character's reply on that thread
//! read back, said by the front end, and heard back in its voice. The
//! character's turn is the one part stood in for: its reply is written on
//! the thread as its turn would write it.
//!
//! The parasite runs two slots: the call's, and an echo that is fed the
//! front end's audio one frame late, as a second call on its own transport
//! thread would be — so its transcriber hears what the front end said aloud.

use std::sync::mpsc;

use candle::quantized::Int8Mode;
use candle::{DType, Device};
use candle_conversation::guest::realtime::{
    VoiceCall, VoiceHost, VoiceModels, VoiceTokens, FRAME_SAMPLES,
};
use candle_transformers::models::kyutai_stt::score::{normalize, word_error_rate_within};

use super::apply::{call_heard, call_opened, said_after};
use super::call::{Call, CallEvent};
use super::feed::{from_s16le, packets, silence, PACKET_SAMPLES, SAMPLE_RATE};
use crate::sim::phone::{Origin, Said, Who};
use crate::world::Hosted;

const ROOMS: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/../npc-map/maps");
/// The call's seat: a voice channel in the world's server.
const GUILD: u64 = 600;
const CHANNEL: u64 = 610;

/// "A MAN SAID TO THE UNIVERSE SIR I EXIST", LibriSpeech 1272-141231-0000,
/// 24 kHz, as the codec's tests read it.
const SPEECH: &[u8] = include_bytes!(
    "../../../../candle-transformers/src/models/mimi/fixtures/speech/1272-141231-0000.s16le"
);
const REPLY: &str = "I hear you. Tell me more.";
/// Silence after the utterance before the reply is queued, and after it.
const BEFORE_REPLY_SECONDS: f32 = 2.0;
const AFTER_REPLY_SECONDS: f32 = 6.0;
/// The word error rate the reply is heard back within. Measured 0.5: the
/// turn's first words, "I hear you", come out run together as "IQ", and
/// "tell me more" is heard exactly.
const HEARD_BACK_WER: f64 = 0.5;

/// LibriSpeech's form, one space apart.
fn words(text: &str) -> String {
    normalize(text).join(" ")
}

/// **A call over the emulated feed hears the person and says the
/// character's reply aloud**: the utterance gives one line, its words, heard
/// on the call's thread to the character; the character's reply on the
/// thread read back and queued, the front end says it word for word and
/// makes audio every step but the first; and the echo's transcriber hears the
/// reply in that audio, within [`HEARD_BACK_WER`].
#[test]
#[ignore = "loads the three CPU packs (~10 GB of RAM, fetched on first run) and steps a 7B \
            model on the CPU for a few minutes. Run with --include-ignored --nocapture \
            --test-threads=1"]
fn the_emulated_feed_is_heard_and_answered() {
    let hosted = Hosted::load("creators-vault", ROOMS).unwrap();
    let zen = Who::new("npc-1", "Zen");
    let wren = Who::new("discord:31", "Wren (@wren)");
    let thread = call_opened(&hosted, GUILD, CHANNEL, "zenworld 🔊 #lounge", &zen);
    let models = VoiceModels::load(Int8Mode::Off, DType::F32, &Device::Cpu).unwrap();
    let host = VoiceHost::start(VoiceCall::new(models, 2, 7).unwrap(), |_| {}).unwrap();
    let tokens = VoiceTokens::load().unwrap();
    let mut call = Call::start(&host, &tokens, 0);
    let mut echo = Call::start(&host, &tokens, 1);
    let (to_echo, echo_frames) = mpsc::channel::<Vec<f32>>();

    let pcm = from_s16le(SPEECH);
    let (lines, said, audio_seconds, echoed) = std::thread::scope(|s| {
        let echo_thread = s.spawn(move || {
            let mut heard = Vec::new();
            for frame in echo_frames {
                for p in frame.chunks(PACKET_SAMPLES) {
                    for CallEvent::Line(text, _) in echo.packet(p).unwrap() {
                        heard.push(text);
                    }
                }
            }
            heard
        });

        // The echo's frame for each step is the front end's audio of the
        // step before; silence before it has any.
        let mut packets_sent = 0;
        let mut audio_sent = 0;
        to_echo.send(vec![0.0; FRAME_SAMPLES]).unwrap();
        let mut feed = |call: &mut Call, p: &[f32]| {
            let events = call.packet(p).unwrap();
            packets_sent += 1;
            if packets_sent % (FRAME_SAMPLES / PACKET_SAMPLES) == 0 {
                let audio = call.audio();
                let frame = if audio.len() > audio_sent {
                    audio[audio_sent..].to_vec()
                } else {
                    vec![0.0; FRAME_SAMPLES]
                };
                audio_sent = audio.len();
                to_echo.send(frame).unwrap();
            }
            events
        };

        let mut lines = Vec::new();
        for p in packets(&pcm).chain(silence(BEFORE_REPLY_SECONDS)) {
            for CallEvent::Line(text, end) in feed(&mut call, &p) {
                assert!(call_heard(&hosted, GUILD, CHANNEL, &wren, &text, &zen.id));
                lines.push((text, end));
            }
        }
        // The character answers on the call's thread, as its turn would; the
        // call reads back what it said and says it.
        let heard_through = hosted.sim(|s| s.threads.get(&thread).unwrap().last_seq());
        hosted.with_sim(|s| {
            s.threads
                .send_on(&thread, &zen.id, Said::words(REPLY))
                .unwrap()
        });
        for (_, text) in said_after(&hosted, GUILD, CHANNEL, &zen.id, heard_through) {
            call.say(&text).unwrap();
        }
        for p in silence(AFTER_REPLY_SECONDS) {
            feed(&mut call, &p);
        }
        let said = call.said().unwrap();
        let audio_seconds = call.audio().len() as f32 / SAMPLE_RATE as f32;
        drop(call);
        drop(to_echo);
        (lines, said, audio_seconds, echo_thread.join().unwrap())
    });

    println!("heard {lines:?}");
    assert_eq!(lines.len(), 1, "one line: {lines:?}");
    assert_eq!(words(&lines[0].0), "A MAN SAID TO THE UNIVERSE SIR I EXIST");
    let on_thread = hosted.sim(|s| {
        s.threads
            .get(&thread)
            .unwrap()
            .messages
            .iter()
            .map(|m| (m.from.clone(), m.text.clone(), m.origin, m.to.clone()))
            .collect::<Vec<_>>()
    });
    assert_eq!(
        on_thread,
        [
            (
                wren.id.clone(),
                lines[0].0.clone(),
                Some(Origin::Voice {
                    guild: GUILD,
                    channel: CHANNEL
                }),
                Some(zen.id.clone())
            ),
            (zen.id.clone(), REPLY.to_string(), None, None),
        ],
        "the line heard on the call's thread, to the character, and its reply"
    );

    println!("the front end said {said:?}; {audio_seconds:.1} s of its audio");
    assert!(
        words(&said).contains(&words(REPLY)),
        "the reply was not said word for word: {said:?}"
    );
    let input_seconds =
        (pcm.len() as f32 / SAMPLE_RATE as f32) + BEFORE_REPLY_SECONDS + AFTER_REPLY_SECONDS;
    assert!(
        audio_seconds >= input_seconds - 0.5,
        "{audio_seconds:.1} s of audio for {input_seconds:.1} s heard"
    );

    let echoed = echoed.join(" ");
    let wer = word_error_rate_within(&normalize(&echoed), &normalize(REPLY));
    println!("the echo heard the front end say {echoed:?}: the reply within {wer:.3} WER");
    assert!(
        wer <= HEARD_BACK_WER,
        "the reply was not heard in the front end's voice: {echoed:?}"
    );
}
