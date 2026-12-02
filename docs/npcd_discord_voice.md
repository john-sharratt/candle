# npcd on Discord voice

**A person talks to Zen in a Discord voice channel, and Zen answers aloud, at the speed
of a conversation.** First sound comes within about 300 ms of the person stopping. Zen
can be talked over, and it makes the small sounds a listener makes ("mm", "right") while
the person speaks. The bar is the in-car voice assistants of 2026: a native
speech-to-speech model answering in 0.7–0.8 s (§1). This design aims to be faster than
that, and it keeps what those assistants do not have, Zen's own mind and memory.

It builds on `docs/npcd_discord.md` and `docs/parasite_model.md`:
- **From `npcd_discord.md`:** the character's bot, its gateway shard, linking, the
  world's authority and the bridge's records.
- **From `parasite_model.md`:** mounts on the card.

`npcd_discord.md` §9 put voice out of scope; this document is its voice half.

## 0. Summary

- **Two models in tandem.**
  - **The front end** is a small full-duplex speech model: PersonaPlex-7B, of Kyutai's
    Moshi architecture. It listens and speaks continuously in 80 ms steps, so it decides
    *when* to speak and *how it sounds*.
  - **Zen's own model**, on npcd's substrate, decides *what is said*. Its reply streams
    into the front end as text, and the front end speaks it.
  - Neither model alone is enough. A speech model alone is not Zen: no substrate, no
    journal, no missions. Zen's model alone cannot hear or speak (§2.1).
- **A transcriber gives Zen the words.** Kyutai STT 1B reads the same Mimi codes the
  front end hears and writes the person's speech as lines on the call's thread. Zen
  answers those lines with an ordinary talk turn (`docs/npc_conversations.md` §6),
  thinking off.
- **Our own voice transport** runs on npcd's gateway client: the voice websocket, UDP
  and RTP, transport encryption, and Discord's mandatory end-to-end encryption, DAVE.
  - DAVE's MLS group cryptography comes from a Rust MLS library. It is the one part not
    written here (§4.3).
  - Opus comes from `libopus`.
- **The front end and the transcriber are a quantized parasite on BlackWorld,** mounted
  and unmounted through the parasite engine as the image generator is: on demand, with
  a cooldown (`parasite_model.md` §9.2, §9.4).
  - **While a person is in the channel,** the call is awake and its weights stay on
    the card, about 6.6 GiB of BlackWorld's 72 GB (§6.3), whether anyone is talking or
    not. The card switches between the call and Zen's own inference by time, never by
    moving weights. They step on their own clock, beside Zen's waves.
  - **While Zen is alone in its channel,** the call is **dormant**: no step, no
    launch, and after a 60 s cooldown no ground either. The 6.6 GiB go back to Zen's
    expert zone, so a channel Zen sits in alone costs Zen nothing (§6.2,
    `parasite_model.md` §9.5).
  - **Zen is in the channel only while it can hear.** When the mount goes, the bot
    leaves the channel. A person joining mounts it again, about 2 s, and the bot
    rejoins once it is ready: its arrival is the cue that Zen is listening (§4.5).
- **The substrate stays the record.** A call is a thread. What each side said is lines
  on it, so Zen remembers a call as it remembers a DM. Audio is not kept.

## 1. The target

What makes a voice assistant feel live, measured from the moment the person stops
speaking:

| | Time to first audio | Overlap and interruption |
|---|---|---|
| Grok Voice Think Fast 2.0 (in Tesla cars) | ~0.70 s, reported | full-duplex, one speech-to-speech model |
| Grok Voice 3.0 | ~0.81 s, reported | full-duplex |
| Cascade (speech-to-text, LLM, text-to-speech) | 0.8–1.5 s | none: a silence detector ends the turn, and the reply cannot be interrupted cleanly |
| **This design** | **≤ 400 ms p50, heard on Discord** | **full-duplex: back-channels, barge-in, overlap** |

The xAI figures are xAI's and secondary coverage's, not an independent measurement
([xAI](https://x.ai/news/grok-voice-3),
[i10x](https://i10x.ai/news/grok-voice-3-0-launches-sub-second-latency-flat-pricing),
[basenor](https://www.basenor.com/blogs/news/tesla-summer-update-wires-in-grok-voice-think-fast-2-0)).

**Barge-in:** when the person speaks over Zen, Zen falls silent within **200 ms**.

The budget for first audio, end of speech to the first sound out of the listener's
speaker:

| Step | Budget |
|---|---:|
| Discord inbound: the last Opus frame (20 ms), network, our jitter buffer (40 ms) | ~90 ms |
| The front end's frame: an 80 ms step boundary, half on average | ~40 ms |
| The front end's step: temporal and depth transformer, one frame | ≤ 60 ms |
| Mimi decode, resample, Opus encode | ~15 ms |
| Discord outbound: network, the listener's jitter buffer | ~80 ms |
| The front end's own choice of when to answer (its turn-taking) | ~100 ms |
| **Total** | **~385 ms** |

Moshi's authors give 160 ms in theory and 200 ms in practice for the model alone, and
PersonaPlex reports 170–200 ms
([PersonaPlex](https://arxiv.org/html/2602.06053v1)). The rest is Discord's.

What Zen *says* arrives as Zen decodes, not within that budget. The front end opens with
what a listener says first ("yeah, so —", "mm, let me think"), and Zen's words follow
under it (§7.3). On a short answer, Zen's first clause is decoded inside the front end's
opening.

## 2. Decisions

1. **Tandem, not one model and not a cascade.**
   - The front end is a full-duplex speech model, and the back end is Zen's own model
     (§2.1).
   - This is the architecture the 2025–2026 work converged on:
     - KAME's oracle stream ([arXiv 2510.02327](https://arxiv.org/abs/2510.02327));
     - the delegating front end of [arXiv 2609.19334](https://huggingface.co/papers/2609.19334),
       which with Qwen3-235B-A22B behind it beat GPT-realtime-mini and Qwen3-Omni on
       Full-Duplex-Bench v3;
     - Context Spanning's chunked prefill of the back end's text
       ([arXiv 2609.33443](https://arxiv.org/pdf/2609.33443));
     - SALMONN-duo's learned delegation
       ([arXiv 2609.34247](https://arxiv.org/pdf/2609.34247)).
2. **The front end is PersonaPlex-7B** (§2.2), with Haru-4B as the second choice.
3. **The transcriber is Kyutai STT 1B.** It reads Mimi codes, so the front end's encode
   feeds it for free (§7.1).
4. **The transport is our own,** on npcd's gateway client (`npcd/src/discord/gateway/`).
   - The MLS cryptography inside DAVE comes from a library (§4.3).
   - Opus comes from `libopus`, through a binding (§5).
5. **The front end and transcriber are a realtime parasite on BlackWorld** (§6.2), and
   on no other machine.
   - **Why BlackWorld:** its 72 GB holds them beside Flash-Next without the expert zone
     feeling it.
   - **Why resident while a person is there:** an awake call keeps its ground while
     the room is quiet, so the card oscillates between the call and Zen's inference
     with no weight copy either way.
   - **Why not resident while dormant:** with no person in the channel nobody can talk
     to Zen, so the mount goes as the image generator's does, after a cooldown, and
     Zen gets its 6.6 GiB back (§6.2).
   - **Why realtime:** they step every 80 ms whether or not Zen's wave is done.
   - That is a new mount kind, written into `parasite_model.md` §9.5.
6. **The voice models are quantized, never BF16** (§6.1).
   - The weights are stored as the tree's quantized formats in a twinned pack, the vision
     tower's mechanism (`parasite_model.md` §5), so a mount is a straight copy.
   - The front end's temporal transformer starts at `Q4_KO`. Its depth transformer, the
     transcriber and Mimi start at `Q8_0`.
   - Build step 3 measures each against the reference implementation's output and keeps
     the smallest rung that holds.
7. **A call is a thread, and audio is not stored** (§8). What was said is kept as words,
   as a DM is. Audio would be a second, larger record of the same thing, and one a
   person did not agree to leave behind.
8. **Zen's words reach the front end by forcing its text stream** (§7.3).
   - The front end decides the timing, and Zen the words.
   - Nothing is trained for the first build. A KAME-style fine-tune of the front end is
     the remedy only if forcing measures short (§15).
9. **A voice turn is reply first, act after** (§7.2).
   - Zen's reply decode starts on the person's line with no decision fork in front of it.
   - The acts a call asks for (a mission, an order) are decided once the line is spoken,
     on the same fork the talk turn uses.
   - This is §6.2 of `npc_conversations.md` reordered: "what the character can do itself
     it says it will do, and does once the call is over".
10. **Only a character with its own bot can be in a call.** A webhook cannot join voice
    (`npcd_discord.md` §2).
    - **Joining:** the character joins by its own act, when a person it may talk to
      asks it to (§4.5).
    - **Leaving:** it leaves when nobody it can hear is left.

### 2.1 Why not one model

A native speech-to-speech model is a speech model with its own small language model
inside. Using one as Zen would:
- **Lose the substrate.** Zen's journal, missions, agenda, the provenance-selected
  context its mind runs on, and the knowledge base would all go. What Zen knows lives
  in npcd's substrate, bound to npcd's model (`shared_model_host.md` §4).
- **Make Zen two people.** It would speak differently on a call from how it writes in a
  DM.
- **Cap Zen at 4–11B.** The open full-duplex models are that size, and the 2026
  benchmarks (Full-Duplex-Bench v3, τ-Voice) show their knowledge and tool use falling
  well short of a large back end. That shortfall is what the tandem papers exist to fix.

A cascade (STT, then Zen, then TTS) keeps Zen but loses what makes it feel live:
- the reply cannot start until a silence detector ends the person's turn;
- nothing listens while it speaks, so it cannot be interrupted;
- it sits at 0.8–1.5 s.

### 2.2 The front end

| Model | Latency (reported) | Licence | Why or why not |
|---|---|---|---|
| **PersonaPlex-7B** (NVIDIA, Jan 2026) | 170–200 ms | weights: NVIDIA Open Model License, gated; built on Moshi weights, CC-BY 4.0 | **Chosen.** Moshi's architecture, which Kyutai's own inference runs in Rust on candle, and the architecture KAME's tandem is published on. Its role and voice are set by a text prompt and a voice sample ([HF](https://huggingface.co/nvidia/personaplex-7b-v1), [paper](https://arxiv.org/html/2602.06053v1)) |
| **Haru-4B** (higurashi) | 65 ms p50 on an M1 Max, int8 (the vendor's figure) | Apache-2.0 | **Second choice.** Qwen3.5-4B backbone (the `qwen35` family is in this tree), smaller on the card. But it is a pretrained base model and needs a conversation fine-tune before it can be a front end ([HF](https://huggingface.co/hyperakrep/Haru-4B)) |
| NemotronLabs VoiceChat 11B | ~450 ms turn-taking | OpenMDW, research only | Has a native tool channel, but cannot be shipped ([HF](https://huggingface.co/nvidia/NVIDIA-NemotronLabs-VoiceChat-11B)) |
| Sophon-Realtime 32B | ~0.31 s | Apache-2.0 | 32B held resident for the odd call is too much of BlackWorld's ground to keep from Zen ([GitHub](https://github.com/adventists-ai/sophon-realtime)) |
| Qwen3-Omni / Qwen3.5-Omni | 234 ms first packet | Apache / unpublished | Not full-duplex: it takes turns ([report](https://arxiv.org/abs/2509.17765)) |

The front end is a replaceable part. Everything this design asks of it is listed below
(§6.1), and Haru-4B meets all of it once fine-tuned:
- Mimi-rate frames (or its own codec's);
- a text stream that leads its audio;
- a role prompt;
- a voice sample.

## 3. The shape

```
 Discord voice channel                       BlackWorld (the call, the parasite, Zen's turns)
 ┌──────────────────────┐   UDP: RTP,   ┌───────────────────────────────────────────────┐
 │ the person speaking   │   transport-  │ voice::Call (one per bot per voice channel)    │
 │ (Opus, DAVE-encrypted)│   encrypted,  │   ├ udp: RTP in/out, transport AEAD           │
 │                       │◄─────────────►│   ├ dave: per-sender frame keys (MLS)          │
 │ Zen's bot             │   DAVE frames │   ├ opus: decode in, encode out, 20 ms paced   │
 └──────────────────────┘               │   └ jitter + mix: one 24 kHz stream in         │
          ▲ voice websocket (v8,         │                 │ 80 ms frames  ▲ 80 ms frames │
          │ DAVE opcodes 21–31)          │                 ▼               │              │
          └────────────────────────────►│ realtime voice parasite (quantized)             │
                                         │   Mimi encode ──► front end (PersonaPlex-7B) ──►│
                                         │        │          ▲ forced text: Zen's words    │
                                         │        ▼          │                             │
                                         │   transcriber (Kyutai STT 1B)                   │
                                         │        │ the person's line                      │
                                         │        ▼          │ Zen's reply, token by token │
                                         │ the call's thread ──► Zen's talk turn (Flash-   │
                                         │                       Next, thinking off)       │
                                         └───────────────────────────────────────────────┘
```

**Three clocks run.**
- **The call's 20 ms Opus clock**, on the call's own task.
- **The front end's 80 ms frame clock**, on the parasite's thread and stream.
- **Zen's waves**, on BlackWorld's card driver.

The transport hands frames to the parasite through a ring, and the parasite hands lines
to the thread and takes tokens from the talk turn through channels. No clock waits on
another.

## 4. The transport

From Discord's documentation (November 2026, `docs.discord.com/developers/topics/voice-connections`)
and its DAVE protocol description
([discord/dave-protocol](https://github.com/discord/dave-protocol)). These are statements
about Discord, not about this repository. The code assumes them, and a fake voice
gateway in tests holds the code to them (§11).

### 4.1 Joining a channel

1. **Intent.** The bot's main shard (`npcd_discord.md` §6) also IDENTIFYs with
   `GUILD_VOICE_STATES`, so it sees who is in which voice channel.
2. **The ask.** To join, the shard sends gateway opcode 4, Voice State Update
   `{guild_id, channel_id, self_mute: false, self_deaf: false}`.
3. **The answer.** Discord answers with two dispatches: `VOICE_STATE_UPDATE`, which
   carries the bot's `session_id`, and `VOICE_SERVER_UPDATE`, which carries the `token`
   and `endpoint`. The call starts when it holds both.
4. **The voice websocket**, at `wss://<endpoint>/?v=8`:
   - **Hello (8):** the heartbeat interval.
   - **Identify (0):** `{server_id, user_id, session_id, token,
     max_dave_protocol_version}`.
   - **Ready (2):** `{ssrc, ip, port, modes}`.
   - **IP discovery:** a 74-byte request over UDP to `ip:port`, answered with the bot's
     external address and port.
   - **Select Protocol (1):** `{protocol: "udp", data: {address, port, mode}}`.
     - `mode` is `aead_aes256_gcm_rtpsize` when Ready offers it, else
       `aead_xchacha20_poly1305_rtpsize`.
     - Both are the modes Discord requires. The older modes are gone.
   - **Session Description (4):** the transport `secret_key` and the
     `dave_protocol_version` in force.
   - **Heartbeats (3/6)** carry `seq_ack`, the last sequence number of a numbered
     message received. Resume (7, answered by Resumed 9) carries it too.
5. **Speaking (5).**
   - **From us:** sent with the `microphone` flag before the bot's first frame.
   - **From Discord:** maps each `ssrc` to a `user_id`, as do Client Connect (11) and
     Client Disconnect (13). That map is how a voice is attributed (§5.3).

**A bot without DAVE is refused.** Discord has required end-to-end encryption for every
non-stage voice call since 2 March 2026, and closes an unsupporting client's voice
connection (close code 4017 is reported)
([Discord](https://discord.com/blog/bringing-dave-to-all-discord-platforms)). So DAVE is
part of joining, not an option.

### 4.2 Transport encryption and RTP

- **Each packet:** a 12-byte RTP header (version 2, payload type `0x78`, sequence,
  timestamp at 48 kHz, our `ssrc`), then the encrypted payload.
- **The AEAD:**
  - its nonce is a 32-bit counter appended to the packet, incremented per packet;
  - its associated data is the RTP header, unencrypted under the `_rtpsize` modes;
  - its key is the session's `secret_key`.
- **Inbound:** a packet whose header extension or CSRC count varies is parsed by the
  header's own lengths, never by a fixed offset. RTCP packets (payload types 200–204) are
  dropped.
- **Outbound:** one packet every 20 ms on the call's own clock, timestamp +960 per frame.
  On going silent, five frames of Opus silence (`F8 FF FE`) follow, then Speaking is
  cleared.

### 4.3 DAVE

DAVE puts a second layer inside the first: each sender encrypts its Opus frames with its
own key before transport encryption. The keys come from an **MLS group** (RFC 9420) of
everyone in the call, whose handshake is relayed by the voice gateway:

| Opcode | Direction | What |
|---|---|---|
| 21 | server → | Prepare Transition: a protocol version change is coming |
| 22 | server → | Execute Transition |
| 23 | → server | Transition Ready |
| 24 | server → | Prepare Epoch: a new MLS group is starting |
| 25 | server → (binary) | MLS External Sender: the voice gateway's credential |
| 26 | → server (binary) | MLS Key Package: ours |
| 27 | server → (binary) | MLS Proposals: add and remove members |
| 28 | → server (binary) | MLS Commit Welcome: our commit, and the welcomes, when we commit |
| 29 | server → (binary) | Announce Commit Transition: the commit that won |
| 30 | server → (binary) | MLS Welcome: our way into the group |
| 31 | → server | Invalid Commit Welcome: ask to be re-added |

- **Frame keys.** Each member's key is exported from the group's epoch secret, bound to
  that member's user id, and ratcheted by generation.
- **Frame layout.** A DAVE frame carries:
  - the Opus payload, encrypted with AES-128-GCM under a truncated 8-byte tag;
  - the nonce as a ULEB128 counter;
  - the ranges left unencrypted (none, for Opus);
  - a supplemental-data length;
  - the `0xFAFA` marker.

  The exact layout is the protocol description's. Our tests assert it in raw bytes
  against frames libdave produced.
- **Inbound:** decrypted with the sender's key. The sender comes from the `ssrc` map
  (§4.1).
- **During a transition** (a member joins or leaves), frames from the previous epoch's
  keys are accepted for its grace period, as libdave does.

**MLS itself is a library's.**
- **What we write here:** the opcodes, the frame codec, the key ratchet and the
  transitions. They are small, specified and testable in raw bytes.
- **What we take:** the MLS state machine (key packages, proposals, commits, welcomes,
  the exporter). It is a cryptographic protocol we do not write.
- **The choice:**
  - **`davey`**, a Rust DAVE implementation on OpenMLS, if its MLS group handling can be
    used beneath our own opcodes. Its licence and maintenance are checked at step 1 of
    §13.
  - Otherwise **OpenMLS** directly, or **`mls-rs`**.
- **The ciphersuite:** whichever library is used must speak DAVE's,
  `MLS_128_DHKEMP256_AES128GCM_SHA256_P256`. Its test is a group of three, two of them
  libdave, agreeing a frame key (§11).

### 4.4 Which bot, where

- **Who:** a call belongs to one character's bot in one voice channel. A bot is in at
  most one voice channel per server, as Discord allows.
- **Where it runs: on BlackWorld, always,** beside the voice parasite (§6.2). This
  holds even when the world's authority, and the bot's main shard, are on another
  member. A voice connection is separate from the gateway shard, authenticated by the
  `session_id`, `token` and `endpoint` of §4.1.
  1. The shard, wherever it runs, sends opcode 4.
  2. It hands the two dispatches' fields to BlackWorld's npcd member over the cluster.
  3. BlackWorld opens the voice websocket and UDP itself.
  4. The call's lines go to the world's authority as `WorldOp`s, as every other member's
     writes do (`npcd_discord.md` §5).
- **Why only audio stays on one machine.** Audio, the front end and the transcriber
  never leave BlackWorld. What crosses the cluster is words and acts, which tolerate a
  LAN hop.
- **Zen's voice turns decode on BlackWorld's card too** (§7.2), so the card that speaks
  is the card that thinks. This needs npcd to serve on BlackWorld: BlackWorld rejoins
  npcd's cluster as a member that runs Zen's mind, its model mounted as
  `parasite_model.md` §4 places a tenant's model. That is build step 0 (§13).
- **A machine without the parasite** never joins a call: `join_call` is not offered
  while BlackWorld is out of the cluster, and the character says so if asked.
- **When BlackWorld's npcd member stops, or the world's authority moves:** the call
  ends, and the bot leaves the channel (opcode 4 with `channel_id: null`). Nothing
  rejoins on its own: a call is a conversation, and a dropped call is ended like one
  (§8).
- **The trace:** the call is in the bot's trace ring and on
  `GET /v1/npc/:nid/discord/trace` (`npcd_discord.md` §5.5). It records:
  - the channel, members, `ssrc` map, DAVE epoch and protocol version;
  - packets in, out and lost, and the jitter buffer's depth;
  - the front end's step time, p50 and p99.

  Never audio, never words.

### 4.5 Joining and leaving

- **A character joins by its own act.** It is offered `join_call` when two things hold:
  - a person it may talk to (`visible_to`, `npcd_discord.md` §3.2) is in a voice channel
    of a server its bot is in, as `GUILD_VOICE_STATES` shows it;
  - that person has asked it, in a DM or a channel ("Zen, come to voice").
- **The act's argument** is the channel, from the voice channels such a person is in.
  - The world's authority opens the call.
  - The character is told "You are in the voice channel <server> #<channel>", as a join
    is told (`WorldOp::Notice`).
- **The bot is in the channel exactly while Zen can hear.** Its presence is the cue:
  the channel sees Zen there only when the voice parasite is mounted and stepping is a
  wake away, so a person who sees Zen in the channel is heard at low latency.
  - **The channel empties:** the call goes dormant (§6.2). The bot stays through the
    mount's cooldown, since it can still hear at once.
  - **The cooldown ends and the mount goes:** the bot leaves the channel (opcode 4
    with `channel_id: null`). It cannot hear, so it is not shown as there.
  - **A person joins the channel while the bot is out:** the bot sees it on the main
    gateway (`GUILD_VOICE_STATES`, which reports every voice channel of the server,
    not only ones the bot is in). The parasite mounts, and once its step graphs are
    captured and a slot is ready, the bot rejoins (§4.1). Discord's join sound is
    Zen saying it is listening now.
- **The seat.** `join_call` gives the character a seat in the channel, and the seat
  outlives the bot's presence. A seat is what makes the bot rejoin when a person
  arrives. It is given up in two cases:
  - by `leave_call`;
  - when the call ends (§8).
- **Who is heard.** A call's channel follows `npcd_discord.md` §3.4's rule for a server
  channel: anyone the server lets speak there is heard. Lines from an unlinked speaker
  carry their Discord name, as a channel message does.

## 5. Audio

### 5.1 In

1. **Per sender:** its own **jitter buffer**, 40 ms deep, ordered by RTP sequence, with
   one frame of Opus packet-loss concealment for a gap. A sender silent for 200 ms has
   its buffer reset.
2. **Opus decode** at 48 kHz, mixed down to mono.
3. **The mix:** every sender heard is summed, with a soft limiter, into **one stream**.
   The front end is a two-party model, so the room is one party to it. Each sender's
   energy per 20 ms is kept beside the mix, for attribution (§5.3).
4. **Resampled to 24 kHz,** Mimi's rate, and cut into **80 ms frames** (1,920 samples)
   on the parasite's input ring.

### 5.2 Out

1. The front end's Mimi decode gives **80 ms of 24 kHz audio** per step.
2. Resampled to 48 kHz, cut into four 20 ms frames, Opus-encoded (64 kb/s, `VOIP`
   application, in-band FEC on), DAVE-encrypted, transport-encrypted and paced out
   (§4.2).
3. **The output ring** holds at most 160 ms. More than that means the front end is ahead
   of the clock, and it waits a step. An empty ring means it is behind, and silence is
   sent rather than a stutter.

### 5.3 Who said it

A transcript line (§7.1) is attributed to the sender whose energy led during the line's
span. A line where two senders each held more than 30% of the energy is split at the
handover, when the transcriber's word timings allow, and otherwise given to the first.
This is the same `from` a Discord channel message has (`npcd_discord.md` §3.4).

## 6. The voice parasite

### 6.1 What the front end is

**PersonaPlex-7B is Moshi.** It has five parts:
- the **Mimi** codec: 24 kHz audio to 12.5 Hz frames of residual-quantized codes;
- a **7B temporal transformer** over frames, Helium;
- a small **depth transformer** that predicts one frame's codebooks;
- two audio streams, the user's and its own;
- a **text stream** of its own words, leading its own audio by a frame or two.

Each 80 ms step:
1. takes the person's frame;
2. emits one text token (a word piece, or a pad);
3. emits its own audio frame.

Speaking and listening happen in the same step, which is what full-duplex means. The
context window is 2,048 frames, about 164 s: NVIDIA's own loader sets it
(`moshi/models/loaders.py`). moshi.cpp's config says 3,000, which is Moshiko's, and
PersonaPlex's code never reads it. A longer call slides the window: frames past it
leave the front end's context. The words stay on the thread (§8), which is Zen's
memory, not the front end's.

**Its persona** is two prompts:
- **a role:** a short text from the character's identity. It names who is speaking,
  says that what it says comes from the text it is given (§7.3), and gives how it
  speaks;
- **a voice:** a few seconds of audio. The voice sample is the character's, kept beside
  its portrait (`npcs/`). A character without one gets a default voice, and the console's
  character page takes an upload.

**The port is `candle-transformers/src/models/moshi/`.**
- **The pieces:**
  - temporal and depth transformers;
  - the per-stream delays;
  - the text-forcing logits filter (§7.3).
- **Built on the tree's own parts,** not new ones:
  - the layers are the quantized models': projections through `QMatMul` at the load's
    int8 mode, the norms `quantized_nn::RmsNorm`, the FFN `QuantizedMlp` (the
    checkpoint's `linear_in` is already its fused `[gate ‖ up]`);
  - the caches are `candle_nn`'s scattered ones, which Kyutai wrote for batched Moshi:
    every call slot steps at once at its own position, and a slot resets alone;
  - the existing `models/mimi` codec, brought to the names Kyutai's current code reads;
  - NVIDIA's Python reference and Kyutai's Rust inference, read as references.

  So one forward is the CPU reference the tests hold to NVIDIA's and the card path the
  mount runs, the way the vision tower's is (`qwen_vision/tower.rs`).
- **The weights come from the hub, pinned,** as every guest's do (`PinnedPack`,
  `model_pack/pinned.rs`): fetched, held to their length and SHA-256, packed, and the
  source released.

  | Model | Pinned GGUF | Stored |
  |---|---|---|
  | PersonaPlex | `alvanalrakib/personaplex-7b-q8-GGUF` @ `11d5fcd0`, `model-q8_0.gguf`, 8.9 GB | Q8_0 matrices and tables, F32 norms |
  | Mimi | `Codes4Fun/moshi-common` @ `a39d6430`, `mimi-e351c8d8-125.gguf`, 347 MB | F32, its convolutions F16 |
  | Transcriber | `Codes4Fun/stt-1b-en_fr-GGUF` @ `f52b1bcb`, `model.gguf`, 2.0 GB | F16 matrices, F32 norms |

  All three were converted by moshi.cpp from the published checkpoints and keep their
  tensor names under `lm.` / `mimi.`. NVIDIA's checkpoint is gated and its upload is
  BF16 safetensors, which the pack build does not read. The reference test is what
  holds the conversion to NVIDIA's numbers. The NVIDIA Open Model License still
  applies (§10).
- **The vocabulary is a `tokenizer.json`,** converted from Kyutai's SentencePiece
  `.model` (`candle-transformers/src/sentencepiece/`). The pack carries it like any
  model's tokenizer, and text forcing (§7.3) encodes through the `tokenizers` crate. The
  conversion reproduces SentencePiece's encode exactly or refuses the model by name.
  The 32k file is byte-identical to NVIDIA's.
- **The quantisation.** Every weight is quantized, never BF16 (decision 6, §2).
  - **The formats:** the temporal transformer starts at `Q4_KO`; the depth transformer
    and Mimi at `Q8_0`.
  - **The pack:** they are stored twinned, so the mount copies them as stored
    (`parasite_model.md` §5). PersonaPlex's Q8_0 matrices twin to `Q8_KO` at either
    int8 mode. Its embedding tables are gathered from, never multiplied, so they stay
    Q8_0. The `Q4_KO` rung is a narrowing of those `Q8_KO` twins at pack build, which
    build step 3 adds and measures.
  - **The kernels:** they are the tree's int8 tile GEMMs on Blackwell (sm_120 IMMA).
  - **How a rung is chosen:** it is kept when, on real speech and the reference's own
    reply to it, every choice on the streams the front end generates (its text and its
    eight codebooks) is one the reference rates within a factor of three of its best,
    and the forced speech of build step 5 is unchanged to the ear. Otherwise the next
    rung up is taken.
  - **Why not the reference's argmax.** Along a real trajectory the reference often
    chooses between two codes it rates nearly alike: every flip Q8_0 makes on the
    generated streams there is at p ≤ 0.59, with the runner-up close behind. A rule on
    the argmax alone fails a rung for a coin the reference barely tossed. Measured on
    the `Q8_0` pack: 641 positions of the generated streams, the rule held at all of
    them.
  - **Why real speech.** On the port's random-code block (`moshi/tests_reference.rs`)
    the reference's top choice has a median probability of 0.044: it measures the
    port, which matches the reference within 2e-4 on the checkpoint's own weights, and
    cannot measure a rung.

**The transcriber, Kyutai STT 1B,** is a delayed-streams model on the same Mimi codes. It
emits the person's words about 500 ms behind their speech, with word timings and a
semantic end-of-turn signal
([Kyutai](https://kyutai.org/stt/),
[repo](https://github.com/kyutai-labs/delayed-streams-modeling/)). It lives at
`models/kyutai_stt/`, quantized at `Q8_0`.

### 6.2 The mount

**The voice parasite mounts while a call is awake, as the image generator mounts
while it has draws.**
- **What mounts:** Mimi, the front end and the transcriber, as one parasite on
  BlackWorld, through the parasite engine (`parasite_model.md` §6: `open`, then
  `mount`). `open` runs at npcd's start on BlackWorld and holds only the model's
  permanent host-side parts.
- **Where it stands: the voice block.** At boot the expert zone sets aside one
  contiguous ~6.6 GiB stretch directly above its pinned rows, at the span's right edge
  (`docs/voice_ground_compaction.md` §3). Unmounted, the block is ordinary expert
  slots. Mounted, the zone lends it to the parasite. The KV side never sees it, and
  its addresses are the same at every mount.
- **What the ground holds,** for the mount's life:
  - the weights;
  - its arenas, its CUDA graphs and its rings;
  - its per-call state: the front end's KV and stream state for `CALL_SLOTS` = 2 calls.

  Nothing is allocated when a call wakes or sleeps while the mount stands: a call takes
  a slot and resets it.
- **When it mounts.** At the first call to wake (below) that finds it unmounted:
  1. **The zone lends the block** (`WeightZone::lend`). The block is slots
     `[P, P + N)`, directly above the pinned rows in the part of the zone no
     retraction reaches; both floors are `N` higher to keep it there. Its hottest
     experts move onto colder ones' slots outside it, and the rest are dropped, each
     with its copy in the pack or the warm tier. While lent it is a gap in the slot
     array that every zone algorithm passes over unchanged.
     The lend runs where a retraction does: between forwards, under the pass lock,
     behind a device-wide quiesce. So no invocation that could have read the block's
     old addresses is running, and the live table is retargeted before the block is
     the parasite's. The copies take about 10 ms between forwards, so a mount never
     stops Zen's waves.
  2. **The weights are copied in,** about 1.7 s for ~5.3 GiB at the staging pair's
     3.3 GB/s (§6 there).
  3. **The step graphs** are captured at the first mount only. The block's addresses
     never change, so every later mount reuses them.
- **While any call is awake it stays.** An awake call holds the mount whether anyone
  is talking or not: a quiet room is still a room someone can speak into, and a step
  that had to wait for a mount would be two seconds of a person talking to nothing. No
  cooldown runs and no rung takes it.
- **When every call is dormant, its cooldown runs.** `VOICE_COOLDOWN` = 60 s, the image
  generator's (`parasite_model.md` §9.4). A call waking inside the cooldown finds the
  mount standing and costs nothing. At the cooldown's end the mount unmounts and the
  zone takes the block back as expert slots (`WeightZone::return_lent`).
- **A mount is never refused for room.** The block was set aside at boot, so nothing
  has to be shed to place it.
- **So the card oscillates by time while a person is there, and gives the ground back
  when nobody is.**
  - **During an awake call:** each 80 ms the parasite's step runs, and Zen's waves run
    in the rest. No byte of either model moves; a switch costs what a stream switch
    costs.
  - **While every call is dormant:** the parasite takes no time at all, and after the
    cooldown no ground either. The card is Zen's entirely.
- **Two awake calls are a batch of two** in each step: one graph launch, not two. A
  dormant call is not in the batch.

**Why the expert zone and not the KV side** (`docs/voice_ground_compaction.md` §2).
Every guest so far stands on KV regions for one drain, with nothing forwarding. A
call's ground stands for hours beside Zen. On the KV side it would land as the
frontier and pin it there: compaction's frontier plan stops at the first live region a
tenant does not hold (`region_pool::frontier_relocations`). Every hole KV churn opened
below it would then be lost to the expert zone. Under other tenants that pinned it,
those holes have measured 700 to 2,300 regions on BlackWorld, 11–36 GiB. The voice
block costs Zen exactly its own size while mounted and nothing while not. It never
meets compaction, and it never moves.

**The zone accounts for the lent block.** While the block is lent, the zone's
capacity, the effective weight zone admission reads, and the resident fraction the
planner learns against all exclude it.

**The wave planner learns Zen's card, not Zen's card with a call on it.** The
parasite publishes its duty, an awake step's time over the 80 ms frame. The planner
divides learned forward times by `1 + duty`, and multiplies its projections by it
while a call is awake.

**A call is awake or dormant.**
- **Who counts.** A call is awake while at least one person other than the bot is in
  its channel. Other bots do not count: they do not talk to Zen. The count comes from
  `VOICE_STATE_UPDATE` on the main gateway, which the bot already receives
  (`GUILD_VOICE_STATES`, §4.1), and from the voice gateway's client connect and
  disconnect opcodes (11 and 13), whichever arrives first.
- **Going dormant.** When the last person leaves, the call is dormant from the next
  step boundary.
  - Its slot leaves the step's batch. With no awake call, the parasite's thread parks
    on its wake signal: no clock, no graph launch, no ring copy, no transcriber.
  - The output path sends the five frames of silence Discord asks for, then speaking
    off (opcode 5), and nothing after.
  - A voice turn in flight is cancelled as a barge-in is (§7.4), its spoken prefix
    sealed. No voice turn starts on a dormant call.
  - Through the cooldown the bot stays in the channel. The voice websocket's
    heartbeat and the UDP keepalive go on, on the host, so Discord keeps the
    connection; DAVE's group stays as it is. None of that touches the card. When the
    cooldown ends and the mount goes, the bot leaves the channel (§4.5).
  - The driver sees no awake call, so the gate's remedy 1 (a cap on Zen's wave
    launches, below) is off. With every call dormant, the mount's cooldown starts
    (above); once it unmounts, Zen's inference is exactly as it is with no voice at
    all.
- **Waking.** When a person joins, the call wakes.
  - **If the mount is gone,** the bot is out of the channel (§4.5). The person's
    `VOICE_STATE_UPDATE` on the main gateway starts the mount (above), and only once
    the graphs are captured and the slot is ready does the bot rejoin: the voice
    websocket, UDP and the DAVE handshake (§4.1, §4.3). Nothing of the person's is
    missed, because the bot is not shown as listening until it is.
  - **Its slot is reset:** the front end's position goes back to zero and its stream
    state to the role and voice prompts, which are replayed into the slot as at the
    call's start. The thread is not reset: what was said before is Zen's, not the
    front end's (§8).
  - The parasite's thread unparks and steps from the next 80 ms boundary.
  - **Inside the cooldown,** no weight moves and nothing is allocated: the slot, the
    graph and the rings are the standing mount's. Zen is ready before the person can
    speak.
- **`join_call` mounts at the act.** When a person asks Zen to voice, the mount starts
  as the act is taken, and the bot joins the channel when the mount is ready, as a
  rejoin does.
- **The thread stays open across dormancy and rejoins.** A seat's call that empties,
  unloads, and fills again is one call and one thread. The members it gains are added
  as they are heard.

**It keeps time, which no other mount does.**
- **The clock.** A step is due every 80 ms. A late step is not slower; it is silence or
  a stutter on the call.
- **Why it cannot share the driver's turn.** A wave of Zen's model can take longer than
  80 ms (prefill, a large decode wave), so the parasite cannot wait for the driver's
  next pass, as the vision tower does. Nor is it an LLM parasite that takes the card
  for a slice (§8 there): it never holds the card, only a few milliseconds of every
  frame.
- **Its own thread and stream.** It steps on its own thread and its own CUDA stream,
  created at the highest stream priority the device offers.
- **What the card's ordering means for it.** Its launches interleave with Zen's wave:
  the card's one ordering (`parasite_model.md` §1) holds for the models' work, and the
  parasite's step is ordered only against itself.
- **What it shares.**
  - **Memory:** its ground is the voice block, lent by the expert zone while it is
    mounted.
  - **The expert cache:** only the block it borrows. The front end is dense, so it
    routes no expert.
  - **The card:** it touches nothing of Zen's. Its only cost to Zen is the card's time
    during an awake call and the ground it holds while mounted.
- **The step is one CUDA graph** per batch width, captured at the first mount over
  the block's fixed buffers and kept for the process's life. A step costs one graph
  launch and the two ring copies (frame in, audio out). The text logits filter (§7.3) is in the graph, reading the forced token
  from a device word the talk turn's channel writes.

**The gate.** Build step 3 (§13) measures a step's p99 on BlackWorld while Flash-Next
forwards at its ordinary load. It must be **under 60 ms**, which leaves 20 ms of an
80 ms frame. If it is not, the remedies, cheapest first:
1. **Bound Zen's wave launches while a call is awake.** The driver caps a wave's width
   so that no single launch holds the card longer than a frame.
2. **A lower rung** for the depth transformer and the transcriber (`Q4_KO`).
3. **Haru-4B** in place of PersonaPlex: half the weights.

### 6.3 What it costs the card

BlackWorld's RTX PRO 5000, 72 GB, Flash-Next primary (`parasite_model.md` §3). The
parasite's ground, at the starting rungs (§6.1):

| | Size |
|---|---:|
| Front end, temporal transformer, `Q4_KO` | ~3.9 GiB |
| Front end, depth transformer, `Q8_0` | ~0.3 GiB |
| Mimi, `Q8_0` | ~0.1 GiB |
| Transcriber, `Q8_0` | ~1.0 GiB |
| Per-call state, two slots in `Q8_0` KV, and activations | ~1.3 GiB |
| **The parasite's ground** | **~6.6 GiB** |

The per-call state is the front end's K/V: 32 layers at d = 4096 over a context of
2,048 frames (about 164 s; PersonaPlex's own loader, measured at the port,
`models/moshi/config.rs`) is ~1.0 GiB a call in BF16, and ~0.53 GiB in this tree's
`Q8_0` KV format, which the call slots use. The transcriber's own state is checked
at its port (`docs/voice_ground_compaction.md` §7).

- **Where it comes from:** the voice block, slots directly above the expert zone's
  pinned rows, set aside at boot (`docs/voice_ground_compaction.md` §3). The zone is
  smaller by the block while a call is awake and through the cooldown after, and whole
  again once the mount goes. The KV side's reach into the zone is `N` slots shorter,
  call or no call.
- **What Zen pays while mounted:** on 72 GB that is a few percent of Flash-Next's expert
  working set. Build step 3 measures Zen's decode rate with and without the ground
  taken, and it is reported beside the gate.
- **What Zen pays while dormant past the cooldown:** nothing. No ground, no time.
- **What Zen pays during a call:** the parasite's step time per 80 ms, measured at the
  same step, and only while the call is awake. A dormant call costs Zen no time.

## 7. The link to Zen

### 7.1 Up: the person's words become a line

- **Where the words come from.** The transcriber reads the Mimi codes the front end's
  encode already made: one encode, two readers. Its words accumulate into the
  **current line** until it signals the end of a turn.
- **A line closes only once its words are written.** The transcriber writes a word about
  500 ms behind its speech and reads each frame one step late, so a line can close only
  after 640 ms (8 frames) of the mix below the speech floor. From then on it ends on the
  first of:
  - the transcriber's end-of-turn signal (head 2's first class ≥ 0.5);
  - 2 s with neither speech nor a new word, whatever the signal says. A word written
    after a line ends starts the next line's 2 s, so speech under the floor still arrives
    as whole lines rather than one line per word.
- **The signal decides, not the quiet, and not the front end.** Measured on LibriSpeech
  1272-141231-0000 through the emulated feed: the reader pauses 640 ms mid-sentence with
  the signal at 0.18, and at the end the signal crosses 0.5 two frames before the
  transcriber writes the last word. Ending on 600 ms of quiet cut that utterance into
  three lines. The front end speaks into the same mid-sentence pause, so ending on its
  answer cut it into two. The rule above hears it as one.
- **A line becomes a message** on the call's thread (§8), `from` the speaker (§5.3), with
  `origin: Voice { guild, channel }`.
- **It is said to the character, urgently,** as a DM line is (`EventKind::Talk`,
  `npc_conversations.md` §9). Zen's talk turn is woken by it.

**The front end does not wait for the line.** It hears the person directly and may start
its opening before the transcriber has finished (§7.3). The line is what Zen answers.

### 7.2 Zen's turn on a call

A voice turn is a talk turn (`npc_conversations.md` §6) with four differences:

1. **Reply first.** No decision fork runs before the voice decode. The turn is a `reply`
   on the call's thread, as a telling is (§6.2 there). The catch-up still runs, but on
   a live call the gap is the last line and there is nothing to summarise.
2. **The reply streams.** The voice decode hands each token to the call as it is
   decoded, through a channel from the talk turn to the parasite. Today a talk turn
   hands over its whole text when it seals. Streaming is an option of
   `send_turn_with_options_async` that the voice turn sets. The text sealed on the
   thread is still the whole reply, cut to what was spoken (§7.4).
3. **A voice template and a short line.**
   - **The template:** the `response` offer is `talk/voice/*`, from
     `responses/talk/voice/`. It asks for speech: short sentences, no markdown, no lists,
     numbers said as words.
   - **The cap:** `VOICE_TOKENS` = 160, about a minute spoken. The person can always
     ask for more.
4. **Acts after.** Once the reply is spoken, the decision fork of §6.2 runs on the turn
   just sealed, offered every act but `reply`, so a mission change or an order the call
   asked for is made. A call that asked for nothing decides nothing.

**Thinking is off** for a voice turn, as for every talk turn (§6.3 there). A question
that needs thought is the main loop's, handed over after the call, as a DM's is.

**The band is `Urgent`,** a person's conversation's (§6.5 there). The turn's frame and
sections seal at it.

### 7.3 Down: Zen's words, in the front end's voice

The front end's text stream is what it is about to say: its audio follows its text
tokens by a frame or two. **Forcing that stream makes the front end say Zen's words**, in
its own voice and its own timing. This is the mechanism, and it needs no training.

The stream is pads (3) between words. Each word opens with the **end of padding** (0) on
the step before its first piece, and its pieces follow on consecutive steps. The
reference's greedy reply to LibriSpeech 1272-141231-0000 is 69 pads, then `0`, then its
first word. A logits filter on the text head gives each step's text token one of three
sources:

| State | The text token may be |
|---|---|
| **Saying** (a queued word is open) | its next piece |
| **Forced** (Zen's words queued, the person quiet) | a pad, or the end of padding, which opens the next queued word |
| **Own** (otherwise) | anything, as the model chooses, for at most `FREE_TOKENS` = 6 word pieces since the person began speaking; then only a pad. A call opens with none, before the person has spoken |

- **Why the cap covers the person's speech.** Uncapped while the person spoke, the front
  end answered over them in full: "and that it's essentially a rather absurd and
  frightful thing to do", across the 6 s of 1272-141231-0000. Six pieces is a
  back-channel or an opening, not an answer.
- **Why a call opens with none.** With the allowance whole at the start, the sampler
  talked into the silence before the person had said anything, and the dialogue the
  model believed it was in never gave the turn back: through the 4 s after the person's
  line, the end of padding sat 6.5 nats below the pad.

- **Why the end of padding, not the piece.** A filter admitting "a pad or the next
  piece" offers the model a choice it is never trained to make: a word's first piece
  always follows the end of padding.

- **Own lets the front end back-channel and open.** It can say "mm" while the person
  speaks, and "yeah, so", "let me look" the moment they stop, with no facts of its own.
  - The role prompt tells it that what it says beyond an opening comes from the text it
    is given.
  - The cap keeps a front end that ignores its prompt from improvising an answer.
- **Forced lets the front end choose when, not what.**
  - **When:** whether a pad (a pause, a breath, the pace of speech) or Zen's next word
    comes now, for at most `WAIT_STEPS` = 4 steps (320 ms); then the filter opens the
    word. A front end that has already answered in its own words does not hand itself
    another turn, and without the bound would never say Zen's.
  - **What:** Zen's.
- **Measured through the emulated feed** (`npcd/src/discord/voice/tests_emulated.rs`,
  CPU, the `Q8_0` packs). A second slot is fed the front end's audio one frame late, so its
  transcriber hears what was said aloud. Queued "I hear you. Tell me more.", the
  front end opened "I" at the bound, opened "hear" itself on the next step, and was
  opened at the bound for each word after, about 400 ms a word. The echo heard
  "…AND IQ TELL ME MORE": the reply within 0.5 WER, its first words run together and
  "tell me more" exact. With its text capped, the front end's *audio* still spoke over the
  person: the echo heard "still think these adventures" that its text stream never
  wrote.
- **The queue.** Zen's tokens are detokenised, re-tokenised with the front end's
  SentencePiece vocabulary at word boundaries, and queued. A word Zen has not finished
  is held until its boundary.
- **The forced token lives on the device.** It is one word the filter reads inside the
  step's graph (§6.2), written by the parasite's thread from the queue. No readback.

Context Spanning reports this family of approach on full-duplex models without a
dedicated oracle stream ([arXiv 2609.33443](https://arxiv.org/pdf/2609.33443)). Whether
PersonaPlex's prosody holds up when its text is forced, and whether its turn-taking
still behaves, is the measurement of build step 5 (§13).

### 7.4 Interruption

- **The front end hears while it speaks.** When the person talks over it, its own
  frames go quiet within a step or two: that is the model's training, not a rule here.
  The call ends the forced state, clears the queue, and cancels Zen's voice decode.
- **The line sealed on the thread is what was spoken.** The call knows how far the
  forced queue was consumed, so the sealed reply is cut there and marked
  `(interrupted)`. Zen's next turn reads that it was cut off, and where.
- **A back-channel is not an interruption.** A sound from the person shorter than
  `BARGE_MS` = 300 ms, while the front end keeps speaking, leaves the queue alone. The
  front end itself decides whether it yields. The call only follows what its audio
  does.

## 8. The record

- **A call is a thread** in the character's world, `call:<guild>:<channel>`, named
  `<server> 🔊 #<channel>`.
  - It is a group, `named` and not `permanent`.
  - Its members are the character and everyone heard.
  - It is opened at `join_call` and closed when the call ends, then kept as a closed
    group is (`npcd_discord.md` §3). The bot leaving at an unmount and rejoining for a
    person does not end the call (§4.5).
- **Its lines are the transcriber's lines and Zen's spoken replies,** with `origin:
  Voice`. They are not posted to any Discord text channel: they were heard.
- **The journal.** The character's journal reads the call as it reads a DM: `heard`
  for the person's lines and `said` for its own (`npc_conversations.md` §5).
- **On ending,** the main loop is told the call is over, with its thread, so what the
  call asked for that the voice turn did not do is the mind's to do.
- **Audio is never written** to the substrate, a log, the trace or disk.
- **A call ends** in four ways:
  - the seat is given up by `leave_call` (§4.5);
  - the authority moves (§4.4);
  - the parasite cannot mount (the character says so on the thread that asked);
  - Discord closes the voice connection without a resume.

## 9. Code layout

| Where | What |
|---|---|
| `npcd/src/discord/voice/protocol.rs` | the voice websocket's opcodes and payloads, v8 |
| `npcd/src/discord/voice/gateway.rs` | the voice websocket task: identify, heartbeat with `seq_ack`, resume |
| `npcd/src/discord/voice/udp/` | IP discovery, the RTP header, the two AEAD modes, the 20 ms send clock |
| `npcd/src/discord/voice/dave/` | DAVE's opcodes, the frame codec, the key ratchet and transitions, over the MLS library |
| `npcd/src/discord/voice/opus.rs` | the `libopus` binding's encoder and decoder |
| `npcd/src/discord/voice/jitter.rs`, `mix.rs`, `resample.rs` | §5 |
| `npcd/src/discord/voice/call/` | a call: its task, the `ssrc` map, attribution, its trace |
| `npcd/src/discord/voice/feed.rs`, `framer.rs` | the emulated feed (a recording as the transport's 20 ms packets), and packets into the parasite's 80 ms frames |
| `npcd/src/discord/voice/line.rs` | the transcriber's pieces into the person's lines (§7.1) |
| `npcd/src/discord/voice/call.rs` | one call on a parasite slot: packets in, lines out, the character's words queued to be said |
| `npcd/src/discord/voice/apply.rs` | the call's world half: its thread `call:<guild>:<channel>` (`sim/phone/call.rs`), each line heard on it to the character (`WorldOp::CallLine`, `Origin::Voice`), the character's lines read back |
| `npcd/src/engine/talk/voice.rs` | the voice turn (§7.2): reply first, streaming, acts after |
| `npcd/src/engine/acts/` | `join_call`, `leave_call` |
| `candle-transformers/src/models/moshi/` | the front end: its pinned pack, temporal, depth, delays, the text-forcing filter |
| `candle-transformers/src/models/model_pack/pinned.rs` | `PinnedPack`: a guest's pinned GGUF and tokenizer, packed (shared with the vision towers) |
| `candle-transformers/src/sentencepiece/` | a SentencePiece `.model` written out as the `tokenizer.json` that encodes as it does |
| `candle-transformers/src/models/kyutai_stt/` | the transcriber: the front end's temporal transformer at its own size, its extra heads, Kyutai's decoding loop |
| `candle-transformers/src/models/mimi/` | the codec, read from moshi.cpp's GGUF under the names its code reads (`pack_names`, `ggml_names`) |
| `candle-transformers/src/models/voice/` | a call's 80 ms step over its slots: encode once, the front end and the transcriber, decode |
| `candle-conversation/src/guest/realtime/` | the realtime voice parasite: its thread over the call slots, stepping in lockstep with the frames handed in, parked with no call awake, its duty published (`host`); its mount and cooldown on the voice block, its stream and graphs (`parasite_model.md` §9.5) |

## 10. Licences

Checked before step 1 of §13, and the result written here:

| Part | Licence | What it asks |
|---|---|---|
| PersonaPlex-7B weights | NVIDIA Open Model License (gated) | commercial terms to confirm before a product ships on it |
| Moshi weights (PersonaPlex's base) | CC-BY 4.0 | attribution |
| The GGUF conversions (§6.1) | the weights' own; moshi.cpp's uploads add none | the weights' terms, as above |
| Kyutai STT 1B | CC-BY 4.0, to confirm | attribution |
| `libopus` | BSD-3-Clause | notice |
| OpenMLS / `mls-rs` / `davey` | MIT or Apache-2.0, to confirm | notice |

Haru-4B, Apache-2.0, is the way out if PersonaPlex's terms do not permit the product
(§2.2).

## 11. Tests

TDD, alongside each part (`AGENTS.md`). Codec and crypto assert raw bytes.

- **RTP:**
  - a header written and read back, against fixed bytes;
  - an inbound header with an extension and CSRCs parsed by its lengths.
- **Transport AEAD:** both modes, a fixed key, nonce and header, against fixed
  ciphertext.
- **DAVE:**
  - the frame codec against frames libdave produced;
  - the key ratchet's generations against fixed keys;
  - a group of three (ours and two libdave) agreeing a frame key across an add and a
    remove;
  - a transition's grace period.
- **The voice gateway:** a fake voice gateway (beside `discord/gateway/fake.rs`) drives
  Hello, Ready, Session Description, the DAVE handshake, a resume and a 4017 close.
- **Opus:** a fixed PCM frame encoded and decoded, against fixed packet bytes at a fixed
  bitrate and complexity.
- **Jitter and mix:** reordered, lost and late packets give a fixed output sequence.
- **Attribution:** the energy ledger splits a two-speaker span at the handover.
- **The front end:**
  - the port's logits against NVIDIA's reference implementation's on a fixed input,
    on the checkpoint's own weights (within 2e-4);
  - the pack's rung on real speech: a LibriSpeech utterance (`mimi/fixtures/speech/`)
    as the person's stream and the reference's own greedy reply as the front end's,
    every choice on the generated streams one the reference rates within a factor of
    three of its best;
  - the text-forcing filter on synthetic logits, so that Saying, Forced and Own
    each admit exactly their token sets, the cap holds over the person's speech, and
    a pause runs four steps before the filter opens the word.
- **The codec on real speech:** its codes the reference Mimi's (all eight codebooks
  at least 0.989, the 32 at a mean of 0.977), and its decoding of the reference's
  codes within 60 dB of the reference's.
- **The transcriber on real speech:** the three utterances heard within 0.15 word
  error rate overall (measured 0.103).
- **A call, live:** each utterance streamed through a slot one 80 ms frame at a time,
  heard as the batch transcriber hears it, the front end's audio every step after
  the first; two slots at once, each hearing its own, one reset for a third call, a
  slot fed silence hearing nothing.
- **The parasite's thread,** over a fake call: one step per frame in order, awake slots
  in lockstep, a dormant slot stepping nothing and the thread parked at zero duty,
  forcing reaching the slot.
- **Lines:** a line closes only after the transcriber's lag of quiet, ends on the
  end-of-turn signal with its last word, survives a mid-sentence pause with the signal
  low and the front end speaking into it, ends after 2 s of quiet whatever the
  signal says, and gathers words written under the floor after such an ending into one
  line.
- **The call's thread:** opened under its seat's id, opened again when closed; a line
  heard on it from its speaker, to the character, with the call as its origin; the
  character's lines after a seq read back in order; a call with no open thread takes
  nothing.
- **The emulated feed, end to end** (`npcd/src/discord/voice/tests_emulated.rs`, CPU):
  LibriSpeech 1272-141231-0000 in 20 ms packets heard as one line on the call's
  thread; the character's reply on the thread said word for word; and a second slot,
  fed the front end's audio one frame late, hearing the reply within 0.5 WER (§7.3).
- **The voice turn:**
  - the reply streams token by token;
  - a cancel mid-decode seals the spoken prefix, marked `(interrupted)`;
  - the acts-after fork runs on the sealed turn.
- **The parasite's ground:** within one mount, a call's slot taken and reset, with no
  allocation or free on the device between a call's start and its end.
- **The voice block:**
  - the startup fill puts the pinned rows at `[0, P)` and the block at `[P, P + N)`;
  - lending it moves the block's hottest experts onto colder ones' slots outside it,
    drops the rest, and leaves `[P, P + N)` a gap that `alloc` and retractions pass
    over;
  - returning it puts `[P, P + N)` back on the free list, taken first;
  - a serving retraction stops at `minimum_resident_slots + N` and a paused one at
    `P + N`, lent or not;
  - lent, the block is never read: a continuation taken with every byte of it set to
    `0xFF` matches one taken before the lend, token for token;
  - the zone's stats and the effective weight zone fall by exactly the block while it
    is lent;
  - two mounts place every tensor at the same address, and the second captures no
    graph;
  - the wave planner, fed forwards slowed by `1 + duty`, learns the layer time it
    learns with no call.

  The full list is `docs/voice_ground_compaction.md` §6.
- **Dormancy and the seat:** a fake main gateway's and voice gateway's joins and leaves
  drive the awake count.
  - The last person leaving parks the step thread with no launch after the boundary,
    sends five silence frames and speaking off, and cancels a voice turn in flight.
  - A person joining inside the cooldown resets the slot and replays the prompts, with
    no allocation, capture or weight copy.
  - The cooldown's end unmounts, returns the block to the expert zone, and sends
    opcode 4 with `channel_id: null`; the seat and the thread stay.
  - A person joining a seat's channel with the bot out mounts, and the bot's opcode 4
    join is sent only after the mount reports ready.
  - Another bot joining wakes nothing.
- **The gate** (`#[ignore]`, run on BlackWorld with the card alone, `real_cuda` rules):
  the parasite's step p99 with Flash-Next forwarding beside it, under 60 ms (§6.2).

## 12. Telemetry

Per call, on the trace (§4.4), and as a summary at INFO when the call ends:
- **Latency:** end of speech to first audio out, p50 and p99, measured at our socket.
  Discord's outbound leg is the one part not ours.
- **Interruption:** barge-in to silence.
- **Model time:** the front end's step p50 and p99, and the transcriber's lag.
- **Zen:** time from a line to its first token, and its tokens per second.
- **Packets:** in, out, lost and concealed.
- **Dormancy:** time awake, dormant and unmounted; mounts and unmounts; and each wake's
  time from the person's join to the bot's first step, split into the lend, the weight
  copy and the rejoin.

## 13. Build order

Each step ends with its tests and, where named, its measurement. Which steps are done,
their measurements and the next work are kept in `docs/npcd_discord_voice_progress.md`.

0. **npcd on BlackWorld.** BlackWorld rejoins npcd's cluster as a member that runs Zen's
   mind (§4.4), and Zen's talk turns decode on its card. The world's authority and
   Zen's text DMs are otherwise unchanged.
1. **The transport and DAVE.**
   - The voice websocket, UDP, both AEAD modes and the DAVE layer over the chosen MLS
     library.
   - The bot joins a voice channel, stays, and sends silence. A person in the channel
     hears nothing wrong, and Discord does not close it.
   - Licences checked (§10).
2. **Opus in and out.** The bot echoes the mix back, delayed 1 s: the person hears
   themselves, which proves the whole audio path both ways.
3. **The front end alone, as the voice parasite.**
   - The Moshi port and its quantized pack (§6.1), the mount and its cooldown, its
     the voice block (set aside at boot, lent and returned), the call slots, the step
     graph.
   - PersonaPlex talks on the call with its own role prompt and no Zen.
   - Dormancy and the seat: the call sleeps when the channel empties, the mount goes
     after its cooldown and the bot leaves, and a person joining mounts it and brings
     the bot back.
   - **Gate:** step p99 under 60 ms with Flash-Next forwarding. Reported beside it: Zen's
     decode rate with the block returned, lent with no call awake, and during an awake
     call; and a rejoin's time from the person's join to the bot's first step.
4. **The transcriber and the thread.** The person's lines land on the call's thread as
   messages to the character, attributed. Zen answers in text on the thread, which
   proves the turn before it is spoken.
5. **Zen's words, spoken.**
   - The streaming voice turn and text forcing.
   - **Measured:** first audio, Zen's first token, how natural forced speech sounds, and
     whether the front end's turn-taking holds when forced. The result decides §15's one
     open question.
6. **Interruption.** Barge-in, the cut line, the cancelled decode, back-channels left
   alone.
7. **Joining and leaving by the character's own acts,** the voice sample on the
   character page, and the call's telemetry.

## 14. Decided

- **Tandem:** PersonaPlex-7B speaks, and Zen's own model decides what is said (§2).
- **Transport and DAVE are ours,** MLS is a library's, Opus is `libopus` (§4, §5).
- **A quantized realtime parasite on BlackWorld only, mounted as the image generator
  is.** While a person is in the channel it holds its ground, quiet or not, so the call
  and Zen's inference alternate by time with no weight moved. It has its own stream and
  graph, gated at 60 ms (§6.1–§6.3).
- **It stands on the voice block,** expert slots directly above the pinned rows, set
  aside at boot: expert slots while it is unmounted, lent to it while mounted. The KV side
  never sees it, so it never pins the frontier or meets compaction, and its addresses
  never change (`docs/voice_ground_compaction.md`).
- **Dormant when Zen is alone, unmounted after the cooldown.** A call with no person in
  its channel steps nothing; 60 s later the mount goes and Zen has its 6.6 GiB back (§6.2).
- **The bot is in the channel only while Zen can hear.** It leaves when the mount goes
  and rejoins once a person's join has mounted it again: its arrival says Zen is
  listening (§4.5).
- **A call is a thread of words.** Audio is never stored (§8).
- **Reply first, act after,** thinking off, `VOICE_TOKENS` = 160 (§7.2).
- **Out of scope:**
  - stage channels;
  - video and screen share;
  - Zen calling a person unasked;
  - more than one character in one call. Two front ends in one channel would talk over
    each other.

## 15. Open

One question, answered by build step 5's measurement:

- **Does forcing the text stream give natural speech?**
  - **If it does,** nothing is trained.
  - **If it does not** (prosody flattens, or the front end loses its turn-taking when
    forced), the front end is fine-tuned on forced-text dialogues, KAME's recipe
    ([arXiv 2510.02327](https://arxiv.org/abs/2510.02327)). A simulator model writes the
    guidance stream for ordinary dialogue data, and the front end learns to follow it.
    That is a training run on BlackWorld, not a change to anything else here.
