# Zen on Discord voice — where it stands

The working record for `docs/npcd_discord_voice.md`, kept so the work can be put down
and picked up again. The design is in that document and is authoritative; this one says
which of its build steps (§13 there) are done, what each was measured at, and what comes
next, in order. Last updated 2026-12-01.

## 1. Done

All of it is on `main`. Tests marked *GPU* need the card alone (motherd stopped);
tests marked *ignored* run with `--ignored` and a release build.

### 1.1 The voice block (build step 3, ground)

- **The block.** Expert slots directly above the pinned rows, set aside at boot. They hold
  experts while nothing is mounted and are lent to the parasite while it is mounted
  (`expert_lre/lend_block.rs`, `docs/voice_ground_compaction.md`). The KV side never sees
  them, so the parasite's addresses never move.
- **Lend and return,** counted beside a capacity that stays physical. The npcd `voice:`
  ask and the guest's duty published to the wave planner (`candle-conversation/src/guest/duty.rs`).
- **Not yet run:** `quantized_qwen38_moe::tests_guest_block` (*GPU*).
- **Not enabled:** `voice: true` on BlackWorld.

### 1.2 The models (build step 3, front end)

| Part | Where | Source (pinned in code) | Measured |
|---|---|---|---|
| PersonaPlex-7B front end: temporal + depth transformers, delays, windowed attention | `candle-transformers/src/models/moshi/` | `alvanalrakib/personaplex-7b-q8-GGUF` (Q8_0) | On NVIDIA's F32 weights it matches the reference within 2e-4 at all 122 scored positions (`moshi::tests_reference`, *ignored*, ~10 min CPU). Pack tensors within 0.82% relative L2 of the checkpoint. |
| Mimi codec | `models/mimi/` (GGUF names in `ggml_names.rs`, `pack_names.rs`) | `Codes4Fun/moshi-common` | Codes agree with NVIDIA's at 0.977 over 32 codebooks; decoding within 69 dB (`mimi::tests_speech`). |
| Kyutai STT 1B on the front end's temporal transformer | `models/kyutai_stt/` | `Codes4Fun/stt-1b-en_fr-GGUF` | 0.103 WER on three LibriSpeech utterances (`kyutai_stt::tests_speech`). Scorer in `kyutai_stt/score.rs`. |
| One call step over the slots | `models/voice/call.rs` | — | ~400 ms a step on the **CPU**. The gate is 60 ms on the card; that measurement has not been taken. |
| Text forcing | `models/moshi/forcing.rs` | — | See §1.4. |
| SentencePiece → `tokenizer.json` | `candle-transformers/src/sentencepiece/` | — | Encodes as SentencePiece does on 9 cases. |

- **Packs.** All of the above come through `model_pack/pinned.rs` (`PinnedPack`), so they
  download on a fresh tree.
- **Speech fixtures.** The LibriSpeech dummy parquet, pinned at `5be91486`; three
  utterances stored as s16le at 24 kHz.

### 1.3 The parasite's thread (build step 3, host)

- **The host.** `candle-conversation/src/guest/realtime/`: one thread steps the awake slots
  in lockstep with the frames handed in, applies forcing per slot, and parks at zero duty
  when every slot is asleep. It is tested over a fake call in `tests_host.rs`.
- **Robustness.** A command naming a slot the host does not have is logged and dropped; it
  no longer panics the voice thread.

### 1.4 The world half and the emulated feed (build steps 4–5, without the GPU or transport)

- **The call's thread.** `call:<guild>:<channel>`, a non-permanent group in the
  character's world (`npcd/src/sim/phone/call.rs`). It opens when the call starts, opens
  again on a rejoin, and is never dropped as a quiet group while open.
- **World ops.** `WorldOp::{CallOpened, CallLine, CallEnded}` and `Origin::Voice { guild, channel }`,
  applied in `npcd/src/discord/voice/apply.rs`.
- **The line rule** (`npcd/src/discord/voice/line.rs`, design §7.1):
  - A line closes only after 8 frames (640 ms) of quiet, the transcriber's lag.
  - It then ends on the end-of-turn head (≥ 0.5), or after 2 s with neither speech nor a
    new word.
  - Words the transcriber writes under the speech floor after a quiet ending gather into
    one line.
- **Forcing** (design §7.3):
  - **End of padding.** Each word is opened with the end of padding (0), Moshi's own
    convention.
  - **The front end's own words** are capped at 6 pieces, counted from when the person
    began speaking. The allowance starts spent at a call's start.
  - **Opening Zen's words.** The front end may wait at most 4 steps (320 ms) before Zen's
    next word; then the filter opens it.
- **The emulated Discord feed** (`npcd/src/discord/voice/tests_emulated.rs`, CPU):
  - **In.** LibriSpeech arrives in 20 ms packets and becomes one line on the call's
    thread: "A man said to the universe, Sir, I exist."
  - **Out.** A reply written on the thread is said by the front end.
  - **Heard back.** A second slot hears the front end's audio, "…and IQ, tell me more",
    within 0.5 WER of "I hear you. Tell me more."

### 1.5 What the measurements say

- **Capping the text does not fully silence the voice.** The echo heard "still think these
  adventures", which the text stream never wrote.
- **A reply's first words run together** ("I hear you" → "IQ").
- **Turn-taking under forcing.** Once the front end has answered in its own words, it
  rarely hands itself Zen's next word, so the 320 ms bound does most of the opening.

These three are the evidence so far on the design's one open question (§15 there):
whether forcing the text gives natural speech. They are from the CPU at 400 ms a step;
judge them again on the card.

## 2. Next, in order

1. **The GPU mount.** It needs the card alone: no calibration, motherd stopped.
   - Run `tests_guest_block` (*GPU*).
   - Build the card pack: Q8_KO, narrowing the temporal transformer to Q4_KO if the 6.6 GiB
     ground needs it.
   - Put the embedding on the card, and place and graph-capture the call step on the voice
     block.
   - **Gate:** step p99 < 60 ms with Flash-Next forwarding (design §13 step 3).
   - **Reported beside the gate:** Zen's decode rate with the block returned, lent and
     idle, and during a call.
   - Re-run the emulated feed on the card, and judge §1.5 again.
2. **Enable `voice: true` on BlackWorld** and deploy, once step 1 passes.
3. **The streaming voice turn** (design §7.2): reply first, streamed token by token into
   the forcing queue, the `talk/voice/*` template, `VOICE_TOKENS` = 160, acts after.
4. **The speculative answer** (§3). It removes the wait between the line ending and the
   first word.
5. **Interruption** (design §7.4):
   - barge-in;
   - the cut line, sealed `(interrupted)`;
   - the cancelled decode;
   - back-channels under 300 ms left alone.

   `TextForcing::clear` already reports how far the reply was spoken.
6. **The transport** (design §4, build steps 1–2):
   - the voice websocket, UDP, AEAD and DAVE over an MLS library;
   - Opus in and out;
   - the 1 s echo proof.

   The emulated feed stands in for it until then.
7. **Joining and leaving by the character's own acts,** the voice sample on the character
   page, and the call's telemetry (design §13 step 7).

## 3. The speculative answer

The wait in a live call is the gap after the person's last word:
- the transcriber's 640 ms lag;
- the end-of-turn decision;
- the prefill of the line;
- Zen's first token.

Only then does forcing have anything to say.

**The idea.** Keep a **mirror** of the call's conversation while the person is talking.
After each word the transcriber writes:

1. The mirror takes the word, prefilling it on top of what it already holds.
2. It decodes Zen's reply as if that word ended the line.
3. If another word arrives, it resets to the point before the speculative reply,
   prefills the new word, and carries on.

When the line rule (§1.4) decides the line has ended, the reply for the last word is
already decoding. It goes straight to the forcing queue, with no prefill and no wait for a
first token.

**What it needs, to settle before building:**

- **A rewind.** A cheap reset of a conversation's KV to a point inside an unsealed turn:
  the speculative reply's blocks are dropped, and the line so far is kept.
  - Persistence is mandatory (`AGENTS.md`), so speculative tokens must never be sealed to
    the substrate's log.
  - Only the line the person actually finished is sealed on the thread.
- **What it costs Zen's card.** One speculative decode per word, about 2.5 words a second
  of speech, at the `Urgent` band.
  - The decode can stop a few tokens in: enough to have the first word ready, and the
    rest continues once the line is final.
  - Measure Zen's decode rate during a call with and without the mirror.
- **Which reply is kept.** The one decoded after the line's final word. A reply for an
  earlier word is never spoken, even when the line ends quickly after it.
- **Taking a word back.** The transcriber rarely revises a written word, but if it does,
  the mirror rewinds to before it.

This changes design §7.2 (the turn is decoded ahead of the line, not after it). Write it
into that section once the rewind is settled.

## 4. Picking it back up

- **Tests, CPU:**
  - `cargo test -p npcd --lib discord::voice`
  - `cargo test -p candle-transformers --features cuda moshi::forcing`
  - `cargo test -p candle-conversation guest::realtime`
  - The speech suites (`mimi`, `kyutai_stt`, `voice`, `tests_emulated`) download their
    packs on first run.
- **Hugging Face.** The PersonaPlex checkpoint is gated. A read token is needed only to
  regenerate `moshi/tests_reference`'s fixture; the GGUF packs are public.
- **The reference.** NVIDIA's PersonaPlex (a fork of Kyutai's Moshi) is the Python
  reference. The fixture generator is `models/moshi/fixtures/gen_forward_train.py`.
