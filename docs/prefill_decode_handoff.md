# The prefill → decode handoff

How a turn whose prompt has finished prefilling becomes a decoding sequence,
and what is done when the card cannot take it into decode.

## 1. What happens now

1. The last chunk of a prompt lands (`prefill/wave_step.rs`), the wave group
   completes (`prefill/wave_run.rs::complete_wave_group`), and the first token
   is sampled while the wave still holds its logits row
   (`prefill/first_samples.rs::sample_first_rows`, `PrefillEnd::Sampled`).
2. `promote_finished_prefills_to_decodes` (`first_samples.rs`), called after
   every decode step and every loop pass, takes the finished prefills out of
   `active_prefills` and hands each to `finish_first_sample`, which streams the
   first token and inserts the sequence into `active_decodes`.
3. **No admission check runs at that moment.** The decode the prompt will run
   was priced once, when the prompt was admitted (`decodes_after: true` →
   `WaveRate::decode_would_carry`); by the time it finishes, minutes later on a
   long prompt, the card it was priced against is gone. `gate::may_start_decode`
   is reachable only through `Kind::Decode`, which nothing queues, and
   `WaveRate::judge_promotion` — written for exactly this moment — runs only in
   tests.

A long prefill therefore always joins decode, whatever it costs the decodes
already running: its K/V and recurrent state stay on the card, its decode rows
widen every step, and on a card short of expert ground the zone concedes to
make room for it.

## 2. What it does instead

At promotion, before the first token is streamed, a **large** finished prefill
— one whose prompt is at least `handoff.large_tokens` tokens — is judged for
decode the way an admission is: against the device's headroom now
(`Headroom`, as the admission pass builds its `room`) and the rate model
(`WaveRate::judge_promotion`, with the residency before and after the turn joins
decode). A turn the judge admits joins decode as today.

A turn the judge refuses is **set aside** with probability
`handoff.park_chance`, and joins decode as today otherwise:

1. Its prompt half is sealed to the substrate as the turn's user half — the K/V
   and the recurrent state exactly as a seal writes them — with the first token
   it sampled recorded beside it, and marked *awaiting decode*. It is not a
   finished turn: no assistant half is written, and a reader of the timeline
   sees the turn as pending, not as an empty answer.
2. Its slot is released, and its sampling state returned the way an abandoned
   promotion returns it.
3. It is requeued as a **resume**: when admission next takes it, its view is
   rebuilt from the substrate as any turn's is — the prompt half restored from
   its stream, never prefilled again — its recurrent state unparked from the
   record, and it enters decode with the recorded first token as its first
   streamed token. Sampling is deterministic from there, so the turn reads as if
   it had never left.

Nothing a client sees changes but when the first token arrives.

## 3. Why a chance and not a rule

The behaviour has never run against real load, and whether setting a turn
aside pays depends on the load: a card full of long background decodes gains
from it, a card serving one live conversation only delays that conversation. A
probability lets the tuner step it like any other lever (`throughput_tuner`)
and find where it starts to pay, rather than a switch that is either never on
or always on. At `0` — the default, for both resident and streaming cards — the
handoff is today's.

## 4. Tunables

| Name | Default | Range | What it sets |
|---|---|---|---|
| `handoff.large_tokens` | 4096 | 256 – 131072 | The least prompt a turn is judged at the handoff for. A short prompt never pays a seal and a resume. |
| `handoff.park_chance` | 0 | 0 – 1 | The probability a refused turn is set aside rather than joining decode. |

## 5. What it reuses

- The judge: `WaveRate::judge_promotion` (`admit/rate/judge.rs`), made a
  production path, and the `Headroom` the admission pass builds.
- The seal writer: `perform_seal_and_write` (`perform_seal.rs`), with the
  awaiting-decode marking in place of an assistant half.
- The requeue: `prefill_queue.push_front` (`prefill/admitting.rs`), carrying a
  resume rather than a fresh prompt, so `begin_prefill` does not restart it at
  offset 0.
- The resume: `unpark_from_record` (`recurrent_park.rs`) and the view rebuild
  every turn's projection already runs.

## 6. Insertion point

`first_samples.rs::promote_finished_prefills_to_decodes`, after `ready` is
built and before the `finish_first_sample` loop — before the first token is
streamed, so a turn set aside never shows a token it does not then continue.

## 7. Tests

- A refused large turn at chance 1 is sealed awaiting decode, its slot freed,
  and resumes into decode with the same first token and the same tokens after
  it as a turn that was never set aside.
- At chance 0 the handoff is byte-for-byte today's.
- A turn under `handoff.large_tokens` is never judged.
- A turn the judge admits joins decode at any chance.
- A pending turn is never read as an answered one by the timeline's readers.
