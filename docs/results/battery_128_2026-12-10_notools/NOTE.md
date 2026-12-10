# Battery-128, 2026-12-10: each question asked alone, on a turn with no tools

Arms A1, D1 and C1 of the battery (128 questions, retired eight left out, one run each) on
BlackWorld at `c2a3dd234`. The memory arms now ask each question alone, with no instruction ahead
of it (`7d7a9229f`). A turn with no tools is shown no tool and runs none (`8cefd20dc`,
`c2a3dd234`):
- its persona and reasoning stance are wordings that name no tool, and the journal's
  introduction, which sends the model to `journal_read`, is left out;
- the tool-call opener is banned from its sampling, and a call written anyway is answered that
  the turn has no tools;
- its seed leaves out the anchor documents that mention calling a tool, which here are
  `candle/AGENTS.md` and `yenbot/AGENTS.md`.

Set against the run of the same day at `9210442d7` (`battery_128_2026-12-10_rr`), which asked
every question behind the instruction. The telemetry (`telemetry.jsonl`) stays off the
repository.

**Recall rose again.** C1 33.1% against 27.1%, D1 32.4% against 27.6%, A1 8.4% against 12.0%.
The memory's effect, C1 − A1, is +24.7 points (18.6 to 31.2, Holm p 7.6e-9) against +15.1.
Continuous against retrieve-once, C1 − D1, is +0.7 (−3.0 to 4.3). No answer called a tool.

**An answer file is in view for the first answer token on 49% of D1's answers and 52% of C1's**,
against 44% and 43% with the instruction, which took part of the question's reading window. The
selection probe on the same selection places an answer section for 85 of the 128 (66%).

**Six answers failed**: questions d22 and t31 under all three arms. Each failed at selection
with "stream 7455802929125080805's chunks never cover its 1823 tokens". That is one stored
section whose chunks are incomplete, which both questions shortlist. The run of the same morning
had no such failure. It is most likely a seal cut off when motherd was stopped twice during the
day's re-ingest, and it is left to be found and sealed again.
