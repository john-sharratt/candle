# Battery-128, 2026-12-07: the three phases live

The full battery (128 questions, retired eight left out, 10 arms, one run) on BlackWorld at
`b6cd5333e`: the knowledge base chosen once a question, at its first reading, by the three
phases (`docs/provenance_selection_v2.md` §9.10), with no calibration questions in the gallery.
Set against the phase-1 baseline of 2026-12-05.

Every figure read back from the daemon stands: the battery waited for each turn to be
recorded (`e14723b4e`). One answer of 1,200 failed (T1 on a16: its tool loop ran past the
20-minute limit on all three tries). The telemetry (`telemetry.jsonl`, 162 MB) stays off the
repository.

**Recall fell.** C1 18.3% against 31.5%, C0 16.7% against 34.4%, B0 16.4% against 30.4%,
D1 17.8% against 29.3%. The memory's effect, C1 − A1, is +7.4 points against +20.7. P1, valid
for the first time, was handed an answer file for 3 of 120 questions (hit@k 2.5%); the sweep
the phases were tuned on placed one for 42 of 128.

**The live choice is not the sweep's.** The first readings chose nearly the same files for
unrelated questions — a conventions journal and a Battle Cities journal led most lists in the
log. The live question window is the turn's user half from its first token, read by its head
(at most `LOCK_QUESTION_ROWS`, 72): the battery's instruction (`prompt::PREFIX`, ~30 tokens,
the same for every question) and the template come first, so a large part of what the phases
score is the same for every question. The sweep captured the question's text alone. This is
the leading explanation and is not yet confirmed.

**The card was lighter.** KV arenas held 5.3 GiB on average (17.2 GiB in the baseline), and
the expert zone kept 33.6 GiB on average (23.4 GiB). With no calibration windows in the gallery,
the expert zone was conceded less.
