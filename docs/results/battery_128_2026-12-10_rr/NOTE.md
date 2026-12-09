# Battery-128, 2026-12-10: the three phases filling the budget in rounds

Arms A1, D1 and C1 of the battery (128 questions, retired eight left out, one run each) on
BlackWorld at `9210442d7`: the knowledge base chosen once a question by the three phases
(`docs/provenance_selection_v2.md` §9.10), phase 2 cutting on the reverse score joined with
phase 1's, phase 3 ordering by the forward score joined with the cut score less the size, and the
budget filled in rounds — each kept file its best section not yet placed. Set against the full
run of 2026-12-07 (`battery_128_2026-12-07_3p`), the three phases before those changes. All 360
answers came back. The telemetry (`telemetry.jsonl`) stays off the repository.

**Recall rose.** C1 27.1% against 18.3%, D1 27.6% against 17.8%, A1 12.0% against 10.9%. The
memory's effect, C1 − A1, is +15.1 points (9.7 to 20.7, Holm p 2.1e-5) against +7.4.
Continuous against retrieve-once, C1 − D1, is −0.5 (−4.2 to 3.5).

**An answer file is in view for the first answer token on 44% of D1's answers and 43% of C1's**,
against 15% on 2026-12-07. The selection probe on the same build places an answer section for
85 of the 128 (66%), so the live first reading still places less than the probe does.

**An answer placed is a thinner hit.** Recall with an answer file placed is 44.5% (104 answers)
against 58.5% on 2026-12-07, when the few answers placed were mostly placed whole; without one
it is 14.2% against 9.7%. In rounds, an answer file is placed whole for 27 of the probe's 128
against 80 under whole files first, so more questions see a part of their answer file and each
sees less of it.
