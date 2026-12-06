# Battery-128, 2026-12-05: the phase-1 baseline

The full battery (128 questions, retired eight left out, 10 arms, one run) on BlackWorld, with
the knowledge base selected by phase 1's scan alone and calibration windows in the gallery
(6 a section). It is the baseline the three-phase run is set against.

**What stands:** every recall figure (Figure 9.12-1), the effects (9.12-2, 9.12-2b), R1's
retrieval and T1. Recall was scored from each answer's text.

**What does not:** everything read back from the daemon after an answer. The battery read the
conversation the moment the chat answer returned, while the turn was still being sealed
(fixed in `e14723b4e`), so:
- 599 of the 1,200 answers recorded no projection points and no reasoning length — most of
  the seeded arms' (B1 104 of 120, C1 96, D1 98), fewer of the others' (B0 19, C0 53);
- §6.5's placement rates, Figure 9.12-6 and the in-view table count those answers as placing
  nothing;
- **P1 is void**: its files are what C1's turn placed, read back the same way, so it was
  handed 0.6 files a prompt and its 1.1% recall measures an empty prompt, not provenance.

The run was also slow: the battery's K/V and the gallery's calibration windows conceded the
expert zone to a mean of 23 GiB of the 62 GiB the model loads with.
