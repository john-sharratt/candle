# Question genres: the battery against calibration, 2026-12-14

Every calibration question on BlackWorld (241,871, `GET /v1/substrate/zend/calibrations`)
against the 120 battery questions of the 12-14 light run (C1, build 515b180a2). The 42 misses
are the questions with no answer file placed at the first answer token.

Each question is sorted into genres by the same rules for both sides (regex over the question's
text). A question can fall into several genres. The shares are indicative, not exact.

## The genres

| Genre | Calibration | Battery | Battery misses |
|---|---:|---:|---:|
| Names an identifier in backticks | 81.5% | 35.8% | 45.2% |
| Names no identifier | 18.5% | 64.2% | 54.8% |
| **Describes a thing, asks for its name** | **0.8%** | **55.8%** | **52.4%** |
| Several things asked at once | 18.8% | 90.8% | 92.9% |
| Describes, and asks several names at once | 0.27% | 50.0% | 45.2% |
| What calls / uses X | 14.0% | 45.8% | 59.5% |
| Where is X defined | 6.0% | 35.8% | 45.2% |
| **Event or sequence** ("when X happens, which…") | **4.9%** | **24.2%** | **26.2%** |
| **Spans Rust and CUDA** | **0.3%** | **15.0%** | **11.9%** |
| **States there is no call path** | **0.0%** | **5.8%** | **9.5%** |

## What is missing

1. **Describe, then ask for the name.** This is the reverse lookup: a role, behaviour or
   contract is described, and the question asks what it is called. Half the battery asks this
   way, and calibration almost never does. Every code, kernel and config prompt requires each
   question to name, exactly as written, the function or type it asks about, so the genre is
   excluded by the prompts themselves.
2. **Event or sequence chains.** "When X happens, which call does A, which method then B, what
   wakes C": a path through several files, asked by its steps. The battery asks this five times
   as often. Calibration's few are within one file.
3. **Contracts with no call path.** One format, constant or layout kept in step by code that never
   calls each other: Rust and CUDA, or three unrelated writers. The `assumptions` prompt asks
   about this, but from a named constant and only as far as the one file shows.

## What is present but thin: direct questions

The genre of the direct questions, "where is X defined, and which files call it", is in
calibration. For the 19 direct misses, the identifier asked about appears in its answer files'
calibration questions for only **15 of 43 answer files**. A defining file names it sometimes. A
calling file almost never does: the `calls` prompt asks at most 8 questions, one per 1,000
tokens, spread over everything the file uses.

The facts several transitive misses need are absent from their answer files' calibrations
entirely. Each of these appears in 0 calibration questions:
- `set_free`, `recycle_head`, `try_claim_one`;
- `landed_ahead`, `pin_pad`;
- `wait_doorbell`, `moe_live_cpu_wait`;
- `append_turn_index_page`, `TierBlocked`.

## Where the gap lies

The battery's answer files are code and kernels, and so are the genres' gaps. Prompts added to
the documents' profile alone (`docs/calibration_experience.md` §5.1) would not reach them.

## Method

`genres.py` (scratchpad; not kept) parsed `battery.yaml` and `answers.jsonl` from git and the
calibration dump, classified each question by regex, and counted, per missed question, the
calibration questions of its answer files that name each expected item.
