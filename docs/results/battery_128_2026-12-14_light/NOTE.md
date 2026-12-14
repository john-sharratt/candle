# Light battery, 2026-12-14: C1, one run, reasoning kept

BlackWorld, build 515b180a2: the reasoning windows, with the cadence counted per
turn. 120 answers, no errors.

The first light battery (`zend/examples/dependency_battery/main.rs`). It is also the
first run whose lines keep each answer's reasoning (`reasoning`, c47b05203). C1 runs
without tools, so every answer is one turn and the per-turn cadence fix does not
touch it.

| | 12-13 (3 runs) | 12-14 (52 answers) | This run |
|---|---:|---:|---:|
| Recall | 35.1% | 35.9% | **36.7%** (30.6–43.0) |
| Answer file placed at the opening | 60.3% | 61.5% | 60.0% |
| Placed for the first answer token | 60.3% | 69.2% | **65.0%** |
| Opening's misses brought in | 0.7% | 20.0% | **12.5%** |
| Recall, an answer file placed | 48.3% | 47.1% | 48.9% |
| Recall, none placed | 14.4% | 13.9% | 14.1% |

The reasoning windows lift placement by 5 points between the opening and the first
answer token. Recall moves little: the files they bring in are read no better than
the rest.

## How a failed answer ends

A think block **states a gap** when it says what it does not have: "I don't have",
"isn't provided", "can't confirm", "I should be honest that…".

| Answers | n | States a gap | In the block's last 30% | The gap names a file or identifier |
|---|---:|---:|---:|---:|
| Recall 0 | 46 | **91.3%** | 82.6% | 69.6% |
| 0 < recall < 1 | 58 | 69.0% | 65.5% | 50.0% |
| Recall 1 | 16 | 43.8% | 37.5% | 43.8% |
| Recall 0, answer file placed | 14 | 92.9% | 92.9% | **85.7%** |
| Recall 0, none placed | 32 | 90.6% | 78.1% | 62.5% |

A failed answer ends the same way nine times in ten: the reasoning names what it is
missing, often by file or identifier ("the `paged-latent/` directory is mentioned …
but its contents aren't provided", "lines 179-355 are missing", "I should search for
`blank_bans`"), then decides to answer with what it has ("I should be honest…", "I
should state what I know and note what I can't confirm"). The block's last lines
open "I should be", "Let me be", "I should tell", "I don't have", "Let me search".

- **The exit is a decision to stop, made right after the model says what it needs.**
  The gap sentence is the query a branch point wants: the model wrote down the next
  hop and closed the block.
- **When the answer file is placed and still missed, the model says it lacks it**
  (85.7% name what they lack). The file is in the slot; the model does not know it
  holds it: the reading gap of §9.12, visible in its own words.
- Direct questions that failed reasoned less (median 290 tokens); multi-hop ones that
  failed reasoned more (845), against 407–508 for successes.

`telemetry.jsonl` and `fig_9_6_telemetry.csv` are not committed.
