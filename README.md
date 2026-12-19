# GridPuzzlesOpus

Two questions left open by [GridPuzzles](https://github.com/anttiluode/GridPuzzles)' navigator run:

1. **Depth 3.** At depth 2 the navigator was correct but pointless: one check costs 33 µs, and trying every
   depth-2 program on all 100 puzzles takes about 2 s, against 795 s of Qwen calibration. Does ranking pay
   off when the search is deep (about 24 tools, so 24³ ≈ 14,000 three-step programs per puzzle)?
2. **Random-encoder control.** Is Qwen's advantage pretrained knowledge, or the geometry of any big network?
   `qwen_random` is Qwen3-1.7B's exact architecture, block 8, same text, same atlas and search, with random
   weights. Only the weights differ.

## Run

```
python3.13 deep.py                        # pixels + Qwen3-1.7B + random-weight Qwen3, 60 tasks, RTX 3060
python3.13 deep.py --tiny --tasks 8       # plumbing only: tiny random model, no download
python3.13 test_deep.py                   # CPU tests, NumPy only
```

Results go to `runs/<time>/`: `report.md`, `report.html` (curve of puzzles solved by checks allowed) and
`results.json` (every arm, every task, checks, seconds, the first three programs tried). The files are
rewritten after each encoder, so a stopped run keeps what finished. Expect roughly half an hour or more on
the 3060: each Qwen arm calibrates its atlas per puzzle, because the colour tools change with each palette.

## What is compared

All arms share one search: try every single tool, then the arm's best 24 two-step programs, keep 12 reached
states, then extend those in the arm's order until 300 checks are spent. Every program execution is a check.
Only the judge sees the two held-out test pairs.

| arm | ordering |
|---|---|
| `qwen` | Qwen3-1.7B residual after block 8, atlas as in GridPuzzles' navigator |
| `qwen_random` | same, random weights (the control) |
| `pixels` | colour one-hot on a 6×6 relative grid + log size |
| `*_shuffled` | each encoder with tool names permuted (geometry kept, meaning destroyed) |
| `blind`, `random` | fixed or random order, no encoder |
| `exhaustive` | every program in fixed order, no budget, timed: the cost a ranker must beat |

Tasks come from `grids.py` (unchanged from GridPuzzles) at depth 3 with colour tools. A task is kept only if a
three-step program over the visible tools fits its three examples **and no shorter program does**. The seed
909 run rejected 40 of 100 generated tasks because a shorter program fit.

## Preview: pixel arms only (cloud CPU, real run, not Qwen)

[`runs/20261219-053113_pixels_preview`](runs/20261219-053113_pixels_preview/report.md). Same 60 tasks the
default command makes; the 3060 run reproduces these rows exactly (same seed, deterministic).

| arm | 40 | 60 | 100 | 150 | 200 | 300 checks |
|---|---:|---:|---:|---:|---:|---:|
| pixels | 0 | 24 | 34 | 37 | 41 | **45** |
| pixels_shuffled | 0 | 0 | 0 | 0 | 1 | 5 |
| blind | 0 | 0 | 5 | 11 | 11 | 14 |
| random | 0 | 1 | 2 | 4 | 6 | 7 |

Exhaustive brute force solves all 60 with a median of **2,104 checks** to its first fitting program, in 2.07 s
for all 60 on this CPU. No program fit the examples and failed the test pairs at depth 3 in this set.

Verified so far: at depth 3, cheap pixel geometry puts the right program within 300 checks in 45 of 60 puzzles,
where exhaustive needs a median of 2,104, and shuffling tool names drops it to 5. Still a cost note: with
checks this cheap, exhaustive is faster in wall time (2 s total). The ranker matters only when a check costs
more than a few milliseconds.

Open: whether `qwen` beats `pixels`, and whether `qwen` beats `qwen_random`. That is the 3060 run.

## Lineage

GridPuzzles (world, navigator atlas) → this repo. Atlas and bearings idea from LooseQualia3 via
GridPuzzles/navigator.py. Part of the [Genealogy](https://github.com/anttiluode/Genealogy) atlas.
