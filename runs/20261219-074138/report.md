# Depth 3 and the random-encoder control — run 20261219-074138

60 depth-3 tasks (seed 909), ~24 tools per task, budget 300 checks (depth 1 all, depth 2 best 24, beam 12), 24 calibration probes per task, block 8.

Task filter: rejected 40 where a shorter program fits, 0 not expressible in the visible tools.

## Solved on held-out test pairs, by checks allowed

| arm | 40 | 60 | 100 | 150 | 200 | 300 | fit-but-wrong | encoder calibration s | search s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| qwen | 0 | 25 | 35 | 40 | 42 | 47 | 0 | 426.7 | 217.47 |
| qwen_random | 0 | 25 | 28 | 35 | 41 | 47 | 0 | 422.8 | 195.15 |
| pixels | 0 | 24 | 34 | 37 | 41 | 45 | 0 | 1.4 | 1.86 |
| qwen_shuffled | 0 | 2 | 2 | 2 | 4 | 7 | 0 |  | 67.14 |
| qwen_random_shuffled | 0 | 1 | 2 | 2 | 5 | 8 | 0 |  | 68.86 |
| pixels_shuffled | 0 | 0 | 0 | 0 | 1 | 5 | 0 |  | 2.05 |
| blind | 0 | 0 | 5 | 11 | 11 | 14 | 0 |  | 0.38 |
| random | 0 | 1 | 2 | 4 | 6 | 7 | 0 |  | 0.43 |
| exhaustive | 0 | 0 | 0 | 0 | 0 | 0 | 0 |  | 3.24 |

Exhaustive brute force (no budget): 60/60 right, median 2104 checks to the first fitting program, 3.24 s for all tasks on this CPU.

## How to read it

- **qwen vs qwen_random** is the question: same architecture, block, text, atlas and search. Only the weights differ. If they tie, the ranking comes from geometry, not pretraining.
- ***_shuffled** keeps each encoder's geometry but swaps tool names. It should collapse.
- **exhaustive** is the cost baseline. A ranker is only worth its calibration seconds if checks are expensive; its number of checks is what a ranker must beat.
- fit-but-wrong: the program fits all three examples and fails the test pairs (underdetermination).
