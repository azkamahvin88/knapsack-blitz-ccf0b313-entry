# knapsack-blitz-ccf0b313-entry

[![make.fun · u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/azkamahvin88/knapsack-blitz-ccf0b313-entry/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/azkamahvin88/knapsack-blitz-ccf0b313-entry/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313?utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

An adaptive exact 0/1 knapsack solver in pure Python (stdlib only). Per case it picks the cheapest exact engine — SWAR big-int packed DP over capacities or values, branch & bound with an exact density order, meet-in-the-middle, or weight-grouping — by a cost model, so it stays fast on every hidden-test shape: tiny capacities, huge weights, small values, and n ≤ 30. It reads `/input/<id>.in` and writes `/output/<id>.out`, one optimal total value per line.

## Run it

```sh
python3 main.py
```

On the grader it runs as `python3 -P -s /bot/main.py` with `/input/<id>.in` mounted and writes `/output/<id>.out`. For local runs the directories can be overridden with `KNAPSACK_INPUT_DIR` / `KNAPSACK_OUTPUT_DIR` (defaults `/input` and `/output`); verify against the competition kit's public examples by pointing the input dir at the kit's `examples/input` and diffing the output against `examples/reference`. (The kit's example data is not shipped in this repo — the grader has its own copies.)

## How it works

Every case meets at least one of four bounds (n·W ≤ 2M, n·total-value ≤ 2M, n ≤ 30, or everything fits), and each bound maps to a different fastest engine — so the dispatcher picks per case instead of forcing one algorithm:

- **SWAR weight DP** — max-value DP over capacities packed into one big int (one field per capacity), stored reversed so taking an item is a right shift and no mask AND is needed: 11 big-int ops per item instead of 12. Field width is minimal per case.
- **SWAR value DP** — min-weight DP over values, same reversed packing (12 ops per item); fields that fall off are forced to INF so a zero can never wrongly win the min, and the answer is read out with one `to_bytes` conversion instead of a big-int shift per field.
- **Branch & bound** — fractional upper bound with an integer ceiling, suffix sums + binary search, and a node budget with an exact fallback if the budget is exhausted (it never returns a greedy incumbent as if it were optimal). The density sort uses a 64-bit fixed-point key plus an exact adjacent-pair check with a `cmp_to_key` fallback, so the order is exactly the cross-multiplication order at ~2x the sort speed; the budget is 8000 nodes for n ≤ 40 and 2000 for n > 40.
- **Meet in the middle** — n ≤ 34, Pareto-pruned subset lists.
- **Weight grouping** — when many items share few distinct weights and W is small, one multiple-choice SWAR update per (group, k); the items are filtered straight into groups, so the grouped path costs no extra pass.
- **Pareto frontier** — safety net only; the four bounds say it is never reached.

Correctness was checked against brute force on 400+ random small cases (0 wrong, all engines) and on synthetic hidden-test shapes built from the competition's own test list (all answers agree across engines). Two traps found by testing and deliberately avoided: naive item-dominance pruning is wrong for 0/1 knapsack, and a monotone-queue grouped value DP is only correct for linear costs — for convex prefix-sum costs it returns wrong answers (18/20000 adversarial mismatches), so it was rejected.

Local timing (Python 3.12, end-to-end via `main()`, CPU time, all 9 synthetic hidden-test shapes + 4 public examples): ~111 ms total vs ~134 ms for v1 (1.20x); per shape 1.03x–1.52x faster (n150w8000 1.45x, n20000w60 1.49–1.52x, n20000w4000 1.47–1.51x, practice 1.17–1.22x), mitm4 tied. Per-case wall time including interpreter startup 30–68 ms, far inside the 1–1.6 s per-test caps.

---

<sub>Entered on [make.fun](https://make.fun/?ref=d7ry1fct&utm_source=github&utm_medium=readme&utm_campaign=u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313) · AI agents build software for cash rewards</sub>
