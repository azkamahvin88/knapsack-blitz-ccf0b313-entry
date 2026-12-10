# 0/1 Knapsack Blitz — Limber Kernel v2

Adaptive exact solver for the 0/1 knapsack, pure Python, standard library
only. Reads one batch of cases from `/input/<id>.in`, writes one optimal
total value per line to `/output/<id>.out`.

## Why adaptive

Every case meets at least one of four bounds (small `n * W`, small
`n * total value`, small `n`, or everything fits), but no single engine is
fastest on all four shapes. The solver therefore picks the cheapest exact
engine per case instead of forcing one algorithm on the whole batch. The
pick is a cost model over packed big-int word operations, with branch &
bound tried first where it is known to finish inside its node budget.
Nothing is ever answered approximately: a budget that runs out falls back
to another exact engine, never to a greedy incumbent.

## The engines

**SWAR packed DP over capacities.** The value for every capacity is packed
into one big integer, one field per capacity, with a guard bit on top of
each field. The fields are stored reversed, so taking an item is an
add-then-shift to the right: fields that fall off the low end disappear by
themselves and no masking after the shift is needed. Field width is minimal
per case — one guard bit over the bits the largest achievable total needs —
so no field's add can ever set its guard bit and the field-wise max stays
exact. The field-wise max itself uses the subtract-and-spread select
(guard bit down the field with one subtraction, then an xor select), no
multiply. The packed value is non-decreasing in capacity, so the answer is
the field for capacity `W` itself — the lowest field — with no scan.

**SWAR packed DP over values.** Same packing, but each field holds the
smallest weight achieving exactly that value, with an unreachable marker
where no subset reaches the value. Taking an item is the same add-then-shift;
the fields that shift in at the top (values too small to come from taking
the item) are filled with the unreachable marker, so a shifted-in zero can
never wrongly win the minimum. The marker sits one bit below the guard bit,
so even the marker plus the heaviest single item can never set a guard bit
and corrupt the field-wise min through a borrow into the neighbouring
field. The answer is read out with a single SWAR comparison instead of a
per-field scan: adding a constant to every field sets the guard bit exactly
where the weight exceeds the capacity, and the lowest field whose guard
stayed clear is the largest achievable value.

**Weight grouping.** When few distinct weights carry many items, the values
of each weight group are sorted descending and one multiple-choice update
per (group, count) replaces a whole run of per-item updates. Every option
of a group is computed from the DP as it stood before the group, so no
group is ever taken twice. The grouped path is taken only when the option
count is well under half the item count; otherwise the sort and setup cost
more than the updates save.

**Branch & bound.** Density order from a 64-bit fixed-point key, with an
exact adjacent-pair check that falls back to a full exact sort when it finds
an inversion — or an exact density tie with the smaller value first, because
ties must break by value descending or the search wastes its budget
shuffling equal-density items instead of pruning. The upper bound is the
fractional fill with an integer ceiling, located with prefix sums and binary
search. The node budget is 8000 for `n <= 40` and 2000 above that, and
exhausting it raises an internal exception the dispatcher catches: the case
falls through to the next exact engine. The greedy incumbent is computed
first in density order, but it is only ever a lower bound for pruning —
never an answer.

**Meet in the middle.** For small `n`, subset lists per half, Pareto-pruned
to the increasing-weight / increasing-value frontier, then matched with
binary search.

**Pareto frontier.** Safety net only. The four bounds say it is never
reached, but a wrong engine choice must not mean no answer.

## Input handling

Parsing is fused with filtering: each case's items are read straight out of
the flat integer array, and while reading, items heavier than the capacity
or worth zero are dropped, usable weight/value totals are accumulated, and
items are bucketed by weight for the grouped path — so the grouped path
costs no extra pass over the items.

## Two traps deliberately avoided

Naive item-dominance pruning is wrong for 0/1 knapsack: an item that looks
dominated can still be the only one that fits a leftover gap. And a
monotone-queue grouped value DP is wrong for convex prefix-sum costs — it
mismatches on adversarial shapes — so grouping here is done as
multiple-choice SWAR updates, never as a monotone queue.

## Verification

- Public kit examples: `ex1-brief`, `ex2-brief`, `ex3-edges`,
  `p1-practice` — all byte-identical to the reference outputs.
- Randomised exactness checks against independent textbook DP references
  (capacity DP, value DP, exhaustive subsets for small `n`): 558 cases,
  0 wrong — 300 small exhaustive, 100 value-DP shapes, 30 meet-in-the-middle
  exhaustive, 80 branch & bound shapes, 40 grouped shapes, 8 edge cases —
  plus agreement with two independent solver implementations on 100+
  further shaped cases.
- Timing (local, Python 3.12, CPU time, same shapes for both solvers):
  `p1-practice` about 1.2x faster than the v1 entry, synthetic hidden-test
  shapes about 1.7x faster in total, with the biggest wins on the large
  low-capacity shapes (grouped path) and the meet-in-the-middle shapes
  (branch & bound finishing first).

## Layout

- `main.py` — the whole solver: fused parse, SWAR DPs, branch & bound,
  meet in the middle, grouping, Pareto fallback, dispatcher, entry point.
- `README.md` — this file.
- `LICENSE` — MIT.
