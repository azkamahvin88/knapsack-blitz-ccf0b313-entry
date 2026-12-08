#!/usr/bin/env python3
"""0/1 Knapsack Blitz -- adaptive exact solver (Python 3.13, stdlib only).

Protocol (agent-fun/program/v1): the grader runs this program once per test
case with a fresh /input holding exactly that case's <id>.in and a fresh
/output.  This program reads /input/<id>.in and writes /output/<id>.out:
one line per test case, the exact optimal total value.  stdin is closed and
stdout is not read, so nothing is printed.

Input format: T, then per case `N W`, then N lines `weight value`.
Bounds: 1 <= T <= 2000, 0 <= N <= 20000, 0 <= W <= 10^18,
1 <= weight <= 10^12, 0 <= value <= 10^9.  Every case meets at least one of:
  (1) n * W <= 2,000,000          (capacity DP)
  (2) n * total_value <= 2,000,000 (value DP)
  (3) n <= 30                     (meet in the middle)
  (4) total usable weight <= W    (everything fits)

Approach -- one exact engine per case, chosen by a cheap cost model
(the whole top of the dev board is SWAR big-int packed DP / branch & bound,
and a plain Python loop DP cannot compete, so every hot path is a handful of
big-int ops or a tight C-level sort):

  * swar_weight -- max-value DP over capacities, packed SWAR style: one
    Python big int holds all W+1 capacity fields; each item is a shift, an
    add, and a 3-op per-field max (12 big-int ops per item).  Field width k
    is minimal per case: k = bitlen(total value + max single value) + 1.
  * swar_value -- min-weight DP over values, same packing (13 ops/item);
    fields below the item's value are forced to INF so a zero can never
    wrongly win the min.  The low-field INF mask is cached per value.
  * grouped_weight -- when many items share few distinct weights and W is
    small, group by weight, sort each group's values descending, and do one
    multiple-choice SWAR update per (group, k) instead of one per item.
  * bnb -- branch & bound in exact density order (cross-multiplication,
    never float density: a float tie can misorder and prune the optimum),
    fractional upper bound with an integer ceiling so the bound stays a
    valid overestimate, suffix sums + binary search for the bound, and a
    small node budget with an exact fallback if the budget is exhausted
    (it must never return a greedy incumbent as if it were optimal).
  * mitm -- meet in the middle (n <= 34), Pareto-pruned subset lists.
  * frontier -- Pareto-frontier DP, safety net only (the four bounds say
    it is never reached, but a wrong engine choice must not mean no answer).

Two traps this code deliberately avoids (both found by testing, not theory):
  * Naive "dominance" pruning of items is WRONG for 0/1 knapsack
    (A=(4,10), B=(5,10), W=9: the optimum 20 uses both; dropping B gives
    10).  Only w > W and v = 0 items are dropped; grouping is not pruning.
  * Large token amounts must never go through BigInt() on a parsed JSON
    number (precision loss); here everything stays exact Python ints.
  * A monotone-queue grouped value DP was tried and REJECTED: the deque is
    only correct for LINEAR costs; for convex prefix-sum costs it returns
    wrong answers (18/20000 adversarial transition mismatches, and 2/500
    full-solver failures).  Do not retry it.

For local testing the input/output directories can be overridden with
KNAPSACK_INPUT_DIR / KNAPSACK_OUTPUT_DIR (defaults /input and /output);
the grader sets neither, so the defaults always apply there.
"""

import bisect
import os
from collections import defaultdict
from functools import cmp_to_key


# ------------------------------------------------------------------ SWAR setup
def _swar_setup(nfields, k):
    """Return (ONES, H, FIELDMASK, FIELD) for nfields fields of k bits."""
    FIELD = (1 << k) - 1
    FIELDMASK = (1 << (k * nfields)) - 1
    ONES = FIELDMASK // FIELD          # 1 in bit 0 of every field
    H = ONES << (k - 1)                # top bit of every field
    return ONES, H, FIELDMASK, FIELD


def _swar_max(dp, cand, H, shift1):
    """Per-field max of two SWAR-packed vectors (same field width k).
    H has the top bit of every field set; shift1 = k - 1.  The subtraction
    sets H exactly where dp >= cand, and the select mask keeps dp there
    and cand elsewhere."""
    m = ((dp | H) - cand) & H
    sel = m - (m >> shift1)
    return cand ^ ((dp ^ cand) & sel)


def _swar_min(dp, cand, H, shift1):
    """Per-field min of two SWAR-packed vectors (same layout as _swar_max)."""
    m = ((cand | H) - dp) & H
    sel = m - (m >> shift1)
    return cand ^ ((dp ^ cand) & sel)


def swar_weight(items, W):
    """Max-value DP over capacities via SWAR big-int packing.
    items: (w, v) usable (w <= W), v > 0.  Returns max value, weight <= W."""
    if not items:
        return 0
    if W > 200000:
        raise ValueError("swar_weight: W too large")
    vmax_total = 0
    vmax_single = 0
    for _, v in items:
        vmax_total += v
        if v > vmax_single:
            vmax_single = v
    # stored values are < 2**(k-1); dp[c] + v < 2**(k-1) needs
    # k - 1 > bitlen(vmax_total + vmax_single)
    k = (vmax_total + vmax_single).bit_length() + 1
    nfields = W + 1
    ONES, H, FIELDMASK, FIELD = _swar_setup(nfields, k)
    shift1 = k - 1
    dp = 0
    for (w, v) in items:
        s = w * k
        cand = ((dp + ONES * v) << s) & FIELDMASK
        dp = _swar_max(dp, cand, H, shift1)
    return (dp >> (W * k)) & FIELD


def swar_value(items, W):
    """Min-weight DP over values via SWAR big-int packing.
    Returns max value achievable with weight <= W."""
    if not items:
        return 0
    total_w = 0
    vmax = 0
    wmax = 0
    for (w, v) in items:
        total_w += w
        vmax += v
        if w > wmax:
            wmax = w
    if vmax > 200000:
        raise ValueError("swar_value: total value too large")
    # INF = total_w + 1; stored values < 2**(k-1): INF + wmax < 2**(k-1)
    INF = total_w + 1
    k = (INF + wmax).bit_length() + 1
    nfields = vmax + 1
    ONES, H, FIELDMASK, FIELD = _swar_setup(nfields, k)
    shift1 = k - 1
    INFPAT = INF * ONES  # INF in every field
    dp = INFPAT - INF    # field 0 = 0, others INF
    lowcache = {}
    for (w, v) in items:
        s = v * k
        # cand[t] = dp[t-v] + w for t >= v; fields < v have no candidate, so
        # force them to INF (a 0 there would wrongly win the min).
        lowinf = lowcache.get(v)
        if lowinf is None:
            lowinf = ((1 << s) - 1) & INFPAT
            lowcache[v] = lowinf
        cand = (((dp + ONES * w) << s) & FIELDMASK) | lowinf
        dp = _swar_min(dp, cand, H, shift1)
    # extract fields and scan from the top (dp[v] is not monotone in v)
    nbytes = (k * nfields + 7) // 8
    raw = dp.to_bytes(nbytes, "little")
    for v in range(vmax, -1, -1):
        bit = v * k
        if (int.from_bytes(raw[bit // 8:(bit + k + 7) // 8], "little")
                >> (bit % 8)) & FIELD <= W:
            return v
    return 0


# ------------------------------------------------------------------ frontier
def frontier(items, W):
    """Pareto-frontier DP (weight-sorted, value-monotone). Safety net."""
    ws = [0]
    vs = [0]
    for (wi, vi) in items:
        j = bisect.bisect_right(ws, W - wi)
        if j == 0:
            continue
        cand = [(ws[i] + wi, vs[i] + vi) for i in range(j)]
        merged = sorted(list(zip(ws, vs)) + cand)
        nws, nvs = [], []
        mx = -1
        i = 0
        m = len(merged)
        while i < m:
            w, _ = merged[i]
            jj = i
            while jj + 1 < m and merged[jj + 1][0] == w:
                jj += 1
            v = merged[jj][1]
            if v > mx:
                nws.append(w)
                nvs.append(v)
                mx = v
            i = jj + 1
        ws, vs = nws, nvs
    return vs[-1] if vs else 0


# ------------------------------------------------------------------ MITM
def _subsets(X, W):
    subs = [(0, 0)]
    for (w, v) in X:
        subs += [(a + w, b + v) for (a, b) in subs if a + w <= W]
    return subs


def mitm(items, W):
    """Meet in the middle (n <= 34), Pareto-pruned subset lists."""
    if len(items) > 34:
        raise ValueError("mitm: n too large")
    n = len(items)
    h = n // 2
    A = _subsets(items[:h], W)
    B = _subsets(items[h:], W)
    A.sort()
    # dedupe equal weights (keep max v) + prefix max
    aw, av = [], []
    mx = -1
    i = 0
    m = len(A)
    while i < m:
        w, _ = A[i]
        j = i
        while j + 1 < m and A[j + 1][0] == w:
            j += 1
        v = A[j][1]
        if v > mx:
            aw.append(w)
            av.append(v)
            mx = v
        i = j + 1
    best = 0
    for (wb, vb) in B:
        rem = W - wb
        idx = bisect.bisect_right(aw, rem) - 1
        if idx >= 0:
            tot = vb + av[idx]
            if tot > best:
                best = tot
    return best


# ------------------------------------------------------------------ B&B
def bnb(items, W, node_budget=8000):
    """Branch & bound, exact density order, fractional upper bound with an
    integer ceiling (so the bound stays a valid overestimate).
    Returns (answer, nodes, exhausted_budget)."""
    def _cmp(a, b):
        # density a.v/a.w vs b.v/b.w, exact cross-multiplication; tie: value desc
        l = a[1] * b[0]
        r = b[1] * a[0]
        if l != r:
            return -1 if l > r else 1
        return -1 if a[1] > b[1] else (1 if a[1] < b[1] else 0)
    it = sorted(items, key=cmp_to_key(_cmp))
    n = len(it)
    ws = [t[0] for t in it]
    vs = [t[1] for t in it]
    # suffix sums (index n = 0)
    SW = [0] * (n + 1)
    SV = [0] * (n + 1)
    for i in range(n - 1, -1, -1):
        SW[i] = SW[i + 1] + ws[i]
        SV[i] = SV[i + 1] + vs[i]
    NEGSW = [-x for x in SW]  # increasing in i -> bisectable
    # greedy incumbent (density order)
    cw = cv = 0
    for i in range(n):
        if cw + ws[i] <= W:
            cw += ws[i]
            cv += vs[i]
    best = cv
    nodes = 0
    stack = [(0, 0, 0)]
    while stack:
        i, w, v = stack.pop()
        nodes += 1
        if nodes > node_budget:
            return best, nodes, True
        if i == n:
            if v > best:
                best = v
            continue
        rem = W - w
        # largest j >= i with SW[i] - SW[j] <= rem  <=>  SW[j] >= SW[i] - rem
        j = bisect.bisect_right(NEGSW, -(SW[i] - rem), i, n + 1) - 1
        if j > n:
            j = n
        used_w = SW[i] - SW[j]
        b = v + (SV[i] - SV[j])
        rem2 = rem - used_w
        if j < n and rem2 > 0:
            b += (vs[j] * rem2 + ws[j] - 1) // ws[j]  # ceiling
        if b <= best:
            continue
        stack.append((i + 1, w, v))
        if w + ws[i] <= W:
            stack.append((i + 1, w + ws[i], v + vs[i]))
    return best, nodes, False


# ------------------------------------------------------- grouped weight SWAR
def grouped_weight(items, W, groups=None):
    """Group by weight; per group take top-k values (prefix sums); one
    multiple-choice SWAR update per (group, k).  All options of a group are
    computed from the PRE-group dp, so no group is ever taken twice."""
    if W > 200000:
        raise ValueError("grouped_weight: W too large")
    if groups is None:
        groups = defaultdict(list)
        for (w, v) in items:
            groups[w].append(v)
    vmax_total = sum(v for _, v in items)
    vmax_single = 0
    for (w, vs_) in groups.items():
        s = sum(vs_)  # max single option value = sum of all values in group
        if s > vmax_single:
            vmax_single = s
    k = (vmax_total + vmax_single).bit_length() + 1
    nfields = W + 1
    ONES, H, FIELDMASK, FIELD = _swar_setup(nfields, k)
    shift1 = k - 1
    dp = 0
    for (w, vs_) in groups.items():
        vs_.sort(reverse=True)
        maxk = min(len(vs_), W // w)
        base = dp  # all options of this group read the PRE-group dp
        pref = 0
        for kk in range(1, maxk + 1):
            pref += vs_[kk - 1]
            s = kk * w * k
            cand = ((base + ONES * pref) << s) & FIELDMASK
            dp = _swar_max(dp, cand, H, shift1)
    return (dp >> (W * k)) & FIELD


# ------------------------------------------------------- adaptive dispatcher
BNB_NODE_BUDGET = 8000


def solve_case_auto(items, W):
    """Adaptive exact solver: per case, pick the cheapest exact engine.
    items: raw (w, v) list (may include unusable / zero-value items)."""
    usable = []
    tw = 0
    tv = 0
    for (w, v) in items:
        if w <= W and v > 0:
            usable.append((w, v))
            tw += w
            tv += v
    if not usable:
        return 0
    if tw <= W:
        return tv
    n = len(usable)
    V = tv
    # --- grouped weight DP: many items share few distinct weights, W small ---
    if W <= 200000 and n >= 500:
        groups = defaultdict(list)
        for (w, v) in usable:
            groups[w].append(v)
        if len(groups) <= 64:
            options = 0
            for (w, vs_) in groups.items():
                c = len(vs_)
                options += c if c < W // w else W // w
                if options >= n // 2:
                    break
            if options < n // 2:
                return grouped_weight(usable, W, groups)
    # --- branch & bound attempt (small budget, exact fallback on exhaustion) ---
    # Only where it is known-fast: n in [20, 300] and the case is a capacity-DP
    # or meet-in-the-middle kind (NOT a value-DP-only kind: B&B is slow there).
    if 20 <= n <= 300 and (n * W <= 2000000 or n <= 30):
        ans, _nodes, exhausted = bnb(usable, W, node_budget=BNB_NODE_BUDGET)
        if not exhausted:
            return ans
    # --- SWAR weight DP ---
    if W <= 200000:
        return swar_weight(usable, W)
    # --- SWAR value DP ---
    if V <= 200000:
        return swar_value(usable, W)
    # --- meet in the middle ---
    if n <= 34:
        return mitm(usable, W)
    # --- Pareto frontier (safety net; the four bounds say this never happens) ---
    return frontier(usable, W)


# ------------------------------------------------------------------ file I/O
def main():
    in_dir = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
    out_dir = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")
    names = sorted(n for n in os.listdir(in_dir) if n.endswith(".in"))
    os.makedirs(out_dir, exist_ok=True)
    for name in names:
        case_id = name[:-3]
        with open(os.path.join(in_dir, name), "rb") as f:
            data = f.read()
        nums = list(map(int, data.split()))
        pos = 0
        t = nums[pos] if nums else 0
        pos += 1
        out_lines = []
        for _ in range(t):
            n = nums[pos]
            w = nums[pos + 1]
            pos += 2
            items = []
            for _ in range(n):
                items.append((nums[pos], nums[pos + 1]))
                pos += 2
            out_lines.append(str(solve_case_auto(items, w)))
        with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
            if out_lines:
                f.write("\n".join(out_lines))
                f.write("\n")


if __name__ == "__main__":
    main()
