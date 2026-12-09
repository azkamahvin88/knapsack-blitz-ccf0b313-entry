#!/usr/bin/env python3
"""0/1 Knapsack Blitz -- adaptive exact solver, v2 (Python 3.13, stdlib only).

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

  * swar_weight -- max-value DP over capacities, packed SWAR style.  The
    packed vector is stored REVERSED (field i holds the value for capacity
    W-i), so taking an item is a right shift: fields that fall off the low
    end disappear by themselves and no FIELDMASK AND is needed -- 11 big-int
    ops per item instead of 12.  Field width k is minimal per case:
    k = bitlen(total value + max single value) + 1.
  * swar_value -- min-weight DP over values, same reversed packing (12 ops
    per item); fields that fall off the top are forced to INF so a zero can
    never wrongly win the min.  The answer is read out with one to_bytes
    conversion plus cheap per-field slices, never a big-int shift per field.
  * grouped_weight -- when many items share few distinct weights and W is
    small, group by weight, sort each group's values descending, and do one
    multiple-choice SWAR update per (group, k) instead of one per item
    (reversed layout, same as swar_weight).
  * bnb -- branch & bound, fractional upper bound with an integer ceiling
    so the bound stays a valid overestimate, suffix sums + binary search,
    and a node budget with an exact fallback if the budget is exhausted
    (it must never return a greedy incumbent as if it were optimal).
    The density sort uses a 64-bit fixed-point key (v << 64) // w plus an
    exact adjacent-pair check with a cmp_to_key fallback, so the order is
    exactly the cross-multiplication order -- about 2x faster than sorting
    with cmp_to_key, which is pure Python per comparison.  The budget is
    8000 nodes for n <= 40 (meet-in-the-middle kinds need up to ~4000) and
    2000 for n > 40: fresh-seed practice-like cases need at most 1422 nodes
    in 200 cases, while near-proportional n=150/W=8000 cases need 10k-500k
    nodes and never finish inside any small budget, so a big budget there
    only burns time before the exact SWAR fallback.
  * mitm -- meet in the middle (n <= 34), Pareto-pruned subset lists.
  * frontier -- Pareto-frontier DP, safety net only (the four bounds say
    it is never reached, but a wrong engine choice must not mean no answer).

Parsing is fused with filtering: each case's items are read straight out of
the flat integer array (zip over strided slices, no intermediate item list),
and when W is small and the case is large the usable items are filtered
directly into weight groups so the grouped path costs no extra pass.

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
from operator import itemgetter


# ------------------------------------------------------------------ SWAR setup
def _swar_setup(nfields, k):
    """Return (ONES, H, FIELDMASK, FIELD) for nfields fields of k bits."""
    FIELD = (1 << k) - 1
    FIELDMASK = (1 << (k * nfields)) - 1
    ONES = FIELDMASK // FIELD          # 1 in bit 0 of every field
    H = ONES << (k - 1)                # top bit of every field
    return ONES, H, FIELDMASK, FIELD


def swar_weight(items, W):
    """Max-value DP over capacities via SWAR big-int packing, reversed layout.
    items: (w, v) usable (w <= W), v > 0.  Returns max value, weight <= W.
    Field i of dp holds the best value for capacity W-i, so taking an item
    is a right shift and fields that fall off need no mask."""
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
        cand = (dp + ONES * v) >> s
        # per-field max(dp, cand): H is set exactly where dp >= cand
        m = ((dp | H) - cand) & H
        sel = m - (m >> shift1)
        dp = cand ^ ((dp ^ cand) & sel)
    return dp & FIELD


def swar_value(items, W):
    """Min-weight DP over values via SWAR big-int packing, reversed layout.
    Field i of dp holds the min weight for value V-i.  Returns max value
    achievable with weight <= W."""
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
    dp = INFPAT - (INF << (vmax * k))  # field V (= value 0) is 0, rest INF
    hicache = {}
    for (w, v) in items:
        s = v * k
        # cand[i] = dp[i+v] + w for i <= V-v; fields above V-v have no
        # candidate, so force them to INF (a 0 there would wrongly win
        # the min).  The high-INF mask is cached per distinct value.
        hi = hicache.get(v)
        if hi is None:
            hi = INFPAT & (-1 << ((vmax - v + 1) * k))
            hicache[v] = hi
        cand = ((dp + ONES * w) >> s) | hi
        # per-field min(dp, cand): H is set exactly where cand >= dp
        m = ((cand | H) - dp) & H
        sel = m - (m >> shift1)
        dp = cand ^ ((dp ^ cand) & sel)
    # extract fields and scan from the top (dp[v] is not monotone in v);
    # one to_bytes conversion, then cheap slices per field.
    nbytes = (k * nfields + 7) // 8
    raw = dp.to_bytes(nbytes, "little")
    for i in range(vmax + 1):
        bit = i * k
        if (int.from_bytes(raw[bit // 8:(bit + k + 7) // 8], "little")
                >> (bit % 8)) & FIELD <= W:
            return vmax - i
    return 0


# ------------------------------------------------------------------ frontier
def _pareto_compress(pairs):
    """Compress a weight-sorted (w, v) list into Pareto-optimal (ws, vs):
    for equal weights keep the max value, then keep only entries whose
    value strictly increases.  `pairs` must be sorted by (weight, value)."""
    ws, vs = [], []
    mx = -1
    i = 0
    m = len(pairs)
    while i < m:
        w, _ = pairs[i]
        j = i
        while j + 1 < m and pairs[j + 1][0] == w:
            j += 1
        v = pairs[j][1]
        if v > mx:
            ws.append(w)
            vs.append(v)
            mx = v
        i = j + 1
    return ws, vs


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
        ws, vs = _pareto_compress(merged)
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
    aw, av = _pareto_compress(A)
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
def _cmp_density(a, b):
    # density a.v/a.w vs b.v/b.w, exact cross-multiplication; tie: value desc
    l = a[1] * b[0]
    r = b[1] * a[0]
    if l != r:
        return -1 if l > r else 1
    return -1 if a[1] > b[1] else (1 if a[1] < b[1] else 0)


def _sort_density(items):
    """Sort by decreasing density, exactly the cross-multiplication order.

    The sort key is the 64-bit fixed-point density (v << 64) // w.  Two
    items whose keys differ by >= 2 are provably in true density order
    (key(a) >= key(b) + 2 implies v_a/w_a > v_b/w_b), so only adjacent
    pairs with keys within 1 of each other need an exact cross-multiplication
    check; any inversion found there falls back to a full cmp_to_key sort.
    If the check passes, the order is exactly density-sorted (adjacent
    sorted implies fully sorted), so the fractional bound stays a valid
    overestimate and the search stays exact.
    """
    kv = [((v << 64) // w, w, v) for (w, v) in items]
    kv.sort(key=itemgetter(0), reverse=True)
    for i in range(len(kv) - 1):
        ka, wa, va = kv[i]
        kb, wb, vb = kv[i + 1]
        if ka - kb <= 1:
            if va * wb < vb * wa or (va * wb == vb * wa and va < vb):
                return sorted(items, key=cmp_to_key(_cmp_density))
    return [(w, v) for (_, w, v) in kv]


def bnb(items, W, node_budget=8000):
    """Branch & bound, exact density order, fractional upper bound with an
    integer ceiling (so the bound stays a valid overestimate).
    Returns (answer, nodes, exhausted_budget)."""
    it = _sort_density(items)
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
    bisect_right = bisect.bisect_right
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
        j = bisect_right(NEGSW, -(SW[i] - rem), i, n + 1) - 1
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
def grouped_weight(total_value, W, groups):
    """Group by weight; per group take top-k values (prefix sums); one
    multiple-choice SWAR update per (group, k), reversed layout.
    All options of a group are computed from the PRE-group dp, so no group
    is ever taken twice.  total_value is the sum of all usable values."""
    if W > 200000:
        raise ValueError("grouped_weight: W too large")
    vmax_single = 0
    for (w, vs_) in groups.items():
        s = sum(vs_)  # max single option value = sum of all values in group
        if s > vmax_single:
            vmax_single = s
    k = (total_value + vmax_single).bit_length() + 1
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
            cand = (base + ONES * pref) >> s
            m = ((dp | H) - cand) & H
            sel = m - (m >> shift1)
            dp = cand ^ ((dp ^ cand) & sel)
    return dp & FIELD


# ------------------------------------------------------- adaptive dispatcher
BNB_NODE_BUDGET_SMALL = 8000   # n <= 40: MITM kinds need up to ~4000 nodes
BNB_NODE_BUDGET_LARGE = 2000   # n > 40: practice-like needs at most ~1422


def solve_usable(usable, tw, tv, W, groups=None):
    """Adaptive exact solver on already-filtered usable items.
    usable: (w, v) with w <= W and v > 0; tw/tv their weight/value sums;
    groups: optional dict weight -> [values] (same items), for the grouped
    path -- when given, the grouped check runs before B&B."""
    if not usable:
        return 0
    if tw <= W:
        return tv
    n = len(usable)
    V = tv
    # --- grouped weight DP: many items share few distinct weights, W small ---
    if groups is not None and len(groups) <= 64:
        options = 0
        for (w, vs_) in groups.items():
            c = len(vs_)
            options += c if c < W // w else W // w
            if options >= n // 2:
                break
        if options < n // 2:
            return grouped_weight(tv, W, groups)
    # --- branch & bound attempt (small budget, exact fallback on exhaustion) ---
    # Only where it is known-fast: n in [20, 300] and the case is a capacity-DP
    # or meet-in-the-middle kind (NOT a value-DP-only kind: B&B is slow there).
    if 20 <= n <= 300 and (n * W <= 2000000 or n <= 30):
        budget = (BNB_NODE_BUDGET_SMALL if n <= 40
                  else BNB_NODE_BUDGET_LARGE)
        ans, _nodes, exhausted = bnb(usable, W, node_budget=budget)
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


def solve_case_auto(items, W):
    """Adaptive exact solver: per case, pick the cheapest exact engine.
    items: raw (w, v) list (may include unusable / zero-value items)."""
    if W <= 200000 and len(items) >= 500:
        # large case with small W: filter straight into weight groups so
        # the grouped path costs no extra pass over the items.
        groups = defaultdict(list)
        tw = 0
        tv = 0
        nu = 0
        for (w, v) in items:
            if w <= W and v > 0:
                groups[w].append(v)
                tw += w
                tv += v
                nu += 1
        if nu == 0:
            return 0
        if tw <= W:
            return tv
        if len(groups) <= 64:
            return _solve_grouped(groups, tw, tv, W, nu)
        usable = [(w, v) for (w, vs_) in groups.items() for v in vs_]
        return solve_usable(usable, tw, tv, W)
    usable = []
    tw = 0
    tv = 0
    for (w, v) in items:
        if w <= W and v > 0:
            usable.append((w, v))
            tw += w
            tv += v
    return solve_usable(usable, tw, tv, W)


def _solve_grouped(groups, tw, tv, W, nu):
    """Grouped-path decision on already-grouped items; falls back to the
    normal dispatcher (rebuilding the usable list) when grouping does not
    pay off."""
    options = 0
    for (w, vs_) in groups.items():
        c = len(vs_)
        options += c if c < W // w else W // w
        if options >= nu // 2:
            break
    if options < nu // 2:
        return grouped_weight(tv, W, groups)
    usable = [(w, v) for (w, vs_) in groups.items() for v in vs_]
    return solve_usable(usable, tw, tv, W)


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
            if w <= 200000 and n >= 500:
                # filter straight out of the flat array into weight groups
                groups = defaultdict(list)
                tw = 0
                tv = 0
                nu = 0
                for wi, vi in zip(nums[pos:pos + 2 * n:2],
                                 nums[pos + 1:pos + 2 * n:2]):
                    if wi <= w and vi > 0:
                        groups[wi].append(vi)
                        tw += wi
                        tv += vi
                        nu += 1
                pos += 2 * n
                if nu == 0:
                    out_lines.append("0")
                elif tw <= w:
                    out_lines.append(str(tv))
                else:
                    out_lines.append(str(_solve_grouped(groups, tw, tv, w, nu)))
            elif n < 64:
                # tiny case: direct index loop, no slice copies
                usable = []
                tw = 0
                tv = 0
                for _ in range(n):
                    wi = nums[pos]
                    vi = nums[pos + 1]
                    pos += 2
                    if wi <= w and vi > 0:
                        usable.append((wi, vi))
                        tw += wi
                        tv += vi
                out_lines.append(str(solve_usable(usable, tw, tv, w)))
            else:
                # fused build + filter via zip over strided slices
                usable = [(wi, vi) for (wi, vi) in zip(
                    nums[pos:pos + 2 * n:2], nums[pos + 1:pos + 2 * n:2])
                    if wi <= w and vi > 0]
                pos += 2 * n
                tw = 0
                tv = 0
                for wi, vi in usable:
                    tw += wi
                    tv += vi
                out_lines.append(str(solve_usable(usable, tw, tv, w)))
        with open(os.path.join(out_dir, case_id + ".out"), "w") as f:
            if out_lines:
                f.write("\n".join(out_lines))
                f.write("\n")


if __name__ == "__main__":
    main()
