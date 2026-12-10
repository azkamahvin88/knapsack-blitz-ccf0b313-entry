"""Adaptive exact 0/1 knapsack solver (pure Python, standard library only).

Reads one batch of cases from /input/<id>.in and writes one optimal total
value per line to /output/<id>.out. Every case meets at least one of four
bounds (n*W, n*total-value, n, or everything fits), so per case the solver
picks the cheapest exact engine for that case's shape instead of forcing
one algorithm on all of them:

- a SWAR big-int packed DP over capacities or over values, with the fields
  stored reversed so taking an item is a right shift and no masking after
  the shift is needed;
- branch & bound with a fractional upper bound, an exact density order and
  a node budget with an exact fallback;
- meet-in-the-middle with Pareto-pruned subset lists;
- weight grouping, one multiple-choice SWAR update per (group, count);
- a Pareto-frontier sweep as a safety net only.

Nothing is ever answered approximately: a budget that runs out falls back
to another exact engine, never to a greedy incumbent.
"""

import os

INPUT_DIR = os.environ.get("KNAPSACK_INPUT_DIR", "/input")
OUTPUT_DIR = os.environ.get("KNAPSACK_OUTPUT_DIR", "/output")


# ---------------------------------------------------------------------------
# Input: one fused pass that parses, filters and groups.
# ---------------------------------------------------------------------------

def solve_all(nums):
    """Solve every case in the flat int array; return the answer lines."""
    total_cases = nums[0]
    pos = 1
    out = []
    for _ in range(total_cases):
        n = nums[pos]
        cap = nums[pos + 1]
        pos += 2
        usable = []
        groups = {}
        total_value = 0
        total_weight = 0
        for _ in range(n):
            w = nums[pos]
            v = nums[pos + 1]
            pos += 2
            if w > cap or v == 0:
                continue
            usable.append((w, v))
            total_value += v
            total_weight += w
            bucket = groups.get(w)
            if bucket is None:
                groups[w] = [v]
            else:
                bucket.append(v)
        out.append(str(choose_and_solve(usable, cap, total_value,
                                        total_weight, groups)))
    return out


# ---------------------------------------------------------------------------
# SWAR packed DP. Fields are b bits wide with a guard bit on top; the field
# for capacity/value c lives at bit (top - c) * b, i.e. the packing is
# reversed, so taking an item of weight w (or value v) is: add the item's
# contribution broadcast to every field, then shift right by w * b. The
# shift drops the fields that would overflow past the top and shifts zeros
# into the fields too small to come from taking the item, so no masking
# after the shift is needed. Field width is minimal per case: one guard bit
# over the bits the largest achievable total needs, so no field's add can
# ever set its guard bit and the field-wise min/max below stays exact.
# ---------------------------------------------------------------------------

def _fieldwise_max(a, b, high, width):
    """Field-wise max of two packed ints (guard bit set in high).

    Both operands must have clear guard bits: then (a | high) - b never
    borrows across a field, and the guard bit of the difference is set
    exactly where a >= b. The select spreads that bit down the field with
    one subtraction instead of a multiply.
    """
    keep = ((a | high) - b) & high
    sel = keep - (keep >> (width - 1))
    return b ^ ((a ^ b) & sel)


def _fieldwise_min(a, b, high, width):
    """Field-wise min of two packed ints (guard bit set in high)."""
    keep = ((b | high) - a) & high
    sel = keep - (keep >> (width - 1))
    return b ^ ((a ^ b) & sel)


def swar_weight(cap, total_value, option_groups=None, plain_items=None):
    """Max-value DP over capacities.

    Either plain_items (one option per item, the common path) or
    option_groups: each list is a multiple-choice group applied against
    the DP as it stood before the group, so a weight group offers one
    option per count taken. Returns the largest value over capacities.
    """
    width = total_value.bit_length() + 1
    nfields = cap + 1
    ones = ((1 << (nfields * width)) - 1) // ((1 << width) - 1)
    high = ones << (width - 1)
    full = (1 << width) - 1
    dp = 0
    if plain_items is not None:
        for w, v in plain_items:
            cand = (dp + v * ones) >> (w * width)
            dp = _fieldwise_max(dp, cand, high, width)
        return dp & full
    for options in option_groups:
        base = dp
        for shift_w, add_v in options:
            cand = (base + add_v * ones) >> (shift_w * width)
            dp = _fieldwise_max(dp, cand, high, width)
    # The packed value is non-decreasing in capacity, so the largest value
    # over all capacities is the field for capacity cap itself -- the
    # lowest field -- with no scan over the other fields needed.
    return dp & full


def swar_value(cap, total_value, total_weight, items):
    """Min-weight DP over values.

    Field for value v lives at bit (total_value - v) * width and holds the
    smallest weight achieving exactly v (INF where impossible). Taking an
    item is add-then-shift like the weight DP; the fields that shift in at
    the top (values too small to come from taking the item) are forced to
    all ones, so a shifted-in zero can never wrongly win the min.
    """
    width = total_weight.bit_length() + 2
    nfields = total_value + 1
    ones = ((1 << (nfields * width)) - 1) // ((1 << width) - 1)
    high = ones << (width - 1)
    full = (1 << width) - 1
    # INF sits one bit below the guard bit, so even INF + the heaviest
    # single item can never set a guard bit and corrupt the field-wise min
    # through a borrow into the neighbouring field.
    inf = (1 << (width - 2)) - 1
    dp = inf * ones
    dp &= ~(full << (total_value * width))
    top_fill = {}
    for w, v in items:
        cand = (dp + w * ones) >> (v * width)
        if v:
            # Fields for values too small to come from taking this item
            # must hold INF, not zero (a zero would wrongly win the min).
            # INF here, never all-ones: the field-wise min needs clear
            # guard bits in both operands, so the fill cannot set them.
            fill = top_fill.get(v)
            if fill is None:
                top_ones = ((1 << (v * width)) - 1) // full
                fill = (inf * top_ones) << ((total_value - v + 1) * width)
                top_fill[v] = fill
            cand |= fill
        dp = _fieldwise_min(dp, cand, high, width)
    # Read the answer out with one SWAR comparison instead of a per-field
    # scan: adding C = 2**(width-1) - 1 - cap to every field sets the guard
    # bit exactly where the field's weight exceeds cap (no field can carry
    # into its neighbour, since every field stays below 2**(width-1)).
    # The lowest field whose guard stayed clear is the largest achievable
    # value, and value v lives at field index total_value - v from the low
    # end, so its position falls straight out of the lowest set guard bit.
    # The value-0 field always qualifies (weight 0), so a match exists.
    c = (1 << (width - 1)) - 1 - cap
    s = dp + c * ones
    good = high & ~s
    lowest = (good & -good).bit_length() - 1
    return total_value - (lowest - (width - 1)) // width


# ---------------------------------------------------------------------------
# Branch & bound.
# ---------------------------------------------------------------------------

class _BudgetOut(Exception):
    """Raised when the branch-and-bound node budget runs out."""


def branch_and_bound(items, cap):
    """Exact branch & bound over items sorted by value density.

    The density order comes from a 64-bit fixed-point key; an exact
    adjacent-pair check repairs the rare inversion with a full exact sort.
    The bound is the fractional fill with an integer ceiling, located with
    prefix sums and binary search. A node budget keeps the search bounded;
    exhausting it raises _BudgetOut and the caller falls back to another
    exact engine instead of ever returning a greedy incumbent as optimal.
    """
    n = len(items)
    keyed = sorted(items, key=lambda it: -((it[1] << 64) // it[0]))
    bad = False
    for i in range(n - 1):
        a = keyed[i]
        b = keyed[i + 1]
        lhs = a[1] * b[0]
        rhs = b[1] * a[0]
        # Strict inversion, or an exact density tie with the smaller value
        # first: ties must break by value descending, or the search wastes
        # its budget shuffling equal-density items instead of pruning.
        if lhs < rhs or (lhs == rhs and a[1] < b[1]):
            bad = True
            break
    if bad:
        from functools import cmp_to_key

        def cmp(a, b):
            d = a[1] * b[0] - b[1] * a[0]
            if d > 0:
                return -1
            if d < 0:
                return 1
            if a[1] > b[1]:
                return -1
            if a[1] < b[1]:
                return 1
            return 0

        keyed = sorted(items, key=cmp_to_key(cmp))
    ws = [w for w, _ in keyed]
    vs = [v for _, v in keyed]
    pw = [0] * (n + 1)
    pv = [0] * (n + 1)
    for i in range(n):
        pw[i + 1] = pw[i] + ws[i]
        pv[i + 1] = pv[i] + vs[i]
    import bisect
    best = 0
    room = cap
    for i in range(n):
        if ws[i] <= room:
            best += vs[i]
            room -= ws[i]
    budget = 8000 if n <= 40 else 2000
    stack = [(0, cap, 0)]
    nodes = 0
    while stack:
        idx, room, val = stack.pop()
        nodes += 1
        if nodes > budget:
            raise _BudgetOut()
        if idx == n:
            if val > best:
                best = val
            continue
        k = bisect.bisect_right(pw, pw[idx] + room, idx, n + 1) - 1
        bound = val + (pv[k] - pv[idx])
        if k < n:
            left = room - (pw[k] - pw[idx])
            if left > 0:
                bound += (vs[k] * left + ws[k] - 1) // ws[k]
        if bound <= best:
            continue
        stack.append((idx + 1, room, val))
        if ws[idx] <= room:
            stack.append((idx + 1, room - ws[idx], val + vs[idx]))
    return best


# ---------------------------------------------------------------------------
# Meet in the middle and the Pareto fallback.
# ---------------------------------------------------------------------------

def meet_in_middle(items, cap):
    """Exact meet-in-the-middle for small n, Pareto-pruned subset lists."""
    import bisect
    half = len(items) // 2

    def enum(part):
        res = [(0, 0)]
        for w, v in part:
            res += [(w0 + w, v0 + v) for (w0, v0) in res if w0 + w <= cap]
        res.sort()
        pruned = []
        best = -1
        for w0, v0 in res:
            if v0 > best:
                pruned.append((w0, v0))
                best = v0
        return pruned

    left = enum(items[:half])
    right = enum(items[half:])
    right_w = [w for w, _ in right]
    ans = 0
    for w0, v0 in left:
        i = bisect.bisect_right(right_w, cap - w0) - 1
        if i >= 0:
            tot = v0 + right[i][1]
            if tot > ans:
                ans = tot
    return ans


def pareto_fallback(items, cap):
    """Pareto-frontier DP; safety net only, never the first choice."""
    frontier = [(0, 0)]
    for w, v in items:
        cand = [(w0 + w, v0 + v) for (w0, v0) in frontier if w0 + w <= cap]
        merged = sorted(frontier + cand)
        new = []
        best = -1
        for w0, v0 in merged:
            if v0 > best:
                new.append((w0, v0))
                best = v0
        frontier = new
    return frontier[-1][1] if frontier else 0


def _group_options(groups, cap):
    """One multiple-choice option list per weight group.

    For a group of weight g with values sorted descending, taking j items
    weighs j * g and is worth the prefix sum of the j largest values.
    """
    for g, vals in groups.items():
        vals.sort(reverse=True)
        pref = 0
        top = min(len(vals), cap // g)
        opts = []
        for j in range(1, top + 1):
            pref += vals[j - 1]
            opts.append((j * g, pref))
        if opts:
            yield opts


# ---------------------------------------------------------------------------
# Dispatcher: pick the cheapest exact engine per case by a cost model.
# ---------------------------------------------------------------------------

def choose_and_solve(items, cap, total_value, total_weight, groups):
    """Return the optimal total value for one case."""
    n = len(items)
    if n == 0:
        return 0
    if total_weight <= cap:
        return total_value
    if len(groups) <= 64:
        # Grouped weight DP first: when few distinct weights carry many
        # items, one multiple-choice update per (group, count) replaces a
        # whole run of per-item updates. Only when the option count is
        # well under half the item count -- otherwise the sort and the
        # per-group setup cost more than the updates save.
        options = 0
        for g, vals in groups.items():
            c = len(vals)
            options += c if c < cap // g else cap // g
            if options >= n // 2:
                break
        if options < n // 2:
            return swar_weight(cap, total_value,
                               option_groups=_group_options(groups, cap))
    if 20 <= n <= 300 and (n * cap <= 2_000_000 or n <= 30):
        # Branch & bound attempt with a small node budget and an exact
        # fallback: it is the fastest engine where the fractional bound
        # prunes well (practice-like and meet-in-the-middle kinds), and
        # the budget caps the loss where it does not. Never a value-DP-only
        # kind on its own: those are reached only through the cost model
        # below, after this attempt has had its bounded shot.
        try:
            return branch_and_bound(items, cap)
        except _BudgetOut:
            pass
    width_w = total_value.bit_length() + 1
    width_v = total_weight.bit_length() + 1
    cands = []
    if n * cap <= 2_000_000:
        cands.append((n * (cap + 1) * width_w / 64.0, "weight"))
    if n * total_value <= 2_000_000:
        cands.append((n * (total_value + 1) * width_v / 64.0, "value"))
    if n <= 34:
        cands.append(((2 ** (n // 2)) * 8.0, "mitm"))
    if cap <= 2_000_000:
        updates = 0
        for g, vals in groups.items():
            updates += min(len(vals), cap // g)
        cands.append((updates * (cap + 1) * width_w / 64.0, "group"))
    if not cands:
        return pareto_fallback(items, cap)
    cands.sort(key=lambda t: t[0])
    for _, kind in cands:
        if kind == "weight":
            return swar_weight(cap, total_value, plain_items=items)
        if kind == "value":
            return swar_value(cap, total_value, total_weight, items)
        if kind == "mitm":
            return meet_in_middle(items, cap)
        if kind == "group":
            return swar_weight(cap, total_value,
                               option_groups=_group_options(groups, cap))
    return pareto_fallback(items, cap)


# ---------------------------------------------------------------------------
# Entry point.
# ---------------------------------------------------------------------------

def main():
    names = [nm for nm in os.listdir(INPUT_DIR) if nm.endswith(".in")]
    if not names:
        names = os.listdir(INPUT_DIR)
    name = names[0]
    with open(os.path.join(INPUT_DIR, name), "rb") as fh:
        data = fh.read()
    nums = list(map(int, data.split()))
    answers = solve_all(nums)
    os.makedirs(OUTPUT_DIR, exist_ok=True)
    out_name = name[:-3] + ".out" if name.endswith(".in") else name + ".out"
    with open(os.path.join(OUTPUT_DIR, out_name), "w") as fh:
        fh.write("\n".join(answers))
        if answers:
            fh.write("\n")


if __name__ == "__main__":
    main()
