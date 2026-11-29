"""Pass-rate statistics with Wilson CIs, and paired A/B comparison (bootstrap + exact McNemar)."""
from __future__ import annotations

import math
import random
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 0.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def _block(rs):
    n, k = len(rs), sum(r["passed"] for r in rs)
    steps = max(1, sum(r["steps"] for r in rs))
    lo, hi = wilson(k, n)
    return {"n": n, "pass_rate": k / n if n else 0.0, "ci95": [lo, hi],
            "finish_rate": sum(r["finished"] for r in rs) / n if n else 0.0,
            "budget_exhausted_rate": sum(r["budget_exhausted"] for r in rs) / n if n else 0.0,
            "mean_steps": sum(r["steps"] for r in rs) / n if n else 0.0,
            "invalid_action_rate": sum(r["invalid_actions"] for r in rs) / steps,
            "cmd_timeout_rate": sum(r["cmd_timeouts"] for r in rs) / steps}


def summarize(results):
    fam, grp = defaultdict(list), defaultdict(list)
    for r in results:
        fam[r["family"]].append(r)
        grp[r["split_group"]].append(r)
    return {"overall": _block(results), "by_group": {g: _block(v) for g, v in sorted(grp.items())},
            "by_family": {f: _block(v) for f, v in sorted(fam.items())}}


def paired_compare(a, b, n_boot=10000, seed=0):
    ra, rb = {r["id"]: bool(r["passed"]) for r in a}, {r["id"]: bool(r["passed"]) for r in b}
    ids = sorted(set(ra) & set(rb))
    if not ids:
        raise ValueError("no overlapping task ids")
    da, db = [ra[i] for i in ids], [rb[i] for i in ids]
    diffs = [int(y) - int(x) for x, y in zip(da, db)]
    n, rng = len(ids), random.Random(seed)
    boots = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(n_boot))
    b01 = sum(1 for x, y in zip(da, db) if not x and y)
    b10 = sum(1 for x, y in zip(da, db) if x and not y)
    m = b01 + b10
    p = 1.0 if m == 0 else min(1.0, 2 * sum(math.comb(m, j) for j in range(min(b01, b10) + 1)) / 2 ** m)
    return {"n_paired": n, "pass_a": sum(da) / n, "pass_b": sum(db) / n, "delta": sum(diffs) / n,
            "delta_ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
            "fixed_by_b": b01, "broken_by_b": b10, "mcnemar_p": p}
