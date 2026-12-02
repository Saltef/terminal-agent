"""Pass-rate statistics with Wilson CIs, and paired A/B comparison (bootstrap + exact McNemar).

Limits worth stating with every result: Wilson CIs and the task-level bootstrap treat the test
tasks as independent draws. They are not: tasks come from 9 templates, so tasks in one family are
correlated. paired_compare() therefore also reports a family-cluster bootstrap, which resamples
whole families. With only 9 (or 3 unseen) families it is wide and coarse; read it as a robustness
check, not a precise interval. Neither covers variance from the few-shot demo draw or the task seed."""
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
            # share of model replies from which no usable bash/finish action could be extracted
            "action_parse_failure_rate": sum(r["invalid_actions"] for r in rs) / steps,
            "invalid_action_rate": sum(r["invalid_actions"] for r in rs) / steps,  # old name, kept for old runs
            "cmd_timeout_rate": sum(r["cmd_timeouts"] for r in rs) / steps,
            "truncated_reply_rate": sum(r.get("truncated_replies", 0) for r in rs) / steps,
            "action_kinds": _sum_kinds(rs)}


def _sum_kinds(rs):
    out = defaultdict(int)
    for r in rs:
        for k, v in (r.get("action_kinds") or {}).items():
            out[k] += v
    return dict(sorted(out.items()))


def summarize(results):
    fam, grp = defaultdict(list), defaultdict(list)
    for r in results:
        fam[r["family"]].append(r)
        grp[r["split_group"]].append(r)
    return {"overall": _block(results), "by_group": {g: _block(v) for g, v in sorted(grp.items())},
            "by_family": {f: _block(v) for f, v in sorted(fam.items())}}


def paired_compare(a, b, n_boot=10000, seed=0, allow_partial=False):
    """Paired comparison on the same tasks. Refuses duplicate ids, and by default refuses runs whose
    task-id sets differ (an incomplete or different run would otherwise shrink n silently).
    With allow_partial=True it compares the overlap and reports what was left out."""
    for name, rs in (("A", a), ("B", b)):
        ids_ = [r["id"] for r in rs]
        if len(ids_) != len(set(ids_)):
            dup = sorted({i for i in ids_ if ids_.count(i) > 1})
            raise ValueError(f"run {name} has duplicate task ids: {dup[:5]}")
    ra, rb = {r["id"]: bool(r["passed"]) for r in a}, {r["id"]: bool(r["passed"]) for r in b}
    only_a, only_b = sorted(set(ra) - set(rb)), sorted(set(rb) - set(ra))
    if (only_a or only_b) and not allow_partial:
        raise ValueError(f"task-id sets differ: {len(only_a)} only in A (e.g. {only_a[:3]}), "
                         f"{len(only_b)} only in B (e.g. {only_b[:3]}); pass allow_partial=True to compare the overlap")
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
    out = {"n_paired": n, "pass_a": sum(da) / n, "pass_b": sum(db) / n, "delta": sum(diffs) / n,
           "delta_ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
           "fixed_by_b": b01, "broken_by_b": b10, "mcnemar_p": p,
           "excluded_only_a": len(only_a), "excluded_only_b": len(only_b)}
    fam = {r["id"]: r.get("family") for r in a}
    if all(fam.get(i) for i in ids):
        out.update(family_cluster_bootstrap([(fam[i], d) for i, d in zip(ids, diffs)], n_boot, seed))
    return out


def family_cluster_bootstrap(fam_diffs, n_boot=10000, seed=0):
    """Resample whole task families with replacement; delta = pooled mean of paired diffs."""
    by = defaultdict(list)
    for f, d in fam_diffs:
        by[f].append(d)
    groups = [(sum(v), len(v)) for v in by.values()]
    rng, g = random.Random(seed), len(groups)
    boots = []
    for _ in range(n_boot):
        s = [groups[rng.randrange(g)] for _ in range(g)]
        boots.append(sum(x for x, _ in s) / sum(m for _, m in s))
    boots.sort()
    return {"n_families": g, "delta_ci95_family": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot) - 1]],
            "share_boot_delta_le_0_family": sum(b <= 0 for b in boots) / n_boot}
