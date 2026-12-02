"""Break action-parsing failures into categories from saved trajectories (no model, no Docker).

  python scripts/06_action_failures.py runs/baseline runs/fewshot3 runs/nmc_baseline

Re-reads every assistant reply in runs/<name>/results.jsonl and labels it with
tprobe.agent.classify_action. Works on runs made before the categories were logged.
The "parse failure" rate it prints should match summary.json's action_parse_failure_rate
(old runs: invalid_action_rate); a mismatch means the run used a different parser."""
import json
import sys
from collections import Counter
from pathlib import Path

from _common import ROOT  # noqa: F401
from tprobe.agent import ACCEPTED_NONSTRICT, FAILURE, classify_action

for d in map(Path, sys.argv[1:]):
    rows = [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]
    c = Counter()
    examples = {}
    for r in rows:
        for m in r.get("messages", [])[1:]:
            if m["role"] == "assistant":
                k = classify_action(m["content"] or "")
                c[k] += 1
                examples.setdefault(k, (r["id"], (m["content"] or "")[:160].replace("\n", "\\n")))
    n = sum(c.values()) or 1
    fail = sum(c[k] for k in FAILURE)
    nonstrict = sum(c[k] for k in ACCEPTED_NONSTRICT)
    print(f"\n{d.name}: {n} replies in {len(rows)} episodes")
    print(f"  parse failure (not executed): {fail / n:.1%}   accepted but not strict: {nonstrict / n:.1%}   "
          f"strict: {c['strict'] / n:.1%}")
    for k in ("strict",) + ACCEPTED_NONSTRICT + FAILURE:
        if c[k]:
            print(f"    {k:18s} {c[k]:6d}  {c[k] / n:6.1%}   e.g. {examples[k][0]}: {examples[k][1]!r}")
