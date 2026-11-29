"""Step 6: paired comparison of two runs on the same tasks, overall and seen/unseen.

  python scripts/05_compare.py runs/baseline runs/lora
"""
import json
import sys
from pathlib import Path

from _common import ROOT  # noqa: F401
from tprobe.grade import paired_compare

a_dir, b_dir = map(Path, sys.argv[1:3])
load = lambda d: [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]
A, B = load(a_dir), load(b_dir)
for label, keep in [("overall", lambda r: True), ("seen families", lambda r: r["split_group"] == "seen"),
                    ("unseen families", lambda r: r["split_group"] == "unseen")]:
    a, b = [r for r in A if keep(r)], [r for r in B if keep(r)]
    if not a:
        continue
    res = paired_compare(a, b)
    lo, hi = res["delta_ci95"]
    verdict = "IMPROVED" if lo > 0 else "WORSE" if hi < 0 else "NO CLEAR DIFFERENCE (CI includes 0)"
    print(f"{label:16s} {res['pass_a']:.1%} -> {res['pass_b']:.1%}  delta {res['delta']:+.1%} "
          f"(95% CI {lo:+.1%} to {hi:+.1%}), McNemar p={res['mcnemar_p']:.3g}, n={res['n_paired']}, "
          f"fixed {res['fixed_by_b']}, broke {res['broken_by_b']} -> {verdict}")
