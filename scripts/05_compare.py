"""Step 6: paired comparison of two runs on the same tasks, overall and seen/unseen.
The verdict uses the task-level bootstrap; the family-cluster line shows how much of the result
survives treating each task family as one unit (see tprobe/grade.py for the limits of both).

  python scripts/05_compare.py runs/baseline runs/lora
  python scripts/05_compare.py runs/baseline runs/lora --allow-partial   # compare only the overlap, and say so
"""
import json
import sys
from pathlib import Path

from _common import ROOT  # noqa: F401
from tprobe.grade import paired_compare

args = [x for x in sys.argv[1:] if not x.startswith("--")]
allow_partial = "--allow-partial" in sys.argv
a_dir, b_dir = map(Path, args[:2])
load = lambda d: [json.loads(l) for l in (d / "results.jsonl").read_text().splitlines() if l.strip()]
A, B = load(a_dir), load(b_dir)
for label, keep in [("overall", lambda r: True), ("seen families", lambda r: r["split_group"] == "seen"),
                    ("unseen families", lambda r: r["split_group"] == "unseen")]:
    a, b = [r for r in A if keep(r)], [r for r in B if keep(r)]
    if not a:
        continue
    res = paired_compare(a, b, allow_partial=allow_partial)
    lo, hi = res["delta_ci95"]
    verdict = "IMPROVED" if lo > 0 else "WORSE" if hi < 0 else "NO CLEAR DIFFERENCE (CI includes 0)"
    print(f"{label:16s} {res['pass_a']:.1%} -> {res['pass_b']:.1%}  delta {res['delta']:+.1%} "
          f"(95% CI {lo:+.1%} to {hi:+.1%}), McNemar p={res['mcnemar_p']:.3g}, n={res['n_paired']}, "
          f"fixed {res['fixed_by_b']}, broke {res['broken_by_b']} -> {verdict}")
    if res["excluded_only_a"] or res["excluded_only_b"]:
        print(f"{'':16s} PARTIAL: excluded {res['excluded_only_a']} tasks only in A, {res['excluded_only_b']} only in B")
    if "delta_ci95_family" in res:
        flo, fhi = res["delta_ci95_family"]
        print(f"{'':16s} family-cluster bootstrap ({res['n_families']} families): 95% CI {flo:+.1%} to {fhi:+.1%}, "
              f"{res['share_boot_delta_le_0_family']:.0%} of resamples show no gain")
