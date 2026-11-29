"""Step 1: generate train and test tasks.
train: SEEN families only.  test: fresh instances of SEEN families + UNSEEN (test-only) families."""
import argparse
import json
from pathlib import Path

from _common import ROOT, dump
from tprobe.tasks import SEEN, UNSEEN, generate, instance_hash, write_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--out-dir", default=str(ROOT / "data/tasks"))
ap.add_argument("--n-train", type=int, default=300)
ap.add_argument("--n-test-seen", type=int, default=90)
ap.add_argument("--n-test-unseen", type=int, default=60)
ap.add_argument("--seed", type=int, default=13)
a = ap.parse_args()

train = generate(SEEN, a.n_train, a.seed, "train")
test = generate(SEEN, a.n_test_seen, a.seed + 1, "test-seen") + generate(UNSEEN, a.n_test_unseen, a.seed + 2, "test-unseen")
# instance-level dedup: no test instance (instruction + files + setup) may also appear in train
train_hashes = {instance_hash(t) for t in train}
n_before = len(test)
test = [t for t in test if instance_hash(t) not in train_hashes]
if len(test) < n_before:
    print(f"[dedup] removed {n_before - len(test)} test tasks identical to train tasks")
out = Path(a.out_dir)
manifest = {"seed": a.seed, "seen_families": sorted(SEEN), "unseen_families": sorted(UNSEEN),
            "n_train": len(train), "n_test": len(test),
            "sha256": {"train.jsonl": write_jsonl(train, out / "train.jsonl"),
                       "test.jsonl": write_jsonl(test, out / "test.jsonl")}}
dump(manifest, out / "manifest.json")
print(json.dumps({k: manifest[k] for k in ("n_train", "n_test", "seen_families", "unseen_families")}, indent=2))
