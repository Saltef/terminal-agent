"""Step 3: roll out a stronger teacher on TRAIN tasks; keep only trajectories whose final state
passes the checker (rejection sampling). Output is chat-format SFT data.
Check that the teacher's terms allow training on its outputs."""
import argparse
import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from _common import ROOT, dump, load_env
from tprobe.agent import OraclePolicy, run_episode
from tprobe.llm import ChatClient
from tprobe.sandbox import make_sandbox
from tprobe.tasks import UNSEEN, read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default=str(ROOT / "data/tasks/train.jsonl"))
ap.add_argument("--client", default="TEACHER")
ap.add_argument("--backend", default="docker", choices=["docker", "local"])
ap.add_argument("--image", default="tprobe-sandbox")
ap.add_argument("--samples", type=int, default=3)  # the reported run used 3 (900 rollouts / 300 tasks)
ap.add_argument("--temperature", type=float, default=0.7)
ap.add_argument("--max-per-task", type=int, default=1)
ap.add_argument("--max-steps", type=int, default=20)
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--out", default=str(ROOT / "data/sft/sft.jsonl"))
a = ap.parse_args()
load_env()

tasks = read_jsonl(a.tasks)[: a.limit or None]
assert all(t["id"].startswith("train-") and t["family"] not in UNSEEN for t in tasks), "train tasks only"
client = OraclePolicy(tasks) if a.client == "oracle" else ChatClient.from_env(a.client, max_tokens=768)

out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
rolls_path = out.with_suffix(".rolls.jsonl")

# Resume: load already-completed rollouts so we skip them on restart.
done_rolls = []
done_keys = set()
if rolls_path.exists():
    for line in rolls_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            done_rolls.append(r)
            done_keys.add((r["id"], r.get("_sample_idx", 0)))

jobs = []
for t in tasks:
    for s in range(a.samples):
        if (t["id"], s) not in done_keys:
            jobs.append((t, s))
if done_rolls:
    print(f"Resuming: {len(done_rolls)} rollouts done, {len(jobs)} remaining", file=sys.stderr, flush=True)

_lock = threading.Lock()


def one(item):
    t, sample_idx = item
    try:
        r = run_episode(client, make_sandbox(a.backend, a.image), t, a.max_steps, temperature=a.temperature)
    except Exception as e:
        r = {"id": t["id"], "passed": False, "infra_error": str(e)}
    r["_sample_idx"] = sample_idx
    with _lock:
        done_rolls.append(r)
        with open(rolls_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        n = len(done_rolls)
        total = len(done_rolls) + len(jobs) - n + len([j for j in jobs if (j[0]["id"], j[1]) in done_keys])
        passed = sum(1 for x in done_rolls if x.get("passed"))
        if n % 10 == 0:
            print(f"  [{n}] {passed} passed so far", file=sys.stderr, flush=True)
    return r


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(one, jobs))

# Post-process: apply max-per-task filtering on all rollouts. Sort first so the kept trajectory is the
# lowest-index successful sample, not whichever thread finished first (that order is not reproducible).
# This keeps the FIRST success, not the best one: no efficiency or quality ranking is applied.
done_rolls.sort(key=lambda r: (r["id"], r.get("_sample_idx", 0)))
kept, per = [], {}
for r in done_rolls:
    if r["passed"] and per.get(r["id"], 0) < a.max_per_task:
        per[r["id"]] = per.get(r["id"], 0) + 1
        kept.append({"id": r["id"], "family": r["family"], "steps": r["steps"], "messages": r["messages"]})
out.write_text("".join(json.dumps(k) + "\n" for k in kept))
stats = {"rollouts": len(done_rolls), "kept": len(kept), "tasks": len(tasks), "tasks_solved": len(per),
         "yield": len(per) / max(1, len(tasks)), "infra_errors": sum(1 for r in done_rolls if r.get("infra_error")),
         "usage": getattr(client, "usage", {})}
dump(stats, out.with_suffix(".stats.json"))
print(json.dumps(stats, indent=2))
