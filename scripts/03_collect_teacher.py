"""Step 3: roll out a stronger teacher on TRAIN tasks; keep only trajectories whose final state
passes the checker (rejection sampling). Output is chat-format SFT data.
Check that the teacher's terms allow training on its outputs."""
import argparse
import json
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
ap.add_argument("--samples", type=int, default=2)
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
jobs = [t for t in tasks for _ in range(a.samples)]


def one(t):
    try:
        return run_episode(client, make_sandbox(a.backend, a.image), t, a.max_steps, temperature=a.temperature)
    except Exception as e:
        return {"id": t["id"], "passed": False, "infra_error": str(e)}


with ThreadPoolExecutor(a.workers) as ex:
    rolls = list(ex.map(one, jobs))
kept, per = [], {}
for r in rolls:
    if r["passed"] and per.get(r["id"], 0) < a.max_per_task:
        per[r["id"]] = per.get(r["id"], 0) + 1
        kept.append({"id": r["id"], "family": r["family"], "steps": r["steps"], "messages": r["messages"]})
out = Path(a.out)
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text("".join(json.dumps(k) + "\n" for k in kept))
stats = {"rollouts": len(rolls), "kept": len(kept), "tasks": len(tasks), "tasks_solved": len(per),
         "yield": len(per) / max(1, len(tasks)), "infra_errors": sum(1 for r in rolls if r.get("infra_error")),
         "usage": getattr(client, "usage", {})}
dump(stats, out.with_suffix(".stats.json"))
print(json.dumps(stats, indent=2))
