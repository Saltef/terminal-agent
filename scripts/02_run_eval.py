"""Step 2 (and 5): run a model as a terminal agent on tasks and score it.

  python scripts/02_run_eval.py --client oracle --name oracle              # validates checkers (must be 100%)
  python scripts/02_run_eval.py --client STUDENT --name baseline
  python scripts/02_run_eval.py --client STUDENT --name fewshot3 --fewshot data/sft/sft.jsonl --k 3
"""
import argparse
import json
import random
from concurrent.futures import ThreadPoolExecutor

from _common import ROOT, dump, load_env
from tprobe.agent import OraclePolicy, run_episode
from tprobe.grade import summarize
from tprobe.llm import ChatClient
from tprobe.sandbox import make_sandbox
from tprobe.tasks import read_jsonl

ap = argparse.ArgumentParser()
ap.add_argument("--tasks", default=str(ROOT / "data/tasks/test.jsonl"))
ap.add_argument("--client", default="STUDENT", help="env prefix (STUDENT, TEACHER) or 'oracle'")
ap.add_argument("--name", required=True)
ap.add_argument("--backend", default="docker", choices=["docker", "local"])
ap.add_argument("--image", default="tprobe-sandbox")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--max-steps", type=int, default=20)
ap.add_argument("--cmd-timeout", type=int, default=30)
ap.add_argument("--temperature", type=float, default=0.0)
ap.add_argument("--fewshot", default="")
ap.add_argument("--k", type=int, default=3)  # the reported few-shot arm used k=3
ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--seed", type=int, default=0)
a = ap.parse_args()
load_env()
if a.backend == "local" and a.client != "oracle":
    print("WARNING: --backend local runs model-written commands directly on this machine.")

tasks = read_jsonl(a.tasks)[: a.limit or None]
client = OraclePolicy(tasks) if a.client == "oracle" else ChatClient.from_env(a.client, max_tokens=768)
fewshot = None
if a.fewshot:
    demos = random.Random(a.seed).sample(read_jsonl(a.fewshot), a.k)
    fewshot = [r["messages"] for r in demos]
    # Record which demos were drawn: the draw depends on the line order of the sft file, so the seed alone
    # does not identify them.
    fewshot_ids = [(r.get("id"), r.get("family")) for r in demos]
    print(f"few-shot demos: {fewshot_ids}", flush=True)


out = ROOT / "runs" / a.name
out.mkdir(parents=True, exist_ok=True)
results_path = out / "results.jsonl"

# Resume: load already-completed task ids so we skip them on restart.
done = {}
if results_path.exists():
    for line in results_path.read_text().splitlines():
        if line.strip():
            r = json.loads(line)
            done[r["id"]] = r
remaining = [t for t in tasks if t["id"] not in done]
if done:
    print(f"Resuming: {len(done)} done, {len(remaining)} remaining", flush=True)

import threading
_lock = threading.Lock()


def one(t):
    try:
        r = run_episode(client, make_sandbox(a.backend, a.image), t, a.max_steps, a.cmd_timeout,
                        temperature=a.temperature, fewshot=fewshot)
    except Exception as e:
        r = {"id": t["id"], "family": t["family"], "split_group": t["split_group"], "passed": False,
             "detail": "", "steps": 0, "invalid_actions": 0, "cmd_timeouts": 0, "nonzero_exits": 0,
             "finished": False, "budget_exhausted": False, "messages": [], "infra_error": str(e)}
    with _lock:
        done[r["id"]] = r
        with open(results_path, "a") as f:
            f.write(json.dumps(r) + "\n")
        n = len(done)
        if n % 10 == 0 or n == len(tasks):
            _write_summary(list(done.values()))
            print(f"  [{n}/{len(tasks)}] {sum(1 for v in done.values() if v['passed'])}/{n} passed", flush=True)
    return r


def _write_summary(results):
    s = summarize(results)
    s["infra_errors"] = sum(1 for r in results if r.get("infra_error"))
    s["usage"], s["config"] = getattr(client, "usage", {}), vars(a)
    if fewshot:
        s["fewshot_demos"] = fewshot_ids
    dump(s, out / "summary.json")


with ThreadPoolExecutor(a.workers) as ex:
    list(ex.map(one, remaining))

all_results = [done[t["id"]] for t in tasks if t["id"] in done]
# Rewrite results.jsonl in task order (appended order may differ).
results_path.write_text("".join(json.dumps(r) + "\n" for r in all_results))
_write_summary(all_results)
s = json.loads((out / "summary.json").read_text())
o = s["overall"]
print(f"{a.name}: pass {o['pass_rate']:.1%} (95% CI {o['ci95'][0]:.1%}-{o['ci95'][1]:.1%}, n={o['n']}), "
      f"finished {o['finish_rate']:.0%}, ran out of budget {o['budget_exhausted_rate']:.0%}, "
      f"mean steps {o['mean_steps']:.1f}, infra errors {s['infra_errors']}")
for g, b in s["by_group"].items():
    print(f"  [{g}] {b['pass_rate']:.1%} (n={b['n']})")
for f, b in s["by_family"].items():
    print(f"    {f:15s} {b['pass_rate']:.1%} (n={b['n']})")
