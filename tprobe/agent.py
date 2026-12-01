"""Terminal agent loop with a plain JSON-action protocol (works with any chat model).
Budgets mirror Terminal-Bench's main failure mode: running out of steps or time."""
from __future__ import annotations

import json
import time

from .tasks import check, prepare

SYSTEM = """You are an expert software engineer working in a Linux terminal. Complete the task, then stop.

Each turn, respond with exactly ONE JSON object and nothing else:
{"tool": "bash", "args": {"command": "<shell command>"}}   run a command in the task directory
{"tool": "finish", "args": {}}                              when the task is complete

Rules: commands run non-interactively (no editors, no prompts); each command has a time limit;
you have a limited number of turns, so inspect efficiently, act, verify, then finish."""

MAX_OBS = 3000


def parse_action(text: str):
    dec = json.JSONDecoder()
    i = text.find("{")
    while i != -1:
        try:
            obj, _ = dec.raw_decode(text[i:])
            if isinstance(obj, dict) and "tool" in obj:
                args = obj.get("args", {})
                return str(obj["tool"]), args if isinstance(args, dict) else {}
        except json.JSONDecodeError:
            pass
        i = text.find("{", i + 1)
    return None


def build_messages(instruction: str, fewshot=None):
    msgs = [{"role": "system", "content": SYSTEM}]
    for traj in fewshot or []:
        msgs.extend(m for m in traj if m["role"] != "system")
    msgs.append({"role": "user", "content": f"Task: {instruction}"})
    return msgs


def run_episode(client, sandbox, task: dict, max_steps: int = 20, cmd_timeout: int = 30,
                wall_budget_s: int = 600, temperature=None, fewshot=None) -> dict:
    if hasattr(client, "for_task"):  # oracle: bind the reference solution of this exact task
        client = client.for_task(task)
    t0 = time.time()
    stats = {"steps": 0, "invalid_actions": 0, "cmd_timeouts": 0, "nonzero_exits": 0, "finished": False,
             "budget_exhausted": False, "model_s": 0.0, "cmd_s": 0.0}
    try:
        sandbox.start()
        gold = prepare(task, sandbox)
        msgs = build_messages(task["instruction"], fewshot)
        n_prefix = len(msgs) - 1
        for _ in range(max_steps):
            # The time budget counts sandbox (command) time only, so slow local or remote
            # inference cannot turn into task failures and bias arms with longer prompts.
            if stats["cmd_s"] > wall_budget_s:
                stats["budget_exhausted"] = True
                break
            stats["steps"] += 1
            tm = time.time()
            reply = client.chat(msgs, temperature=temperature)
            stats["model_s"] += time.time() - tm
            msgs.append({"role": "assistant", "content": reply})
            act = parse_action(reply)
            if act is None or act[0] not in ("bash", "finish"):
                stats["invalid_actions"] += 1
                msgs.append({"role": "user", "content": 'Observation: {"error": "reply with exactly one JSON action: bash or finish"}'})
                continue
            tool, args = act
            if tool == "finish":
                stats["finished"] = True
                break
            tc = time.time()
            r = sandbox.run(str(args.get("command", "")), timeout=cmd_timeout)
            stats["cmd_s"] += time.time() - tc
            stats["cmd_timeouts"] += r["timed_out"]
            stats["nonzero_exits"] += r["exit_code"] != 0
            out = r["output"]
            if len(out) > MAX_OBS:
                out = out[: MAX_OBS // 2] + "\n...[truncated]...\n" + out[-MAX_OBS // 2:]
            msgs.append({"role": "user", "content": "Observation: " + json.dumps(
                {"exit_code": r["exit_code"], "timed_out": r["timed_out"], "output": out})})
        else:
            stats["budget_exhausted"] = True
        passed, detail = check(task, sandbox, gold)
    finally:
        sandbox.close()
    return {"id": task["id"], "family": task["family"], "split_group": task["split_group"],
            "passed": passed, "detail": detail, "wall_s": round(time.time() - t0, 1),
            **{k: round(v, 1) if isinstance(v, float) else v for k, v in stats.items()},
            "messages": [msgs[0]] + msgs[n_prefix:]}


class OraclePolicy:
    """Replays each task's reference solution. Validates the checkers: must pass 100%."""

    usage: dict = {}

    def __init__(self, tasks=None, task=None):
        self.task = task

    def for_task(self, task):
        return OraclePolicy(task=task)

    def chat(self, messages, temperature=None):
        qi = max(i for i, m in enumerate(messages) if m["role"] == "user" and m["content"].startswith("Task: "))
        n = sum(1 for m in messages[qi:] if m["role"] == "assistant")
        sol = self.task["solution"]
        if n < len(sol):
            return json.dumps({"tool": "bash", "args": {"command": sol[n]}})
        return json.dumps({"tool": "finish", "args": {}})
