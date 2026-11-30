# Terminal Agent Probe

**Question:** does a small amount of *verifiable* terminal-task data make a small Cohere model a
better terminal agent, and does the gain carry over to task types it never trained on?

This is a laptop-to-one-GPU stand-in for **Terminal-Bench**, the benchmark where Command A+
sits near the bottom (Vals Terminal-Bench 2.1: 17.6%, 74th of 75). It copies Terminal-Bench's
structure: each task has an instruction, a starting directory, a sandboxed shell, a step and time
budget, and an automatic check of the final state. The tasks are procedurally generated, so you
can make as many as you need, and none come from Terminal-Bench itself, so there's nothing to
contaminate.

The question it answers is the one a data team needs answered before buying or building
data: **is this kind of data worth scaling, and does it generalise?**

## What's being tested

**Second student: Cohere North Mini Code 1.0** (Jun 2026; 30B MoE, 3B active; Apache 2.0). This is Cohere's
agentic coding model, trained for the OpenCode harness. Run arms A and B against it through the Cohere API or
OpenRouter (see `.env.example`); LoRA on a 30B MoE does not fit a single consumer GPU, so arm C stays on R7B.
Artificial Analysis reports it near 0% on Terminal-Bench 4.1 with mini-swe-agent; this probe's plain JSON-action
harness is a cheap way to test whether harness format is part of that gap.

**Student: Cohere Command R7B** (`CohereLabs/c4ai-command-r7b-12-2024`; Ollama `command-r7b`).
It is Cohere's own open model, small enough for a laptop, and built for tool use.
- License: CC-BY-NC 4.0, which is fine for personal research but not for commercial use. The Hugging Face weights are gated.
- Controls of similar size: swap `STUDENT_MODEL` to Qwen2.5-Coder-7B or Qwen3-8B (Apache 2.0)
  to see whether the effect is specific to Cohere's model.

**Teacher:** a stronger model, for example Command A / A+ via Cohere's API (Apache-2.0 weights).
Its trajectories are kept only if the task's checker passes (rejection sampling).

| Arm | What changes | GPU? |
|---|---|---|
| A. Baseline | nothing | no |
| B. Few-shot | 2 verified teacher trajectories in the prompt | no |
| C. LoRA SFT | fine-tune on all verified teacher trajectories | one 24GB GPU |
| D. (optional) Other data source | train on a different trajectory set, e.g. a vendor sample, at the **same size** as C | one 24GB GPU |

## Task families

| Family | Split | What the agent must do | Checked by |
|---|---|---|---|
| log_errors | seen | parse an access log, count distinct IPs with errors | exact answer |
| csv_totals | seen | aggregate a CSV, write a sorted, formatted report | exact file |
| json_filter | seen | filter JSON records (e.g. with jq), write sorted output | exact file |
| fix_bug | seen | find and fix a bug so the unit tests pass, without touching tests | tests pass, tests unchanged (hash) |
| git_find | seen | find the commit that introduced a string | commit hash |
| write_script | seen | write a reusable bash script | run on a **hidden** input |
| sqlite_query | **unseen** | query a SQLite database | exact answer |
| organize_files | **unseen** | reorganise files by extension | final directory layout |
| rename_symbol | **unseen** | rename a function across a small codebase | tests pass, tests unchanged |

**Seen** families appear in training; test uses fresh instances of them. **Unseen** families are
test-only. The gap between the two is the most interesting number: a gain only on seen families
means the model learned the templates, while a gain on unseen ones means it got better at terminal work.

### What keeps the result trustworthy
- **The checkers are themselves tested.** The oracle (reference solutions) must pass 100%, and an
  agent that does nothing must pass 0%. `tests/test_pipeline.py` enforces both.
- **No leakage.** Unseen families never appear in training, and test instances identical to a train instance
  are dropped (hash of instruction, files and setup). Hashes and the seed are saved in `data/tasks/manifest.json`.
- **Anti-gaming.** Tests must be unchanged, and scripts are run on inputs the agent never saw.
- **Honest statistics.** Every result has a Wilson 95% CI, and comparisons are paired on the same
  tasks with a bootstrap CI and an exact McNemar test. A gain whose CI includes 0 is reported as
  "no clear difference". With 150 test tasks, expect to detect gains of about 10 points or more.
- **Behaviour metrics**, not just pass rate:
  - finish rate
  - out-of-budget rate (Terminal-Bench's main failure mode)
  - invalid-action rate
  - command-timeout rate
  - mean steps

## Setup

You need Python 3.10+ and Docker.

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env                 # fill in student and teacher endpoints
python tests/test_pipeline.py        # offline self-test (local backend, no model)
docker build -t tprobe-sandbox docker/
ollama pull command-r7b              # student on a laptop
```

The Docker sandbox runs every model command with **no network**, 1 CPU, 1GB RAM and a process
limit. `--backend local` exists only for the offline self-test and oracle runs, because it
runs commands directly on your machine.

## Run it

```bash
# 1. Generate tasks: 300 train (seen families), 150 test (90 seen + 60 unseen)
python scripts/01_build_tasks.py

# 2. Check the checkers with the oracle: must be 100%
python scripts/02_run_eval.py --client oracle --name oracle

# 3. Arm A, baseline
python scripts/02_run_eval.py --client STUDENT --name baseline

# 4. Teacher trajectories on train tasks (try --limit 30 first to check yield and cost)
python scripts/03_collect_teacher.py --samples 2

# 5. Arm B, few-shot (no GPU)
python scripts/02_run_eval.py --client STUDENT --name fewshot2 --fewshot data/sft/sft.jsonl --k 2

# 6. Arm C, LoRA (GPU box)
pip install -r requirements-train.txt
python scripts/04_train_lora.py --model CohereLabs/c4ai-command-r7b-12-2024 --data data/sft/sft.jsonl --load-4bit
vllm serve CohereLabs/c4ai-command-r7b-12-2024 --enable-lora --lora-modules probe=out/lora --max-lora-rank 16
#    .env: STUDENT_BASE_URL=http://localhost:8000/v1, STUDENT_MODEL=probe
python scripts/02_run_eval.py --client STUDENT --name lora
#    for a fair comparison, re-run the baseline through vLLM too (STUDENT_MODEL = base model id)

# 7. Paired comparisons, overall and split into seen and unseen families
python scripts/05_compare.py runs/baseline runs/fewshot2
python scripts/05_compare.py runs/baseline runs/lora
```

A rented 24GB GPU (an A10, L4 or 4090) for a few hours is enough for step 6.

Each run writes:
- `runs/<name>/summary.json`: pass rates with CIs, by group and family, plus behaviour metrics and tokens
- `runs/<name>/results.jsonl`: full trajectories. Read about 20 baseline failures and tag them, for example:
  - wrong approach
  - broke the tests
  - edited the tests
  - looped
  - never finished
  - bad JSON
  - ran out of budget

  That table is the most useful thing to show.

## Using it to judge a data source

Any trajectory file in the same JSONL format (`{"messages": [...]}`, same tool protocol) can be
dropped in as arm D. Train on it at the **same number of examples** as arm C and compare both
against the baseline on the same test set. This is a direct way to ask whether vendor X's data,
or open dataset Y, is worth paying for or scaling. Report the unseen-family result as the headline.

## Connecting to the real benchmark (optional)

After the probe, run the baseline and LoRA student on the public Terminal-Bench tasks with
the official harness, as an evaluation only. Never train on those tasks, and keep the benchmark's canary
string in your decontamination blocklist. Check tbench.ai for the current harness and
instructions; versions 2.x, 3.0 and 4.0 are not interchangeable. Expect small absolute numbers
from a 7B model; what matters is the direction of change and its CI.

## Limitations
- **Easier than Terminal-Bench.** The tasks are short and single-container; the real benchmark has long-horizon,
  multi-service, ML and scientific tasks. Treat a positive result as "this data type helps",
  not as a predicted Terminal-Bench score.
- **Narrow templates.** With 9 families, the unseen-family split is small. Add families in
  `tprobe/tasks.py` to strengthen it: each needs a generator, a checker and a reference solution.
- **Teacher terms.** The teacher's terms of service apply to its trajectories, and Command R7B's license is non-commercial.
- **Tested so far:** the local backend passes the full self-test. The Docker backend passed the
  oracle on 7 of 9 families using a plain python:3.12-slim image; the command timeouts and the
  no-network setting were also confirmed. git_find and json_filter need the git and jq from
  `docker/Dockerfile`, which I couldn't build in my environment. After building the image, run the oracle once
  (step 2) and confirm 100%.

## Layout
```
tprobe/tasks.py    task families, reference solutions, checkers, instance hashing
tprobe/sandbox.py  Docker sandbox (default) and a local backend for tests
tprobe/agent.py    JSON-action terminal agent loop with step and time budgets; oracle policy
tprobe/llm.py      OpenAI-compatible chat client (Ollama, vLLM, Cohere compatibility API)
tprobe/grade.py    Wilson CIs, paired bootstrap, McNemar test
scripts/01..05     pipeline steps
docker/Dockerfile  sandbox image
tests/             offline self-test
DATA_CARD.md       datasheet for generated tasks and trajectories
```
