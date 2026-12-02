# Terminal Agent Probe

**Question:** does a small amount of *verifiable* terminal-task data make a small Cohere model a
better terminal agent, and does the gain carry over to task types it never trained on?

This is a laptop-to-one-GPU stand-in for **Terminal-Bench**. It copies Terminal-Bench's
structure: each task has an instruction, a starting directory, a sandboxed shell, a step and time
budget, and an automatic check of the final state. The tasks are procedurally generated, so you
can make as many as you need, and none come from Terminal-Bench itself, so there's nothing to
contaminate.

The question it answers is the one a data team needs answered before buying or building
data: **is this kind of data worth scaling, and does it generalise?**

## Results

See [RESULTS.md](RESULTS.md) for full data, per-family breakdowns, and reproducing instructions.
See [TB41_TRAINING_OBSERVATIONS.md](TB41_TRAINING_OBSERVATIONS.md) for observations directed at Cohere's modelling team.

| Experiment | Model | Pass rate (95% CI) | n |
|---|---|---|---|
| R7B baseline | command-r7b (7B) | 6.0% (3.2%--11.0%) | 150 |
| R7B few-shot (k=3) | command-r7b + 3 demos | 17.3% (12.1%--24.2%) | 150 |
| NMC baseline | north-mini-code-1.0 (30B MoE) | 66.7% (58.8%--73.7%) | 150 |
| NMC on TB 4.1 (exploratory) | north-mini-code-1.0 / terminus-2 | 0/7 | 7 |

For R7B, getting a usable action out of the reply is the first bottleneck: on 81% of its turns
the parser could not extract a `bash` or `finish` action. Three teacher demonstrations cut that
to 55% and raised the pass rate from 6% to 17%, but the gain sits in two of nine task families.
NMC scored 67% on the same tasks. That is a descriptive cross-model observation, not a
controlled comparison: the two runs differ in model size, backend, time-budget accounting,
token limit and serving stack (see [RESULTS.md](RESULTS.md#how-comparable-are-the-r7b-and-nmc-runs)).
NMC's own failures are mostly schema drift (`"tool_name"` instead of `"tool"`, `"parameters"`
instead of `"args"`), and only 5% of its replies follow the protocol strictly
(see [RESULTS.md](RESULTS.md#nmc-action-breakdown)).
An exploratory run of NMC on 7 of the 66 Terminal-Bench 4.1 tasks, through Harbor's terminus-2
agent with a 15- or 30-turn cap, solved none; it does not support general claims about NMC's TB 4.1 performance.

## What's being tested

**Student 1: Cohere Command R7B** (`CohereLabs/c4ai-command-r7b-12-2024`; Ollama `command-r7b`).
Cohere's open model, small enough for a laptop, built for tool use.
- License: CC-BY-NC 4.0 plus Cohere's acceptable use policy: non-commercial use only. Hugging Face weights are gated.
- Controls of similar size: swap `STUDENT_MODEL` to Qwen2.5-Coder-7B or Qwen3-8B (Apache 2.0).

**Student 2: Cohere North Mini Code 1.0** (30B MoE, 3B active; Apache 2.0). Cohere's
agentic coding model. Run through the Cohere API or OpenRouter (see `.env.example`);
LoRA on a 30B MoE does not fit a single consumer GPU, so arm C stays on R7B.

**Teacher:** Command A+ via Cohere's API. Its trajectories are subject to Cohere's API terms.
Each train task gets 3 teacher rollouts; a trajectory is kept only if the task's checker passes
(rejection sampling), and at most one is kept per task (the lowest-numbered successful sample,
not the best one).

| Arm | What changes | GPU? |
|---|---|---|
| A. Baseline | nothing | no |
| B. Few-shot | 3 verified teacher trajectories in the prompt (`--k 3`, one seeded draw) | no |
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
suggests the model learned the templates. A gain on unseen families is evidence of transfer to
new task *templates*, not to new capabilities: the unseen families reuse skills the seen ones
train (for example `rename_symbol` and `fix_bug` both edit code and keep tests passing), and with
only 3 unseen families one family can carry the whole result.

### What keeps the result trustworthy
- **The checkers are themselves tested.** The oracle (reference solutions) must pass 100%, and an
  agent that does nothing must pass 0%. `tests/test_pipeline.py` enforces both.
- **No leakage.** Unseen families never appear in training, and test instances identical to a train instance
  are dropped (hash of instruction, files and setup). Hashes and the seed are saved in `data/tasks/manifest.json`.
  This is exact-match dedup only: near-duplicates and structurally identical instances of a seen family
  are expected, by design, and are not detected.
- **Anti-gaming.** Tests must be unchanged, and scripts are run on inputs the agent never saw.
- **Statistics, and their limits.** Every result has a Wilson 95% CI, and comparisons are paired on the same
  tasks with a task-level bootstrap CI and an exact McNemar test. `05_compare.py` refuses runs with duplicate task ids or different task sets
  unless `--allow-partial` is given, and then reports how many tasks were left out. A gain whose CI includes 0 is reported as
  "no clear difference". These treat the 150 tasks as independent, but they come from 9 templates, so
  `05_compare.py` also prints a family-cluster bootstrap that resamples whole families. Neither captures
  variance from the few-shot demo draw or the task-generation seed. No power analysis has been done:
  the detectable effect depends on how many tasks flip between arms, not just on n.
- **Behaviour metrics**, not just pass rate:
  - finish rate
  - out-of-budget rate (Terminal-Bench's main failure mode)
  - action-parsing failure rate (see below)
  - command-timeout rate and truncated-reply rate (reply cut off at `max_tokens`)
  - mean steps

### How actions are parsed
The system prompt asks for exactly one JSON object and nothing else. The parser (`parse_action` in
`tprobe/agent.py`) is more permissive: it takes the first JSON object anywhere in the reply that has a
`"tool"` key, ignores surrounding prose, code fences and any later objects, and does not validate
the arguments (a `bash` action with no command runs an empty command). So the
**action-parsing failure rate** counts replies from which no usable `bash`/`finish` action could be
extracted. It is not a strict JSON-compliance rate; strict compliance would be lower.
`classify_action` labels every reply (strict, code_fence, extra_text, multiple_objects, bad_args,
no_json, invalid_json, missing_tool, unsupported_tool), and `scripts/06_action_failures.py`
applies it to saved runs, including runs made before these labels were logged.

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
python scripts/03_collect_teacher.py --samples 3   # 3 rollouts per task; the reported run had 900

# 5. Arm B, few-shot with k=3 teacher demos (no GPU)
python scripts/02_run_eval.py --client STUDENT --name fewshot3 --fewshot data/sft/sft.jsonl --k 3

# 6. Arm C, LoRA (GPU box)
pip install -r requirements-train.txt
python scripts/04_train_lora.py --model CohereLabs/c4ai-command-r7b-12-2024 --data data/sft/sft.jsonl --load-4bit
vllm serve CohereLabs/c4ai-command-r7b-12-2024 --enable-lora --lora-modules probe=out/lora --max-lora-rank 16
#    .env: STUDENT_BASE_URL=http://localhost:8000/v1, STUDENT_MODEL=probe
python scripts/02_run_eval.py --client STUDENT --name lora
#    for a fair comparison, re-run the baseline through vLLM too (STUDENT_MODEL = base model id)

# 7. Paired comparisons, overall and split into seen and unseen families
python scripts/05_compare.py runs/baseline runs/fewshot3
python scripts/05_compare.py runs/baseline runs/lora

# 8. Break action-parsing failures into categories
python scripts/06_action_failures.py runs/baseline runs/fewshot3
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
  - no usable action (see `06_action_failures.py` for the categories)
  - ran out of budget

  That table is the most useful thing to show.

## Using it to judge a data source

Any trajectory file in the same JSONL format (`{"messages": [...]}`, same tool protocol) can be
dropped in as arm D. Train on it at the **same number of examples** as arm C and compare both
against the baseline on the same test set. This is a direct way to ask whether vendor X's data,
or open dataset Y, is worth paying for or scaling. Report the unseen-family result as the headline.

## Connecting to the real benchmark

We ran an exploratory evaluation of NMC on 7 of the 66 Terminal-Bench 4.1 tasks via Harbor v0.27.0
and its terminus-2 reference agent. terminus-2 owns the prompt and the action protocol, so those runs
say little about NMC's own protocol compliance. See [RESULTS.md](RESULTS.md) for the writeup. To run your own:

```bash
OPENAI_API_KEY=<key> OPENAI_BASE_URL=https://api.cohere.ai/compatibility/v1 \
harbor run --repo "harbor-framework/terminal-bench@v4.1.0" \
    -a terminus-2 -m openai/north-mini-code-1.0 -n 1 -l 10 \
    --ak max_turns=30 --ak temperature=0 \
    --ak 'model_info={"max_tokens":16384,"max_input_tokens":128000,"max_output_tokens":16384}'
```

Never train on TB 4.1 tasks.

## Limitations
- **Easier than Terminal-Bench.** The tasks are short and single-container; the real benchmark has long-horizon,
  multi-service, ML and scientific tasks. Treat a positive result as "this data type helps",
  not as a predicted Terminal-Bench score.
- **Narrow templates.** With 9 families, the unseen-family split is small. Add families in
  `tprobe/tasks.py` to strengthen it: each needs a generator, a checker and a reference solution.
- **Not a controlled model comparison.** R7B and NMC ran under different backends, time-budget rules,
  token limits and serving stacks. Treat R7B vs NMC as descriptive.
- **One demo draw, one run.** The few-shot arm used a single seeded draw of 3 demonstrations and one
  temperature-0 run, on one generated task set. Variance across draws and task seeds is unmeasured.
- **Trajectory quality is checked only by final state.** A kept trajectory passed the checker; its
  efficiency, redundancy, robustness and whether it exploited a checker weakness are not scored, and the
  first success per task is kept rather than the best one.
- **Sandbox is isolated, not hardened.** Docker runs with no network and CPU, memory and process limits,
  but as root, with default capabilities and a host-mounted work directory. Fine for these tasks; not
  designed for hostile workloads.
- **Teacher terms.** Generated tasks contain no licensed content, but the teacher trajectories are model
  outputs and are subject to the teacher provider's terms. Command R7B's license is non-commercial.
- **Backend status:** the local backend passes the full self-test. The Docker backend
  (`tprobe-sandbox` from `docker/Dockerfile`) passes the oracle at 100% on all 9 families.
  Experiments 1 (R7B) used `--backend local` on an ephemeral pod; Experiment 2 (NMC) used
  `--backend docker`.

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
RESULTS.md         full experiment results, per-family breakdowns, methodology
TB41_TRAINING_OBSERVATIONS.md  observations for Cohere's modelling team
```
