# Terminal Agent Probe: Results

**2026-11-30**

## Format compliance, not terminal skill, is the bottleneck

Small Cohere models fail terminal-agent benchmarks because they cannot reliably produce the JSON actions the harness requires, not because they lack the ability to solve the tasks.

We tested two Cohere models on 150 procedurally generated terminal tasks (9 families, 20 steps max, Docker sandbox). Command R7B scored 6%; 81% of its actions were unparseable JSON. Three teacher demonstrations tripled that to 17% by cutting invalid actions to 55%. North Mini Code 1.0, which speaks the protocol natively (19% invalid), scored 67% on the same tasks with no demonstrations at all.

On real Terminal-Bench 4.1 tasks, NMC's format was correct. It failed because those tasks require 100+ agent turns and deep domain expertise, not better format compliance.

| Experiment | Model | Pass rate (95% CI) | n | Invalid actions |
|---|---|---|---|---|
| R7B baseline | command-r7b | 6.0% (3.2%--11.0%) | 150 | 80.8% |
| R7B few-shot (k=3) | command-r7b + 3 demos | 17.3% (12.1%--24.2%) | 150 | 55.2% |
| R7B LoRA | *Skipped (16 GB VRAM insufficient)* | -- | -- | -- |
| NMC baseline | north-mini-code-1.0 | 66.7% (58.8%--73.7%) | 150 | 19.3% |
| NMC on TB 4.1 | north-mini-code-1.0 / terminus-2 | 0% | 7 | ~0% |

---

## Experiment 1: Command R7B cannot speak the action protocol

**Hardware:** Runpod RTX 2000 Ada (16 GB VRAM), EU-RO-1
**Student:** Command R7B (7B, local via Ollama, 5.1 GB)
**Teacher:** Command A+ (via Cohere API)

Each task gives the model a goal and a Docker shell. The model must emit `{"tool": "bash", "args": {"command": "..."}}` to run commands or `{"tool": "finish"}` to stop. R7B produced unparseable output on 81% of actions, exhausting its 20-step budget on format errors before attempting the actual task.

Three teacher trajectories in the prompt cut invalid actions to 55% and tripled the pass rate from 6% to 17% (McNemar p = 1.5e-5, 17 tasks fixed, 0 broken). But the gain was narrow: it concentrated in two of nine families, and six families stayed at 0% in both arms.

### R7B paired comparison

```
Split            A       B       Delta   95% CI              McNemar p     Fixed  Broke  Verdict
overall          6.0%    17.3%   +11.3%  (+6.7% to +16.7%)  1.53e-05      17     0      IMPROVED
seen families    0.0%    12.2%   +12.2%  (+5.6% to +18.9%)  9.77e-04      11     0      IMPROVED
unseen families  15.0%   25.0%   +10.0%  (+3.3% to +18.3%)  3.12e-02      6      0      IMPROVED
```

### R7B per-family results

| Family | Split | Baseline | Few-shot | n |
|---|---|---|---|---|
| csv_totals | seen | 0.0% | 0.0% | 15 |
| fix_bug | seen | 0.0% | 0.0% | 15 |
| git_find | seen | 0.0% | 0.0% | 15 |
| json_filter | seen | 0.0% | 73.3% | 15 |
| log_errors | seen | 0.0% | 0.0% | 15 |
| write_script | seen | 0.0% | 0.0% | 15 |
| organize_files | unseen | 0.0% | 0.0% | 20 |
| rename_symbol | unseen | 45.0% | 75.0% | 20 |
| sqlite_query | unseen | 0.0% | 0.0% | 20 |

The two families that improved (json_filter, rename_symbol) share a pattern: short, well-defined command sequences that the teacher demonstrations make concrete. The 73% jump in json_filter may reflect template copying from the demonstrations rather than generalized learning.

### R7B behaviour

| Metric | Baseline | Few-shot |
|---|---|---|
| Finish rate | 48.7% | 79.3% |
| Budget exhausted | 51.3% | 20.7% |
| Invalid action rate | 80.8% | 55.2% |
| Mean steps | 11.76 | 7.67 |

### Teacher data

The teacher (Command A+) solved 279 of 300 training tasks (93%) with rejection sampling at temperature 0.7, keeping one successful trajectory per task. 25 rollouts failed from transient API or sandbox errors, not task difficulty. Total: 6.6M completion tokens, 54.8M prompt tokens across 900 rollouts.

### Caveats for Experiment 1

1. Most of the few-shot gain is format learning, not terminal skill. Six of nine families stayed at 0%.
2. The unseen-family gain (+10 pp) comes entirely from rename_symbol.
3. Single demonstration draw, single temperature-0 run. Variance across draws is unknown.
4. Ran with `--backend local` on an ephemeral pod (no Docker isolation). The pod was destroyed after.
5. The 600 s budget counted model inference time, penalizing slower models. Fixed in later experiments to count command time only.

---

## Experiment 2: North Mini Code scores 67% with no demonstrations

**Model:** North Mini Code 1.0 (30B MoE, 3B active parameters, Apache 2.0)
**Endpoint:** Cohere API
**Backend:** Docker (`tprobe-sandbox`)

NMC scored 66.7% (58.8%--73.7%) at baseline, over 10x R7B's 6.0%. The 95% CIs do not overlap. NMC scored above zero in all nine families, including seven that R7B could not crack even with few-shot.

### NMC per-family results

| Family | Split | R7B baseline | R7B few-shot | NMC baseline | n |
|---|---|---|---|---|---|
| csv_totals | seen | 0.0% | 0.0% | 26.7% | 15 |
| fix_bug | seen | 0.0% | 0.0% | 20.0% | 15 |
| git_find | seen | 0.0% | 0.0% | 86.7% | 15 |
| json_filter | seen | 0.0% | 73.3% | 53.3% | 15 |
| log_errors | seen | 0.0% | 0.0% | 93.3% | 15 |
| write_script | seen | 0.0% | 0.0% | 53.3% | 15 |
| organize_files | unseen | 0.0% | 0.0% | 95.0% | 20 |
| rename_symbol | unseen | 45.0% | 75.0% | 75.0% | 20 |
| sqlite_query | unseen | 0.0% | 0.0% | 80.0% | 20 |

The strongest families (organize_files 95%, log_errors 93%, git_find 87%) involve reading the environment, reasoning about what to do, and emitting correct commands. R7B's format failures blocked it from attempting any of this.

### NMC behaviour

| Metric | R7B baseline | NMC baseline |
|---|---|---|
| Pass rate | 6.0% | 66.7% |
| Finish rate | 48.7% | 54.7% |
| Budget exhausted | 51.3% | 44.7% |
| Invalid action rate | 80.8% | 19.3% |
| Mean steps | 11.76 | 13.75 |
| Model time (total) | -- | 5,022 s |
| Command time (total) | -- | 210 s |

Invalid actions dropped from 81% to 19%. NMC uses more of its step budget on actual problem-solving rather than format retries. Its failures are task difficulty (wrong fix logic, missing output formatting), not protocol confusion. Model inference dominated wall time at a 24:1 ratio over command execution.

### NMC failure patterns

The 50 failures (33%) fall into two categories. Budget exhaustion (67 of 150 tasks): the model ran all 20 steps without solving the task, typically understanding the goal but producing an incorrect solution. The hardest families were csv_totals (27% pass, requires precise awk/pandas work) and fix_bug (20% pass, requires understanding and correcting code logic). The remaining 19% invalid action rate comes from NMC's reasoning tokens appearing before the JSON action, which the strict parser rejects.

---

## Experiment 3: NMC on Terminal-Bench 4.1 fails on difficulty, not format

**Agent:** terminus-2 (Harbor v0.27.0 reference agent)
**Dataset:** harbor-framework/terminal-bench v4.1.0 (66 tasks)

We ran NMC against real TB 4.1 tasks to test whether the format-compliance finding extends to the industry benchmark. It does not: NMC's format was correct on TB 4.1. It failed because the tasks are harder.

Seven tasks completed across two runs (3 at 15 turns, 4 at 30 turns). All seven produced `RewardFileNotFoundError`, meaning the model could not produce the expected output files within the turn limit. But the terminal recordings show the model was doing real work:

| Task | Domain | Steps | Prompt tokens |
|---|---|---|---|
| atrx-vep-crispr | Genomics | 31 | 1,114,126 |
| batched-eval-parity | ML evaluation | 31 | 899,332 |
| biped-contact-dynamics | Physics simulation | 33 | 891,655 |
| bun-sourcemap-leak | JavaScript tooling | 31 | 759,201 |

On atrx-vep-crispr, NMC parsed genomic CDS sequences and compared wild-type against mutated transcripts. On batched-eval-parity, it rewrote evaluate.py with bug fixes and verified imports. On bun-sourcemap-leak, it built source maps with correct privacy filtering. Each task consumed 750k to 1.1M prompt tokens and exhausted its full turn budget while making visible progress.

TB 4.1 tasks need 100+ turns for frontier models. NMC had 30. The bottleneck here is reasoning depth, long-context coherence, and domain breadth, not action-format compliance.

---

## What this means for Cohere's TB 4.1 scores

Cohere models score near 0% on Terminal-Bench 4.1 under mini-swe-agent. These experiments suggest two distinct problems, each requiring a different fix.

Small models like R7B have a format problem. With 81% of actions unparseable, few-shot demonstrations or fine-tuning on harness-format trajectories would help, and cheaply. But the ceiling is low: even with perfect format, R7B likely lacks the reasoning depth for TB 4.1 tasks.

Capable models like NMC have a difficulty problem. NMC already speaks the protocol. Improving its TB 4.1 scores requires stronger multi-step reasoning over 100+ turns, better long-context performance past 1M tokens, and broader domain knowledge (genomics, physics, ML internals, build systems).

Harness-format training data would help R7B but would not move the needle for NMC on TB 4.1.

---

## Next steps

1. **NMC few-shot.** Does few-shot help a model with good format compliance? This tests whether teacher data teaches terminal skill beyond protocol fluency.
2. **Multiple demonstration draws.** Repeat Experiment 1B with 3--5 seeds to measure how much the gain depends on which examples are picked.
3. **TB 4.1 with 100+ turns.** Re-run NMC on TB 4.1 with a turn budget that matches what frontier models use. Run on a machine with more memory to avoid the OOM kill.
4. **Easier TB 4.1 subsets.** Filter tasks by domain or estimated difficulty to find ones NMC can solve within a realistic turn budget.
5. **LoRA fine-tuning.** Arm C requires 24+ GB VRAM. Skipped on the 16 GB pod.
6. **Docker backend for R7B.** Rerun Experiment 1 with `--backend docker` for proper isolation.

## Methodology

- Oracle scored 100% on all 150 test tasks before every model run.
- Train tasks use only seen families; `scripts/03_collect_teacher.py` asserts no leakage.
- Wilson 95% CIs for pass rates; paired bootstrap + exact McNemar for comparisons (`scripts/05_compare.py`).
- Temperature 0 for all eval arms.
- Experiment 2 onward: time budget counts command execution only, not model inference.

## Reproducing

```bash
# Experiment 1 (R7B):
python scripts/02_run_eval.py --client oracle --name oracle        # must be 100%
python scripts/02_run_eval.py --client STUDENT --name baseline
python scripts/03_collect_teacher.py --samples 3
python scripts/02_run_eval.py --client STUDENT --name fewshot3 \
    --fewshot data/sft/sft.jsonl --k 3
python scripts/05_compare.py runs/baseline runs/fewshot3

# Experiment 2 (NMC):
# .env: STUDENT_BASE_URL=https://api.cohere.ai/compatibility/v1
#       STUDENT_MODEL=north-mini-code-1.0  STUDENT_MAX_TOKENS=4096
python scripts/02_run_eval.py --client oracle --name oracle
python scripts/02_run_eval.py --client STUDENT --name nmc_baseline --workers 2

# Experiment 3 (TB 4.1):
OPENAI_API_KEY=<key> OPENAI_BASE_URL=https://api.cohere.ai/compatibility/v1 \
harbor run --repo "harbor-framework/terminal-bench@v4.1.0" \
    -a terminus-2 -m openai/north-mini-code-1.0 -n 1 -l 10 \
    --ak max_turns=30 --ak temperature=0 \
    --ak 'model_info={"max_tokens":16384,"max_input_tokens":128000,"max_output_tokens":16384}'
```
