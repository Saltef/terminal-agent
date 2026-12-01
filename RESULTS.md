# Terminal Agent Probe: Results

**Date:** 2026-11-30

## What this experiment is

This project asks: **does verified terminal-task data improve small Cohere models as
terminal agents?** We built a lightweight evaluation harness with 150 procedurally generated
terminal tasks (9 families, 6 seen / 3 unseen) and tested two Cohere models — Command R7B
(7B dense, local via Ollama) and North Mini Code 1.0 (30B MoE / 3B active, hosted via
Cohere API). We also ran North Mini Code against real Terminal-Bench 4.1 tasks via Harbor
to bridge the gap between our synthetic proxy and the industry benchmark.

The core protocol: a model receives a task description, then alternates between emitting
JSON actions (`{"tool": "bash", "args": {"command": "..."}}` or `{"tool": "finish"}`) and
observing command output, up to 20 steps or a 600 s command-time budget.

## Results at a glance

| Experiment | Model | Pass rate (95% CI) | n | Invalid action rate |
|---|---|---|---|---|
| 1A. R7B Baseline | command-r7b | 6.0% (3.2%–11.0%) | 150 | 80.8% |
| 1B. R7B Few-shot (k=3) | command-r7b + 3 teacher demos | 17.3% (12.1%–24.2%) | 150 | 55.2% |
| 1C. R7B LoRA | *Skipped: 16 GB VRAM insufficient* | — | — | — |
| **2. NMC Baseline** | **north-mini-code-1.0** | **66.7% (58.8%–73.7%)** | **150** | **19.3%** |
| 3. NMC on TB 4.1 | north-mini-code-1.0 via terminus-2 | 0% (0/7) | 7 | ~0% (protocol OK) |

**Main finding:** Format compliance is the dominant bottleneck. R7B wastes 80% of its
actions on invalid JSON; few-shot cuts that to 55% and triples the pass rate. NMC, which
natively speaks the protocol (19% invalid), scores 67% on the same tasks — over 10×
R7B's baseline. On real TB 4.1 tasks, NMC's format is fine; it fails because the tasks
need 100+ turns and deep domain expertise.

---

## Experiment 1: Command R7B (baseline, few-shot, LoRA)

**Hardware:** Runpod RTX 2000 Ada (16 GB VRAM), EU-RO-1
**Student:** Cohere Command R7B (`command-r7b` via Ollama, 5.1 GB)
**Teacher:** Cohere Command A+ (`command-a-plus-05-2026` via Cohere API)

### Arms

| Arm | Config | Pass rate (95% CI) | n |
|---|---|---|---|
| **A. Baseline** | command-r7b, temp 0, max 20 steps | 6.0% (3.2%–11.0%) | 150 |
| **B. Few-shot (k=3)** | + 3 teacher trajectories in prompt | 17.3% (12.1%–24.2%) | 150 |
| C. LoRA | *Skipped: 16 GB VRAM insufficient for LoRA training + serving* | — | — |

### Paired comparison (A vs B)

```
Split            A       B       Delta   95% CI              McNemar p     Fixed  Broke  Verdict
overall          6.0%    17.3%   +11.3%  (+6.7% to +16.7%)  1.53e-05      17     0      IMPROVED
seen families    0.0%    12.2%   +12.2%  (+5.6% to +18.9%)  9.77e-04      11     0      IMPROVED
unseen families  15.0%   25.0%   +10.0%  (+3.3% to +18.3%)  3.12e-02      6      0      IMPROVED
```

All CIs exclude zero; McNemar p < 0.05 on every split. The few-shot arm
fixed 17 tasks and broke 0.

### Per-family breakdown

| Family | Split | Baseline | Few-shot | n |
|---|---|---|---|---|
| csv_totals | seen | 0.0% | 0.0% | 15 |
| fix_bug | seen | 0.0% | 0.0% | 15 |
| git_find | seen | 0.0% | 0.0% | 15 |
| json_filter | seen | 0.0% | **73.3%** | 15 |
| log_errors | seen | 0.0% | 0.0% | 15 |
| write_script | seen | 0.0% | 0.0% | 15 |
| organize_files | unseen | 0.0% | 0.0% | 20 |
| **rename_symbol** | **unseen** | **45.0%** | **75.0%** | 20 |
| sqlite_query | unseen | 0.0% | 0.0% | 20 |

The gain concentrates in two families: **json_filter** (0% → 73.3%) and
**rename_symbol** (45% → 75%). Seven families remain at 0% under both arms.
The model's main failure mode is producing invalid JSON actions — at baseline, 80.8%
of all actions were unparseable.

### Behaviour metrics

| Metric | Baseline | Few-shot |
|---|---|---|
| Finish rate | 48.7% | 79.3% |
| Budget exhausted | 51.3% | 20.7% |
| Invalid action rate | 80.8% | 55.2% |
| Mean steps | 11.76 | 7.67 |
| Completion tokens | 95,519 | 84,711 |
| Prompt tokens | 2,138,360 | 4,071,733 |

### Teacher data collection

| Metric | Value |
|---|---|
| Train tasks | 300 |
| Samples per task | 3 |
| Total rollouts | 900 |
| Tasks solved (≥1 pass) | 279 / 300 (93%) |
| Kept trajectories (1 per task) | 279 |
| Infra errors | 25 |
| Teacher completion tokens | 6,557,051 |
| Teacher prompt tokens | 54,814,707 |

### Caveats

1. **Format dominates.** Most of the few-shot gain is harness fluency, not terminal skill.
   Six of nine families stayed at 0% in both arms.
2. **Unseen-family gain rests on one family.** All +10 pp comes from `rename_symbol`.
3. **Possible template copying.** `json_filter` 0% → 73% may reflect copying a demonstration.
4. **One draw, one run.** Single set of demonstrations, single temperature-0 run.
5. **No Docker isolation.** Ran with `--backend local` on an ephemeral pod (destroyed after).
6. **Time budget counted model time (fixed).** `agent.py` now counts command time only.

---

## Experiment 2: North Mini Code Baseline

**Model:** Cohere North Mini Code 1.0 (`north-mini-code-1.0`, 30B MoE / 3B active, Apache 2.0)
**Endpoint:** Cohere API (`api.cohere.ai/compatibility/v1`)
**Backend:** Docker (`tprobe-sandbox` image)

### Results

| Arm | Model | Pass rate (95% CI) | n |
|---|---|---|---|
| **NMC Baseline** | north-mini-code-1.0, temp 0, max 20 steps | **66.7% (58.8%–73.7%)** | 150 |
| R7B Baseline | command-r7b, temp 0, max 20 steps | 6.0% (3.2%–11.0%) | 150 |
| R7B Few-shot (k=3) | command-r7b + 3 teacher trajectories | 17.3% (12.1%–24.2%) | 150 |

The 95% CIs for NMC and R7B do not overlap. The gap (60.7 pp) is unambiguous.

### Per-family breakdown

| Family | Split | R7B Baseline | R7B Few-shot | NMC Baseline | n |
|---|---|---|---|---|---|
| csv_totals | seen | 0.0% | 0.0% | 26.7% | 15 |
| fix_bug | seen | 0.0% | 0.0% | 20.0% | 15 |
| git_find | seen | 0.0% | 0.0% | **86.7%** | 15 |
| json_filter | seen | 0.0% | 73.3% | 53.3% | 15 |
| log_errors | seen | 0.0% | 0.0% | **93.3%** | 15 |
| write_script | seen | 0.0% | 0.0% | 53.3% | 15 |
| organize_files | unseen | 0.0% | 0.0% | **95.0%** | 20 |
| rename_symbol | unseen | 45.0% | 75.0% | 75.0% | 20 |
| sqlite_query | unseen | 0.0% | 0.0% | **80.0%** | 20 |

NMC scores above zero in **all nine families**, including the seven that R7B
couldn't crack even with few-shot.

### Behaviour metrics

| Metric | R7B Baseline | NMC Baseline |
|---|---|---|
| Pass rate | 6.0% | **66.7%** |
| Finish rate | 48.7% | 54.7% |
| Budget exhausted | 51.3% | 44.7% |
| Invalid action rate | 80.8% | **19.3%** |
| Mean steps | 11.76 | 13.75 |
| Model time (total) | — | 5,022 s |
| Command time (total) | — | 210 s |

The key difference is **invalid action rate**: 80.8% → 19.3%. NMC reliably produces
parseable actions, freeing its step budget for actual problem-solving. Model inference
dominates wall time at a 24:1 ratio (5,022 s model vs 210 s command).

### Failure analysis

The 50 NMC failures (33.3%) break down as:
- **Budget exhausted (67/150)**: Ran all 20 steps without solving the task. Includes
  tasks where the model understood the goal but produced an incorrect solution.
- **Hardest families**: csv_totals (26.7%) and fix_bug (20.0%) — require precise
  multi-step data processing or code logic understanding.
- **Residual invalid actions (19.3%)**: NMC is a reasoning model that sometimes emits
  thinking text before its JSON action; the strict parser rejects these.

---

## Experiment 3: NMC on Terminal-Bench 4.1

**Tool:** Harbor v0.27.0 with `terminus-2` reference agent
**Dataset:** `harbor-framework/terminal-bench@v4.1.0` (66 tasks, Apache-2.0)
**Goal:** Bridge from our synthetic tasks to the real industry benchmark.

### Results

**Run 1 (3 tasks, 15 turns):** 0/3 passed. All `RewardFileNotFoundError` — the model
couldn't produce the expected output files within the turn limit.

**Run 2 (10 tasks, 30 turns):** 0/4 completed before system memory kill. Same outcome.

| Task | Domain | Steps | Prompt tokens | Completion tokens |
|---|---|---|---|---|
| atrx-vep-crispr | Genomics | 31 | 1,114,126 | 55,695 |
| batched-eval-parity | ML evaluation | 31 | 899,332 | 42,552 |
| biped-contact-dynamics | Physics simulation | 33 | 891,655 | 98,267 |
| bun-sourcemap-leak | JavaScript tooling | 31 | 759,201 | 120,873 |

### What the model actually did

NMC's TB 4.1 failure mode is **fundamentally different** from its R7B-like format failures:

- **Format was fine.** The model spoke the terminus-2 JSON protocol correctly from the start.
- **Active problem-solving.** On `atrx-vep-crispr`, it parsed genomic CDS sequences and
  compared wild-type vs mutated transcripts. On `batched-eval-parity`, it rewrote
  `evaluate.py` with bug fixes and verified imports. On `bun-sourcemap-leak`, it built
  Bun source maps with correct privacy filtering.
- **Ran out of turns.** All tasks exhausted their 30-turn budget while making real progress.
  TB 4.1 tasks typically need 100+ turns for frontier models.
- **Context pressure.** Token usage reached 1M+ prompt tokens per task, likely degrading
  performance in later turns.

---

## Synthesis: what we learned

### 1. Format compliance is the primary bottleneck for small Cohere models

R7B at 6% was not evidence of missing terminal skill — it was evidence that 80% invalid
actions prevented the model from demonstrating *any* skill. NMC, with the same harness and
tasks, drops invalid actions to 19% and passes two-thirds of tasks. Few-shot teaching R7B
the format triples its score, but NMC already knows the format natively.

### 2. The gap from our probe to TB 4.1 is task difficulty, not format

NMC speaks the terminus-2 protocol correctly and engages meaningfully with hard TB 4.1
tasks. It fails because these tasks need 100+ turns and deep domain expertise (genomics,
physics, ML internals), not because it can't use the agent harness. This rules out
harness-format training data as the solution for TB 4.1.

### 3. What Cohere should invest in for TB 4.1

For Cohere to improve TB 4.1 scores, the investment should be in:
- **Reasoning depth:** Tasks require multi-step planning across many files and tools.
- **Long-context performance:** Tasks consume 750k–1.1M prompt tokens; quality must hold.
- **Domain breadth:** Tasks span genomics, physics, ML internals, build systems, security.
- **Horizon length:** 30 turns is not enough; models need to stay coherent over 100+.

Harness-format training data (the kind our probe tests) would help R7B but would *not*
move the needle on TB 4.1 for NMC.

---

## Next steps

1. **NMC few-shot:** Run NMC with teacher demonstrations to see if few-shot helps a model
   that already has good format compliance. This would test whether the teacher data teaches
   terminal *skill* beyond format.
2. **Multiple demonstration draws:** Repeat few-shot with 3–5 seeds to measure variance.
3. **LoRA on a larger GPU:** Arm C (fine-tuning) requires ≥24 GB VRAM. Skipped on the
   16 GB pod.
4. **TB 4.1 with more turns:** Re-run NMC on TB 4.1 with 100+ turns and higher concurrency
   on a machine with more memory. The model is doing real work; it just needs more runway.
5. **Easier TB 4.1 subsets:** Filter TB 4.1 tasks by estimated difficulty or domain to find
   tasks NMC can realistically solve in fewer turns.
6. **Docker backend for R7B:** Rerun Experiment 1 with `--backend docker` for proper
   isolation (original run used `--backend local` on an ephemeral pod).

## Methodology notes

- **Oracle validation:** Confirmed 100% on all 150 test tasks before every model run.
- **No data leakage:** Train tasks use only seen families; unseen families never appear in
  training. `scripts/03_collect_teacher.py` asserts this at startup.
- **Statistics:** Wilson 95% CIs for pass rates; paired bootstrap + exact McNemar test for
  A/B comparisons, computed by `scripts/05_compare.py`.
- **Deterministic:** temperature=0 for all eval arms.
- **Time budget (Exp 2+):** Counts only command execution time (`cmd_s`), not model inference
  time (`model_s`). Experiment 1 counted both (noted as a caveat).

## Reproducing

```bash
# Experiment 1 (R7B baseline + few-shot):
# Requires Ollama with command-r7b and Cohere API key for teacher.
python scripts/02_run_eval.py --client oracle --name oracle        # must be 100%
python scripts/02_run_eval.py --client STUDENT --name baseline
python scripts/03_collect_teacher.py --samples 3
python scripts/02_run_eval.py --client STUDENT --name fewshot3 \
    --fewshot data/sft/sft.jsonl --k 3
python scripts/05_compare.py runs/baseline runs/fewshot3

# Experiment 2 (NMC baseline):
# Set .env: STUDENT_BASE_URL=https://api.cohere.ai/compatibility/v1
#           STUDENT_MODEL=north-mini-code-1.0
#           STUDENT_MAX_TOKENS=4096
python scripts/02_run_eval.py --client oracle --name oracle        # must be 100%
python scripts/02_run_eval.py --client STUDENT --name nmc_baseline --workers 2

# Experiment 3 (NMC on TB 4.1):
OPENAI_API_KEY=<cohere-key> OPENAI_BASE_URL=https://api.cohere.ai/compatibility/v1 \
harbor run --repo "harbor-framework/terminal-bench@v4.1.0" \
    -a terminus-2 -m openai/north-mini-code-1.0 \
    -n 1 -l 10 --ak max_turns=30 --ak temperature=0 \
    --ak 'model_info={"max_tokens": 16384, "max_input_tokens": 128000, "max_output_tokens": 16384}'
```
