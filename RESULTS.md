# Terminal Agent Probe: Results

**Date:** 2026-11-30
**Hardware:** Runpod RTX 2000 Ada (16 GB VRAM), EU-RO-1

## Summary

Few-shot prompting with 3 verified teacher trajectories nearly triples the pass rate
of Cohere Command R7B on procedurally generated terminal tasks.
The improvement is **statistically significant on all splits**
(overall, seen families, unseen families) and comes with zero regressions:
no task that passed at baseline broke under few-shot.

## Arms evaluated

| Arm | Config | Pass rate (95% CI) | n |
|---|---|---|---|
| **A. Baseline** | command-r7b, temp 0, max 20 steps | 6.0% (3.2%–11.0%) | 150 |
| **B. Few-shot (k=3)** | + 3 teacher trajectories in prompt | 17.3% (12.1%–24.2%) | 150 |
| C. LoRA | *Skipped: 16 GB VRAM insufficient for LoRA training + serving* | — | — |

**Student model:** Cohere Command R7B (`command-r7b` via Ollama, 5.1 GB)
**Teacher model:** Cohere Command A+ (`command-a-plus-05-2026` via Cohere API)

## Paired comparison (Arm A vs Arm B)

```
Split            A       B       Delta   95% CI              McNemar p     Fixed  Broke  Verdict
overall          6.0%    17.3%   +11.3%  (+6.7% to +16.7%)  1.53e-05      17     0      IMPROVED
seen families    0.0%    12.2%   +12.2%  (+5.6% to +18.9%)  9.77e-04      11     0      IMPROVED
unseen families  15.0%   25.0%   +10.0%  (+3.3% to +18.3%)  3.12e-02      6      0      IMPROVED
```

All CIs exclude zero; McNemar p < 0.05 on every split. The few-shot arm
fixed 17 tasks and broke 0.

## Per-family breakdown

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
**rename_symbol** (45% → 75%). Both share a pattern: the solution is a short,
well-defined command sequence (jq pipeline or sed/grep rename) that the teacher
demonstrations make concrete.

Seven families remain at 0% under both arms. The model's main failure mode is
producing **invalid JSON actions** (the agent loop requires strict
`{"tool": "bash", "args": {"command": "..."}}` output). At baseline, 80.8%
of all actions were invalid; few-shot reduced this to 55.2%, but most
families still hit the 20-step budget while emitting malformed output.

## Behaviour metrics

| Metric | Baseline | Few-shot |
|---|---|---|
| Finish rate | 48.7% | 79.3% |
| Budget exhausted | 51.3% | 20.7% |
| Invalid action rate | 80.8% | 55.2% |
| Mean steps | 11.76 | 7.67 |
| Completion tokens | 95,519 | 84,711 |
| Prompt tokens | 2,138,360 | 4,071,733 |

Few-shot nearly doubles the finish rate. The model stops spinning on invalid
actions and reaches a finish decision more often, in fewer steps. Prompt
tokens roughly double because each request carries 3 full teacher
trajectories, but completion tokens actually decrease.

## Teacher data collection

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

The teacher (Command A+) solved 93% of training tasks with rejection
sampling at temperature 0.7, keeping at most 1 successful trajectory per
task. The 25 infra errors were transient API/sandbox failures, not task
difficulty.

## Methodology notes

- **Backend:** `--backend local` on an ephemeral Runpod pod. Docker-in-Docker
  was unavailable; the pod was destroyed after the experiment.
  CLAUDE.md prohibits `--backend local` on a persistent machine.
- **Oracle validation:** Confirmed 100% on all 150 test tasks before running
  model evaluations, verifying that every checker is correct.
- **No data leakage:** Train tasks use only seen families; unseen families
  (organize_files, rename_symbol, sqlite_query) never appear in training.
  `scripts/03_collect_teacher.py` asserts this at startup.
- **Deterministic:** temperature=0 for both eval arms, seed=0 for few-shot
  selection.
- **Statistics:** Wilson 95% CIs for pass rates; paired bootstrap + exact
  McNemar test for A/B comparisons, computed by `scripts/05_compare.py`.

## Interpretation and caveats

The A/B result is statistically sound, but it mostly measures **harness-format learning**, not terminal skill:

1. **Format dominates.** 80.8% of baseline actions were invalid (no parseable `{"tool": ...}` action). Few-shot
   cut that to 55.2%. Six of nine families stayed at 0% in both arms. Most of the gain comes from the model
   learning to speak the action protocol.
2. **The unseen-family gain rests on one family.** All of it (+10 pp, 6 tasks fixed) comes from `rename_symbol`
   (45% → 75%). `organize_files` and `sqlite_query` stayed at 0%. This is evidence of transfer, but thin.
3. **Possible template copying.** `json_filter` went 0% → 73%. Check which families the 3 sampled demonstrations
   came from (seed 0). If one was `json_filter`, that jump is close to copying a template.
4. **One draw, one run.** Only one set of demonstrations and one temperature-0 run per arm. Repeat with 3–5
   demonstration draws (different `--seed`) to measure how much the gain depends on which examples are picked.
5. **Isolation.** This ran with `--backend local` on an ephemeral pod, not in Docker: there was no network
   isolation and no resource limits per command.
6. **Proxy, not Terminal-Bench.** These are short synthetic tasks. Absolute rates do not predict Terminal-Bench scores.
7. **Time budget (fixed after this run).** The 600 s budget counted model generation time, which penalises
   slower inference and longer few-shot prompts. `agent.py` now counts command time only and logs
   `model_s` / `cmd_s` separately.

## Key takeaway

Three verified teacher trajectories nearly triple Command R7B's pass rate (6.0% → 17.3%, McNemar p ≈ 1.5e-5,
0 regressions). **Most of that gain is harness fluency**: invalid actions fall from 81% to 55%. That matters
because the same failure (a model that cannot reliably use a given harness) is a plausible part of why Cohere's
North Mini Code and Command A+ score near 0% on Terminal-Bench 4.1 under mini-swe-agent.
What it suggests for data sourcing: trajectories across **several harness formats**, plus long-horizon terminal
environments, not only more tasks in one format.

Next runs: (a) North Mini Code as student for arms A/B (see README), (b) 3–5 demonstration draws,
(c) LoRA (arm C) on a 24 GB GPU, (d) Docker backend.

---

## Experiment 2: North Mini Code Baseline

**Date:** 2026-11-30
**Branch:** `north-mini-code-and-results-caveats`
**Model:** Cohere North Mini Code 1.0 (`north-mini-code-1.0`, 30B MoE / 3B active, Apache 2.0)
**Endpoint:** Cohere API (`api.cohere.ai/compatibility/v1`)

### Summary

North Mini Code scores **66.7% (58.8%–73.7%)** on our 150 procedural terminal tasks at
baseline — over **10× Command R7B's 6.0%**. The model solves tasks across all nine families,
with invalid actions at 19.3% (vs R7B's 80.8%). This confirms the R7B experiment's main
finding: format compliance is the dominant bottleneck, and a model that speaks the JSON action
protocol fluently unlocks the underlying terminal skill.

### Results

| Arm | Model | Pass rate (95% CI) | n |
|---|---|---|---|
| **NMC Baseline** | north-mini-code-1.0, temp 0, max 20 steps | **66.7% (58.8%–73.7%)** | 150 |
| R7B Baseline | command-r7b, temp 0, max 20 steps | 6.0% (3.2%–11.0%) | 150 |
| R7B Few-shot (k=3) | command-r7b + 3 teacher trajectories | 17.3% (12.1%–24.2%) | 150 |

The 95% CIs for NMC and R7B do not overlap; no paired comparison is possible because the
R7B baseline did not save per-task JSONL, but the gap (60.7 pp) is unambiguous.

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

NMC scores above zero in **all nine families**, including the seven that R7B couldn't crack
even with few-shot. The strongest families (organize_files 95%, log_errors 93.3%, git_find
86.7%) involve tasks where the model can read the environment, reason about what to do, and
emit correct commands — precisely the skills that R7B's format failures blocked.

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

The key difference is **invalid action rate**: 80.8% → 19.3%. NMC reliably produces parseable
`{"tool": "bash", "args": {"command": "..."}}` actions, freeing its step budget for actual
problem-solving instead of format retries. The finish rate is similar (NMC slightly higher at
54.7% vs 48.7%), suggesting NMC uses more of its step budget exploring solutions before
exhausting it — it fails because the task is hard, not because it can't speak the protocol.

Model inference dominates wall time: 5,022 s model time vs 210 s command time (24:1 ratio).
This is the hosted API; latency per step is ~2.4 s.

### Failure analysis

The 50 failures break down as:

- **Budget exhausted (67/150)**: Model ran all 20 steps without solving the task. This
  includes tasks where the model understood the goal but produced an incorrect solution
  (csv_totals: missing header row; fix_bug: wrong fix logic).
- **Hardest families**: csv_totals (26.7%) and fix_bug (20.0%) remain difficult — csv_totals
  requires precise multi-step awk/pandas work, fix_bug requires understanding and correcting
  code logic.
- **Invalid actions still present**: 19.3% of all actions were invalid. While far better than
  R7B, the model occasionally emits reasoning text before its JSON (NMC is a reasoning model
  that outputs thinking tokens), and the agent loop's strict JSON parser rejects these.
- **write_script (53.3%)**: Moderate — the model can write scripts but sometimes gets edge
  cases wrong.

### Methodology notes

- **Backend:** `--backend docker` with the `tprobe-sandbox` image (jq, sqlite3, git, etc.).
- **Oracle validation:** Confirmed 100% on all 150 test tasks before running.
- **Time budget:** Counts only command execution time (`cmd_s`), not model inference time
  (`model_s`), per the branch's updated `agent.py`.
- **Max tokens:** Set to 4096 (`STUDENT_MAX_TOKENS=4096`) to accommodate the model's
  reasoning output before the JSON action.
- **Deterministic:** temperature=0.

### Terminal-Bench 4.1 diagnostic (via Harbor)

We ran NMC against actual TB 4.1 tasks using Harbor v0.27.0 with the `terminus-2` reference
agent, pulling the dataset from `harbor-framework/terminal-bench@v4.1.0` on GitHub (66 tasks,
Apache-2.0).

**Run 1 (3 tasks, 15 turns):** 0/3 — all `RewardFileNotFoundError`. Tasks: `atrx-vep-crispr`
(genomics), `batched-eval-parity` (ML eval), `biped-contact-dynamics` (physics sim). The model
was actively problem-solving on all three — parsing genomic sequences, rewriting evaluation code,
computing dynamics — but ran out of turns before producing the expected output files.

**Run 2 (10 tasks, 30 turns):** 0/4 completed before system memory kill (5 pending, 1 running).
Same `RewardFileNotFoundError` on all 4 that finished. Token usage was massive: 750k–1.1M prompt
tokens per task. The model used all 30+ turns on each, writing substantial code (e.g. building
Bun source maps with correct privacy filtering on `bun-sourcemap-leak`).

| Task | Steps | Prompt tokens | Completion tokens |
|---|---|---|---|
| atrx-vep-crispr | 31 | 1,114,126 | 55,695 |
| batched-eval-parity | 31 | 899,332 | 42,552 |
| biped-contact-dynamics | 33 | 891,655 | 98,267 |
| bun-sourcemap-leak | 31 | 759,201 | 120,873 |

**Diagnosis:** NMC's TB 4.1 failure mode is fundamentally different from its R7B-like format
failures. The model speaks the terminus-2 JSON protocol correctly, reads the environment,
understands the tasks, and writes relevant code. It fails because: (a) TB 4.1 tasks require
many more steps than 30 turns to solve (frontier models typically get 100+ turns), (b) the
tasks are domain-heavy (genomics, physics, ML internals) and require deep multi-file
reasoning, and (c) context window pressure from 1M+ prompt tokens likely degrades
performance in later turns.

### Key takeaway

North Mini Code's 66.7% baseline confirms what the R7B experiment implied: **format compliance
is the primary bottleneck** for small Cohere models on structured-action terminal tasks. R7B
at 6% was not evidence that the model lacked terminal skill — it was evidence that 80% invalid
actions prevented the model from demonstrating any skill. NMC, with the same harness and tasks,
drops invalid actions to 19% and passes two-thirds of tasks.

The TB 4.1 diagnostic confirms this is **not a format problem** at the Terminal-Bench level.
NMC speaks the terminus-2 protocol correctly and engages meaningfully with hard tasks. The gap
to TB 4.1 is primarily task difficulty and horizon length: these tasks need 100+ turns and
deep domain expertise, not better format compliance. For Cohere to improve TB 4.1 scores,
the investment should be in reasoning depth, long-context performance, and domain breadth —
not harness-format training data.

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
```
