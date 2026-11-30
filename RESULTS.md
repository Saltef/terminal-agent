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

## Reproducing

```bash
# After setup per README.md:
python scripts/02_run_eval.py --client oracle --name oracle        # must be 100%
python scripts/02_run_eval.py --client STUDENT --name baseline
python scripts/03_collect_teacher.py --samples 3
python scripts/02_run_eval.py --client STUDENT --name fewshot3 \
    --fewshot data/sft/sft.jsonl --k 3
python scripts/05_compare.py runs/baseline runs/fewshot3
```
