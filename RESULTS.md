# Terminal Agent Probe: Results

**2026-11-30**

## For R7B, extracting a usable action is the first bottleneck

On 81% of Command R7B's turns, the harness could not extract a usable action from the reply, so most episodes ended before the model's terminal skill was tested.

We tested two Cohere models on 150 procedurally generated terminal tasks (9 families, 20 steps max). Command R7B scored 6%; on 81% of its turns no `bash`/`finish` action could be parsed. Three teacher demonstrations cut that to 55% and raised the pass rate to 17%, with the gain concentrated in two of nine families. North Mini Code 1.0 had a 19% action-parsing failure rate and scored 67% on the same tasks with no demonstrations. The R7B and NMC runs differ in more than the model (see [How comparable are the R7B and NMC runs?](#how-comparable-are-the-r7b-and-nmc-runs)), so that gap is descriptive.

An exploratory run of NMC on 7 of the 66 Terminal-Bench 4.1 tasks, through Harbor's terminus-2 agent with a 30-turn cap, solved none. None finished before its turn cap.

**About the "action-parsing failure" column.** It was reported in earlier versions as "invalid actions" or "unparseable JSON". The parser is permissive: it accepts the first JSON object with a `"tool"` key anywhere in the reply, including one wrapped in prose or code fences, and does not validate arguments. The column is the share of replies from which no usable `bash`/`finish` action could be extracted. It is not a strict JSON-compliance rate; a strict failure rate would be at least as high. For NMC the breakdown by cause is below ([NMC action breakdown](#nmc-action-breakdown)). The R7B trajectories were not kept when the pod was destroyed (only summaries survive), so R7B cannot be broken down.

| Experiment | Model | Pass rate (95% CI) | n | Action-parsing failures (share of turns) |
|---|---|---|---|---|
| R7B baseline | command-r7b | 6.0% (3.2%--11.0%) | 150 | 80.8% |
| R7B few-shot (k=3) | command-r7b + 3 demos | 17.3% (12.1%--24.2%) | 150 | 55.2% |
| R7B LoRA | *Skipped (16 GB VRAM insufficient)* | -- | -- | -- |
| NMC baseline | north-mini-code-1.0 | 66.7% (58.8%--73.7%) | 150 | 19.3% |
| NMC on TB 4.1 (exploratory) | north-mini-code-1.0 / terminus-2 | 0/7 | 7 | not measured (terminus-2 owns the protocol) |

---

## Experiment 1: Command R7B rarely produces a usable action

**Hardware:** Runpod RTX 2000 Ada (16 GB VRAM), EU-RO-1
**Student:** Command R7B (7B, local via Ollama, 5.1 GB)
**Teacher:** Command A+ (via Cohere API)

Each task gives the model a goal and a Docker shell. The model must emit `{"tool": "bash", "args": {"command": "..."}}` to run commands or `{"tool": "finish"}` to stop. On 81% of R7B's turns no usable action could be extracted, so many episodes used up the 20-step budget before any real attempt at the task.

Three teacher trajectories in the prompt cut action-parsing failures to 55% and tripled the pass rate from 6% to 17% (McNemar p = 1.5e-5, 17 tasks fixed, 0 broken). But the gain was narrow: it concentrated in two of nine families, and six families stayed at 0% in both arms.

### R7B paired comparison

Task-level paired bootstrap and exact McNemar (`scripts/05_compare.py`):

```
Split            A       B       Delta   95% CI              McNemar p     Fixed  Broke  Verdict
overall          6.0%    17.3%   +11.3%  (+6.7% to +16.7%)  1.53e-05      17     0      IMPROVED
seen families    0.0%    12.2%   +12.2%  (+5.6% to +18.9%)  9.77e-04      11     0      IMPROVED
unseen families  15.0%   25.0%   +10.0%  (+3.3% to +18.3%)  3.12e-02      6      0      IMPROVED
```

**These intervals treat the 150 tasks as independent; they are not.** The tasks come from 9 templates, and all 17 fixed tasks sit in two families (11 in json_filter, 6 in rename_symbol). Resampling whole families instead of tasks gives a much weaker picture. Because no task broke, the per-family deltas in the table below fully determine this, so it can be computed from the published counts (20,000 resamples, seed 0):

| Split | Task-level bootstrap 95% CI | Family-cluster bootstrap 95% CI | Resamples with no gain |
|---|---|---|---|
| overall (9 families) | +6.7 to +16.7 pp | 0.0 to +27.9 pp | 10% |
| unseen (3 families) | +3.3 to +18.3 pp | 0.0 to +30.0 pp | 29% |

So the few-shot effect is clear for these particular tasks, but whether it holds for task families in general is not established. The McNemar p-values answer the narrower first question. They also do not cover variance from the single demonstration draw or the single generated task set. `05_compare.py` now prints the family-cluster interval for future runs.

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

The two families that improved (json_filter, rename_symbol) share a pattern: short, well-defined command sequences that the teacher demonstrations make concrete. The 73% jump in json_filter may reflect template copying from the demonstrations rather than generalized learning. Which three demonstrations were drawn (and their families) was not recorded; `02_run_eval.py` now saves them in `summary.json`. Because the draw depends on the line order of `sft.jsonl`, the seed alone does not identify them.

### R7B behaviour

| Metric | Baseline | Few-shot |
|---|---|---|
| Finish rate | 48.7% | 79.3% |
| Budget exhausted | 51.3% | 20.7% |
| Action-parsing failure rate | 80.8% | 55.2% |
| Mean steps | 11.76 | 7.67 |

### Teacher data

The teacher (Command A+) was run 3 times per training task (`--samples 3`) at temperature 0.7 and solved 279 of 300 tasks (93%) at least once. One successful trajectory was kept per task. In the run reported here, "kept" meant the first success to finish, which depends on thread timing; the script now keeps the lowest-numbered successful sample so reruns are deterministic. Either way it is the first success, not the best: trajectories are filtered on final-state correctness only, with no check of efficiency, redundant steps or checker exploitation. 25 rollouts failed from transient API or sandbox errors, not task difficulty. Total: 6.6M completion tokens, 54.8M prompt tokens across 900 rollouts.

### Caveats for Experiment 1

1. Most of the few-shot gain looks like format learning, not terminal skill. Six of nine families stayed at 0%.
2. The unseen-family gain (+10 pp) comes entirely from rename_symbol, a family that shares its skill (edit code, keep tests passing) with the seen fix_bug family. This is improved performance on held-out task templates, with limited evidence of broader generalisation.
3. Single demonstration draw, single temperature-0 run, single task set. Variance across draws is unknown, and the family-cluster interval above includes zero.
4. Ran with `--backend local` on an ephemeral pod (no Docker isolation). The pod was destroyed after.
5. The 600 s budget counted model inference time, penalizing slower models. Fixed in later experiments to count command time only.

---

## Experiment 2: North Mini Code scores 67% with no demonstrations

**Model:** North Mini Code 1.0 (30B MoE, 3B active parameters, Apache 2.0)
**Endpoint:** Cohere API
**Backend:** Docker (`tprobe-sandbox`)

NMC scored 66.7% (58.8%--73.7%) at baseline, against R7B's 6.0% in Experiment 1. NMC scored above zero in all nine families, including seven where R7B stayed at 0% even with few-shot. This is a descriptive observation across two runs under different conditions, not a controlled measurement of how much better one model is than the other.

### How comparable are the R7B and NMC runs?

| | R7B (Experiment 1) | NMC (Experiment 2) |
|---|---|---|
| Model | 7B dense | 30B MoE, 3B active |
| Serving | Ollama's 5.1 GB (quantised) build on a rented RTX 2000 Ada | Cohere API |
| Execution backend | `--backend local` (no container) | `--backend docker` |
| Time budget | 600 s including model inference | 600 s of command time only |
| Max output tokens per reply | 768 (script default, assuming `STUDENT_MAX_TOKENS` was unset) | 4096 (`STUDENT_MAX_TOKENS`) |
| Tasks, step cap, temperature | same 150 tasks, 20 steps, 0 | same |

The output-token limit matters for the parsing metric: a reply cut off at the limit usually leaves unclosed JSON and counts as a parsing failure. Truncation was not logged in these runs; `truncated_reply_rate` is now recorded. A controlled comparison would rerun R7B with the Docker backend, command-only time budget and the same token limit.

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
| Action-parsing failure rate | 80.8% | 19.3% |
| Mean steps | 11.76 | 13.75 |
| Model time (total) | -- | 5,022 s |
| Command time (total) | -- | 210 s |

Action-parsing failures were 19% for NMC against 81% for R7B (under the different conditions above). NMC spends more of its step budget on commands, though see the breakdown below: about a third of its turns still did nothing. From the failures we read, they look like task difficulty: wrong fix logic, missing output formatting. These were not systematically tagged. Model inference dominated wall time at a 24:1 ratio over command execution.

### NMC failure patterns

The 50 failures (33%) cluster in two patterns. Most ran all 20 steps, understanding the goal but producing the wrong solution. The hardest families were csv_totals (27% pass, requires precise awk/pandas work) and fix_bug (20% pass, requires code logic fixes). ### NMC action breakdown

`scripts/06_action_failures.py runs/nmc_baseline` labels all 2,062 NMC replies across 150 episodes. The three failure categories add up to the 19.3% in the summary, which cross-checks the classifier against the logged metric.

| Reply type | Executed? | Count | Share |
|---|---|---|---|
| strict: exactly one valid action, nothing else | yes | 104 | 5.0% |
| extra_text: valid action plus other text (often a stray trailing `}`) | yes | 1,136 | 55.1% |
| multiple_objects: more than one action object | first one only | 121 | 5.9% |
| bad_args: `tool: bash` without a usable command (e.g. `"parameters"` instead of `"args"`) | yes, as an **empty command** | 303 | 14.7% |
| missing_tool: JSON with no `tool` key (e.g. `"tool_name": "bash"`) | no (parse failure) | 235 | 11.4% |
| no_json: prose only, no JSON | no (parse failure) | 127 | 6.2% |
| invalid_json: prose plus JSON that does not decode | no (parse failure) | 36 | 1.7% |

What this shows:
- **The 19% is mostly schema drift, not reasoning leakage.** The largest failure type is valid JSON with the wrong key names (`tool_name`, `tool_id`). An earlier version of this file blamed reasoning text before the JSON being rejected by a strict parser. That was wrong: the parser accepts surrounding text.
- **Another 14.7% of turns were silently wasted.** `bash` actions with the arguments under the wrong key were accepted and ran an empty command. They count as valid in the 19% metric. Together, about 34% of NMC's turns did nothing.
- **Only 5% of replies follow the stated protocol strictly.** A strict parser would have failed most of NMC's turns. The pass rate therefore depends heavily on how lenient the harness is, which is one reason harness choice moves agent benchmark scores.
- Truncation was not logged in this run. Some `no_json` and `invalid_json` replies look like reasoning cut off before the action.

---

## Experiment 3 (exploratory): NMC on 7 Terminal-Bench 4.1 tasks

**Agent:** terminus-2 (Harbor v0.27.0 reference agent)
**Dataset:** harbor-framework/terminal-bench v4.1.0 (66 tasks; 7 attempted)

This is an exploratory look at 7 of 66 tasks, one attempt each, with a 15- or 30-turn cap. It is not an estimate of NMC's Terminal-Bench 4.1 score. terminus-2 builds the prompt and parses the model's actions, so these runs do not measure NMC's own protocol compliance the way Experiments 1 and 2 do.

Seven tasks were attempted across two runs: 3 with `max_turns=15` and 4 with `max_turns=30` (the command under Reproducing is the 30-turn run; the 15-turn run used the same command with `max_turns=15`). The table shows only the 4 tasks from the 30-turn run. Its Steps column is the step count in Harbor's trajectory log, which is 31 to 33, above the 30-turn cap, most likely because the log also records steps that are not model turns (such as the initial task prompt). We have not confirmed the exact mapping, so read Steps as "the full 30-turn budget was used", not as 31 to 33 model turns. All seven ended with `RewardFileNotFoundError`: Harbor found no reward file for the trial, so none was scored as solved. The terminal recordings show the model doing relevant work:

| Task | Domain | Steps | Prompt tokens |
|---|---|---|---|
| atrx-vep-crispr | Genomics | 31 | 1,114,126 |
| batched-eval-parity | ML evaluation | 31 | 899,332 |
| biped-contact-dynamics | Physics simulation | 33 | 891,655 |
| bun-sourcemap-leak | JavaScript tooling | 31 | 759,201 |

On atrx-vep-crispr, NMC parsed genomic CDS sequences and compared wild-type against mutated transcripts. On batched-eval-parity, it rewrote evaluate.py with bug fixes and verified imports. On bun-sourcemap-leak, it built source maps with correct privacy filtering. Each task consumed 750k to 1.1M prompt tokens **in total across all its turns** (about 25k to 36k per call on average; the context was capped at 128k input tokens) and used its full turn budget while making visible progress.

With 7 tasks and a 15- or 30-turn cap, these runs cannot separate "needs more turns" from "cannot solve the task". Whether a longer budget would help is the open question (next step 3).

---

## What this suggests for Cohere's TB 4.1 scores

Cohere models score near 0% on Terminal-Bench 4.1 under mini-swe-agent (Artificial Analysis). These small experiments are consistent with two different problems, which would need different data. They are hypotheses to test, not conclusions.

For a small model like R7B, the first problem is producing a usable action at all: on 81% of turns none could be parsed. Demonstrations helped on these synthetic tasks, so harness-format trajectories are a cheap first step. Even with perfect format, R7B may lack the capability for TB 4.1 tasks; we did not test that.

For NMC, action parsing was much less of a problem on the synthetic tasks (19%). On 7 TB 4.1 tasks it made progress but finished none within 15 or 30 turns. That points toward harder, longer, domain-rich trajectories rather than more format data, but 7 tasks under one agent harness cannot establish which skill is missing.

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
- Action parsing is permissive (first JSON object with a `"tool"` key, anywhere in the reply); see the note at the top.
- Train tasks use only seen families; `scripts/03_collect_teacher.py` asserts no leakage.
- Wilson 95% CIs for pass rates; task-level paired bootstrap + exact McNemar for comparisons (`scripts/05_compare.py`). These assume independent tasks; the family-cluster bootstrap above shows how much changes when families are the unit. No power analysis was done.
- Temperature 0 for all eval arms.
- Checker change after these runs: the `write_script` checker now also requires the script to exit 0 without timing out (before, matching output was enough). The reported write_script numbers (R7B 0%/0%, NMC 53.3%) used the older checker. Only a script that printed the exact expected output and then exited non-zero could be affected, which could lower NMC's write_script count but not raise any number. This cannot be rechecked without rerunning, because final sandbox states were not kept.
- Experiment 2 onward: time budget counts command execution only, not model inference.

## Reproducing

```bash
# Experiment 1 (R7B):
python scripts/02_run_eval.py --client oracle --name oracle        # must be 100%
python scripts/02_run_eval.py --client STUDENT --name baseline
python scripts/03_collect_teacher.py --samples 3      # 300 tasks x 3 = 900 rollouts
python scripts/02_run_eval.py --client STUDENT --name fewshot3 \
    --fewshot data/sft/sft.jsonl --k 3 --seed 0
python scripts/05_compare.py runs/baseline runs/fewshot3
python scripts/06_action_failures.py runs/baseline runs/fewshot3
# Note: Experiment 1 used --backend local and a 600 s budget that included inference time.
# The current code counts command time only, and kept-trajectory order is now deterministic,
# so a rerun will not reproduce Experiment 1 exactly.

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
