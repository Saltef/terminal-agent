# Improving Cohere's Terminal-Bench 4.1 Scores: Observations for Training

**To:** Cohere Modelling Team
**From:** Terminal Agent Probe (independent evaluation)
**Date:** December 2, 2026

## Key observation

North Mini Code 1.0 already has the agent-protocol fluency to work on Terminal-Bench 4.1 tasks. It fails because the tasks are harder than what the model can solve in 30 turns, not because it cannot speak the harness format. Improving TB 4.1 scores requires harder training data: successful long-horizon trajectories on domain-rich tasks, collected from your frontier models and used for supervised fine-tuning first, then reinforcement learning.

The most direct path is to run Command A+ on TB 4.1 tasks, collect 200 to 500 successful trajectories, and fine-tune NMC on them. This single intervention addresses multi-step reasoning, domain knowledge, long-context usage, and horizon length simultaneously.

## What we tested

We evaluated two Cohere models on 150 procedurally generated terminal tasks (9 families, Docker sandbox, 20 steps max) and ran NMC against 7 real TB 4.1 tasks via Harbor.

| Experiment | Model | Pass rate (95% CI) | n | Invalid actions |
|---|---|---|---|---|
| R7B baseline | command-r7b (7B) | 6.0% (3.2%--11.0%) | 150 | 80.8% |
| R7B + 3 teacher demos | command-r7b | 17.3% (12.1%--24.2%) | 150 | 55.2% |
| NMC baseline | north-mini-code-1.0 (30B MoE) | 66.7% (58.8%--73.7%) | 150 | 19.3% |
| NMC on TB 4.1 | north-mini-code-1.0 / terminus-2 | 0% | 7 | ~0% |

R7B's 6% score is a format problem: 81% of its actions are unparseable JSON. NMC's 0% on TB 4.1 is a difficulty problem: its format was correct on every task, but each task exhausted its 30-turn budget while consuming 750k to 1.1M prompt tokens. The two problems need different fixes.

## The four gaps between NMC and TB 4.1, and how to close them

### 1. Multi-step reasoning: NMC works incrementally instead of planning

NMC approaches tasks one command at a time. On `batched-eval-parity`, it edited `evaluate.py` across many turns instead of reading the file, diagnosing the bug, and writing a single fix. It burns turns on exploration that a planning model would skip.

**What to collect.** Run Command A+ (or Command R+) on TB 4.1 tasks with 150-turn budgets. Keep the successful trajectories. Each one shows NMC what efficient multi-step planning looks like on a hard task: when to read vs act, when to pivot, how to structure a multi-file fix.

**How to train.** Supervised fine-tuning on 200 to 500 successful trajectories is the first step. Each trajectory is 64k to 128k tokens, so a dataset of 300 trajectories is roughly 25M to 40M tokens of agent data. After SFT establishes a baseline, train a process reward model (PRM) on step-level labels (productive vs wasteful steps) and use it for RL. The PRM data can come from comparing successful and failed trajectories on the same task: steps that appear in solves but not in failures are productive.

**Expected cost.** Each TB 4.1 task costs roughly 1M prompt tokens per attempt from a frontier model. At a 30% solve rate and 3 attempts per task, collecting 200 trajectories from 66 tasks would cost roughly 600M prompt tokens from Command A+. This is the largest cost in the plan and the highest-leverage spend.

### 2. Long-context performance: quality degrades past 750k tokens

Each TB 4.1 task filled 750k to 1.1M prompt tokens. NMC's 4096-token sliding window means information from early turns (file contents, error messages, partial fixes) is accessible only through global attention heads. At 1M tokens, those heads are spread across the full context.

**What to collect.** The same Command A+ trajectories from recommendation 1 are naturally 64k to 128k tokens. Additionally, create synthetic needle-in-a-haystack examples embedded in agent conversations. Plant a fact (a file path, a variable name, an error code) at position 10k, 50k, or 100k in a conversation, and require the model to use it at the end.

**How to train.** Fine-tune on the full-length trajectories (not truncated). Most SFT pipelines cap sequence length at 8k or 16k tokens. Running at 64k to 128k is more expensive per example but teaches the attention mechanism to preserve long-range dependencies in agent-loop data. Consider also training NMC to emit periodic state summaries ("progress so far: identified the bug in line 42, the modulo operation is wrong, next step is to fix it and re-run tests"). This compresses useful information into recent tokens where sliding-window attention is strongest.

**Architecture note.** If NMC's sliding window size (4096) is a hard constraint on long-range attention, increasing it to 8192 or 16384 during fine-tuning (with RoPE interpolation) may yield a larger gain than any data intervention. This is worth benchmarking before committing to data collection.

### 3. Domain breadth: TB 4.1 spans domains NMC covers thinly

TB 4.1 tasks span genomics (VEP annotation, CDS parsing), physics simulation (contact dynamics), ML internals (batch evaluation parity), JavaScript tooling (Bun source maps), and security. NMC engaged with all four domains we tested, so it has partial coverage. But domain gaps cost turns. Not knowing that VEP annotations use a specific coordinate system, or that Bun's source map format differs from Node's, forces exploratory commands that a domain-aware model would skip.

**What to collect.** Scrape documentation for the 30 to 40 CLI tools and libraries that TB 4.1 tasks use: samtools, bcftools, BioPython, MuJoCo, PyTorch internals, Bun, and others. Estimate 50 to 100 MB of tool documentation total. Supplement with domain-specific code from public repositories: bioinformatics pipelines, physics simulation scripts, ML evaluation harnesses.

**How to train.** Continued pretraining on 5 to 10 GB of domain-specific text per underrepresented domain. This is the cheapest intervention per token of improvement. It does not teach agent behaviour, but it gives the model the domain vocabulary and tool knowledge to act efficiently when it encounters these domains during agent fine-tuning.

**Cohere-specific advantage.** NMC's Apache 2.0 licence means external domain experts (bioinformaticians, physicists) could contribute domain-specific evaluation tasks and trajectories without IP concerns. Consider an open data-collection effort for domain-specific agent trajectories.

### 4. Horizon length: staying coherent over 100+ turns

We did not directly test NMC past 30 turns (the second run was killed by an OOM). The question is whether NMC can track what it has tried, what worked, and what to try next over 100+ turns without repeating failed approaches or losing track of partial progress.

**What to collect.** Long trajectories (100+ turns) that include dead ends and recovery. Most training data shows only the successful path. The model never sees what to do when stuck. Collect trajectories from Command A+ where the model tried multiple approaches before succeeding, including the failed attempts and the pivot. Also collect trajectories with explicit self-reflection: every 15 to 20 turns, the model assesses its progress and decides whether to continue or pivot.

**How to train.** Long-horizon RL with reward only at task completion. Standard RLHF trains on short conversations (1 to 5 turns); long-horizon RL forces the model to learn strategies that pay off over many steps. This is the hardest intervention to implement (credit assignment over 100 steps is a known RL challenge) but has the highest ceiling. Start with SFT on the long trajectories to establish a baseline, then apply RL with a PRM trained on step-level labels.

**Practical constraint.** Long-horizon RL requires holding full 100+ turn trajectories in memory during training. At 128k tokens per trajectory and typical batch sizes, this may require infrastructure changes to your RL pipeline. Budget for this when planning.

## Suggested sequence

| Phase | Intervention | Data cost | Training cost | Expected impact |
|---|---|---|---|---|
| 1 | Collect 200-500 Command A+ trajectories on TB 4.1 | ~600M prompt tokens | -- | Foundation for phases 2-4 |
| 2 | SFT on full-length trajectories (64k-128k tokens) | From phase 1 | Moderate (long-sequence training) | Multi-step reasoning + long-context |
| 3 | Continued pretraining on domain documentation | 50-100 MB scraping | Low | Domain breadth |
| 4 | PRM training + RL on trajectory step labels | Labelling from phase 1 pairs | High | Planning efficiency |
| 5 | Long-horizon RL with 100+ turn rollouts | New rollouts from NMC-after-SFT | High | Horizon coherence |

Phases 1 through 3 can run in parallel. Phase 2 (SFT) is the highest-leverage single step: it uses existing infrastructure, requires no new research, and addresses three of the four gaps. Phase 4 (PRM + RL) and phase 5 (long-horizon RL) are higher-ceiling but require more infrastructure and research investment.

## Caveats

Our TB 4.1 sample is 7 tasks (of 66). The observations about NMC's behaviour on these tasks are diagnostic, not statistically powered. The proxy-task evaluation (n=150) is statistically sound (Wilson 95% CIs, paired bootstrap, McNemar tests) but uses synthetic tasks that are easier than TB 4.1.

The pass-rate estimates for the trajectory collection cost assume Command A+ solves TB 4.1 tasks at roughly 30%. If Command A+'s solve rate is lower, the cost scales proportionally. A pilot run of 10 tasks would calibrate this estimate before committing to full collection.

Full experimental results, per-family breakdowns, and reproducing instructions are in [RESULTS.md](RESULTS.md).
