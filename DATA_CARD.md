# Data card: procedurally generated terminal tasks and trajectories

**Motivation.** A small, fully verifiable dataset for testing whether terminal-agent training data
improves a small model, and whether the gain transfers to unseen task types. It is a proxy for Terminal-Bench.

**Composition.**
- `data/tasks/train.jsonl`: 300 tasks from 6 seen families.
- `data/tasks/test.jsonl`: 150 tasks, 90 from the 6 seen families (15 each) and 60 from 3 unseen families (20 each).
  Dedup against train removed none in the reported build; it can remove a few with other seeds.
- Each task holds an instruction, starting files, setup commands, a checker spec and a reference solution.
- `data/sft/sft.jsonl`: teacher trajectories (Command A+ via Cohere's API, 3 rollouts per train task at
  temperature 0.7) that passed the checker; at most one per task. The reported run kept 279 trajectories.

**Collection.**
- *Tasks* are fully synthetic, generated from seeded templates. They contain no scraped, personal or
  licensed content, and nothing comes from Terminal-Bench.
- *Trajectories* are model outputs: the teacher's replies to those tasks, plus the sandbox output of
  the commands it ran. They are not covered by the statement above (see Licensing).

**Labels.** Programmatic checkers. They are validated by two checks on every task: the reference solution
must pass, and an empty attempt must fail.

**Trajectory quality.** A trajectory is kept if the final state passes the checker. Nothing else is scored:
not efficiency (steps, tokens), redundant commands, robustness to input variation, or whether it exploited
a checker weakness. Message structure is only checked by the permissive action parser. The first successful
sample per task is kept, not the best one.

**Splits.**
- Family-level hold-out: the unseen families appear in test only.
- Instance-level dedup: a SHA-256 of instruction, files and setup is compared against train. This removes
  exact duplicates only; near-duplicates within a seen family are expected and not detected.

**Known limitations.** Short, single-container tasks; 9 families; and template regularity that a model can learn.
Only the NMC evaluation trajectories were retained; the R7B runs kept summaries only (see RESULTS.md).

**Licensing.** These are different things and should be treated separately.
- Generator code and generated tasks: written for this project, no third-party content.
- Teacher trajectories: model outputs, governed by the teacher provider's terms for API outputs
  (here Cohere's). Check that those terms allow training on and sharing the outputs before redistributing them.
- Adapters trained on Command R7B: bound by R7B's CC-BY-NC 4.0 licence (non-commercial).

**Versioning.** `data/tasks/manifest.json` stores the seed, the family lists and the file hashes. Record these
with every result.
