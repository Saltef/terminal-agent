# Data card: procedurally generated terminal tasks and trajectories

**Motivation.** A small, fully verifiable dataset for testing whether terminal-agent training data
improves a small model, and whether the gain transfers to unseen task types. It is a proxy for Terminal-Bench.

**Composition.**
- `data/tasks/train.jsonl`: 300 tasks from 6 seen families.
- `data/tasks/test.jsonl`: about 150 tasks, about 90 from seen families and 60 from 3 unseen families.
- Each task holds an instruction, starting files, setup commands, a checker spec and a reference solution.
- `data/sft/sft.jsonl`: teacher trajectories that passed the checker on train tasks.

**Collection.** Fully synthetic, generated from seeded templates. No scraped, personal or licensed
content. Nothing comes from Terminal-Bench.

**Labels.** Programmatic checkers. They are validated by two checks on every task: the reference solution
must pass, and an empty attempt must fail.

**Splits.**
- Family-level hold-out: the unseen families appear in test only.
- Instance-level dedup: a SHA-256 of instruction, files and setup is compared against train.

**Known limitations.** Short, single-container tasks; 9 families; and template regularity that a model can learn.

**Licensing.**
- The generator code and tasks are yours.
- Trajectories inherit the teacher's terms.
- Adapters trained on Command R7B are CC-BY-NC.

**Versioning.** `data/tasks/manifest.json` stores the seed, the family lists and the file hashes. Record these
with every result.
