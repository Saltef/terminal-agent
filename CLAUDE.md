# Terminal Agent Probe: notes for Claude Code

Small-scale experiment: does verified terminal-task data improve Cohere Command R7B as a terminal agent?
Read README.md for the full design and run order.

- Self-test (no model, no Docker): `python tests/test_pipeline.py`. Run it after any code change.
- Real runs use `--backend docker` (the default) with the `tprobe-sandbox` image from `docker/Dockerfile`.
  Never run a model with `--backend local`: that runs model-written commands on this machine.
- Before any model run, confirm the oracle scores 100%: `python scripts/02_run_eval.py --client oracle --name oracle`.
- Secrets live in `.env` (copied from `.env.example`). Never commit `.env`, `data/`, `runs/` or `out/`.
- Never train on test tasks or on unseen families; `scripts/03_collect_teacher.py` asserts this.
- Report every result with n and its 95% CI; use `scripts/05_compare.py` for A/B claims.
