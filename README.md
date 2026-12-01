# Stage-wise context compaction for PEAR on LIBERO-Long

Code for *Forget What You Finished*. See `TEAM_PLAN.md` for who runs what.

```
stagecompact/
  context_policy.py   full_history | drop_reasoning | stage_compaction (Algorithm 1, incl. in-stage fallback)
  stages.py           BDDL goal -> stages (motion phases for single-goal task), StageTracker + final check
  loop.py             agent loop: env <-> model through a context policy; logging; resumable runs
  libero_env.py       LIBERO-Long wrapper: oracle, EE-delta pose executor, scripted controller, demo replay
  clients.py          OpenAI-compatible client (vLLM) and MockClient (no model)
  actions.py          parse ```json action blocks (PEAR format: deltas in cm / rad)
  shadow.py           shadow-mode stage planning / completion judging + metrics
  prefix_cache.py     peak context and tokens reprocessed after cache misses
  schema.py           JSONL episode logs
  analysis/           Wilson CIs, exact McNemar, stuck-vs-progressing diagnosis, report + plots
scripts/run_eval.py   run one condition (mock or real model)
notebooks/            four Colab notebooks (regenerate with make_notebooks.py)
tests/                pytest suite with a fake simulator (no MuJoCo, no GPU)
```

Quick check on any machine: `pip install numpy matplotlib pytest h5py && python -m pytest -q tests`

Person 3 simulator prep: [docs/PERSON3.md](docs/PERSON3.md), or notebook A.

Report from logs: `python -m stagecompact.analysis.report logs/*.jsonl --out results/`
