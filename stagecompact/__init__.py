"""Stage-wise context compaction for long-horizon robot-use agents (PEAR on LIBERO-Long).

Layout
------
- schema.py          episode / round log records (JSONL), shared by every module
- stages.py          BDDL goal parsing -> stages, stage text, StageTracker (incl. final check)
- context_policy.py  the three conditions: full history, drop reasoning, stage-wise compaction
- prefix_cache.py    peak context + tokens reprocessed after prefix-cache misses
- actions.py         parse the model's ```json action block, convert to EE-pose deltas
- loop.py            agent loop: env + client + context policy + stage tracker + logger
- clients.py         model clients: OpenAI-compatible (vLLM) and a scripted mock
- shadow.py          shadow-mode prompts/parsers (model proposes stages, judges completion)
- libero_env.py      LIBERO wrapper: per-predicate oracle, motion phases, pose executor
- analysis/          stats (Wilson, McNemar), failure diagnosis, report tables/plots

Nothing outside libero_env.py / clients.OpenAIClient needs a simulator or a GPU.
"""

__version__ = "0.1.0"
