"""Check Person 1's dev episodes against the two gates in TEAM_PLAN.md.

    python -m stagecompact.analysis.gate logs/dev_*/episodes.shard*.jsonl

Gate 1 (full history + drop reasoning may start): a full_history episode whose actions parse, whose arm moves,
and whose prompts are served from the prefix cache within a stage (server-reported `cached_tokens`).
Gate 2 (stage compaction may start): a stage_compaction episode that compacts at least once and keeps acting
after the rewrite.

The other half of each gate (Person 2's CHECK fixes, Person 3's oracle check) is not in the logs; the script
reminds you of it. Exit code 0 if every gate it could check passed.
"""

from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from typing import Optional

from ..schema import EpisodeRecord, read_episodes

MIN_PARSED_ROUNDS = 5        # enough rounds to see the loop working, not just one lucky parse
MIN_ARM_TRAVEL_M = 0.02      # the end effector moved at least 2 cm over the episode
MIN_CACHE_HIT = 0.90         # within a stage, the previous call's prompt + output should be cached


@dataclass
class EpisodeCheck:
    ep: EpisodeRecord
    parsed: int
    travel_m: Optional[float]
    cache_hit: Optional[float]          # cached / (previous prompt + output), over in-stage rounds
    cache_share: Optional[float]        # cached / prompt, over in-stage rounds
    cache_pairs: int
    after_compaction_parsed: int
    after_compaction_share: Optional[float]
    problems: list[str] = field(default_factory=list)


def arm_travel(ep: EpisodeRecord) -> Optional[float]:
    pts = [r.ee_pos for r in ep.rounds if r.ee_pos]
    if len(pts) < 2:
        return None
    return max(math.dist(p, q) for p in pts for q in pts)


def in_stage_cache(ep: EpisodeRecord) -> tuple[Optional[float], Optional[float], int]:
    """Rounds whose context was not rewritten after the previous round (no compaction, no fallback)."""
    hit_num = hit_den = share_den = 0
    n = 0
    for prev, cur in zip(ep.rounds, ep.rounds[1:]):
        if prev.compacted or prev.fallback or cur.cached_tokens is None:
            continue
        n += 1
        hit_num += cur.cached_tokens
        hit_den += prev.prompt_tokens + prev.completion_tokens
        share_den += cur.prompt_tokens
    if n == 0:
        return None, None, 0
    return min(1.0, hit_num / hit_den) if hit_den else None, hit_num / share_den if share_den else None, n


def check_episode(ep: EpisodeRecord) -> EpisodeCheck:
    parsed = sum(r.action is not None for r in ep.rounds)
    travel = arm_travel(ep)
    hit, share, pairs = in_stage_cache(ep)
    first_c = next((i for i, r in enumerate(ep.rounds) if r.compacted), None)
    after = ep.rounds[first_c + 1:] if first_c is not None else []
    ac_share = None
    if after and after[0].cached_tokens is not None and after[0].prompt_tokens:
        ac_share = after[0].cached_tokens / after[0].prompt_tokens
    c = EpisodeCheck(ep, parsed, travel, hit, share, pairs, sum(r.action is not None for r in after), ac_share)

    if parsed < MIN_PARSED_ROUNDS and ep.outcome != "success":
        c.problems.append(f"only {parsed} parsed rounds (want {MIN_PARSED_ROUNDS}+)")
    if travel is None:
        c.problems.append("no end-effector positions logged")
    elif travel < MIN_ARM_TRAVEL_M:
        c.problems.append(f"arm moved only {travel * 100:.1f} cm")
    if ep.condition != "drop_reasoning":      # drop_reasoning removes the last reasoning, so it misses by design
        if pairs == 0:
            c.problems.append("no server-reported cached_tokens (is --enable-prompt-tokens-details on?)"
                              if not any(r.cached_tokens is not None for r in ep.rounds)
                              else "no in-stage round pairs to measure the cache on")
        elif hit is not None and hit < MIN_CACHE_HIT:
            c.problems.append(f"in-stage cache hit {hit:.0%} (want {MIN_CACHE_HIT:.0%}+)")
    if ep.condition == "stage_compaction":
        finished = [r.t for r in ep.rounds if r.stage_done is not None]
        if ep.n_compactions == 0 and finished:
            bad = sorted({a.status for a in ep.auxiliary_calls if a.purpose == "note" and a.status != "ok"})
            c.problems.append(f"a stage finished at step {finished[0]} but no compaction followed "
                              f"(note calls: {', '.join(bad) or 'none'})")
        elif ep.n_compactions == 0:
            c.problems.append("never compacted (stage 1 not finished)")
        elif c.after_compaction_parsed == 0:
            c.problems.append("no parsed action after the first compaction")
    if ep.outcome == "error":
        c.problems.append("episode ended in error")
    return c


def fmt(x: Optional[float], spec: str) -> str:
    return "-" if x is None else format(x, spec)


def table(checks: list[EpisodeCheck]) -> str:
    rows = ["| condition | episode | outcome | rounds | parsed | arm travel | in-stage cache hit | cached share "
            "| compactions | fallbacks | after 1st compaction | verdict |",
            "|" + "---|" * 12]
    for c in checks:
        e = c.ep
        ac = "-" if not e.n_compactions else (f"{c.after_compaction_parsed} parsed, "
                                               f"{fmt(c.after_compaction_share, '.0%')} cached")
        rows.append(f"| {e.condition} | {e.episode_id} | {e.outcome} | {len(e.rounds)} | {c.parsed} "
                    f"| {'-' if c.travel_m is None else f'{c.travel_m * 100:.1f} cm'} "
                    f"| {fmt(c.cache_hit, '.1%')} ({c.cache_pairs}) "
                    f"| {fmt(c.cache_share, '.1%')} | {e.n_compactions} | {e.n_fallbacks} | {ac} "
                    f"| {'ok' if not c.problems else '; '.join(c.problems)} |")
    return "\n".join(rows)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("logs", nargs="+")
    a = ap.parse_args(argv)

    checks = [check_episode(e) for e in read_episodes(a.logs)]
    if not checks:
        print("no episodes in", a.logs)
        return 1
    print(table(checks))
    for c in checks:
        if c.ep.notes:
            print(f"\nfirst progress note ({c.ep.condition} {c.ep.episode_id}): {c.ep.notes[0]}")

    ok = True
    print()
    gates = [("Gate 1", "full_history", "Person 2's CHECK fixes are pushed (system prompt, effort key)"),
             ("Gate 2", "stage_compaction", "Person 3 confirmed the stage oracle and pose executor")]
    for name, cond, other in gates:
        mine = [c for c in checks if c.ep.condition == cond]
        if not mine:
            print(f"{name}: not checked (no {cond} episodes in these logs)")
            continue
        passing = [c for c in mine if not c.problems]
        if passing:
            print(f"{name}: PASS on our side ({len(passing)}/{len(mine)} {cond} episodes ok). "
                  f"Before posting '{name.lower()} open', also confirm: {other}.")
        else:
            ok = False
            print(f"{name}: FAIL ({len(mine)} {cond} episodes, none passed; see the table).")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
