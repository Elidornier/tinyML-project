"""Tables and plots for the paper from JSONL logs.

    python -m stagecompact.analysis.report logs/full_history.jsonl logs/drop_reasoning.jsonl \
        logs/stage_compaction.jsonl --out results/
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

from ..loop import DEFAULT_CONTEXT_LIMIT
from ..schema import CONDITIONS, OUTCOMES, EpisodeRecord, read_episodes
from ..shadow import JudgeStats, plan_agreement
from .diagnose import diagnose_all, summarize
from .stats import mcnemar, wilson


def load(paths) -> dict[str, dict[str, EpisodeRecord]]:
    by_cond: dict[str, dict[str, EpisodeRecord]] = defaultdict(dict)
    for ep in read_episodes(paths):
        episodes = by_cond[ep.condition]
        if ep.episode_id in episodes:
            raise ValueError(f"Duplicate episode ID {ep.episode_id} in {ep.condition}")
        episodes[ep.episode_id] = ep
    return by_cond


def require_complete(by_cond, expected: int) -> None:
    if set(by_cond) != set(CONDITIONS):
        raise ValueError(f"Final report requires {', '.join(CONDITIONS)}")
    baseline_ids = set(by_cond["full_history"])
    for condition, episodes in by_cond.items():
        if len(episodes) != expected:
            raise ValueError(f"{condition}: expected {expected} episodes, found {len(episodes)}")
        if episodes.keys() != baseline_ids:
            missing = sorted(baseline_ids - episodes.keys())
            extra = sorted(episodes.keys() - baseline_ids)
            raise ValueError(f"{condition}: IDs differ from full_history (missing={missing}, unexpected={extra})")
        if any(ep.meta.get("shadow") or ep.shadow_stages is not None or ep.meta.get("shadow_tokens")
               for ep in episodes.values()):
            raise ValueError(f"{condition}: shadow diagnostics belong in a separate report")
        failed_requests = sorted(ep.episode_id for ep in episodes.values()
                                 if any(call.status.startswith("request_error") for call in ep.auxiliary_calls))
        if failed_requests:
            raise ValueError(f"{condition}: rerun episodes with auxiliary request errors: {failed_requests}")


def main_table(by_cond) -> str:
    failures = OUTCOMES[1:]
    columns = ["Condition", "n", "Success (95% CI)", *failures, "Peak ctx (med)", "Gen tok/ep (mean)",
               "Reprocessed tok/ep", "Compactions", "Fallbacks", "Aux calls non-OK", "Wall s/ep"]
    rows = ["| " + " | ".join(columns) + " |", "|" + "---|" * len(columns)]
    for c, eps in by_cond.items():
        E = list(eps.values())
        n = len(E)
        k = sum(e.success for e in E)
        p, lo, hi = wilson(k, n)
        oc = Counter(e.outcome for e in E)
        aux_failures = sum(call.status != "ok" for e in E for call in e.auxiliary_calls)
        rows.append(f"| {c} | {n} | {p:.1%} [{lo:.1%}, {hi:.1%}] | " +
                    " | ".join(str(oc.get(o, 0)) for o in failures) +
                    f" | {median(e.peak_context for e in E):,.0f} | {mean(e.total_generated for e in E):,.0f}"
                    f" | {mean(e.total_reprocessed for e in E):,.0f} | {sum(e.n_compactions for e in E)}"
                    f" | {sum(e.n_fallbacks for e in E)} | {aux_failures} | {mean(e.wall_s for e in E):.0f} |")
    return "\n".join(rows)


def paired_table(by_cond, base="full_history") -> str:
    if base not in by_cond:
        return f"(no {base} logs)"
    out = []
    B = by_cond[base]
    for c, eps in by_cond.items():
        if c == base:
            continue
        ids = sorted(set(B) & set(eps))
        a = [B[i].success for i in ids]
        b = [eps[i].success for i in ids]
        pr = mcnemar(a, b)
        rescued = [i for i in ids if not B[i].success and eps[i].success]
        rescued_cl = [i for i in rescued if B[i].outcome == "context_limit"]
        lost = [i for i in ids if B[i].success and not eps[i].success]
        warning = (f"\n- Partial comparison: matched {len(ids)} of {len(B)} {base} "
                   f"and {len(eps)} {c} episodes.") if len(ids) != len(B) or len(ids) != len(eps) else ""
        out.append(f"**{c} vs {base}**: {pr}{warning}\n"
                   f"- rescued ({len(rescued)}, of which context-limit in {base}: {len(rescued_cl)}): {rescued}\n"
                   f"- lost ({len(lost)}): {[(i, eps[i].outcome) for i in lost]}")
    return "\n\n".join(out)


def shadow_table(by_cond) -> str:
    js = JudgeStats()
    plans = []
    for eps in by_cond.values():
        for e in eps.values():
            for r in e.rounds:
                if r.shadow_truth is not None:
                    js.add(r.shadow_done, r.shadow_truth)
            if e.shadow_stages is not None:
                plans.append(plan_agreement(e.shadow_stages, e.stages))
    if not plans and js.tp + js.fp + js.tn + js.fn + js.invalid == 0:
        return "(no shadow-mode data)"
    s = (f"Stage-done judgements: precision={js.precision:.2f} recall={js.recall:.2f} "
         f"(tp={js.tp} fp={js.fp} tn={js.tn} fn={js.fn} invalid={js.invalid})")
    if plans:
        s += (f"\nStage plans: same count {mean(p['same_count'] for p in plans):.0%}, "
              f"mean coverage {mean(p['coverage'] for p in plans):.2f} over {len(plans)} episodes")
    return s


def plots(by_cond, out: Path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(6, 3.5))
    limits = set()
    has_legacy = False
    for c, eps in by_cond.items():
        for i, e in enumerate(eps.values()):
            limit = e.meta.get("context_limit")
            if limit is None:
                has_legacy = True
            else:
                limits.add(limit)
            ctx = [r.prompt_tokens + r.completion_tokens for r in e.rounds]
            ax.plot(range(1, len(ctx) + 1), [x / 1000 for x in ctx], lw=0.8, alpha=0.5,
                    label=c if i == 0 else None,
                    color={"full_history": "C0", "drop_reasoning": "C1", "stage_compaction": "C2"}.get(c, "C3"))
    for limit in sorted(limits):
        ax.axhline(limit / 1000, ls="--", c="k", lw=0.8, label=f"Limit ({limit / 1000:g}k)")
    if has_legacy and DEFAULT_CONTEXT_LIMIT not in limits:
        ax.axhline(DEFAULT_CONTEXT_LIMIT / 1000, ls=":", c="k", lw=0.8,
                   label=f"Default limit for old logs ({DEFAULT_CONTEXT_LIMIT / 1000:g}k)")
    ax.set_xlabel("round")
    ax.set_ylabel("action-call context (k tokens)")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(out / "context_vs_round.png", dpi=200)
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("logs", nargs="+")
    ap.add_argument("--out", default="results")
    ap.add_argument("--expected-episodes", type=int,
                    help="For final results, require this many identical episode IDs in each of the three conditions.")
    a = ap.parse_args(argv)
    if a.expected_episodes is not None and a.expected_episodes <= 0:
        ap.error("--expected-episodes must be positive")
    try:
        by_cond = load(a.logs)
        if not by_cond:
            raise ValueError("No episodes found in the supplied logs")
        if a.expected_episodes is not None:
            require_complete(by_cond, a.expected_episodes)
    except ValueError as exc:
        ap.error(str(exc))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    parts = ["## Main results", main_table(by_cond), "## Paired comparisons", paired_table(by_cond),
             "## Shadow mode", shadow_table(by_cond)]
    if "full_history" in by_cond:
        d = diagnose_all(by_cond["full_history"].values())
        parts += ["## Context-limit diagnosis (full history)", "```\n" + json.dumps(summarize(d), indent=1) + "\n```"]
        (out / "diagnosis.jsonl").write_text("\n".join(json.dumps(x.__dict__) for x in d))
    md = "\n\n".join(parts)
    (out / "report.md").write_text(md)
    plots(by_cond, out)
    print(md)


if __name__ == "__main__":
    main()
