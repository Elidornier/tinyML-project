"""Figures and every number quoted in the report, from the episode logs.

    python paper/make_figures.py                    # uncapped run over inits 0,1,3 (init 2 still running)
    python paper/make_figures.py --nocap-inits 0-3  # once all four inits have uncapped reruns

Writes paper/figures/*.pdf (and copies the two camera frames there) and paper/generated/stats.md.
Reads only the logs tracked in git: capped runs from logs/<condition>_xhigh_init<i>/, uncapped reruns from
logs/<condition>_xhigh_nocap[_remaining]_init<i>/ (see scripts/nocap.py).
"""

from __future__ import annotations

import argparse
import glob
import shutil
import sys
from collections import Counter
from pathlib import Path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from stagecompact.analysis.diagnose import diagnose_all  # noqa: E402
from stagecompact.analysis.stats import mcnemar, wilson  # noqa: E402
from stagecompact.schema import CONDITIONS, read_episodes  # noqa: E402
import nocap  # noqa: E402

CAP = 32_768
CONTEXT_LIMIT = 260_096
FALLBACK_BUDGET = CONTEXT_LIMIT * 25 // 32          # 203,200
NAMES = {"full_history": "Full history", "drop_reasoning": "Drop reasoning", "stage_compaction": "Stage compaction"}
ORDER = ["full_history", "drop_reasoning", "stage_compaction"]
GROUPS = {"pick-and-place (0,1,4,6,7)": [0, 1, 4, 6, 7], "stove (2,8)": [2, 8],
          "drawer, book, microwave (3,5,9)": [3, 5, 9]}

# Outcome categories, in stacking order. Colors: the dataviz reference categorical palette, slots 1-5 in order
# (validated: adjacent CVD dE >= 11.8; contrast < 3:1 for slots 2-5, so every segment carries its count).
CATS = ["success", "reply_cap", "no_action", "context_limit", "step_budget"]
CAT_LABEL = {"success": "success", "reply_cap": "32k-token reply cap", "no_action": "stopped without action",
             "context_limit": "context limit", "step_budget": "step budget"}
CAT_COLOR = {"success": "#257de0", "reply_cap": "#f47230", "no_action": "#00b894",
             "context_limit": "#f2a600", "step_budget": "#ee7fac"}
INK, INK2, GRID = "#191919", "#666666", "#e3e3e3"


def category(ep, capped: bool) -> str:
    if ep.outcome == "unparseable":
        return "reply_cap" if capped and ep.rounds and ep.rounds[-1].completion_tokens >= CAP else "no_action"
    return ep.outcome


def parse_inits(s: str) -> list[int]:
    out = set()
    for part in s.split(","):
        lo, _, hi = part.partition("-")
        out.update(range(int(lo), int(hi or lo) + 1))
    return sorted(out)


def load_capped(inits):
    data = {}
    for c in CONDITIONS:
        files = [f for i in inits for f in sorted(glob.glob(str(ROOT / f"logs/{c}_xhigh_init{i}/episodes.shard*.jsonl")))]
        data[c] = {e.episode_id: e for e in read_episodes(files)}
    return data


def load_uncapped(inits):
    data = {c: {} for c in CONDITIONS}
    for c in CONDITIONS:
        for i in inits:
            eps = nocap.uncapped(c, i)
            if len(eps) != nocap.TASKS_PER_INIT:
                raise SystemExit(f"uncapped {c} init {i}: {len(eps)} of {nocap.TASKS_PER_INIT} episodes. "
                                 "Leave an unfinished init out with --nocap-inits.")
            data[c].update(eps)
    return data


# --------------------------------------------------------------------------- numbers

def first_stage_round(ep):
    return next((r.t for r in ep.rounds if r.stage_done is not None), None)


def first_compaction_round(ep):
    return next((r.t for r in ep.rounds if r.compacted), None)


def split_replies(E, first):
    """Reply lengths up to and including round first(e), and after it (all rounds count as 'before' if None)."""
    before, after = [], []
    for e in E:
        f = first(e)
        for r in e.rounds:
            (before if f is None or r.t <= f else after).append(r.completion_tokens)
    return before, after


def goals_held_at_end(ep) -> str:
    p = next((r.predicates for r in reversed(ep.rounds) if r.predicates), {})
    return f"{sum(p.values())}/{len(p)}"


def run_stats(name, data, capped: bool) -> list[str]:
    L = [f"## {name}", ""]
    fh = data["full_history"]
    for c in ORDER:
        eps = data[c]
        E = list(eps.values())
        n, k = len(E), sum(e.success for e in E)
        p, lo, hi = wilson(k, n)
        cats = Counter(category(e, capped) for e in E)
        calls = [x for e in E for x in (*e.rounds, *e.auxiliary_calls)]
        cached = sum(x.cached_tokens or 0 for x in calls) / sum(x.prompt_tokens for x in calls)
        replies = [r.completion_tokens for e in E for r in e.rounds]
        reasoning = [r.reasoning_tokens for e in E for r in e.rounds]
        before, after = split_replies(E, first_stage_round)
        succ_steps = [e.meta.get("sim_steps", 0) for e in E if e.success]
        out_of_steps = [e for e in E if category(e, capped) == "step_budget"]
        fails = [e for e in E if category(e, capped) in ("reply_cap", "no_action")]
        fails_pre = [e for e in fails if first_stage_round(e) is None]
        long_eps = [e for e in E if any(r.completion_tokens >= CAP for r in e.rounds)]
        L += [f"### {NAMES[c]}",
              f"- success {k}/{n} = {p:.1%} [Wilson 95%: {lo:.1%}, {hi:.1%}]",
              f"- endings: " + ", ".join(f"{CAT_LABEL[x]} {cats.get(x, 0)}" for x in CATS),
              f"- by task group: " + ", ".join(
                  f"{g} {sum(eps[i].success for i in eps if eps[i].task_id in ts)}/"
                  f"{sum(1 for i in eps if eps[i].task_id in ts)}" for g, ts in GROUPS.items()),
              f"- by task: {[sum(e.success for e in E if e.task_id == t) for t in range(10)]}",
              f"- peak context per episode: median {median(e.peak_context for e in E):,.0f}, "
              f"max {max(e.peak_context for e in E):,}",
              f"- prompt tokens served from the prefix cache: {cached:.1%}",
              f"- generated tokens per episode: mean {mean(e.total_generated for e in E):,.0f}; "
              f"per success {sum(e.total_generated for e in E) / max(k, 1):,.0f}",
              f"- prompt tokens reprocessed per episode (cache misses): mean {mean(e.total_reprocessed for e in E):,.0f}",
              f"- wall time per episode (4 episodes share a GPU): mean {mean(e.wall_s for e in E):,.0f} s, "
              f"median {median(e.wall_s for e in E):,.0f} s",
              f"- rounds per episode: median {median(len(e.rounds) for e in E):g}; simulator steps: median "
              f"{median(e.meta.get('sim_steps', 0) for e in E):g}; simulator steps of successful episodes: median "
              f"{(f'{median(succ_steps):g}' if succ_steps else '-')}",
              f"- step-budget endings: {len(out_of_steps)}; goal predicates holding at the end (held/total): "
              f"{dict(sorted(Counter(goals_held_at_end(e) for e in out_of_steps).items()))}; on the drawer, book "
              f"and microwave tasks (3,5,9): {sum(e.task_id in (3, 5, 9) for e in out_of_steps)}",
              f"- tokens per reply: mean {mean(replies):,.0f}, median {median(replies):,.0f}, max {max(replies):,}; "
              f"replies >= {CAP:,}: {sum(x >= CAP for x in replies)} in {len(long_eps)} episodes "
              f"({sum(e.success for e in long_eps)} of them succeeded)",
              f"- reasoning tokens per round: mean {mean(reasoning):,.0f}",
              f"- median tokens per reply up to and including the round that finished the first stage: "
              f"{median(before):,.0f} (n={len(before)}); after it: "
              f"{(f'{median(after):,.0f}' if after else '-')} (n={len(after)})",
              f"- episodes ending at the reply cap or without an action: {len(fails)}, of which before any stage "
              f"was finished: {len(fails_pre)}"]
        if c == "stage_compaction":
            notes = [x.split(":", 1)[1] if ":" in x else x for e in E for x in e.notes]
            words = [len(x.split()) for x in notes]
            st = Counter(a.status for e in E for a in e.auxiliary_calls if a.purpose == "note")
            comp = [e for e in E if e.n_compactions > 0]
            cb, ca = split_replies(comp, first_compaction_round)
            L += [f"- episodes that compacted only ({len(comp)}): median tokens per reply up to and including the "
                  f"round of the first compaction: {median(cb):,.0f} (n={len(cb)}); after it: {median(ca):,.0f} "
                  f"(n={len(ca)}); ratio {median(ca) / median(cb):.2f}" if comp else "- no compactions"]
            L += [f"- compactions: {sum(e.n_compactions for e in E)} in {sum(e.n_compactions > 0 for e in E)} "
                  f"episodes; in-stage fallbacks: {sum(e.n_fallbacks for e in E)} in "
                  f"{sum(e.n_fallbacks > 0 for e in E)} episodes",
                  f"- note calls by status: {dict(st)}; note length in words: median {median(words):.0f}, "
                  f"max {max(words)}" if words else "- no notes"]
        if c != "full_history":
            pr = mcnemar([fh[i].success for i in sorted(fh)], [eps[i].success for i in sorted(fh)])
            trans = Counter((category(fh[i], capped), category(eps[i], capped)) for i in fh)
            L += [f"- vs full history: both {pr.both}, lost {pr.only_a}, rescued {pr.only_b}, neither {pr.neither}; "
                  f"exact McNemar p = {pr.p_exact:.2g}",
                  f"- transitions (full history -> this policy): " + ", ".join(
                      f"{a}->{b}: {v}" for (a, b), v in sorted(trans.items()))]
        L.append("")
    d = [x for x in diagnose_all(fh.values()) if x.outcome == "context_limit"]
    L += [f"Full-history context-limit episodes: {len(d)}; stuck {sum(x.label == 'stuck' for x in d)}, "
          f"progressing {sum(x.label == 'progressing' for x in d)}: "
          + ", ".join(f"{x.episode_id} ({x.label})" for x in d), ""]
    return L


def variability(capped, uncapped) -> list[str]:
    """Episodes whose capped run never reached the cap: the uncapped run is a second sample of the same episode."""
    L = ["## Run-to-run variation (capped episodes with no reply at the cap vs. their uncapped rerun)", ""]
    for c in ORDER:
        rows = [(i, capped[c][i], uncapped[c][i]) for i in uncapped[c]
                if not any(r.completion_tokens >= CAP for r in capped[c][i].rounds)]
        flips = [(i, a.outcome, b.outcome) for i, a, b in rows if a.success != b.success]
        L.append(f"- {NAMES[c]}: {len(rows)} episodes, success changed in {len(flips)}: {flips}")
    capped_sub = {c: {i: capped[c][i] for i in uncapped[c]} for c in ORDER}
    L += ["", "Same episodes, capped vs uncapped success: " + ", ".join(
        f"{NAMES[c]} {sum(e.success for e in capped_sub[c].values())} -> "
        f"{sum(e.success for e in uncapped[c].values())}" for c in ORDER), ""]
    return L


# --------------------------------------------------------------------------- figures

def style():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    plt.rcParams.update({
        "font.family": "serif", "font.serif": ["Times New Roman", "Times", "DejaVu Serif"],
        "mathtext.fontset": "stix", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7,
        "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "ps.fonttype": 42,
        "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
    })
    return plt


def fig_outcomes(plt, runs, out: Path):
    fig, axes = plt.subplots(1, len(runs), figsize=(5.5, 1.45), sharey=True)
    for ax, (title, data, capped) in zip(axes, runs):
        n = len(next(iter(data.values())))
        for row, c in enumerate(ORDER):
            cats = Counter(category(e, capped) for e in data[c].values())
            left = 0
            for x in CATS:
                v = cats.get(x, 0)
                if not v:
                    continue
                ax.barh(row, v - 0.15, left=left + 0.075, height=0.62, color=CAT_COLOR[x], linewidth=0)
                if v >= 2:
                    ax.text(left + v / 2, row, str(v), ha="center", va="center", fontsize=7,
                            color="white" if x == "success" else INK)
                left += v
        ax.set_xlim(0, n)
        ax.set_ylim(len(ORDER) - 0.5, -0.5)
        ax.set_yticks(range(len(ORDER)), [NAMES[c] for c in ORDER])
        ax.tick_params(axis="y", length=0)
        ax.set_xticks(range(0, n + 1, 10))
        ax.set_xlabel("episodes")
        ax.set_title(title, loc="left", fontsize=8)
        ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=CAT_COLOR[x]) for x in CATS]
    # anchored below the x-axis labels ("episodes"), so the legend never overlaps them
    fig.legend(handles, [CAT_LABEL[x] for x in CATS], loc="upper center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.12), handlelength=1.0, columnspacing=1.2)
    fig.savefig(out / "outcomes.pdf")
    plt.close(fig)


def fig_context(plt, runs, out: Path):
    fig, axes = plt.subplots(len(runs), 3, figsize=(5.5, 1.55 * len(runs) + 0.3), sharex=True, sharey=True)
    xmax = max(len(e.rounds) for _, data, _ in runs for c in ORDER for e in data[c].values())
    for r, (title, data, capped) in enumerate(runs):
        for col, c in enumerate(ORDER):
            ax = axes[r][col]
            for x in reversed(CATS):            # successes drawn last, on top
                for e in data[c].values():
                    if category(e, capped) != x:
                        continue
                    ctx = [(q.prompt_tokens + q.completion_tokens) / 1000 for q in e.rounds]
                    ax.plot(range(1, len(ctx) + 1), ctx, lw=0.8, alpha=0.85, color=CAT_COLOR[x])
            ax.axhline(CONTEXT_LIMIT / 1000, ls="--", lw=0.6, color=INK2)
            ax.grid(axis="y", color=GRID, lw=0.5)
            ax.set_xlim(0, xmax + 1)
            ax.set_ylim(0, 275)
            if r == 0:
                ax.set_title(NAMES[c], fontsize=8)
            if col == 0:
                ax.set_ylabel(f"{title}\ncontext (k tokens)")
            if r == len(runs) - 1:
                ax.set_xlabel("round")
    # label the limit in the drop-reasoning panel, whose context stays far below it
    axes[0][1].text(1, CONTEXT_LIMIT / 1000 - 6, "context limit 260,096", fontsize=6.5, color=INK2, va="top")
    handles = [plt.Line2D([], [], color=CAT_COLOR[x], lw=1.2) for x in CATS]
    fig.legend(handles, [CAT_LABEL[x] for x in CATS], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.06), handlelength=1.4, columnspacing=1.2)
    fig.savefig(out / "context.pdf")
    plt.close(fig)


def fig_reply(plt, runs, out: Path):
    light, dark = "#84b9f3", "#1757ac"     # ordinal blue ramp, steps 250 and 600
    fig, axes = plt.subplots(1, len(runs), figsize=(5.5, 1.75), sharey=True)
    for ax, (title, data, capped) in zip(axes, runs):
        for j, c in enumerate(ORDER):
            before, after = [], []
            for e in data[c].values():
                f = first_stage_round(e)
                for q in e.rounds:
                    (before if f is None or q.t <= f else after).append(q.completion_tokens)
            for dx, vals, col in ((-0.19, before, light), (0.19, after, dark)):
                v = median(vals)
                ax.bar(j + dx, v, width=0.36, color=col, linewidth=0)
                ax.text(j + dx, v + 40, f"{v:,.0f}", ha="center", va="bottom", fontsize=6.5)
        ax.set_xticks(range(len(ORDER)), [NAMES[c].replace(" ", "\n") for c in ORDER])
        ax.tick_params(axis="x", length=0)
        ax.grid(axis="y", color=GRID, lw=0.5)
        ax.set_axisbelow(True)
        ax.set_title(title, loc="left", fontsize=8)
    axes[0].set_ylabel("median tokens per reply")
    handles = [plt.Rectangle((0, 0), 1, 1, color=light), plt.Rectangle((0, 0), 1, 1, color=dark)]
    fig.legend(handles, ["up to the first finished stage", "after it"], loc="lower center", ncol=2,
               frameon=False, bbox_to_anchor=(0.5, -0.16), handlelength=1.0)
    fig.savefig(out / "reply_length.pdf")
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--nocap-inits", default="0,1,3", help="inits with complete uncapped reruns (default 0,1,3)")
    a = ap.parse_args(argv)
    nocap_inits = parse_inits(a.nocap_inits)
    capped = load_capped(range(4))
    uncapped = load_uncapped(nocap_inits)
    capped_sub = {c: {i: capped[c][i] for i in uncapped[c]} for c in CONDITIONS}
    n_nc = len(uncapped["full_history"])
    inits_txt = ",".join(map(str, nocap_inits))

    lines = ["# Numbers for the report (generated by paper/make_figures.py; do not edit)", ""]
    lines += run_stats(f"Capped run: 32,768-token reply cap, inits 0-3 (n=40)", capped, True)
    lines += run_stats(f"Capped run restricted to inits {inits_txt} (n={n_nc})", capped_sub, True)
    lines += run_stats(f"Uncapped run: no reply cap, inits {inits_txt} (n={n_nc})", uncapped, False)
    lines += variability(capped, uncapped)
    gen = ROOT / "paper" / "generated"
    gen.mkdir(parents=True, exist_ok=True)
    (gen / "stats.md").write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines))

    out = ROOT / "paper" / "figures"
    out.mkdir(parents=True, exist_ok=True)
    plt = style()
    runs = [(f"(a) 32k reply cap, n = 40", capped, True), (f"(b) no reply cap, n = {n_nc}", uncapped, False)]
    fig_outcomes(plt, runs, out)
    fig_reply(plt, runs, out)
    fig_context(plt, [("32k cap", capped, True), ("no cap", uncapped, False)], out)
    for f in ("agentview.png", "wrist.png"):
        shutil.copyfile(ROOT / "logs" / "person3" / f, out / f)
    print(f"\nWrote {gen / 'stats.md'} and figures in {out}")


if __name__ == "__main__":
    main()
