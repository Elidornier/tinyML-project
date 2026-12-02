"""No-cap rerun of only the episodes that ended at the 32,768-token reply cap (docs/NOCAP_RERUN.md).

An episode in which no reply reached the cap is already an uncapped episode: the cap never acted on it. So the
uncapped result set is the capped-run episodes that never hit the cap, plus reruns (MAX_NEW=0) of the ones that did.

    python scripts/nocap.py tasks <init> <condition>   # tasks to rerun, as a comma list ("" if none)
    python scripts/nocap.py merge [--inits 0-3]        # writes logs/nocap_merged/<condition>.jsonl

Folders: capped logs/<condition>_xhigh_init<init>/, reruns logs/<condition>_xhigh_nocap_init<init>/.
"""

import argparse
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stagecompact.schema import CONDITIONS, EpisodeRecord, append_episode, read_episodes  # noqa: E402

CAP = 32_768          # the Phase 2 cap per reply (serve_eval.sbatch MAX_NEW)
TASKS_PER_INIT = 10
LOGS = Path(__file__).resolve().parents[1] / "logs"


def ended_at_cap(ep: EpisodeRecord) -> bool:
    """The last reply ran to the cap without an action (logged as unparseable)."""
    return ep.outcome == "unparseable" and bool(ep.rounds) and ep.rounds[-1].completion_tokens >= CAP


def folder(condition: str, init: int, nocap: bool) -> Path:
    return LOGS / f"{condition}_xhigh_{'nocap_' if nocap else ''}init{init}"


def episodes(path: Path) -> dict[str, EpisodeRecord]:
    return {ep.episode_id: ep for f in sorted(path.glob("episodes.shard*.jsonl")) for ep in read_episodes(f)}


def cap_tasks(init: int, condition: str) -> list[int]:
    capped = episodes(folder(condition, init, nocap=False))
    if len(capped) != TASKS_PER_INIT:
        raise SystemExit(f"{folder(condition, init, False)} has {len(capped)} episodes, expected {TASKS_PER_INIT}: "
                         "finish (or pull) the capped run first")
    return sorted(ep.task_id for ep in capped.values() if ended_at_cap(ep))


def merge(inits: list[int], out: Path, paired_only: bool = False) -> int:
    chosen: dict[str, dict[str, EpisodeRecord]] = {}
    missing = []
    for c in CONDITIONS:
        chosen[c] = {}
        for init in inits:
            capped = episodes(folder(c, init, nocap=False))
            if not capped:
                print(f"  {c} init {init}: no capped run, skipped")
                continue
            rerun = episodes(folder(c, init, nocap=True))
            for eid, ep in sorted(capped.items()):
                if eid in rerun:
                    ep = rerun[eid]
                    ep.meta["nocap_source"] = "rerun without cap"
                elif ended_at_cap(ep):
                    missing.append(f"{c} {eid}")
                    continue
                else:
                    ep.meta["nocap_source"] = "capped run, cap never reached"
                chosen[c][eid] = ep
    if paired_only:   # at the hard stop: keep only episodes that have an uncapped result in every condition
        common = set.intersection(*(set(eps) for eps in chosen.values()))
        chosen = {c: {eid: ep for eid, ep in eps.items() if eid in common} for c, eps in chosen.items()}
    out.mkdir(parents=True, exist_ok=True)
    for c, eps in chosen.items():
        path = out / f"{c}.jsonl"
        path.unlink(missing_ok=True)
        for ep in eps.values():
            append_episode(path, ep)
        used = Counter(ep.meta["nocap_source"] for ep in eps.values())
        print(f"{c:17} {len(eps):3} episodes  " + ", ".join(f"{n} {s}" for s, n in used.items()))
    if missing:
        print(f"\nNot rerun yet ({len(missing)}): " + ", ".join(missing))
        if not paired_only:
            print("The report refuses these files until every condition has the same episodes "
                  "(at the hard stop, use --paired-only).")
    print(f"\nWrote {out}/<condition>.jsonl")
    return 1 if missing and not paired_only else 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="print the tasks to rerun for one init and condition")
    t.add_argument("init", type=int)
    t.add_argument("condition", choices=CONDITIONS)
    m = sub.add_parser("merge", help="build the uncapped result set")
    m.add_argument("--inits", default="0-3")
    m.add_argument("--out", type=Path, default=LOGS / "nocap_merged")
    m.add_argument("--paired-only", action="store_true",
                   help="keep only episodes with an uncapped result in all three conditions (for the hard stop)")
    a = ap.parse_args(argv)
    if a.cmd == "tasks":
        print(",".join(map(str, cap_tasks(a.init, a.condition))))
        return 0
    lo, _, hi = a.inits.partition("-")
    return merge(list(range(int(lo), int(hi or lo) + 1)), a.out, a.paired_only)


if __name__ == "__main__":
    sys.exit(main())
