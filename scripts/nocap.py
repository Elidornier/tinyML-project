"""Uncapped reruns (MAX_NEW=0): find the episodes that ended at the 32,768-token reply cap, and merge the reruns.

The uncapped result set is one fresh uncapped run of EVERY episode. Capped-run episodes are never used in it: rerunning
only the episodes that failed at the cap would give just those a second try.

    python scripts/nocap.py tasks <init> <condition>   # tasks that ended at the cap, as a comma list ("" if none)
    python scripts/nocap.py merge [--inits 0,1,3]      # writes logs/nocap_merged/<condition>.jsonl

Reruns are read from logs/<condition>_xhigh_nocap_init<init>/ and logs/<condition>_xhigh_nocap_remaining_init<init>/
(an init may be split over the two); capped runs are in logs/<condition>_xhigh_init<init>/.
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from stagecompact.schema import CONDITIONS, EpisodeRecord, append_episode, read_episodes  # noqa: E402

CAP = 32_768          # the Phase 2 cap per reply (serve_eval.sbatch MAX_NEW)
TASKS_PER_INIT = 10
LOGS = Path(__file__).resolve().parents[1] / "logs"


def ended_at_cap(ep: EpisodeRecord) -> bool:
    """The last reply ran to the cap without an action (logged as unparseable)."""
    return ep.outcome == "unparseable" and bool(ep.rounds) and ep.rounds[-1].completion_tokens >= CAP


def cap_tasks(init: int, condition: str) -> list[int]:
    folder = LOGS / f"{condition}_xhigh_init{init}"
    capped = {ep.episode_id: ep for f in sorted(folder.glob("episodes.shard*.jsonl")) for ep in read_episodes(f)}
    if len(capped) != TASKS_PER_INIT:
        raise SystemExit(f"{folder} has {len(capped)} episodes, expected {TASKS_PER_INIT}: "
                         "finish (or pull) the capped run first")
    return sorted(ep.task_id for ep in capped.values() if ended_at_cap(ep))


def uncapped(condition: str, init: int) -> dict[str, EpisodeRecord]:
    """The fresh uncapped episodes of one init, from both rerun folders. An episode must appear only once."""
    found: dict[str, EpisodeRecord] = {}
    for kind in ("nocap", "nocap_remaining"):
        for f in sorted((LOGS / f"{condition}_xhigh_{kind}_init{init}").glob("episodes.shard*.jsonl")):
            for ep in read_episodes(f):
                if ep.condition != condition or ep.init_idx != init:
                    raise SystemExit(f"{f}: unexpected episode {ep.condition} {ep.episode_id}")
                if ep.episode_id in found:
                    raise SystemExit(f"{f}: {condition} {ep.episode_id} was already run; keep only one of the two")
                found[ep.episode_id] = ep
    return found


def merge(inits: list[int], out: Path) -> int:
    chosen = {c: [ep for init in inits for ep in uncapped(c, init).values()] for c in CONDITIONS}
    missing = []
    for c, eps in chosen.items():
        done = {(ep.init_idx, ep.task_id) for ep in eps}
        for init in inits:
            tasks = [t for t in range(TASKS_PER_INIT) if (init, t) not in done]
            if tasks:
                missing.append(f"  {c} init {init}: tasks {','.join(map(str, tasks))}")
    out.mkdir(parents=True, exist_ok=True)
    for c, eps in chosen.items():
        path = out / f"{c}.jsonl"
        path.unlink(missing_ok=True)
        if not missing:
            for ep in eps:
                append_episode(path, ep)
        print(f"{c:17} {len(eps):3}/{len(inits) * TASKS_PER_INIT} uncapped episodes")
    if missing:
        print("\nNothing written. Not run yet without the cap:\n" + "\n".join(missing))
        print("Leave an unfinished init out with --inits (e.g. --inits 0,1,3). Its finished episodes are mostly the "
              "ones that failed at the cap, so they would bias the result.")
        return 1
    print(f"\nWrote {out}/<condition>.jsonl")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("tasks", help="print the tasks to rerun for one init and condition")
    t.add_argument("init", type=int)
    t.add_argument("condition", choices=CONDITIONS)
    m = sub.add_parser("merge", help="build the uncapped result set")
    m.add_argument("--inits", default="0-3", help="range or comma list, e.g. 0-3 or 0,1,3")
    m.add_argument("--out", type=Path, default=LOGS / "nocap_merged")
    a = ap.parse_args(argv)
    if a.cmd == "tasks":
        print(",".join(map(str, cap_tasks(a.init, a.condition))))
        return 0
    inits = set()
    for part in a.inits.split(","):
        lo, _, hi = part.partition("-")
        inits.update(range(int(lo), int(hi or lo) + 1))
    return merge(sorted(inits), a.out)


if __name__ == "__main__":
    sys.exit(main())
