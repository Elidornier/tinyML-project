# Phase 2 guide: final runs on ORCD (for teammates and their coding agents)

**Deadline: we have 24 hours for all runs (from 2026-12-01). Submit within the next 1–2 hours.**

You run your share of the final experiment on MIT ORCD: 3 SLURM jobs (one per condition), 10 LIBERO-Long episodes
each, all at your own initial state. You change no code and no settings.

| Person | 1 | 2 | 3 | 4 |
|---|---|---|---|---|
| `<init>` | 0 | 1 | 2 | 3 |

## For an agent helping a teammate

- You cannot reach ORCD yourself: login needs the person's Kerberos password and a Duo push. Give them commands to
  paste and read the output they paste back. Pasting sometimes drops the first character (`ash: command not found`):
  if so, ask them to paste again.
- Do not edit code, `env.sh`, `WORKERS`, `EFFORT` or `MAX_NEW`. All 120 episodes must use the same commit and settings,
  or they cannot be compared.
- Do not run `setup.sh` unless step 2 says so. It takes 1–2 hours.

## Steps

**1. Log in and get the code**
```bash
ssh <kerb>@orcd-login.mit.edu          # Kerberos password, then Duo (type 1, approve on the phone)
git clone git@github.com:Elidornier/tinyML-project.git ~/tinyML-project   # or: cd ~/tinyML-project && git pull
cd ~/tinyML-project && git log --oneline -1
```
The repo is private: cloning from ORCD needs an SSH key on ORCD added to your GitHub account
(`ssh-keygen -t ed25519`, then paste `~/.ssh/id_ed25519.pub` into GitHub → Settings → SSH keys), or HTTPS with a token.

**2. Use Person 1's shared install** (models and environments are already there)
```bash
echo 'export WORK_DIR=/orcd/pool/007/jxl26/pear' >> ~/.bashrc && source ~/.bashrc
ls $WORK_DIR/envs/server/bin/vllm $WORK_DIR/models/PEAR-LIBERO_only/config.json
$WORK_DIR/envs/server/bin/python -c 'print("server ok")' && $WORK_DIR/envs/libero/bin/python -c 'print("libero ok")'
```
Both paths and both `ok` lines should print. If you get `Permission denied`, ask Person 1 to open read access. Only if that's impossible,
run your own install inside tmux (`tmux new -s setup`, then `unset WORK_DIR; bash cluster/orcd/setup.sh`, detach
with Ctrl-b then d) and skip the `export` line above.

**3. Submit (one command)**
```bash
cd ~/tinyML-project
bash cluster/orcd/submit_share.sh <init> full_history stage_compaction drop_reasoning
```
It prints three job numbers. The jobs run one after another (a per-user CPU limit), each 2–5 hours.

**4. Watch**
```bash
squeue --me                                        # PD = waiting, R = running (last column = node)
tail -n 3 logs/*_xhigh_init<init>/worker*.log      # one line per finished episode
sacct -X --starttime today --format=JobID,JobName%30,NodeList,State,Elapsed
```
Waiting with `(Priority)` or `(QOSMaxCpuPerUserLimit)` is normal.

**5. When a job ends, check it**
```bash
tail -n 3 logs/slurm/pear-<condition>-i<init>-<jobid>.out
```
- `All 4 workers finished and verified their episode logs` → done.
- `TIMEOUT` in `sacct` (6 h limit) → submit that condition again:
  `bash cluster/orcd/submit_share.sh <init> <condition>`. Finished episodes are skipped.
- `FAILED` within a few minutes with `Engine core initialization failed` → probably a bad GPU node. Find the node in
  `sacct`, then resubmit while avoiding it: `EXCLUDE=node3101,<node> bash cluster/orcd/submit_share.sh <init> <condition>`.
  Tell Person 1 the node name.
- Anything else → send Person 1 the output of `tail -n 30` on that `.out` file.

**6. Share results** (when all three are done, or at the hard stop)
```bash
cd ~/tinyML-project
git add logs/*_init<init>/episodes.shard*.jsonl
git commit -m "runs: init <init>"
git pull --rebase && git push
```
These are the only log files git tracks, and each person writes different ones, so there are no conflicts. If you
can't push from ORCD, copy the files to your laptop (`scp -r <kerb>@orcd-login.mit.edu:tinyML-project/logs/*_init<init> .`)
and push from there.

## Hard stop

Person 1 posts the stop time. At that point, cancel anything still running (`scancel <jobid>`) and push what you
have (step 6). The report uses every episode that finished in all three conditions.

## What the settings are (for the report)

xhigh effort, BF16 `Qwen3.8-27B-PEAR-LIBERO_only` on one H200, 4 workers, seed 0, context limit 260,096 tokens,
at most 32,768 tokens per reply (PEAR has no per-reply cap; we keep one so jobs finish in time), 520 simulator steps per
episode. Details: `TEAM_PLAN.md` → *Findings*.
