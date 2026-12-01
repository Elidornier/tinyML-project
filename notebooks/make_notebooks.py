"""Generates the four Colab notebooks. Edit here, then: python notebooks/make_notebooks.py"""

import json
from pathlib import Path

HERE = Path(__file__).parent


def nb(cells):
    out = []
    for kind, src in cells:
        src = src.strip("\n")
        c = {"cell_type": kind, "metadata": {}, "source": src.splitlines(keepends=True)}
        if kind == "code":
            c.update(execution_count=None, outputs=[])
        out.append(c)
    return {"cells": out, "metadata": {"accelerator": "GPU", "colab": {"provenance": []},
                                       "kernelspec": {"name": "python3", "display_name": "Python 3"}},
            "nbformat": 4, "nbformat_minor": 5}


MD, PY = "markdown", "code"

SETUP_REPO = (PY, r'''
# Point this at the shared project folder (Drive) or a git clone.
from google.colab import drive
drive.mount('/content/drive')
REPO = '/content/drive/MyDrive/tinyML-project'      # <-- change if the shared folder lives elsewhere
LOGS = f'{REPO}/logs'
import sys, os; sys.path.insert(0, REPO); os.makedirs(LOGS, exist_ok=True)
!pip -q install openai matplotlib h5py
''')

SETUP_LIBERO = (PY, r'''
# LIBERO + robosuite (CPU is enough). ~3 min.
import os
os.environ['MUJOCO_GL'] = 'egl'; os.environ['PYOPENGL_PLATFORM'] = 'egl'
os.environ['TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD'] = '1'
if not os.path.exists('/content/LIBERO'):
    !git clone -q --depth 1 https://github.com/Lifelong-Robot-Learning/LIBERO.git /content/LIBERO
!pip -q install "numpy<2" "robosuite==1.4.1" "bddl==1.0.1" "mujoco==3.2.3" easydict cloudpickle gym imageio h5py
!pip -q install --no-deps -e /content/LIBERO
sys.path.insert(0, '/content/LIBERO')
from stagecompact.libero_env import setup_libero_config, list_tasks
setup_libero_config('/content/LIBERO', datasets_dir='/content/libero_datasets')
for t in list_tasks(): print(t['task_id'], t['n_init_states'], t['language'])
''')

# ------------------------------------------------------------------------------------------------ A
A = nb([
    (MD, r'''
# Person 3 — Simulator, stage oracle, pose executor (CPU)

Runs the reproducible validation CLI. Outputs: stage inventory for all 10 tasks,
8 asserted pose/gripper checks, per-step oracle comparisons on 10 demos per task,
stage timing, and 90 mock episodes for Person 4.
See `docs/PERSON3.md`. Mock outcomes are pipeline diagnostics, not model results.
'''),
    SETUP_REPO, SETUP_LIBERO,
    (MD, "## 1. Stage inventory and pose executor (base frame; numerical tolerances)"),
    (PY, r'''
import subprocess, json
OUT = f'{LOGS}/person3'
subprocess.run([sys.executable, f'{REPO}/scripts/validate_simulator.py',
    '--libero-root', '/content/LIBERO', '--out', OUT, '--sections', 'stages', 'pose'],
    cwd=REPO, check=True)
pose = json.load(open(f'{OUT}/pose_executor_checks.json'))
for row in pose['checks']: print(row)
assert pose['passed']
'''),
    (MD, "## 2. Download only actions and simulator states (skip camera images)"),
    (PY, r'''
!pip -q install h5py fsspec aiohttp huggingface_hub
DATA = '/content/libero_demo_subset'   # use a fresh directory for each download
subprocess.run([sys.executable, f'{REPO}/scripts/download_demo_subset.py',
    '--out', DATA, '--demos-per-task', '10'], cwd=REPO, check=True)
'''),
    (MD, "## 3. Demo replay: oracle agreement, success and timing reported separately"),
    (PY, r'''
subprocess.run([sys.executable, f'{REPO}/scripts/validate_simulator.py',
    '--libero-root', '/content/LIBERO', '--datasets-dir', DATA, '--out', OUT,
    '--sections', 'demos', '--demos-per-task', '10'], cwd=REPO, check=True)
summary = json.load(open(f'{OUT}/validation_summary.json'))
print(json.dumps(summary['demo_summary'], indent=2))
assert summary['oracle_passed']
# A replay failure can be physics drift. Investigate it; do not label it an oracle mismatch.
'''),
    (MD, "## 4. Three conditions × 10 tasks × 3 initial states; report for Person 4"),
    (PY, r'''
subprocess.run([sys.executable, f'{REPO}/scripts/validate_simulator.py',
    '--libero-root', '/content/LIBERO', '--out', OUT, '--sections', 'smoke'],
    cwd=REPO, check=True)
import glob
subprocess.run([sys.executable, '-m', 'stagecompact.analysis.report',
    *sorted(glob.glob(f'{OUT}/mock_*.jsonl')), '--out', f'{OUT}/mock_report'],
    cwd=REPO, check=True)
'''),
])

A["metadata"].pop("accelerator", None)

# ------------------------------------------------------------------------------------------------ B
B = nb([
    (MD, r'''
# Person B — Prompt format, chat template, token accounting  (CPU runtime; no weights downloaded)

Goal: make sure our loop feeds the model **exactly** what PEAR's harness does, and get real token counts.
Deliverables (to `TEAM_PLAN.md` → "Findings"):
1. Does PEAR's chat template keep `<think>` from past assistant turns? (If it strips them, "full history" via
   the chat API is silently "drop reasoning" — we'd have to render prompts ourselves → `AssistantFormat`.)
2. The name/values of the reasoning-effort kwarg in the template.
3. Tokens per 256×256 image and per state line → set `EnvConfig.image_tokens`.
4. From the PEAR repo: the LIBERO system prompt, observation/action key names, step budget, image size.
   Fill the `CHECK` items in `stagecompact/libero_env.py`, `actions.py`, `scripts/run_eval.py`.
5. Offline context model: peak context and reprocessed tokens per condition (no GPU) → compute estimate.
'''),
    SETUP_REPO,
    (PY, r'''
!pip -q install -U transformers huggingface_hub
from transformers import AutoTokenizer, AutoProcessor
MID = 'mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only'
tok = AutoTokenizer.from_pretrained(MID)
tmpl = tok.chat_template if isinstance(tok.chat_template, str) else str(tok.chat_template)
import re
print(len(tmpl), 'chars')
for kw in ['effort', 'think', 'reasoning_content', 'enable_thinking']:
    print(kw, [m.start() for m in re.finditer(kw, tmpl)][:10])
'''),
    (PY, r'''
print(tmpl[:6000])   # read it: how is effort set? how are past assistant turns rendered?
'''),
    (MD, "### Does past reasoning survive in the rendered prompt?"),
    (PY, r'''
msgs_inline = [{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'obs1'},
               {'role': 'assistant', 'content': '<think>\nREASONING_ONE\n</think>\n\n```json\n{}\n```'},
               {'role': 'user', 'content': 'obs2'}]
msgs_field = [{'role': 'system', 'content': 'SYS'}, {'role': 'user', 'content': 'obs1'},
              {'role': 'assistant', 'content': '```json\n{}\n```', 'reasoning_content': 'REASONING_ONE'},
              {'role': 'user', 'content': 'obs2'}]
for name, m in [('inline', msgs_inline), ('field', msgs_field)]:
    s = tok.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
    print(f'=== {name}: past reasoning kept = {"REASONING_ONE" in s}\n{s}\n')
'''),
    (MD, "### Image and state token counts"),
    (PY, r'''
import numpy as np
from PIL import Image
proc = AutoProcessor.from_pretrained(MID)
img = Image.fromarray((np.random.rand(256, 256, 3) * 255).astype('uint8'))
m = [{'role': 'user', 'content': [{'type': 'text', 'text': '{"arm": {"x": 1.0}}'}, {'type': 'image'}, {'type': 'image'}]}]
text = proc.apply_chat_template(m, tokenize=False, add_generation_prompt=True)
enc = proc(text=[text], images=[img, img], return_tensors='pt')
text_only = tok(proc.apply_chat_template([{'role': 'user', 'content': [{'type': 'text', 'text': '{"arm": {"x": 1.0}}'}]}],
                                         tokenize=False, add_generation_prompt=True))['input_ids']
print('tokens with 2 images:', enc['input_ids'].shape[1], ' text only:', len(text_only),
      ' => per image ≈', (enc['input_ids'].shape[1] - len(text_only)) / 2)
'''),
    (MD, r'''
### PEAR repo facts
Clone https://github.com/mit-han-lab/pear and find: the LIBERO system prompt (save it to
`{REPO}/prompts/pear_libero_system.txt`), observation format, action keys, gripper sign, image size,
step budget, and how the LIBERO env applies the EE delta (IK + controller, frame of roll/pitch/yaw).
'''),
    (PY, r'''
!git clone -q --depth 1 https://github.com/mit-han-lab/pear /content/pear || true
!grep -rIl -i "libero" /content/pear --include=*.py --include=*.yaml --include=*.txt --include=*.md | head -50
!grep -rIn -i "You are controlling a robot" /content/pear | head
!grep -rIn -i -E "max_steps|step_budget|max_episode|context.*(256|262144)|reasoning_effort|effort" /content/pear --include=*.py --include=*.yaml --include=*.sh | head -40
'''),
    (MD, "### Offline context model: what each condition does to context size and cache reuse (paper numbers)"),
    (PY, r'''
from stagecompact.context_policy import FullHistory, DropReasoning, StageCompaction, Observation
from stagecompact.prefix_cache import PrefixCacheSim
from stagecompact.stages import stages_from_goal
IMG_TOK = 256        # <- replace with the measured value above
R_TOK = 3200         # xhigh reasoning tokens / round (paper)
goal = [('in', 'alphabet_soup_1', 'basket_1_contain_region'), ('in', 'tomato_sauce_1', 'basket_1_contain_region')]
def simulate(pol, n_rounds, boundary_at):
    obs = lambda t: Observation('{"arm": {"x": 1.0, "y": 2.0, "z": 3.0}}', ['a', 'b'], IMG_TOK, t)
    pol.reset('S' * 4000, 'put both ...', obs(0), stages_from_goal(goal))
    sim, peak, rep = PrefixCacheSim(), 0, 0
    for t in range(1, n_rounds + 1):
        c = sim.call(pol.segments()); peak = max(peak, c.prompt_tokens + R_TOK); rep += c.reprocessed_tokens
        pol.record_round('w ' * 2 * R_TOK, '```json\n{"arm": {"x": 1}}\n```', obs(t), R_TOK, 30)
        g = pol.generated_segment(); sim.add_generated(g.key, g.est_tokens)
        if t == boundary_at:
            pol.compact(['Stage 1 done: soup in basket; gripper above basket.'], [True, False], 1)
        elif pol.maybe_fallback(200_000): pass
    return peak, rep
for n in (20, 40, 70):
    for P in (FullHistory, DropReasoning, StageCompaction):
        peak, rep = simulate(P(), n, n // 2)
        print(f'{n:3d} rounds {P.name:17s} peak={peak:8,d}  reprocessed={rep:8,d}')
'''),
])

# ------------------------------------------------------------------------------------------------ C
C = nb([
    (MD, r'''
# Person C — Serve the model on Colab and run real (dev) episodes  (A100 runtime, High-RAM)

Goal: answer the compute question with numbers, and get the first real episodes through our loop.
Deliverables (to `TEAM_PLAN.md` → "Findings"):
1. Which checkpoint loads on a Colab A100 40GB (or L4/H100 if offered): NVFP4, or BF16 LIBERO_only with
   on-the-fly 4-bit (bitsandbytes). Note GPU type, memory, max context that fits.
2. Throughput: prefill tok/s, decode tok/s, and whether `cached_tokens` is reported (prefix caching works).
3. 2–3 real episodes at **low** effort for `full_history` and `stage_compaction` through `scripts/run_eval.py`
   (proves context rewriting between rounds works end-to-end = plan Step 1).
4. Extrapolated cost of the real study (feed into Person D's estimator).

⚠️ The released 4-bit checkpoint (`Qwen3.8-27B-PEAR-NVFP4`) is of the **final** PEAR model, not LIBERO-only;
NVFP4 is native on Blackwell only. Results on it are for development, not for the paper's numbers.
'''),
    SETUP_REPO,
    (PY, r'''
!nvidia-smi --query-gpu=name,memory.total --format=csv
!df -h /content | tail -1
'''),
    (MD, r'''
### Install vLLM
Prefer the vLLM version pinned by PEAR (`/content/pear/scripts/install.sh server`); otherwise latest.
Qwen3.8 is a hybrid linear-attention model, so it needs a recent vLLM.
'''),
    (PY, r'''
!git clone -q --depth 1 https://github.com/mit-han-lab/pear /content/pear || true
!grep -n -i "vllm" /content/pear/scripts/install.sh | head
!pip -q install vllm   # or vllm==<version pinned above>
'''),
    (PY, r'''
# Option 1: NVFP4 (18 GB). Option 2: BF16 LIBERO_only quantized on load (needs ~60 GB disk, slow load).
MODEL = 'mit-han-lab/Qwen3.8-27B-PEAR-NVFP4'
EXTRA = ''
# MODEL = 'mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only'; EXTRA = '--quantization bitsandbytes'
MAX_LEN = 65536      # 256k will not fit next to the weights on 40 GB; low effort needs far less
import subprocess
srv = subprocess.Popen(f'vllm serve {MODEL} --served-model-name qwen3_8_27b --max-model-len {MAX_LEN} '
                       f'--enable-prefix-caching --enable-prompt-tokens-details --gpu-memory-utilization 0.92 '
                       f'--limit-mm-per-prompt \'{{"image": 128}}\' {EXTRA} > /content/vllm.log 2>&1', shell=True)
'''),
    (PY, r'''
import time, requests
for _ in range(180):
    try:
        if requests.get('http://localhost:8000/health').ok: print('server up'); break
    except Exception: pass
    time.sleep(10)
!tail -30 /content/vllm.log
'''),
    (MD, "### Throughput and prefix-cache check"),
    (PY, r'''
from openai import OpenAI
cli = OpenAI(base_url='http://localhost:8000/v1', api_key='EMPTY')
long_ctx = 'The robot moved the bowl. ' * 4000     # ~24k tokens of shared prefix
res = []
for i in range(3):
    t0 = time.time()
    r = cli.chat.completions.create(model='qwen3_8_27b', max_tokens=512, temperature=1.0,
        messages=[{'role': 'user', 'content': long_ctx + f'\nQuestion {i}: summarise in one line.'}])
    dt = time.time() - t0
    det = getattr(r.usage, 'prompt_tokens_details', None)
    res.append((r.usage.prompt_tokens, getattr(det, 'cached_tokens', None), r.usage.completion_tokens, dt))
    print(f'prompt={r.usage.prompt_tokens} cached={res[-1][1]} gen={r.usage.completion_tokens} {dt:.1f}s')
print('decode tok/s (cached run) ≈', res[-1][2] / res[-1][3])
'''),
    SETUP_LIBERO,
    (MD, r'''
### Real episodes at low effort
Set `--effort-key/--effort` and `--system-prompt-file` from Person B's findings.
'''),
    (PY, r'''
for cond in ['full_history', 'stage_compaction']:
    !cd {REPO} && python scripts/run_eval.py --condition {cond} --client openai --model qwen3_8_27b \
        --effort low --tasks 0 --inits 0-1 --context-limit {MAX_LEN} --fallback-budget {int(MAX_LEN*0.8)} \
        --max-new-tokens 8192 --libero-root /content/LIBERO --out {LOGS}/dev_{cond}.jsonl
'''),
    (PY, r'''
from stagecompact.schema import read_episodes
import glob
for e in read_episodes(glob.glob(f'{LOGS}/dev_*.jsonl')):
    print(e.condition, e.episode_id, e.outcome, len(e.rounds), 'peak', e.peak_context, 'gen', e.total_generated,
          'wall', round(e.wall_s), 's')
    for r in e.rounds[:3]: print('   ', r.t, r.prompt_tokens, r.completion_tokens, r.reprocessed_tokens, r.action_text[:120])
'''),
])

# ------------------------------------------------------------------------------------------------ D
D = nb([
    (MD, r'''
# Person D — Analysis, statistics, compute estimate  (CPU runtime)

Goal: the whole results section can be produced the moment logs arrive.
Deliverables (to `TEAM_PLAN.md` → "Findings"):
1. Report pipeline working on mock logs (Person A) — tables, paired comparisons, plots.
2. Context-limit diagnosis (progressing vs stuck): tune thresholds on synthetic stuck/progressing episodes,
   then on Person C's real dev episodes; write down the rule for the paper.
3. Power check: with 30 vs 40 episodes, which effects are detectable (McNemar).
4. Compute estimator: H100-hours (and Colab A100-hours) per condition from Person C's throughput numbers.
'''),
    SETUP_REPO,
    (PY, r'''
!cd {REPO} && pip -q install pytest && python -m pytest -q tests
'''),
    (MD, "## 1. Report on synthetic logs (no simulator needed — uses the fake env from the tests)"),
    (PY, r'''
import sys; sys.path.insert(0, f'{REPO}/tests')
from fake_env import FakeEnv, slow_controller
from stagecompact.clients import MockClient
from stagecompact.context_policy import FullHistory, DropReasoning, StageCompaction
from stagecompact.loop import LoopConfig, run_condition
import random
out = f'{LOGS}/synthetic.jsonl'; import os; os.path.exists(out) and os.remove(out)
eps = [(0, i, i) for i in range(30)]
for P in (FullHistory, DropReasoning, StageCompaction):
    def make_env(_t, cache={}):
        return cache.setdefault('e', FakeEnv())
    env = make_env(0)
    cli = MockClient(controller=lambda p, m, c: slow_controller(env, step_cm=random.choice([0.5, 1, 2]))(p, m, c),
                     reasoning_tokens_mean=3200, stuck_prob=0.03, judge=lambda i: env.sat[i], flip_prob=0.15)
    run_condition(make_env, cli, P(), 'SYS', eps, out, LoopConfig(context_limit=120_000, fallback_budget=96_000,
                  step_budget=10**6, shadow=True), verbose=False)
!cd {REPO} && python -m stagecompact.analysis.report {out} --out {LOGS}/synthetic_report
from IPython.display import Image; Image(f'{LOGS}/synthetic_report/context_vs_round.png')
'''),
    (MD, "## 2. Diagnosis thresholds"),
    (PY, r'''
from stagecompact.schema import read_episodes
from stagecompact.analysis.diagnose import diagnose_all, summarize
fh = [e for e in read_episodes(out) if e.condition == 'full_history']
for kw in [dict(), dict(window=4), dict(window=8, stall_frac=0.2)]:
    print(kw, summarize(diagnose_all(fh, **kw)))
for d in diagnose_all(fh)[:10]: print(d.episode_id, d.outcome, d.label, '|', d.reasons)
'''),
    (MD, "## 3. Power with 30–40 paired episodes"),
    (PY, r'''
from stagecompact.analysis.stats import min_lopsided_split, wilson
def need(d):
    k = min_lopsided_split(d)
    return f'{k}:{d - k}' if k >= 0 else 'impossible (even all-one-way is p>=0.05)'
for d in (4, 5, 6, 8, 10, 12, 15):
    print(f'{d:2d} discordant pairs -> need {need(d)} for p<0.05')
for n in (30, 40):
    p, lo, hi = wilson(round(0.532 * n), n); print(f'n={n}: 53.2% success has 95% CI [{lo:.1%}, {hi:.1%}]')
# PEAR LIBERO-Long: 33% of episodes hit the limit. If compaction rescued half of them with no losses:
for n in (30, 40):
    rescued = round(0.33 * n * 0.5); print(f'n={n}: ~{rescued} rescued, 0 lost -> need {need(rescued)}')
'''),
    (MD, "## 4. Compute estimator — fill in Person C's measured throughput"),
    (PY, r'''
def gpu_hours(n_eps, gen_tok_per_ep, decode_tok_s, prefill_tok_per_ep, prefill_tok_s, concurrency=1):
    return n_eps * (gen_tok_per_ep / decode_tok_s + prefill_tok_per_ep / prefill_tok_s) / 3600 / concurrency
# paper: xhigh episode ~100k generated on average (65k normal, 170k when it hits the limit)
DEC = 60      # decode tok/s per stream  <- Person C (H100 BF16 number from PEAR if available)
PRE = 8000    # prefill tok/s            <- Person C
for cond, gen, pre in [('full_history', 100e3, 60e3), ('drop_reasoning', 80e3, 40e3), ('stage_compaction', 85e3, 120e3)]:
    for n in (30, 40):
        print(f'{cond:17s} n={n}: {gpu_hours(n, gen, DEC, pre, PRE):5.1f} GPU-h at concurrency 1, '
              f'{gpu_hours(n, gen, DEC, pre, PRE, concurrency=4):5.1f} at 4')
'''),
])

for name, book in [("A_simulator_and_stage_oracle", A), ("B_prompt_format_and_tokens", B),
                   ("C_model_serving_and_dev_runs", C), ("D_analysis_and_compute", D)]:
    (HERE / f"{name}.ipynb").write_text(json.dumps(book, indent=1))
    print("wrote", name)
