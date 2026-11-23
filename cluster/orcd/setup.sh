#!/bin/bash
# One-time setup on ORCD. Run it on a login node: bash cluster/orcd/setup.sh
# It puts everything under $WORK_DIR, which defaults to /home/$USER/orcd/pool/pear.
# Use your pool or scratch space; the BF16 weights need about 60 GB.
set -euo pipefail

WORK_DIR=${WORK_DIR:-/home/$USER/orcd/pool/pear}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}      # this project folder
mkdir -p "$WORK_DIR" && cd "$WORK_DIR"

# 1. PEAR's own installer pins vLLM, LIBERO and robosuite. It brings its own uv and micromamba.
[ -d pear ] || git clone --depth 1 https://github.com/mit-han-lab/pear
cd pear
export WORK_DIR
bash scripts/install.sh server        # vLLM model server
bash scripts/install.sh libero_run    # LIBERO + robosuite for the evaluation side
cd "$WORK_DIR"

# 2. Model weights. This is about 54 GB for BF16, so it takes a while.
#    Uncomment the NVFP4 line if you want to try it. It runs natively only on B200/B300,
#    and it is the final PEAR model, not the LIBERO-only one.
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}
python3 -m pip install --user -q -U huggingface_hub
huggingface-cli download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only --local-dir "$WORK_DIR/models/PEAR-LIBERO_only"
huggingface-cli download mit-han-lab/Qwen3.8-27B-PEAR-DFlash2      --local-dir "$WORK_DIR/models/PEAR-DFlash2"   # speculative-decoding draft
# huggingface-cli download mit-han-lab/Qwen3.8-27B-PEAR-NVFP4       --local-dir "$WORK_DIR/models/PEAR-NVFP4"

cat <<EOF

Done. Next:
 1. Find the Python environments PEAR's installer created (look in $WORK_DIR). Put the one with vLLM in
    SERVER_ENV and the one with LIBERO in EVAL_ENV in cluster/orcd/env.sh.
 2. Install our package's few dependencies into EVAL_ENV:  <eval python> -m pip install openai matplotlib h5py
 3. List the GPU partitions you can use:  sinfo -o "%P %G %l %a" | grep -i gpu
 4. sbatch cluster/orcd/check_node.sbatch    (driver / CUDA check; PEAR wants a CUDA 13 driver)
EOF
