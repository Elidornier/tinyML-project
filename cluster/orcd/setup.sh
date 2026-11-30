#!/bin/bash
# One-time setup on ORCD. Run it on a login node, inside tmux: bash cluster/orcd/setup.sh 2>&1 | tee setup.log
# It puts everything under $WORK_DIR, which defaults to /home/$USER/orcd/pool/pear. The BF16 weights need about 60 GB.
# Every step skips what is already there, so rerunning it after a failure is safe.
set -euo pipefail

WORK_DIR=${WORK_DIR:-/home/$USER/orcd/pool/pear}
REPO=${REPO:-$(cd "$(dirname "$0")/../.." && pwd)}      # this project folder
mkdir -p "$WORK_DIR" && cd "$WORK_DIR"
export WORK_DIR

# 1. PEAR's own installer pins vLLM, LIBERO and robosuite, and brings its own uv and micromamba.
#    Its targets used here need no GPU. (Its libero_run target does: it also builds the training environment,
#    downloads the base model and tests on a GPU, none of which we need.)
[ -d pear ] || git clone --depth 1 https://github.com/mit-han-lab/pear
bash pear/scripts/install.sh server   # $WORK_DIR/envs/server: vLLM
bash pear/scripts/install.sh libero   # $WORK_DIR/envs/libero: LIBERO (checkout in $WORK_DIR/src), robosuite, CPU torch

# 2. Our package's few dependencies, into the LIBERO environment (it is a uv environment without pip).
"$WORK_DIR/bin/uv" pip install --python "$WORK_DIR/envs/libero/bin/python" openai matplotlib h5py

# 3. Model weights, about 60 GB. hf comes with the server environment.
#    Uncomment the NVFP4 line if you want to try it. It runs natively only on B200/B300,
#    and it is the final PEAR model, not the LIBERO-only one.
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}
HF=$WORK_DIR/envs/server/bin/hf
"$HF" download mit-han-lab/Qwen3.8-27B-PEAR-LIBERO_only --local-dir "$WORK_DIR/models/PEAR-LIBERO_only"
"$HF" download mit-han-lab/Qwen3.8-27B-PEAR-DFlash2      --local-dir "$WORK_DIR/models/PEAR-DFlash2"   # speculative-decoding draft
# "$HF" download mit-han-lab/Qwen3.8-27B-PEAR-NVFP4       --local-dir "$WORK_DIR/models/PEAR-NVFP4"

cat <<EOF

Done. cluster/orcd/env.sh already points at what this made ($WORK_DIR/envs/{server,libero}, $WORK_DIR/src/LIBERO).
Next:
 1. ls $WORK_DIR/src     (LIBERO's checkout; if it is not called LIBERO, set LIBERO_ROOT in cluster/orcd/env.sh)
 2. List the GPU partitions you can use:  sinfo -o "%P %G %l %a" | grep -i gpu
 3. mkdir -p logs/slurm && sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/check_node.sbatch
    (driver / CUDA check; PEAR wants a CUDA 13 driver)
EOF
