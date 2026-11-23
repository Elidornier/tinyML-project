#!/bin/bash
# Quick check that a GPU node can run the stack. Pick the GPU type on the command line:
#   sbatch -p <partition> --gres=gpu:h200:1 cluster/orcd/check_node.sbatch
#SBATCH -J pear-check
#SBATCH -N 1
#SBATCH -c 8
#SBATCH --mem=64G
#SBATCH -t 00:30:00
#SBATCH -o logs/slurm/%x-%j.out

set -uo pipefail
source "$(dirname "$0")/env.sh" 2>/dev/null || source cluster/orcd/env.sh
nvidia-smi
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
echo "CUDA version reported by the driver:"; nvidia-smi | grep -o "CUDA Version: [0-9.]*"

eval "$SERVER_ACTIVATE" && python -c "import vllm, torch; print('vllm', vllm.__version__, 'torch', torch.__version__, torch.cuda.get_device_name())"
eval "$EVAL_ACTIVATE" && cd "$REPO" && python - <<'EOF'
import os, sys
sys.path.insert(0, os.environ["LIBERO_ROOT"])
from stagecompact.libero_env import setup_libero_config, LiberoLongEnv, EnvConfig
setup_libero_config(os.environ["LIBERO_ROOT"])
env = LiberoLongEnv(0, EnvConfig())
o = env.reset(0, 0)
print("LIBERO ok:", env.instruction, "| stages:", [s.text for s in env.stages()], "| images:", len(o.images))
EOF
