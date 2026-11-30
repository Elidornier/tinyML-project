# Shared settings for the ORCD jobs. Each person edits a copy, or the group uses one shared copy.
# Every job script sources this file. The defaults match what cluster/orcd/setup.sh makes.

export WORK_DIR=${WORK_DIR:-/home/$USER/orcd/pool/pear}
export REPO=${REPO:-$HOME/tinyML-project}                         # this project folder on ORCD
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}

# The environments PEAR's installer makes (uv virtualenvs): vLLM, and LIBERO + robosuite + our dependencies.
export SERVER_ACTIVATE=${SERVER_ACTIVATE:-"source $WORK_DIR/envs/server/bin/activate"}
export EVAL_ACTIVATE=${EVAL_ACTIVATE:-"source $WORK_DIR/envs/libero/bin/activate"}

export LIBERO_ROOT=${LIBERO_ROOT:-$WORK_DIR/src/LIBERO}   # PEAR's LIBERO checkout (holds libero/libero)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Default model. To develop on the NVFP4 checkpoint, use a B200/B300 node and point this there.
export MODEL_DIR=${MODEL_DIR:-$WORK_DIR/models/PEAR-LIBERO_only}
export DRAFT_DIR=${DRAFT_DIR:-$WORK_DIR/models/PEAR-DFlash2}

# vLLM flags PEAR serves Qwen3.8-27B with (MODEL_SERVER_ARGS in pear/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh):
# the qwen3 reasoning parser, and prefix-cache settings that keep the linear-attention (Mamba) layers' states at every
# block boundary, without which prefix-cache hits on this hybrid model can be lost. Used by serve_eval and probe.
export PEAR_SERVER_ARGS=${PEAR_SERVER_ARGS:-"--reasoning-parser qwen3 --prefix-cache-retention-interval None \
  --no-enable-extensible-kv-cache --no-mm-device-do-normalize --no-numa-bind"}
