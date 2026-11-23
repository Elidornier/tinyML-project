# Shared settings for the ORCD jobs. Each person edits a copy, or the group uses one shared copy.
# Every job script sources this file.

export WORK_DIR=${WORK_DIR:-/home/$USER/orcd/pool/pear}
export REPO=${REPO:-$HOME/tinyML-project}                         # this project folder on ORCD
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}

# Activate the environment that has vLLM. FILL IN after setup.sh, e.g.:
#   SERVER_ACTIVATE="source $WORK_DIR/envs/server/bin/activate"
export SERVER_ACTIVATE=${SERVER_ACTIVATE:-"echo 'set SERVER_ACTIVATE in cluster/orcd/env.sh'; false"}
# Activate the environment that has LIBERO and robosuite. FILL IN as well.
export EVAL_ACTIVATE=${EVAL_ACTIVATE:-"echo 'set EVAL_ACTIVATE in cluster/orcd/env.sh'; false"}

export LIBERO_ROOT=${LIBERO_ROOT:-$WORK_DIR/LIBERO}       # check where PEAR's installer put LIBERO
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Default model. To develop on the NVFP4 checkpoint, use a B200/B300 node and point this there.
export MODEL_DIR=${MODEL_DIR:-$WORK_DIR/models/PEAR-LIBERO_only}
export DRAFT_DIR=${DRAFT_DIR:-$WORK_DIR/models/PEAR-DFlash2}
