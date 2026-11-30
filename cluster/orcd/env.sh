# Shared settings for the ORCD jobs. Each person edits a copy, or the group uses one shared copy.
# Every job script sources this file. The defaults match what cluster/orcd/setup.sh makes.

export WORK_DIR=${WORK_DIR:-/home/$USER/orcd/pool/pear}
export REPO=${REPO:-$HOME/tinyML-project}                         # this project folder on ORCD
export HF_HOME=${HF_HOME:-$WORK_DIR/hf}

# The environments PEAR's installer makes (uv virtualenvs): vLLM, and LIBERO + robosuite + our dependencies.
# The server also gets PEAR's GPU-process variables, as PEAR's own launches do: CUDA_HOME and nvcc from the CUDA
# toolkit inside the server env (FlashInfer compiles its sampling kernel at the first start and fails without them),
# and JIT caches on the node's local disk (LOCAL_DIR), so concurrent jobs don't race on one shared cache.
export LOCAL_DIR=${LOCAL_DIR:-/tmp/$USER/pear_local}
# Those JIT kernels are built by the g++ on PATH (ORCD's gcc 12) but would load against the node's older
# /lib64/libstdc++.so.6 ("GLIBCXX_3.4.26 not found"). Put that g++'s own libstdc++ first on the library path.
_gxx_libstdcxx=$(g++ -print-file-name=libstdc++.so.6 2>/dev/null || true)
case "$_gxx_libstdcxx" in
  /*) export LD_LIBRARY_PATH=${_gxx_libstdcxx%/*}${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH} ;;
esac
unset _gxx_libstdcxx
export SERVER_ACTIVATE=${SERVER_ACTIVATE:-"source $WORK_DIR/envs/server/bin/activate && mkdir -p $LOCAL_DIR && \
source $WORK_DIR/pear/scripts/gpu_process_variables.sh $WORK_DIR/envs/server"}
export EVAL_ACTIVATE=${EVAL_ACTIVATE:-"source $WORK_DIR/envs/libero/bin/activate"}

export LIBERO_ROOT=${LIBERO_ROOT:-$WORK_DIR/src/LIBERO}   # PEAR's LIBERO checkout (holds libero/libero)
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export TORCH_FORCE_NO_WEIGHTS_ONLY_LOAD=1

# Default model. To develop on the NVFP4 checkpoint, use a B200/B300 node and point this there.
export MODEL_DIR=${MODEL_DIR:-$WORK_DIR/models/PEAR-LIBERO_only}
export DRAFT_DIR=${DRAFT_DIR:-$WORK_DIR/models/PEAR-DFlash2}

# vLLM flags from PEAR's MODEL_SERVER_ARGS (pear/examples/models/qwen3_8_27b_pear/qwen3_8_27b.sh) that plain
# `vllm serve` 0.28 accepts. Two of PEAR's, --prefix-cache-retention-interval None and --no-enable-extensible-kv-cache,
# belong to PEAR's own server launcher and make `vllm serve` exit, so they are left out; probe.sbatch measures whether
# prefix caching still hits on this hybrid model without them. Used by serve_eval and probe.
export PEAR_SERVER_ARGS=${PEAR_SERVER_ARGS:-"--reasoning-parser qwen3 --no-mm-device-do-normalize --no-numa-bind"}
