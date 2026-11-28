#!/usr/bin/env bash
# Nebius AI Cloud (1x RTX PRO 6000 Preemptible) bootstrap & stage launcher.
# Assumes a 50 GB Nebius Shared Filesystem is mounted at EXP_ROOT (default: /mnt/exp).
# Run long stages inside `tmux` so SSH disconnects never kill active jobs.
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-/mnt/exp}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"

export LILICORR_EXP_ROOT="${EXP_ROOT}"
export LILICORR_LOCAL_WORK="${LILICORR_LOCAL_WORK:-/tmp/lilicorr_work}"
export LILICORR_LOCAL_LOGS="${LILICORR_LOCAL_LOGS:-/tmp/lilicorr_logs}"
export HF_HOME="${EXP_ROOT}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TQDM_DISABLE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1

mkdir -p \
  "${EXP_ROOT}"/{wheelhouse_cu128,hf_cache,data,traces,checkpoints,benchmarks,patches,audits,logs} \
  "${LILICORR_LOCAL_WORK}" \
  "${LILICORR_LOCAL_LOGS}"

if [[ -z "${HF_TOKEN:-}" && -f "${EXP_ROOT}/.hf_token" ]]; then
  export HF_TOKEN="$(tr -d '[:space:]' < "${EXP_ROOT}/.hf_token")"
fi

cd "${REPO_DIR}"

cmd="${1:-help}"
case "${cmd}" in
  bootstrap)
    echo "=== Bootstrapping cu128 wheelhouse on ${EXP_ROOT}/wheelhouse_cu128 ==="
    pip install -q uv
    REQ_LOCK="${EXP_ROOT}/requirements.lock"
    if [[ -z "$(ls -A "${EXP_ROOT}/wheelhouse_cu128" 2>/dev/null || true)" ]]; then
      if [[ ! -f "${REQ_LOCK}" ]]; then
        uv pip compile requirements.lock.in \
          --extra-index-url https://download.pytorch.org/whl/cu128 \
          -o "${REQ_LOCK}"
      fi
      uv pip download \
        --dest "${EXP_ROOT}/wheelhouse_cu128" \
        --extra-index-url https://download.pytorch.org/whl/cu128 \
        -r "${REQ_LOCK}"
    fi
    uv pip install --system --no-index \
      --find-links "${EXP_ROOT}/wheelhouse_cu128" \
      -r "${REQ_LOCK}"
    python3 -c "import torch; print('GPU:', torch.cuda.get_device_name(0)); print('Archs:', sorted(torch.cuda.get_arch_list()))"
    ;;

  gate0)
    echo "=== Running Gate 0 (G0.1-G0.5) on RTX PRO 6000 ==="
    for mode in env vllm taps vram resume; do
      echo "--- stage0_inspect.py --mode ${mode} ---"
      python3 src/stage0_inspect.py \
        --drive-root "${EXP_ROOT}" \
        --mode "${mode}" \
        --expected-sku "RTX PRO 6000"
    done
    ;;

  pilot)
    echo "=== Running Gate G3.1 200-prompt trace pilot ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${EXP_ROOT}/data/coding_prompts_100k.jsonl" \
      --max-prompts 200 \
      --max-num-seqs 256 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      --pilot
    ;;

  traces-5k|traces-25k|traces-71k)
    MAX_PROMPTS="${cmd#traces-}"
    MAX_PROMPTS="${MAX_PROMPTS/k/000}"
    [[ "${cmd}" == "traces-71k" ]] && MAX_PROMPTS=71024
    echo "=== Generating ${MAX_PROMPTS} Pure-AR traces (max_num_seqs=256, shard=1000, ${CUDAGRAPH_MODE}) ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${EXP_ROOT}/data/coding_prompts_100k.jsonl" \
      --max-prompts "${MAX_PROMPTS}" \
      --shard-size 1000 \
      --max-num-seqs 256 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}"
    ;;

  train-5k)
    echo "=== Gate 1: 5K x 1 ep training on RTX PRO 6000 (B=4, grad_accum=32, length-bucketed) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --max-prompts 5000 \
      --epochs 1 \
      --micro-batch-size 4 \
      --grad-accum 32 \
      --ckpt-every 50 \
      --resume
    ;;

  train-25k)
    echo "=== Gate 2: 25K x 2 ep training on RTX PRO 6000 (B=4, grad_accum=32, length-bucketed) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --max-prompts 25000 \
      --epochs 2 \
      --micro-batch-size 4 \
      --grad-accum 32 \
      --ckpt-every 50 \
      --resume
    ;;

  verify)
    echo "=== Gate G5.1: 30-prompt offline verification harness ==="
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${EXP_ROOT}/checkpoints/final_lilicorr_export" \
      --num-prompts 30
    ;;

  *)
    cat <<'EOF'
Usage: ./scripts/nebius_run.sh <command>

Commands:
  bootstrap    Build/restore cu128 wheelhouse on /mnt/exp/wheelhouse_cu128
  gate0        Run Stage 0 audit (env, vllm [PIECEWISE vs FULL_AND_PIECEWISE], taps, vram, resume)
  pilot        Run 200-prompt Gate G3.1 trace pilot
  traces-5k    Generate 5K Pure-AR traces (Gate 1)
  traces-25k   Generate 25K Pure-AR traces (Gate 2)
  traces-71k   Generate full 71K Pure-AR traces (Gate 3)
  train-5k     Train 5K x 1 ep on RTX PRO 6000 (Gate 1)
  train-25k    Train 25K x 2 ep on RTX PRO 6000 (Gate 2)
  verify       Run 30-prompt offline verification harness (Gate G5.1)

Environment overrides:
  EXP_ROOT=/mnt/exp  CUDAGRAPH_MODE=FULL_AND_PIECEWISE  REASONING_EFFORT=high
EOF
    ;;
esac
