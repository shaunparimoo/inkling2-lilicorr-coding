#!/usr/bin/env bash
# Nebius AI Cloud (1x RTX PRO 6000 Preemptible) bootstrap & stage launcher.
# Assumes persistent Nebius Shared Filesystem is mounted at EXP_ROOT (default: /mnt/exp).
# Enforces the standing exit-driven watcher protocol: every workload command cleans its
# pre-existing DONE_FLAG and writes `RC=<exit_code>` on EXIT so external watchers can
# stop the VM with zero idle burn.
set -euo pipefail

EXP_ROOT="${EXP_ROOT:-/mnt/exp}"
REPO_DIR="${REPO_DIR:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)}"
VENV_DIR="${VENV_DIR:-/home/ubuntu/venv}"
LOCAL_MODELOPT_DIR="${LOCAL_MODELOPT_DIR:-/home/ubuntu/Model-Optimizer}"
CUDAGRAPH_MODE="${CUDAGRAPH_MODE:-FULL_AND_PIECEWISE}"
REASONING_EFFORT="${REASONING_EFFORT:-high}"
VLLM_STARTUP_TIMEOUT="${VLLM_STARTUP_TIMEOUT:-600}"
TEACHER_MODE="${TEACHER_MODE:-vllm_inline}"

# Default PROMPTS_PATH: prefer stratified 90/10 mix if present, else fallback to coding_prompts_100k.jsonl
if [[ -z "${PROMPTS_PATH:-}" ]]; then
  if [[ -f "${EXP_ROOT}/data/coding_prompts_90_10.jsonl" ]]; then
    PROMPTS_PATH="${EXP_ROOT}/data/coding_prompts_90_10.jsonl"
  else
    PROMPTS_PATH="${EXP_ROOT}/data/coding_prompts_100k.jsonl"
  fi
fi

export LILICORR_EXP_ROOT="${EXP_ROOT}"
export LILICORR_LOCAL_WORK="${LILICORR_LOCAL_WORK:-/tmp/lilicorr_work}"
export LILICORR_LOCAL_LOGS="${LILICORR_LOCAL_LOGS:-/tmp/lilicorr_logs}"
export LILICORR_CACHE_ROOT="${LILICORR_CACHE_ROOT:-${HOME}/.cache/lilicorr_sm_120}"
export VLLM_CACHE_ROOT="${VLLM_CACHE_ROOT:-${LILICORR_CACHE_ROOT}/vllm}"
export TORCHINDUCTOR_CACHE_DIR="${TORCHINDUCTOR_CACHE_DIR:-${LILICORR_CACHE_ROOT}/inductor}"
export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-${LILICORR_CACHE_ROOT}/triton}"
export FLASHINFER_WORKSPACE_BASE="${FLASHINFER_WORKSPACE_BASE:-${LILICORR_CACHE_ROOT}/flashinfer}"
export HF_HOME="${EXP_ROOT}/hf_cache"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
export TQDM_DISABLE=1
export HF_HUB_DISABLE_PROGRESS_BARS=1
export PYTHONUNBUFFERED=1

cmd="${1:-help}"
if [[ $# -gt 0 ]]; then
  shift
fi

# Standing exit-driven watcher protocol: clean stale flag and write RC=<rc> on EXIT
if [[ -n "${DONE_FLAG:-}" || ( "${cmd}" != "help" && "${cmd}" != "-h" && "${cmd}" != "--help" ) ]]; then
  DONE_FLAG="${DONE_FLAG:-${EXP_ROOT}/logs/${cmd}.done}"
  mkdir -p "$(dirname "${DONE_FLAG}")"
  rm -f "${DONE_FLAG}"
  trap 'rc=$?; echo "RC=${rc}" > "${DONE_FLAG}"' EXIT
fi

if [[ "${cmd}" != "help" && "${cmd}" != "-h" && "${cmd}" != "--help" ]]; then
  mkdir -p \
    "${EXP_ROOT}"/{hf_cache,data,traces,checkpoints,benchmarks,patches,audits,logs} \
    "${LILICORR_LOCAL_WORK}" \
    "${LILICORR_LOCAL_LOGS}" \
    "${VLLM_CACHE_ROOT}" \
    "${TORCHINDUCTOR_CACHE_DIR}" \
    "${TRITON_CACHE_DIR}" \
    "${FLASHINFER_WORKSPACE_BASE}"
fi

if [[ -z "${HF_TOKEN:-}" && -f "${EXP_ROOT}/.hf_token" ]]; then
  export HF_TOKEN="$(tr -d '[:space:]' < "${EXP_ROOT}/.hf_token")"
fi

cd "${REPO_DIR}"

if [[ "${cmd}" != "bootstrap" && "${cmd}" != "help" && "${cmd}" != "-h" && "${cmd}" != "--help" && -f "${VENV_DIR}/bin/activate" ]]; then
  # shellcheck disable=SC1091
  source "${VENV_DIR}/bin/activate"
fi

case "${cmd}" in
  bootstrap)
    echo "=== Bootstrapping fast local-SSD venv at ${VENV_DIR} (never virtiofs /mnt/exp/venv) ==="
    if command -v dpkg >/dev/null 2>&1; then
      if ! dpkg -s python3.12-dev >/dev/null 2>&1; then
        echo "Installing python3.12-dev (required for Triton Python.h compilation)..."
        sudo apt-get update -qq && sudo apt-get install -y -qq python3.12-dev
      fi
    fi

    if ! command -v uv >/dev/null 2>&1; then
      pip install -q uv
    fi

    if [[ ! -d "${VENV_DIR}" ]]; then
      uv venv "${VENV_DIR}" --python python3.12
    fi
    # shellcheck disable=SC1091
    source "${VENV_DIR}/bin/activate"

    echo "=== Installing vLLM nightly (cu130) into ${VENV_DIR} ==="
    uv pip install --python "${VENV_DIR}/bin/python" \
      --prerelease=allow \
      --extra-index-url https://wheels.vllm.ai/nightly/cu130 \
      --extra-index-url https://wheels.vllm.ai/nightly \
      --index-strategy unsafe-best-match \
      "vllm>=0.34.0.dev0"

    echo "=== Installing transformers>=5.24.0 + experiment dependencies ==="
    uv pip install --python "${VENV_DIR}/bin/python" \
      "transformers>=5.24.0" \
      evalplus pyarrow datasets safetensors pyyaml huggingface_hub datasketch pytest accelerate sentencepiece protobuf tiktoken einops

    if [[ -d "${EXP_ROOT}/Model-Optimizer" ]]; then
      echo "=== Copying Model-Optimizer to fast local SSD ${LOCAL_MODELOPT_DIR} ==="
      if [[ ! -d "${LOCAL_MODELOPT_DIR}" ]]; then
        cp -a "${EXP_ROOT}/Model-Optimizer" "${LOCAL_MODELOPT_DIR}"
      fi
      uv pip install --python "${VENV_DIR}/bin/python" --no-build-isolation --no-deps -e "${LOCAL_MODELOPT_DIR}"
    else
      echo "WARNING: ${EXP_ROOT}/Model-Optimizer not found; skipping editable Model-Optimizer install."
    fi

    echo "=== Downloading precompiled FlashInfer kernels (vllm download-kernels) ==="
    vllm download-kernels

    python3 -c "import torch, vllm, transformers; print('GPU:', torch.cuda.get_device_name(0)); print('Archs:', sorted(torch.cuda.get_arch_list())); print('vLLM:', vllm.__version__, 'transformers:', transformers.__version__)"
    ;;

  gate0)
    echo "=== Running Gate 0 (G0.1-G0.5) on RTX PRO 6000 ==="
    MODELOPT_PATH="${LOCAL_MODELOPT_DIR}"
    [[ ! -d "${MODELOPT_PATH}" && -d "${EXP_ROOT}/Model-Optimizer" ]] && MODELOPT_PATH="${EXP_ROOT}/Model-Optimizer"
    for mode in env vllm taps vram resume; do
      echo "--- stage0_inspect.py --mode ${mode} ---"
      python3 src/stage0_inspect.py \
        --drive-root "${EXP_ROOT}" \
        --modelopt-dir "${MODELOPT_PATH}" \
        --vllm-startup-timeout "${VLLM_STARTUP_TIMEOUT}" \
        --mode "${mode}" \
        --expected-sku "RTX PRO 6000"
    done
    ;;

  mix-90-10)
    MIX_OUT="${EXP_ROOT}/data/coding_prompts_90_10.jsonl"
    if [[ -f "${MIX_OUT}" && $# -eq 0 ]]; then
      echo "=== Stratified 90/10 prompt mix already exists at ${MIX_OUT}; skipping ==="
    else
      echo "=== Building stratified 90% coding / 10% general (chat+math) prompt mix ==="
      python3 src/mix_general_prompts.py \
        --drive-root "${EXP_ROOT}" \
        "$@"
    fi
    ;;

  gate05)
    echo "=== Running Gate 0.5 Pre-flight (~20 min): 90/10 Mix + AR vs DSpark A/B + 500-Prompt Pilot + 10-Step Train Dry-Run ==="

    # 1. Ensure coding_prompts_90_10.jsonl exists
    MIX_OUT="${EXP_ROOT}/data/coding_prompts_90_10.jsonl"
    if [[ ! -f "${MIX_OUT}" ]]; then
      echo "--- [Gate 0.5 Step 1/4] Building 90/10 prompt mix ---"
      python3 src/mix_general_prompts.py --drive-root "${EXP_ROOT}"
    else
      echo "--- [Gate 0.5 Step 1/4] Found existing ${MIX_OUT} ---"
    fi
    PROMPTS_PATH="${MIX_OUT}"

    # 2. 200-prompt Pure-AR vs lossless DSpark speed A/B at high@12288, max_model_len=16384, max_num_batched_tokens=2048
    echo "--- [Gate 0.5 Step 2/4] 200-prompt Pure-AR vs lossless DSpark speed A/B ---"
    rm -rf \
      "${EXP_ROOT}/traces_gate05_ar" "${LILICORR_LOCAL_WORK}/traces_gate05_ar" \
      "${EXP_ROOT}/traces_gate05_dspark" "${LILICORR_LOCAL_WORK}/traces_gate05_dspark"

    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${PROMPTS_PATH}" \
      --max-prompts 200 \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --shard-size 256 \
      --temperature 1.0 \
      --top-p 0.95 \
      --kv-cache-dtype auto \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      --traces-subdir traces_gate05_ar \
      --diagnostics-path "${EXP_ROOT}/audits/gate05_ab_ar.json"

    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${PROMPTS_PATH}" \
      --max-prompts 200 \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --shard-size 256 \
      --temperature 1.0 \
      --top-p 0.95 \
      --kv-cache-dtype auto \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      --use-dspark \
      --traces-subdir traces_gate05_dspark \
      --diagnostics-path "${EXP_ROOT}/audits/gate05_ab_dspark.json"

    AB_WINNER="$(python3 - "${EXP_ROOT}/audits/gate05_ab_ar.json" "${EXP_ROOT}/audits/gate05_ab_dspark.json" "${EXP_ROOT}/audits/gate05_speed_ab.json" <<'PY'
import json, sys
from datetime import datetime, timezone
from pathlib import Path

ar_path, dsp_path, out_path = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
ar = json.loads(ar_path.read_text(encoding="utf-8"))
dsp = json.loads(dsp_path.read_text(encoding="utf-8"))
ar_tps = float(ar.get("net_tok_per_sec", 0.0))
dsp_tps = float(dsp.get("net_tok_per_sec", 0.0))
speedup = round(dsp_tps / ar_tps, 4) if ar_tps > 0 else 0.0
winner = "dspark" if dsp_tps > ar_tps else "pure_ar"
summary = {
    "gate": "Gate0.5_Speed_AB",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "prompts": 200,
    "config": {
        "reasoning_effort": "high",
        "max_tokens": 12288,
        "max_model_len": 16384,
        "max_num_batched_tokens": 2048,
        "max_num_seqs": 128,
        "kv_cache_dtype": "auto",
        "temperature": 1.0,
        "top_p": 0.95,
    },
    "pure_ar": {
        "net_tok_per_sec": ar_tps,
        "elapsed_s": ar.get("elapsed_s"),
        "total_gen_tokens": ar.get("total_gen_tokens"),
        "eos_rate": ar.get("eos_rate"),
    },
    "lossless_dspark": {
        "net_tok_per_sec": dsp_tps,
        "elapsed_s": dsp.get("elapsed_s"),
        "total_gen_tokens": dsp.get("total_gen_tokens"),
        "eos_rate": dsp.get("eos_rate"),
    },
    "speedup_dspark_vs_ar": speedup,
    "winner": winner,
}
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(f"[gate05] Speed A/B: Pure-AR={ar_tps:.1f} tok/s vs DSpark={dsp_tps:.1f} tok/s (speedup={speedup:.2f}x) -> winner={winner}", file=sys.stderr)
print(winner)
PY
)"
    WINNER_ARGS=()
    if [[ "${AB_WINNER}" == "dspark" ]]; then
      WINNER_ARGS+=(--use-dspark)
    fi
    # Clean up temporary 200-prompt A/B shards now that gate05_speed_ab.json is persisted
    rm -rf \
      "${EXP_ROOT}/traces_gate05_ar" "${LILICORR_LOCAL_WORK}/traces_gate05_ar" \
      "${EXP_ROOT}/traces_gate05_dspark" "${LILICORR_LOCAL_WORK}/traces_gate05_dspark"

    # 3. 500-prompt high@12288 diagnostic pilot (using winning engine) -> stage3_pilot_diagnostics.json
    echo "--- [Gate 0.5 Step 3/4] 500-prompt high@12288 diagnostic pilot (engine=${AB_WINNER}) ---"
    rm -rf "${EXP_ROOT}/traces_pilot" "${LILICORR_LOCAL_WORK}/traces_pilot"
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${PROMPTS_PATH}" \
      --max-prompts 500 \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --shard-size 256 \
      --temperature 1.0 \
      --top-p 0.95 \
      --kv-cache-dtype auto \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      --pilot \
      "${WINNER_ARGS[@]}"

    # 4. 10-step train_lilicorr.py dry-run (5 steps -> save -> resume 5 more steps) on the 500 pilot traces
    echo "--- [Gate 0.5 Step 4/4] 10-step train_lilicorr.py dry-run + mid-epoch --resume check ---"
    DRYRUN_ROOT="${LILICORR_LOCAL_WORK}/gate05_train_dryrun"
    rm -rf "${DRYRUN_ROOT}"
    mkdir -p "${DRYRUN_ROOT}/checkpoints" "${DRYRUN_ROOT}/audits" "${DRYRUN_ROOT}/work"

    PHASE1_LOG="${DRYRUN_ROOT}/phase1_step5.log"
    PHASE2_LOG="${DRYRUN_ROOT}/phase2_step10.log"

    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces_pilot" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 3 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --ckpt-every 5 \
      --dry-run-steps 5 \
      2>&1 | tee "${PHASE1_LOG}"

    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces_pilot" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 3 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --ckpt-every 5 \
      --dry-run-steps 10 \
      --resume \
      2>&1 | tee "${PHASE2_LOG}"

    python3 - "${DRYRUN_ROOT}" "${PHASE1_LOG}" "${PHASE2_LOG}" "${EXP_ROOT}/audits/gate05_train_dryrun.json" <<'PY'
import json, math, sys
from pathlib import Path
import torch

dryrun_root = Path(sys.argv[1])
p1_log = Path(sys.argv[2]).read_text(encoding="utf-8", errors="ignore")
p2_log = Path(sys.argv[3]).read_text(encoding="utf-8", errors="ignore")
out_path = Path(sys.argv[4])

def _extract_last_json(text: str) -> dict:
    # Find the last JSON object containing '"gate": "G4.2"' using raw_decode (handles nested dicts)
    decoder = json.JSONDecoder()
    search_end = len(text)
    while True:
        idx = text.rfind('"gate"', 0, search_end)
        if idx == -1:
            raise RuntimeError("Could not locate Gate G4.2 JSON report in train_lilicorr.py output.")
        start = text.rfind("{", 0, idx)
        if start == -1:
            raise RuntimeError("Malformed JSON around 'gate' in train_lilicorr.py output.")
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and obj.get("gate") == "G4.2":
                return obj
        except json.JSONDecodeError:
            pass
        search_end = idx

r1 = _extract_last_json(p1_log)
r2 = _extract_last_json(p2_log)

vram1 = float(r1.get("peak_vram_gb", 0.0))
vram2 = float(r2.get("peak_vram_gb", 0.0))
max_vram = max(vram1, vram2)
if max_vram >= 55.0:
    raise RuntimeError(f"Gate 0.5 FAILED: peak VRAM {max_vram:.2f} GiB >= 55.0 GiB limit")

for label, rep in (("phase1", r1), ("phase2", r2)):
    for key in ("first_5_avg_loss", "last_5_avg_loss"):
        val = float(rep.get(key, float("nan")))
        if not math.isfinite(val):
            raise RuntimeError(f"Gate 0.5 FAILED: non-finite {label}.{key}={val}")

ckpt_dir = dryrun_root / "checkpoints"
step_dirs = sorted(ckpt_dir.glob("step-*"))
states = {}
for sd in step_dirs:
    json_path = sd / "trainer_state.json"
    pt_path = sd / "trainer_state.pt"
    if json_path.exists():
        st = json.loads(json_path.read_text(encoding="utf-8"))
    elif pt_path.exists():
        st = torch.load(pt_path, map_location="cpu", weights_only=False)
    else:
        continue
    states[sd.name] = {
        "global_step": int(st.get("global_step", 0)),
        "samples_seen": int(st.get("samples_seen", 0)),
        "epoch": int(st.get("epoch", 0)),
        "batch_idx_in_epoch": int(st.get("batch_idx_in_epoch", 0)),
        "samples_seen_in_epoch": int(st.get("samples_seen_in_epoch", 0)),
    }

ordered = sorted(states.values(), key=lambda x: x["global_step"])
if len(ordered) < 2:
    raise RuntimeError(f"Gate 0.5 FAILED: expected >=2 checkpoints (step-00005 & step-00010), found {states}")

s5, s10 = ordered[0], ordered[-1]
if not (s10["global_step"] > s5["global_step"] and s10["samples_seen"] > s5["samples_seen"]):
    raise RuntimeError(f"Gate 0.5 FAILED: mid-epoch resume did not advance cleanly: step5={s5}, step10={s10}")

audit = {
    "gate": "Gate0.5_Train_DryRun",
    "phase1_report": r1,
    "phase2_report": r2,
    "checkpoint_states": states,
    "max_peak_vram_gb": round(max_vram, 2),
    "vram_under_55gb": max_vram < 55.0,
    "resume_samples_advanced": s10["samples_seen"] > s5["samples_seen"],
    "passed": True,
}
out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
PY
    rm -rf "${DRYRUN_ROOT}"
    echo "=== Gate 0.5 Pre-flight PASSED ==="
    ;;

  gate05-train)
    echo "=== Gate 0.5 Step 4/4: 10-step train_lilicorr.py dry-run + mid-epoch --resume check ==="
    DRYRUN_ROOT="${LILICORR_LOCAL_WORK}/gate05_train_dryrun"
    rm -rf "${DRYRUN_ROOT}"
    mkdir -p "${DRYRUN_ROOT}/checkpoints" "${DRYRUN_ROOT}/audits" "${DRYRUN_ROOT}/work"

    PHASE1_LOG="${DRYRUN_ROOT}/phase1_step5.log"
    PHASE2_LOG="${DRYRUN_ROOT}/phase2_step10.log"

    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces_pilot" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 3 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --ckpt-every 5 \
      --dry-run-steps 5 \
      2>&1 | tee "${PHASE1_LOG}"

    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces_pilot" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 3 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --ckpt-every 5 \
      --dry-run-steps 10 \
      --resume \
      2>&1 | tee "${PHASE2_LOG}"

    python3 - "${DRYRUN_ROOT}" "${PHASE1_LOG}" "${PHASE2_LOG}" "${EXP_ROOT}/audits/gate05_train_dryrun.json" <<'PY'
import json, math, sys
from pathlib import Path
import torch

dryrun_root = Path(sys.argv[1])
p1_log = Path(sys.argv[2]).read_text(encoding="utf-8", errors="ignore")
p2_log = Path(sys.argv[3]).read_text(encoding="utf-8", errors="ignore")
out_path = Path(sys.argv[4])

def _extract_last_json(text: str) -> dict:
    decoder = json.JSONDecoder()
    search_end = len(text)
    while True:
        idx = text.rfind('"gate"', 0, search_end)
        if idx == -1:
            raise RuntimeError("Could not locate Gate G4.2 JSON report in train_lilicorr.py output.")
        start = text.rfind("{", 0, idx)
        if start == -1:
            raise RuntimeError("Malformed JSON around 'gate' in train_lilicorr.py output.")
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and obj.get("gate") == "G4.2":
                return obj
        except json.JSONDecodeError:
            pass
        search_end = idx

r1 = _extract_last_json(p1_log)
r2 = _extract_last_json(p2_log)

vram1 = float(r1.get("peak_vram_gb", 0.0))
vram2 = float(r2.get("peak_vram_gb", 0.0))
max_vram = max(vram1, vram2)
if max_vram >= 55.0:
    raise RuntimeError(f"Gate 0.5 FAILED: peak VRAM {max_vram:.2f} GiB >= 55.0 GiB limit")

for label, rep in (("phase1", r1), ("phase2", r2)):
    for key in ("first_5_avg_loss", "last_5_avg_loss"):
        val = float(rep.get(key, float("nan")))
        if not math.isfinite(val):
            raise RuntimeError(f"Gate 0.5 FAILED: non-finite {label}.{key}={val}")

ckpt_dir = dryrun_root / "checkpoints"
step_dirs = sorted(ckpt_dir.glob("step-*"))
states = {}
for sd in step_dirs:
    json_path = sd / "trainer_state.json"
    pt_path = sd / "trainer_state.pt"
    if json_path.exists():
        st = json.loads(json_path.read_text(encoding="utf-8"))
    elif pt_path.exists():
        st = torch.load(pt_path, map_location="cpu", weights_only=False)
    else:
        continue
    states[sd.name] = {
        "global_step": int(st.get("global_step", 0)),
        "samples_seen": int(st.get("samples_seen", 0)),
        "epoch": int(st.get("epoch", 0)),
        "batch_idx_in_epoch": int(st.get("batch_idx_in_epoch", 0)),
        "samples_seen_in_epoch": int(st.get("samples_seen_in_epoch", 0)),
    }

ordered = sorted(states.values(), key=lambda x: x["global_step"])
if len(ordered) < 2:
    raise RuntimeError(f"Gate 0.5 FAILED: expected >=2 checkpoints (step-00005 & step-00010), found {states}")

s5, s10 = ordered[0], ordered[-1]
if not (s10["global_step"] > s5["global_step"] and s10["samples_seen"] > s5["samples_seen"]):
    raise RuntimeError(f"Gate 0.5 FAILED: mid-epoch resume did not advance cleanly: step5={s5}, step10={s10}")

audit = {
    "gate": "Gate0.5_Train_DryRun",
    "phase1_report": r1,
    "phase2_report": r2,
    "checkpoint_states": states,
    "max_peak_vram_gb": round(max_vram, 2),
    "vram_under_55gb": max_vram < 55.0,
    "resume_samples_advanced": s10["samples_seen"] > s5["samples_seen"],
    "passed": True,
}
out_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
print(json.dumps(audit, indent=2))
PY
    rm -rf "${DRYRUN_ROOT}"
    echo "=== Gate 0.5 Step 4/4 Train Dry-Run PASSED ==="
    ;;

  stage2-baselines)
    if [[ -n "${ARM:-}" ]]; then
      ARMS=("${ARM}")
    else
      ARMS=(run_a_ar run_b_dspark)
    fi
    echo "=== Stage 2: Locked Baselines (${ARMS[*]}, ${CUDAGRAPH_MODE}) ==="
    for idx in "${!ARMS[@]}"; do
      arm="${ARMS[${idx}]}"
      echo "--- Stage 2 arm $((idx + 1))/${#ARMS[@]}: ${arm} ---"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm "${arm}" \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --manage-server \
        "$@"
      if (( idx + 1 < ${#ARMS[@]} )) && command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${arm} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${arm} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    done
    ;;

  pilot)
    echo "=== Running Gate G3.1 500-prompt trace pilot (high@12288, ${CUDAGRAPH_MODE}) ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${PROMPTS_PATH}" \
      --max-prompts 500 \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --shard-size 256 \
      --temperature 1.0 \
      --top-p 0.95 \
      --kv-cache-dtype auto \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      --pilot \
      "$@"
    ;;

  traces-5k|traces-25k|traces-71k)
    MAX_PROMPTS="${cmd#traces-}"
    MAX_PROMPTS="${MAX_PROMPTS/k/000}"
    if [[ "${cmd}" == "traces-71k" ]]; then
      if [[ -f "${PROMPTS_PATH}" ]]; then
        MAX_PROMPTS="$(wc -l < "${PROMPTS_PATH}" | tr -d '[:space:]')"
      else
        MAX_PROMPTS=78916
      fi
    fi
    SHARD_SIZE="${SHARD_SIZE:-64}"
    USE_DSPARK="${USE_DSPARK:-1}"
    DSPARK_ARGS=()
    if [[ "${USE_DSPARK}" != "0" ]]; then
      DSPARK_ARGS+=(--use-dspark)
    fi
    echo "=== Generating ${MAX_PROMPTS} traces from ${PROMPTS_PATH} (high@12288, use_dspark=${USE_DSPARK}, max_num_seqs=128, max_num_batched_tokens=2048, shard=${SHARD_SIZE}, ${CUDAGRAPH_MODE}) ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${PROMPTS_PATH}" \
      --max-prompts "${MAX_PROMPTS}" \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --max-num-seqs 128 \
      --shard-size "${SHARD_SIZE}" \
      --temperature 1.0 \
      --top-p 0.95 \
      --kv-cache-dtype auto \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --reasoning-effort "${REASONING_EFFORT}" \
      "${DSPARK_ARGS[@]}" \
      "$@"
    ;;

  extract-5k)
    echo "=== Option C: Extracting 5K NVFP4 teacher hidden-state chunks (disk-capped <= 25 GB) ==="
    python3 src/extract_hidden_states.py \
      --drive-root "${EXP_ROOT}" \
      --traces-dir "${EXP_ROOT}/traces" \
      --output-dir "${LILICORR_LOCAL_WORK}/hidden_chunks_5k" \
      --max-prompts 5000 \
      --chunk-prompts 250 \
      --max-disk-gb 25.0 \
      "$@"
    ;;

  extract-25k)
    echo "=== Option C: Extracting 25K NVFP4 teacher hidden-state chunks (disk-capped <= 25 GB) ==="
    python3 src/extract_hidden_states.py \
      --drive-root "${EXP_ROOT}" \
      --traces-dir "${EXP_ROOT}/traces" \
      --output-dir "${LILICORR_LOCAL_WORK}/hidden_chunks_25k" \
      --max-prompts 25000 \
      --chunk-prompts 250 \
      --max-disk-gb 25.0 \
      "$@"
    ;;

  train-5k)
    echo "=== Gate 1: 5K x 3 ep LiLiCorr training on RTX PRO 6000 (teacher=${TEACHER_MODE}, max_seq_len=8192, anchors=512, GBS=64) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 5000 \
      --epochs 3 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --num-anchors 512 \
      --max-seq-len 8192 \
      --ckpt-every 50 \
      --resume \
      "$@"
    ;;

  gate2-train-ab)
    echo "=== Gate 2 Pre-flight 2-Min Training Speed A/B: Arm A (cb=64, dynamo=8) vs Arm B (cb=512, dynamo=64) ==="
    DRYRUN_ROOT="${LILICORR_LOCAL_WORK}/gate2_train_ab"
    rm -rf "${DRYRUN_ROOT}"
    mkdir -p "${DRYRUN_ROOT}/arm_a/checkpoints" "${DRYRUN_ROOT}/arm_a/audits" "${DRYRUN_ROOT}/arm_a/work"
    mkdir -p "${DRYRUN_ROOT}/arm_b/checkpoints" "${DRYRUN_ROOT}/arm_b/audits" "${DRYRUN_ROOT}/arm_b/work"

    AB_TRACES_DIR="${EXP_ROOT}/traces"
    if [[ ! -d "${AB_TRACES_DIR}" ]] || ! ls "${AB_TRACES_DIR}"/*.parquet >/dev/null 2>&1; then
      AB_TRACES_DIR="${EXP_ROOT}/traces_pilot"
    fi
    echo "--- Using traces from ${AB_TRACES_DIR} (80 micro-batches/arm: grad_accum=16 x dry_run_steps=5) ---"

    ARM_A_LOG="${DRYRUN_ROOT}/arm_a.log"
    ARM_B_LOG="${DRYRUN_ROOT}/arm_b.log"

    echo "--- [Gate 2 Train A/B Arm A] cb=64, dynamo_cache_limit=8 ---"
    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/arm_a/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}/arm_a" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${AB_TRACES_DIR}" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 1 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 16 \
      --lm-head-chunk-blocks 64 \
      --dynamo-cache-limit 8 \
      --ckpt-every 0 \
      --dry-run-steps 5 \
      "$@" \
      2>&1 | tee "${ARM_A_LOG}"

    echo "--- [Gate 2 Train A/B Arm B] cb=512, dynamo_cache_limit=64 ---"
    LILICORR_LOCAL_WORK="${DRYRUN_ROOT}/arm_b/work" python3 src/train_lilicorr.py \
      --drive-root "${DRYRUN_ROOT}/arm_b" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${AB_TRACES_DIR}" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 500 \
      --epochs 1 \
      --max-seq-len 8192 \
      --num-anchors 512 \
      --micro-batch-size 1 \
      --grad-accum 16 \
      --lm-head-chunk-blocks 512 \
      --dynamo-cache-limit 64 \
      --ckpt-every 0 \
      --dry-run-steps 5 \
      "$@" \
      2>&1 | tee "${ARM_B_LOG}"

    python3 - "${ARM_A_LOG}" "${ARM_B_LOG}" "${EXP_ROOT}/audits/gate2_train_speed_ab.json" <<'PY'
import json, math, re, sys
from datetime import datetime, timezone
from pathlib import Path

arm_a_text = Path(sys.argv[1]).read_text(encoding="utf-8", errors="ignore")
arm_b_text = Path(sys.argv[2]).read_text(encoding="utf-8", errors="ignore")
out_path = Path(sys.argv[3])

def _extract_last_g42(text: str) -> dict:
    decoder = json.JSONDecoder()
    search_end = len(text)
    while True:
        idx = text.rfind('"gate"', 0, search_end)
        if idx == -1:
            raise RuntimeError("Could not locate Gate G4.2 JSON report in train_lilicorr.py log.")
        start = text.rfind("{", 0, idx)
        if start == -1:
            raise RuntimeError("Malformed JSON around 'gate' in train_lilicorr.py log.")
        try:
            obj, _ = decoder.raw_decode(text, start)
            if isinstance(obj, dict) and obj.get("gate") == "G4.2":
                return obj
        except json.JSONDecodeError:
            pass
        search_end = idx

def _parse_step_tok_s(text: str) -> list[dict]:
    rows = []
    pattern = re.compile(
        r"step=(\d+)/\d+\s+loss=([0-9.eE+-]+).*?grad=([0-9.eE+-]+).*?tok/s=([0-9.]+)\s+vram=([0-9.]+)GB"
    )
    for m in pattern.finditer(text):
        rows.append(
            {
                "step": int(m.group(1)),
                "loss": float(m.group(2)),
                "grad_norm": float(m.group(3)),
                "tok_per_sec": float(m.group(4)),
                "vram_gb": float(m.group(5)),
            }
        )
    return rows

rep_a = _extract_last_g42(arm_a_text)
rep_b = _extract_last_g42(arm_b_text)
steps_a = _parse_step_tok_s(arm_a_text)
steps_b = _parse_step_tok_s(arm_b_text)

tps_a = steps_a[-1]["tok_per_sec"] if steps_a else 0.0
tps_b = steps_b[-1]["tok_per_sec"] if steps_b else 0.0
speedup = round(tps_b / tps_a, 4) if tps_a > 0 else 0.0

vram_a = float(rep_a.get("peak_vram_gb", 0.0))
vram_b = float(rep_b.get("peak_vram_gb", 0.0))
loss_a = float(rep_a.get("last_5_avg_loss", float("nan")))
loss_b = float(rep_b.get("last_5_avg_loss", float("nan")))
loss_abs_diff = abs(loss_b - loss_a)

recompile_a = arm_a_text.lower().count("recompile_limit")
recompile_b = arm_b_text.lower().count("recompile_limit")

checks = {
    "vram_b_under_70gb": vram_b < 70.0,
    "vram_a_under_70gb": vram_a < 70.0,
    "finite_losses": math.isfinite(loss_a) and math.isfinite(loss_b),
    "loss_parity_lt_1e3": math.isfinite(loss_abs_diff) and loss_abs_diff < 1e-3,
    "zero_recompile_limit_arm_b": recompile_b == 0,
}
passed = all(checks.values())

summary = {
    "gate": "Gate2_Train_Speed_AB",
    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
    "protocol": {
        "micro_batch_size": 1,
        "grad_accum": 16,
        "dry_run_steps": 5,
        "micro_batches_per_arm": 80,
    },
    "arm_a": {
        "lm_head_chunk_blocks": 64,
        "dynamo_cache_limit": 8,
        "tok_per_sec": tps_a,
        "peak_vram_gb": vram_a,
        "last_5_avg_loss": loss_a,
        "recompile_limit_warnings": recompile_a,
        "steps": steps_a,
    },
    "arm_b": {
        "lm_head_chunk_blocks": 512,
        "dynamo_cache_limit": 64,
        "tok_per_sec": tps_b,
        "peak_vram_gb": vram_b,
        "last_5_avg_loss": loss_b,
        "recompile_limit_warnings": recompile_b,
        "steps": steps_b,
    },
    "loss_abs_diff": round(loss_abs_diff, 8) if math.isfinite(loss_abs_diff) else None,
    "speedup_b_vs_a": speedup,
    "checks": checks,
    "passed": passed,
}
out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
print(json.dumps(summary, indent=2))
if not passed:
    raise RuntimeError(f"Gate 2 Train Speed A/B FAILED checks: {checks}")
PY
    rm -rf "${DRYRUN_ROOT}"
    echo "=== Gate 2 Pre-flight 2-Min Training Speed A/B PASSED ==="
    ;;

  reset-train-state)
    echo "=== Clearing local SSD training checkpoints at ${LILICORR_LOCAL_WORK}/checkpoints for fresh step-0 start ==="
    rm -rf "${LILICORR_LOCAL_WORK}/checkpoints"
    ;;

  train-25k)
    # Note: keeps --resume intact (never deletes local ckpts automatically).
    # For a fresh step-0 start (e.g. Gate 2a after Gate 1), run:
    #   ./scripts/nebius_run.sh reset-train-state
    echo "=== Gate 2: 25K x 4 ep LiLiCorr training on RTX PRO 6000 (teacher=${TEACHER_MODE}, max_seq_len=8192, anchors=512, cb=512, dynamo=64, GBS=64) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --max-prompts 25000 \
      --epochs 4 \
      --micro-batch-size 1 \
      --grad-accum 64 \
      --num-anchors 512 \
      --lm-head-chunk-blocks 512 \
      --dynamo-cache-limit 64 \
      --max-seq-len 8192 \
      --ckpt-every 100 \
      --resume \
      "$@"
    ;;

  train-25k-b200|train-71k-b200)
    B200_MAX_PROMPTS=25000
    if [[ "${cmd}" == "train-71k-b200" ]]; then
      B200_MAX_PROMPTS=79000
    fi
    echo "=== B200 Training Preset (${cmd}): max_prompts=${B200_MAX_PROMPTS} x 4 ep (B=2, GA=32, teacher seqs=2/toks=4096, async ckpt every 50) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --config configs/lilicorr_inkling2_mini.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --max-prompts "${B200_MAX_PROMPTS}" \
      --epochs 4 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 512 \
      --lm-head-chunk-blocks 512 \
      --dynamo-cache-limit 64 \
      --max-seq-len 8192 \
      --ckpt-every 50 \
      --resume \
      "$@"
    ;;

  option1a-showdown)
    SHOWDOWN_ROOT="${SHOWDOWN_ROOT:-${EXP_ROOT}/benchmarks/opt1a_b200}"
    STOCHASTIC_REPS="${STOCHASTIC_REPS:-1}"
    echo "=== Option 1A: Fast Single-SKU B200 Showdown (Run A AR vs Run B DSpark vs Run C LiLiCorr, c=1, k=7, reps=${STOCHASTIC_REPS}) ==="
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check
    mkdir -p "${SHOWDOWN_ROOT}"

    SHOWDOWN_ARMS=(run_a_ar run_b_dspark run_c_lilicorr)
    for idx in "${!SHOWDOWN_ARMS[@]}"; do
      arm="${SHOWDOWN_ARMS[${idx}]}"
      echo "--- Option 1A arm $((idx + 1))/3: ${arm} ---"
      EXTRA_ARM_ARGS=()
      if [[ "${arm}" == "run_c_lilicorr" ]]; then
        EXTRA_ARM_ARGS=(--draft-model "${EXP_ROOT}/checkpoints/final_lilicorr_export")
      fi
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm "${arm}" \
        --k 7 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime both \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps "${STOCHASTIC_REPS}" \
        --output-dir "${SHOWDOWN_ROOT}/${arm}" \
        --manage-server \
        "${EXTRA_ARM_ARGS[@]}" \
        "$@"
      if command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${arm} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${arm} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    done

    echo "--- Option 1A: Running compare_runs.py across A / B / C ---"
    python3 src/compare_runs.py \
      --drive-root "${EXP_ROOT}" \
      --run-a "${SHOWDOWN_ROOT}/run_a_ar" \
      --run-b "${SHOWDOWN_ROOT}/run_b_dspark" \
      --run-c "${SHOWDOWN_ROOT}/run_c_lilicorr" \
      --output-md "${SHOWDOWN_ROOT}/comparison_report.md"
    echo "=== Option 1A Showdown COMPLETE -> ${SHOWDOWN_ROOT} ==="
    ;;

  option1b-baselines)
    OPT1B_ROOT="${OPT1B_ROOT:-${EXP_ROOT}/benchmarks/opt1b_b200}"
    OPT1B_LCB_CAP="${OPT1B_LCB_CAP:-100}"
    OPT1B_STOCH_REPS="${OPT1B_STOCH_REPS:-3}"
    mkdir -p "${OPT1B_ROOT}/batched"
    echo "=== Option 1B Paper-Grade B200 Baselines (Run B DSpark k=7 + Run A AR: c=1 full suites + c=16/32 batched + EvalPlus) -> ${OPT1B_ROOT} ==="

    _check_vram_teardown() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    # Run B (Bundled DSpark k=7) first (~2h) for early end-to-end validation, then Run A (Pure AR, ~5h)
    for arm in run_b_dspark run_a_ar; do
      ARM_DIR="${OPT1B_ROOT}/${arm}"
      if [[ -f "${ARM_DIR}/summary.json" ]]; then
        echo "--- [Option 1B c=1] ${arm} already has summary.json; skipping ---"
      else
        echo "--- [Option 1B c=1] Running ${arm} (HE+ 164, MBPP+ 378, LCB ${OPT1B_LCB_CAP}, GSM8K 100; T=0.0 + ${OPT1B_STOCH_REPS}x T=1.0) ---"
        python3 src/benchmark_vllm.py \
          --drive-root "${EXP_ROOT}" \
          --arm "${arm}" \
          --k 7 \
          --concurrency 1 \
          --reasoning-effort "${REASONING_EFFORT}" \
          --max-tokens 12288 \
          --max-model-len 16384 \
          --max-num-batched-tokens 2048 \
          --gpu-memory-utilization 0.90 \
          --cudagraph-mode "${CUDAGRAPH_MODE}" \
          --suites "humaneval_plus,mbpp_plus,lcb_code_gen,ood_control" \
          --regime both \
          --suite-caps "lcb_code_gen=${OPT1B_LCB_CAP}" \
          --stochastic-reps "${OPT1B_STOCH_REPS}" \
          --output-dir "${ARM_DIR}" \
          --manage-server \
          "$@"
        _check_vram_teardown "${arm}_c1"
      fi

      for conc in 16 32; do
        BATCH_DIR="${OPT1B_ROOT}/batched/${arm}_c${conc}"
        if [[ -f "${BATCH_DIR}/summary.json" ]]; then
          echo "--- [Option 1B batched] ${arm} c=${conc} already has summary.json; skipping ---"
        else
          echo "--- [Option 1B batched] Running ${arm} c=${conc} (HE+ 164, T=0.0 + T=1.0) ---"
          python3 src/benchmark_vllm.py \
            --drive-root "${EXP_ROOT}" \
            --arm "${arm}" \
            --k 7 \
            --concurrency "${conc}" \
            --reasoning-effort "${REASONING_EFFORT}" \
            --max-tokens 12288 \
            --max-model-len 16384 \
            --max-num-batched-tokens 2048 \
            --gpu-memory-utilization 0.90 \
            --cudagraph-mode "${CUDAGRAPH_MODE}" \
            --suites "humaneval_plus" \
            --regime both \
            --stochastic-reps 1 \
            --output-dir "${BATCH_DIR}" \
            --manage-server \
            "$@"
          _check_vram_teardown "${arm}_c${conc}"
        fi
      done
    done

    echo "--- [Option 1B] Verifying token_accounting_ok <= 2% across all Run B suites ---"
    python3 - "${OPT1B_ROOT}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
failed = []
for rel in ("run_b_dspark", "batched/run_b_dspark_c16", "batched/run_b_dspark_c32"):
    p = root / rel / "summary.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for sk, sv in d.get("suites", {}).items():
        ok = bool(sv.get("token_accounting_ok", False))
        err = sv.get("token_accounting_rel_err")
        print(f"  [acct] {rel}/{sk}: ok={ok} rel_err={err} tau={sv['spec_decode']['tau']:.4f}")
        if not ok:
            failed.append((rel, sk, err))
if failed:
    raise SystemExit(f"ERROR: token_accounting_ok FAILED on {failed}")
PY

    echo "--- [Option 1B] Sanitizing & running official EvalPlus grading (Base + Plus) on full HE+ (164) & MBPP+ (378) greedy ---"
    for arm in run_b_dspark run_a_ar; do
      ARM_DIR="${OPT1B_ROOT}/${arm}"
      for ds_pair in "humaneval_plus:humaneval" "mbpp_plus:mbpp"; do
        suite_name="${ds_pair%%:*}"
        ep_ds="${ds_pair##*:}"
        raw_samples="${ARM_DIR}/${suite_name}_greedy_samples.jsonl"
        san_samples="${ARM_DIR}/${suite_name}_greedy_samples-sanitized.jsonl"
        eval_json="${ARM_DIR}/${suite_name}_greedy_samples-sanitized_eval_results.json"
        if [[ -f "${raw_samples}" ]]; then
          if [[ ! -f "${san_samples}" ]]; then
            evalplus.sanitize --samples "${raw_samples}" || true
          fi
          if [[ -f "${san_samples}" && ! -f "${eval_json}" ]]; then
            evalplus.evaluate --dataset "${ep_ds}" --samples "${san_samples}" --parallel 16 || true
          elif [[ ! -f "${san_samples}" && ! -f "${ARM_DIR}/${suite_name}_greedy_samples_eval_results.json" ]]; then
            evalplus.evaluate --dataset "${ep_ds}" --samples "${raw_samples}" --parallel 16 || true
          fi
        fi
      done
    done
    echo "=== Option 1B Baselines COMPLETE -> ${OPT1B_ROOT} ==="
    ;;

  option1b-runc)
    G1_79K_EXPORT="${G1_79K_EXPORT:-${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export}"
    OPT1B_ROOT="${OPT1B_ROOT:-${EXP_ROOT}/benchmarks/opt1b_b200}"
    OPT1B_LCB_CAP="${OPT1B_LCB_CAP:-100}"
    OPT1B_STOCH_REPS="${OPT1B_STOCH_REPS:-3}"
    KSWEEP_JSON="${KSWEEP_JSON:-${EXP_ROOT}/benchmarks/g1_79k_b200/k_sweep_summary.json}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${OPT1B_ROOT}/batched"

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    if [[ -z "${BEST_K_FIXED:-}" || -z "${BEST_K_GREEDY:-}" || -z "${BEST_K_STOCH:-}" ]]; then
      if [[ ! -f "${KSWEEP_JSON}" ]]; then
        echo "ERROR: Missing ${KSWEEP_JSON} and BEST_K_* not explicitly set." >&2
        exit 1
      fi
      read -r _kf _kg _ks <<< "$(python3 - "${KSWEEP_JSON}" <<'PY'
import json, sys
d = json.loads(open(sys.argv[1], encoding="utf-8").read())
print(d["best_k_fixed"], d["best_k_greedy"], d["best_k_stoch"])
PY
)"
      BEST_K_FIXED="${BEST_K_FIXED:-${_kf}}"
      BEST_K_GREEDY="${BEST_K_GREEDY:-${_kg}}"
      BEST_K_STOCH="${BEST_K_STOCH:-${_ks}}"
    fi

    echo "=== Option 1B Paper-Grade B200 Run C (79K G1-Fast: fixed k=${BEST_K_FIXED}, greedy k=${BEST_K_GREEDY}, stoch k=${BEST_K_STOCH}) -> ${OPT1B_ROOT} ==="

    _check_vram_teardown_runc() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    FIXED_DIR="${OPT1B_ROOT}/run_c_lilicorr_k${BEST_K_FIXED}"
    if [[ -f "${FIXED_DIR}/summary.json" ]]; then
      echo "--- [Option 1B Run C c=1 fixed k=${BEST_K_FIXED}] already has summary.json; skipping ---"
    else
      echo "--- [Option 1B Run C c=1 fixed k=${BEST_K_FIXED}] HE+ 164, MBPP+ 378, LCB ${OPT1B_LCB_CAP}, GSM8K 100; T=0.0 + ${OPT1B_STOCH_REPS}x T=1.0 ---"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_79K_EXPORT}" \
        --k "${BEST_K_FIXED}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,lcb_code_gen,ood_control" \
        --regime both \
        --suite-caps "lcb_code_gen=${OPT1B_LCB_CAP}" \
        --stochastic-reps "${OPT1B_STOCH_REPS}" \
        --output-dir "${FIXED_DIR}" \
        --manage-server \
        "$@"
      _check_vram_teardown_runc "run_c_fixed_k${BEST_K_FIXED}"
    fi

    if [[ "${BEST_K_GREEDY}" != "${BEST_K_FIXED}" ]]; then
      GREEDY_DIR="${OPT1B_ROOT}/run_c_lilicorr_greedy_k${BEST_K_GREEDY}"
      if [[ -f "${GREEDY_DIR}/summary.json" ]]; then
        echo "--- [Option 1B Run C greedy k=${BEST_K_GREEDY}] already has summary.json; skipping ---"
      else
        echo "--- [Option 1B Run C greedy k=${BEST_K_GREEDY}] HE+ 164, MBPP+ 378, LCB ${OPT1B_LCB_CAP}, GSM8K 100; T=0.0 ---"
        python3 src/benchmark_vllm.py \
          --drive-root "${EXP_ROOT}" \
          --arm run_c_lilicorr \
          --draft-model "${G1_79K_EXPORT}" \
          --k "${BEST_K_GREEDY}" \
          --concurrency 1 \
          --reasoning-effort "${REASONING_EFFORT}" \
          --max-tokens 12288 \
          --max-model-len 16384 \
          --max-num-batched-tokens 2048 \
          --gpu-memory-utilization 0.90 \
          --cudagraph-mode "${CUDAGRAPH_MODE}" \
          --suites "humaneval_plus,mbpp_plus,lcb_code_gen,ood_control" \
          --regime greedy \
          --suite-caps "lcb_code_gen=${OPT1B_LCB_CAP}" \
          --stochastic-reps 1 \
          --output-dir "${GREEDY_DIR}" \
          --manage-server \
          "$@"
        _check_vram_teardown_runc "run_c_greedy_k${BEST_K_GREEDY}"
      fi
    fi

    if [[ "${BEST_K_STOCH}" != "${BEST_K_FIXED}" ]]; then
      STOCH_DIR="${OPT1B_ROOT}/run_c_lilicorr_stochastic_k${BEST_K_STOCH}"
      if [[ -f "${STOCH_DIR}/summary.json" ]]; then
        echo "--- [Option 1B Run C stochastic k=${BEST_K_STOCH}] already has summary.json; skipping ---"
      else
        echo "--- [Option 1B Run C stochastic k=${BEST_K_STOCH}] HE+ 164, MBPP+ 378, LCB ${OPT1B_LCB_CAP}; ${OPT1B_STOCH_REPS}x T=1.0 ---"
        python3 src/benchmark_vllm.py \
          --drive-root "${EXP_ROOT}" \
          --arm run_c_lilicorr \
          --draft-model "${G1_79K_EXPORT}" \
          --k "${BEST_K_STOCH}" \
          --concurrency 1 \
          --reasoning-effort "${REASONING_EFFORT}" \
          --max-tokens 12288 \
          --max-model-len 16384 \
          --max-num-batched-tokens 2048 \
          --gpu-memory-utilization 0.90 \
          --cudagraph-mode "${CUDAGRAPH_MODE}" \
          --suites "humaneval_plus,mbpp_plus,lcb_code_gen" \
          --regime stochastic \
          --suite-caps "lcb_code_gen=${OPT1B_LCB_CAP}" \
          --stochastic-reps "${OPT1B_STOCH_REPS}" \
          --output-dir "${STOCH_DIR}" \
          --manage-server \
          "$@"
        _check_vram_teardown_runc "run_c_stoch_k${BEST_K_STOCH}"
      fi
    fi

    for conc in 16 32; do
      BATCH_DIR="${OPT1B_ROOT}/batched/run_c_lilicorr_k${BEST_K_FIXED}_c${conc}"
      if [[ -f "${BATCH_DIR}/summary.json" ]]; then
        echo "--- [Option 1B Run C batched c=${conc}] already has summary.json; skipping ---"
      else
        echo "--- [Option 1B Run C batched c=${conc}] HE+ 164, T=0.0 + T=1.0, k=${BEST_K_FIXED} ---"
        python3 src/benchmark_vllm.py \
          --drive-root "${EXP_ROOT}" \
          --arm run_c_lilicorr \
          --draft-model "${G1_79K_EXPORT}" \
          --k "${BEST_K_FIXED}" \
          --concurrency "${conc}" \
          --reasoning-effort "${REASONING_EFFORT}" \
          --max-tokens 12288 \
          --max-model-len 16384 \
          --max-num-batched-tokens 2048 \
          --gpu-memory-utilization 0.90 \
          --cudagraph-mode "${CUDAGRAPH_MODE}" \
          --suites "humaneval_plus" \
          --regime both \
          --stochastic-reps 1 \
          --output-dir "${BATCH_DIR}" \
          --manage-server \
          "$@"
        _check_vram_teardown_runc "run_c_k${BEST_K_FIXED}_c${conc}"
      fi
    done

    echo "--- [Option 1B Run C] Verifying token_accounting_ok <= 2% across all Run C summaries ---"
    python3 - "${OPT1B_ROOT}" "${BEST_K_FIXED}" "${BEST_K_GREEDY}" "${BEST_K_STOCH}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
kf, kg, ks = sys.argv[2], sys.argv[3], sys.argv[4]
rels = [
    f"run_c_lilicorr_k{kf}",
    f"batched/run_c_lilicorr_k{kf}_c16",
    f"batched/run_c_lilicorr_k{kf}_c32",
]
if kg != kf:
    rels.append(f"run_c_lilicorr_greedy_k{kg}")
if ks != kf:
    rels.append(f"run_c_lilicorr_stochastic_k{ks}")
failed = []
for rel in rels:
    p = root / rel / "summary.json"
    d = json.loads(p.read_text(encoding="utf-8"))
    for sk, sv in d.get("suites", {}).items():
        ok = bool(sv.get("token_accounting_ok", False))
        err = sv.get("token_accounting_rel_err")
        print(f"  [acct] {rel}/{sk}: ok={ok} rel_err={err} tau={sv['spec_decode']['tau']:.4f}")
        if not ok:
            failed.append((rel, sk, err))
if failed:
    raise SystemExit(f"ERROR: token_accounting_ok FAILED on {failed}")
PY

    echo "--- [Option 1B Run C] Sanitizing & running official EvalPlus grading (Base + Plus) ---"
    EVAL_DIRS=("${FIXED_DIR}")
    if [[ "${BEST_K_GREEDY}" != "${BEST_K_FIXED}" ]]; then
      EVAL_DIRS+=("${OPT1B_ROOT}/run_c_lilicorr_greedy_k${BEST_K_GREEDY}")
    fi
    for ARM_DIR in "${EVAL_DIRS[@]}"; do
      for ds_pair in "humaneval_plus:humaneval" "mbpp_plus:mbpp"; do
        suite_name="${ds_pair%%:*}"
        ep_ds="${ds_pair##*:}"
        raw_samples="${ARM_DIR}/${suite_name}_greedy_samples.jsonl"
        san_samples="${ARM_DIR}/${suite_name}_greedy_samples-sanitized.jsonl"
        eval_json="${ARM_DIR}/${suite_name}_greedy_samples-sanitized_eval_results.json"
        if [[ -f "${raw_samples}" ]]; then
          if [[ ! -f "${san_samples}" ]]; then
            evalplus.sanitize --samples "${raw_samples}" || true
          fi
          if [[ -f "${san_samples}" && ! -f "${eval_json}" ]]; then
            evalplus.evaluate --dataset "${ep_ds}" --samples "${san_samples}" --parallel 16 || true
          elif [[ ! -f "${san_samples}" && ! -f "${ARM_DIR}/${suite_name}_greedy_samples_eval_results.json" ]]; then
            evalplus.evaluate --dataset "${ep_ds}" --samples "${raw_samples}" --parallel 16 || true
          fi
        fi
      done
    done

    if [[ -f "${OPT1B_ROOT}/run_a_ar/summary.json" && -f "${OPT1B_ROOT}/run_b_dspark/summary.json" ]]; then
      echo "--- [Option 1B Run C] Running compare_runs.py across A / B / C (fixed k=${BEST_K_FIXED}) ---"
      python3 src/compare_runs.py \
        --drive-root "${EXP_ROOT}" \
        --run-a "${OPT1B_ROOT}/run_a_ar" \
        --run-b "${OPT1B_ROOT}/run_b_dspark" \
        --run-c "${FIXED_DIR}" \
        --output-md "${OPT1B_ROOT}/comparison_report_fixed_k${BEST_K_FIXED}.md" || true
    fi
    echo "=== Option 1B Run C COMPLETE -> ${OPT1B_ROOT} (fixed=${BEST_K_FIXED}, greedy=${BEST_K_GREEDY}, stoch=${BEST_K_STOCH}) ==="
    ;;

  long-context-probe)
    G1_79K_EXPORT="${G1_79K_EXPORT:-${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export}"
    LC_ROOT="${LC_ROOT:-${EXP_ROOT}/benchmarks/long_context_256k_b200}"
    LC_MAX_TOKENS="${LC_MAX_TOKENS:-4096}"
    LC_MAX_MODEL_LEN="${LC_MAX_MODEL_LEN:-262144}"
    LC_MAX_BATCHED_TOKS="${LC_MAX_BATCHED_TOKS:-8192}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${LC_ROOT}"

    if [[ ! -f "${EXP_ROOT}/data/long_context_256k.jsonl" ]]; then
      echo "ERROR: Missing ${EXP_ROOT}/data/long_context_256k.jsonl" >&2
      exit 1
    fi
    if [[ ! -f "${G1_79K_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing 79K export at ${G1_79K_EXPORT}" >&2
      exit 1
    fi

    # Ensure draft config max_position_embeddings >= LC_MAX_MODEL_LEN in a local staging symlink dir (never mutates source export)
    LC_DRAFT_STAGE="${LILICORR_LOCAL_WORK}/lc_draft_export_256k"
    rm -rf "${LC_DRAFT_STAGE}"
    mkdir -p "${LC_DRAFT_STAGE}"
    ln -sf "$(realpath "${G1_79K_EXPORT}/model.safetensors")" "${LC_DRAFT_STAGE}/model.safetensors"
    python3 - "${G1_79K_EXPORT}/config.json" "${LC_DRAFT_STAGE}/config.json" "${LC_MAX_MODEL_LEN}" <<'PY'
import json, sys
cfg = json.loads(open(sys.argv[1], encoding="utf-8").read())
target_len = max(int(sys.argv[3]), 1048576)
if int(cfg.get("max_position_embeddings", 0)) < target_len:
    cfg["max_position_embeddings"] = target_len
open(sys.argv[2], "w", encoding="utf-8").write(json.dumps(cfg, indent=2))
print(f"[long-context-probe] Staged draft config with max_position_embeddings={cfg['max_position_embeddings']}")
PY

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    _check_vram_teardown_lc() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    echo "=== Long-Context 256K Probe (32K/64K/128K/230K, max_model_len=${LC_MAX_MODEL_LEN}, max_tokens=${LC_MAX_TOKENS}) -> ${LC_ROOT} ==="

    # Run B (DSpark k=7), Run C (k=11 T=0/1), Run C (k=7 T=1), Run A (AR T=0/1)
    LC_SPECS=(
      "run_b_dspark:7:both:run_b_dspark"
      "run_c_lilicorr:11:both:run_c_lilicorr_k11"
      "run_c_lilicorr:7:stochastic:run_c_lilicorr_stoch_k7"
      "run_a_ar:7:both:run_a_ar"
    )
    for spec in "${LC_SPECS[@]}"; do
      IFS=':' read -r arm kval reg outname <<< "${spec}"
      OUT_DIR="${LC_ROOT}/${outname}"
      if [[ -f "${OUT_DIR}/summary.json" ]]; then
        echo "--- [LC-256K] ${outname} already has summary.json; skipping ---"
        continue
      fi
      echo "--- [LC-256K] Running ${outname} (arm=${arm}, k=${kval}, regime=${reg}) ---"
      EXTRA_ARGS=()
      if [[ "${arm}" == "run_c_lilicorr" ]]; then
        EXTRA_ARGS=(--draft-model "${LC_DRAFT_STAGE}")
      fi
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm "${arm}" \
        --k "${kval}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens "${LC_MAX_TOKENS}" \
        --max-model-len "${LC_MAX_MODEL_LEN}" \
        --max-num-batched-tokens "${LC_MAX_BATCHED_TOKS}" \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "long_context_256k" \
        --regime "${reg}" \
        --stochastic-reps 1 \
        --warmup-prompts 4 \
        --output-dir "${OUT_DIR}" \
        --manage-server \
        "${EXTRA_ARGS[@]}" \
        "$@"
      _check_vram_teardown_lc "${outname}"
    done

    echo "--- [LC-256K] Verifying token_accounting_ok <= 2% across speculative arms ---"
    python3 - "${LC_ROOT}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
failed = []
for rel in ("run_b_dspark", "run_c_lilicorr_k11", "run_c_lilicorr_stoch_k7"):
    d = json.loads((root / rel / "summary.json").read_text(encoding="utf-8"))
    for sk, sv in d.get("suites", {}).items():
        ok = bool(sv.get("token_accounting_ok", False))
        err = sv.get("token_accounting_rel_err")
        print(f"  [lc-acct] {rel}/{sk}: ok={ok} rel_err={err} tau={sv['spec_decode']['tau']:.4f} tps={sv['performance']['decode_tps_agg']:.1f}")
        if not ok:
            failed.append((rel, sk, err))
if failed:
    raise SystemExit(f"ERROR: Long-context token_accounting_ok FAILED on {failed}")
PY
    echo "=== Long-Context 256K Probe COMPLETE -> ${LC_ROOT} ==="
    ;;

  g1-gate40-dryrun)
    echo "=== Option G1 Pre-Flight: PyTorch Tests + Gate G4.0 Bit-Exact Parity + G4.2 10-Step Dry-Run + vLLM k=15 Smoke ==="
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check
    pytest -q tests/test_g1_dspark_graft.py tests/test_prelaunch_fixes.py tests/test_stage4a_recipe.py tests/test_data_and_metrics.py

    echo "--- [G1 Step 1/3] Gate G4.0: DSpark-3L Graft Bit-Exact Parity vs vLLM Native Kernels ---"
    python3 scripts/verify_g40_dspark_graft.py \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --mtp-path auto \
      --hf-cache "${EXP_ROOT}/hf_cache" \
      --output "${EXP_ROOT}/audits/gate_g40_dspark_graft.json"

    echo "--- [G1 Step 2/3] Updated Gate G4.2: 10-Step Train (5p1 frozen + 5p2 joint) + BF16 Export ---"
    G1_DRY="${LILICORR_LOCAL_WORK}/g1_dryrun"
    rm -rf "${G1_DRY}"
    mkdir -p "${G1_DRY}/work"
    LILICORR_LOCAL_WORK="${G1_DRY}/work" python3 src/train_lilicorr.py \
      --drive-root "${G1_DRY}" \
      --ckpt-subdir checkpoints_p1 \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --init-dspark-mtp auto \
      --freeze-backbone \
      --backbone-lr 0.0 \
      --lilicorr-lr 4.0e-4 \
      --max-prompts 1000 \
      --epochs 1 \
      --micro-batch-size 2 \
      --grad-accum 8 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --max-seq-len 8192 \
      --ckpt-every 5 \
      --dry-run-steps 5

    LILICORR_LOCAL_WORK="${G1_DRY}/work" python3 src/train_lilicorr.py \
      --drive-root "${G1_DRY}" \
      --ckpt-subdir checkpoints_p2 \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --init-from "${G1_DRY}/checkpoints_p1/final_lilicorr_dspark3l_b16_export" \
      --backbone-lr 7.5e-5 \
      --lilicorr-lr 2.5e-4 \
      --max-prompts 1000 \
      --epochs 1 \
      --micro-batch-size 2 \
      --grad-accum 8 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --max-seq-len 8192 \
      --ckpt-every 5 \
      --dry-run-steps 5

    echo "--- [G1 Step 3/3] Live vLLM Load & k=15 Serving Smoke on Exported DSpark-3L + LiLiCorr ---"
    python3 src/benchmark_vllm.py \
      --drive-root "${EXP_ROOT}" \
      --arm run_c_lilicorr \
      --draft-model "${G1_DRY}/checkpoints_p2/final_lilicorr_dspark3l_b16_export" \
      --k 15 \
      --concurrency 1 \
      --reasoning-effort high \
      --max-tokens 1024 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --gpu-memory-utilization 0.90 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --suites humaneval_plus \
      --regime greedy \
      --suite-caps humaneval_plus=2 \
      --warmup-prompts 2 \
      --output-dir "${G1_DRY}/vllm_k15_smoke" \
      --manage-server

    cp "${G1_DRY}/vllm_k15_smoke/summary.json" "${EXP_ROOT}/audits/gate_g42_g1_vllm_k15_smoke.json"
    rm -rf "${G1_DRY}"
    echo "=== Option G1 Pre-Flight (G4.0 + G4.2 + vLLM k=15 Smoke) PASSED ==="
    ;;

  g1-train)
    echo "=== Option G1 Training on B200: Phase 1 (180 steps frozen head warmup) + Phase 2 (25K x 3 ep joint fine-tune) ==="
    G1_P1_EXPORT="${EXP_ROOT}/checkpoints_g1_p1/final_lilicorr_dspark3l_b16_export"
    G1_P2_EXPORT="${EXP_ROOT}/checkpoints_g1_p2/final_lilicorr_dspark3l_b16_export"
    if [[ ! -f "${G1_P1_EXPORT}/model.safetensors" ]]; then
      echo "--- [G1 Phase 1/2] Frozen DSpark-3L Backbone Head Warmup (180 steps, lilicorr_lr=4e-4) ---"
      python3 src/train_lilicorr.py \
        --drive-root "${EXP_ROOT}" \
        --ckpt-subdir checkpoints_g1_p1 \
        --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
        --traces-dir "${EXP_ROOT}/traces" \
        --teacher-mode "${TEACHER_MODE}" \
        --teacher-max-num-seqs 2 \
        --teacher-max-num-batched-tokens 4096 \
        --init-dspark-mtp auto \
        --freeze-backbone \
        --backbone-lr 0.0 \
        --lilicorr-lr 4.0e-4 \
        --max-prompts 25000 \
        --epochs 2 \
        --max-steps 180 \
        --micro-batch-size 2 \
        --grad-accum 32 \
        --num-anchors 256 \
        --lm-head-chunk-blocks 256 \
        --dynamo-cache-limit 64 \
        --max-seq-len 8192 \
        --ckpt-every 60 \
        --resume
    else
      echo "--- [G1 Phase 1/2] Found existing ${G1_P1_EXPORT}; skipping Phase 1 ---"
    fi

    echo "--- [G1 Phase 2/2] Joint Fine-Tune (25K x 3 ep, backbone_lr=7.5e-5, lilicorr_lr=2.5e-4, decay=6.5) ---"
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir checkpoints_g1_p2 \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --init-from "${G1_P1_EXPORT}" \
      --backbone-lr 7.5e-5 \
      --lilicorr-lr 2.5e-4 \
      --max-prompts 25000 \
      --epochs 3 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len 8192 \
      --ckpt-every 50 \
      --resume
    echo "=== Option G1 Training COMPLETE -> ${G1_P2_EXPORT} ==="
    ;;

  g1-eval-full)
    G1_EXPORT="${EXP_ROOT}/checkpoints_g1_p2/final_lilicorr_dspark3l_b16_export"
    G1_BENCH="${EXP_ROOT}/benchmarks/g1_b200"
    mkdir -p "${G1_BENCH}"
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    echo "--- [G1 Eval 1/4] Gate G5.1 Offline Verify (30 prompts, k in {7, 11, 15}) ---"
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${G1_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/g1_g51_offline_verify.json"

    echo "--- [G1 Eval 2/4] Fast k-Sweep Probe (k in {7, 9, 11, 13, 15} on HumanEval+[:30], T=0.0 + T=1.0) ---"
    for k in 7 9 11 13 15; do
      echo ">>> Probe k=${k} <<<"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_EXPORT}" \
        --k "${k}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites humaneval_plus \
        --regime both \
        --suite-caps humaneval_plus=30 \
        --stochastic-reps 1 \
        --output-dir "${G1_BENCH}/probe_k${k}" \
        --manage-server
      if command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-probe(k=${k}) VRAM: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: VRAM teardown failed after probe k=${k} (${vram_mib} MiB)" >&2
          exit 1
        fi
      fi
    done

    BEST_K="$(python3 - "${G1_BENCH}" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
best_k, best_score = 11, -1.0
table = {}
for k in (7, 9, 11, 13, 15):
    s = json.loads((root / f"probe_k{k}" / "summary.json").read_text())["suites"]
    tg = s["humaneval_plus_greedy"]["performance"]["decode_tps_agg"]
    ts = s["humaneval_plus_stochastic"]["performance"]["decode_tps_agg"]
    tau_g = s["humaneval_plus_greedy"]["spec_decode"]["tau"]
    tau_s = s["humaneval_plus_stochastic"]["spec_decode"]["tau"]
    score = math.sqrt(max(tg, 1e-6) * max(ts, 1e-6))
    table[str(k)] = {"greedy_tps": round(tg, 2), "stoch_tps": round(ts, 2), "greedy_tau": round(tau_g, 4), "stoch_tau": round(tau_s, 4), "geom_tps": round(score, 2)}
    if score > best_score:
        best_score, best_k = score, k
(root / "k_sweep_summary.json").write_text(json.dumps({"best_k": best_k, "results": table}, indent=2))
print(f"[g1-eval] k-sweep summary: {json.dumps(table)} -> BEST_K={best_k}", file=sys.stderr)
print(best_k)
PY
)"
    echo "--- [G1 Eval 3/4] Locked Single-SKU B200 Showdown at k*=${BEST_K} (HE+, MBPP+[:100], GSM8K[:50]) ---"
    python3 src/benchmark_vllm.py \
      --drive-root "${EXP_ROOT}" \
      --arm run_c_lilicorr \
      --draft-model "${G1_EXPORT}" \
      --k "${BEST_K}" \
      --concurrency 1 \
      --reasoning-effort "${REASONING_EFFORT}" \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --gpu-memory-utilization 0.90 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --suites "humaneval_plus,mbpp_plus,ood_control" \
      --regime both \
      --suite-caps "mbpp_plus=100,ood_control=50" \
      --stochastic-reps 1 \
      --output-dir "${G1_BENCH}/run_c_g1_k${BEST_K}" \
      --manage-server

    echo "--- [G1 Eval 4/4] Compare G1 (k*=${BEST_K}) vs Archived B200 Run A & Run B + EvalPlus pass@1 ---"
    python3 src/compare_runs.py \
      --drive-root "${EXP_ROOT}" \
      --run-a "${EXP_ROOT}/benchmarks/opt1a_b200/run_a_ar" \
      --run-b "${EXP_ROOT}/benchmarks/opt1a_b200/run_b_dspark" \
      --run-c "${G1_BENCH}/run_c_g1_k${BEST_K}" \
      --output-md "${G1_BENCH}/comparison_report.md"

    # Run EvalPlus pass@1 on greedy HE+ and MBPP+ across A, B, and C G1 (CPU, ~30-60s)
    for arm_dir in "${EXP_ROOT}/benchmarks/opt1a_b200/run_a_ar" "${EXP_ROOT}/benchmarks/opt1a_b200/run_b_dspark" "${G1_BENCH}/run_c_g1_k${BEST_K}"; do
      if [[ -f "${arm_dir}/humaneval_plus_greedy_samples.jsonl" && ! -f "${arm_dir}/humaneval_plus_greedy_samples_eval_results.json" ]]; then
        evalplus.evaluate --dataset humaneval --samples "${arm_dir}/humaneval_plus_greedy_samples.jsonl" --parallel 16 || true
      fi
      if [[ -f "${arm_dir}/mbpp_plus_greedy_samples.jsonl" && ! -f "${arm_dir}/mbpp_plus_greedy_samples_eval_results.json" ]]; then
        evalplus.evaluate --dataset mbpp --samples "${arm_dir}/mbpp_plus_greedy_samples.jsonl" --parallel 16 || true
      fi
    done
    echo "=== Option G1 Full Evaluation COMPLETE -> ${G1_BENCH} (k*=${BEST_K}) ==="
    ;;

  g1-eval-fast)
    G1_EXPORT="${EXP_ROOT}/checkpoints_g1_p2/final_lilicorr_dspark3l_b16_export"
    G1_FAST_BENCH="${EXP_ROOT}/benchmarks/g1_b200_fast"
    mkdir -p "${G1_FAST_BENCH}"
    export LILICORR_FAST_SERVING=1
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    echo "--- [G1 Fast 1/4] GPU Unit Tests + CUDA-Graph BEFORE/AFTER Micro-Profile & Triton Parity ---"
    pytest tests/test_compact_k8_serving.py tests/test_g1_dspark_graft.py -v
    python3 scripts/profile_g1_serving.py \
      --draft-dir "${G1_EXPORT}" \
      --output-json "${EXP_ROOT}/audits/g1_compact_k8_profile.json" \
      --iters 200

    echo "--- [G1 Fast 2/4] Fast k-Sweep Probe (k in {7, 9, 11, 13} on HumanEval+[:30], T=0.0 + T=1.0) ---"
    for k in 7 9 11 13; do
      echo ">>> Fast Probe k=${k} <<<"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_EXPORT}" \
        --k "${k}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites humaneval_plus \
        --regime both \
        --suite-caps humaneval_plus=30 \
        --stochastic-reps 1 \
        --output-dir "${G1_FAST_BENCH}/probe_k${k}" \
        --manage-server
      if command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-fast-probe(k=${k}) VRAM: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: VRAM teardown failed after fast probe k=${k} (${vram_mib} MiB)" >&2
          exit 1
        fi
      fi
    done

    BEST_K="$(python3 - "${G1_FAST_BENCH}" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
best_k, best_score = 11, -1.0
table = {}
for k in (7, 9, 11, 13):
    s = json.loads((root / f"probe_k{k}" / "summary.json").read_text())["suites"]
    tg = s["humaneval_plus_greedy"]["performance"]["decode_tps_agg"]
    ts = s["humaneval_plus_stochastic"]["performance"]["decode_tps_agg"]
    tau_g = s["humaneval_plus_greedy"]["spec_decode"]["tau"]
    tau_s = s["humaneval_plus_stochastic"]["spec_decode"]["tau"]
    score = math.sqrt(max(tg, 1e-6) * max(ts, 1e-6))
    table[str(k)] = {
        "greedy_tps": round(tg, 2),
        "stoch_tps": round(ts, 2),
        "greedy_tau": round(tau_g, 4),
        "stoch_tau": round(tau_s, 4),
        "greedy_ms_step": round(1000.0 * tau_g / max(tg, 1e-6), 3),
        "stoch_ms_step": round(1000.0 * tau_s / max(ts, 1e-6), 3),
        "geom_tps": round(score, 2),
    }
    if score > best_score:
        best_score, best_k = score, k
(root / "k_sweep_summary.json").write_text(json.dumps({"best_k": best_k, "results": table}, indent=2))
print(f"[g1-eval-fast] k-sweep summary: {json.dumps(table)} -> BEST_K={best_k}", file=sys.stderr)
print(best_k)
PY
)"
    echo "--- [G1 Fast 3/4] Locked Single-SKU B200 Showdown at k*=${BEST_K} (HE+, MBPP+[:100], GSM8K[:50]) ---"
    python3 src/benchmark_vllm.py \
      --drive-root "${EXP_ROOT}" \
      --arm run_c_lilicorr \
      --draft-model "${G1_EXPORT}" \
      --k "${BEST_K}" \
      --concurrency 1 \
      --reasoning-effort "${REASONING_EFFORT}" \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --gpu-memory-utilization 0.90 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --suites "humaneval_plus,mbpp_plus,ood_control" \
      --regime both \
      --suite-caps "mbpp_plus=100,ood_control=50" \
      --stochastic-reps 1 \
      --output-dir "${G1_FAST_BENCH}/run_c_g1_fast_k${BEST_K}" \
      --manage-server

    echo "--- [G1 Fast 4/4] Compare G1-Fast (k*=${BEST_K}) vs Archived B200 Run A & Run B ---"
    python3 src/compare_runs.py \
      --drive-root "${EXP_ROOT}" \
      --run-a "${EXP_ROOT}/benchmarks/opt1a_b200/run_a_ar" \
      --run-b "${EXP_ROOT}/benchmarks/opt1a_b200/run_b_dspark" \
      --run-c "${G1_FAST_BENCH}/run_c_g1_fast_k${BEST_K}" \
      --output-md "${G1_FAST_BENCH}/comparison_report.md"
    echo "=== Option G1 Fast Serving Evaluation COMPLETE -> ${G1_FAST_BENCH} (k*=${BEST_K}) ==="
    ;;

  g1-train-79k)
    G1_P1_EXPORT="${EXP_ROOT}/checkpoints_g1_p1/final_lilicorr_dspark3l_b16_export"
    G1_79K_EXPORT="${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export"
    if [[ ! -f "${G1_P1_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing Phase 1 warm-start export at ${G1_P1_EXPORT}" >&2
      exit 1
    fi
    echo "=== Option G1-79K Phase 2 Joint Fine-Tune (79K uncapped x 2 ep, backbone_lr=7.5e-5, lilicorr_lr=2.5e-4, decay=6.5) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir checkpoints_g1_79k_p2 \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --init-from "${G1_P1_EXPORT}" \
      --backbone-lr 7.5e-5 \
      --lilicorr-lr 2.5e-4 \
      --max-prompts 100000 \
      --epochs 2 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len 8192 \
      --ckpt-every 50 \
      --resume \
      "$@"
    echo "=== Option G1-79K Training COMPLETE -> ${G1_79K_EXPORT} ==="
    ;;

  g1-eval-79k)
    G1_79K_EXPORT="${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export"
    G1_79K_BENCH="${EXP_ROOT}/benchmarks/g1_79k_b200"
    mkdir -p "${G1_79K_BENCH}"
    export LILICORR_FAST_SERVING=1
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    echo "--- [G1-79K Eval 1/5] Gate G5.1 Offline Verify (30 prompts, k in {7, 11, 15}) ---"
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${G1_79K_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/g1_79k_g51_offline_verify.json"

    echo "--- [G1-79K Eval 2/5] Fast k-Sweep Probe (k in {7, 8, 9, 11} on HumanEval+[:30], T=0.0 + T=1.0) ---"
    for k in 7 8 9 11; do
      echo ">>> 79K Probe k=${k} <<<"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_79K_EXPORT}" \
        --k "${k}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites humaneval_plus \
        --regime both \
        --suite-caps humaneval_plus=30 \
        --stochastic-reps 1 \
        --output-dir "${G1_79K_BENCH}/probe_k${k}" \
        --manage-server
      if command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-79K-probe(k=${k}) VRAM: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: VRAM teardown failed after 79K probe k=${k} (${vram_mib} MiB)" >&2
          exit 1
        fi
      fi
    done

    read -r BEST_K_FIXED BEST_K_GREEDY BEST_K_STOCH <<< "$(python3 - "${G1_79K_BENCH}" <<'PY'
import json, math, sys
from pathlib import Path
root = Path(sys.argv[1])
best_fixed, best_fixed_score = 11, -1.0
best_greedy, best_greedy_tps = 11, -1.0
best_stoch, best_stoch_tps = 7, -1.0
table = {}
for k in (7, 8, 9, 11):
    s = json.loads((root / f"probe_k{k}" / "summary.json").read_text())["suites"]
    tg = s["humaneval_plus_greedy"]["performance"]["decode_tps_agg"]
    ts = s["humaneval_plus_stochastic"]["performance"]["decode_tps_agg"]
    tau_g = s["humaneval_plus_greedy"]["spec_decode"]["tau"]
    tau_s = s["humaneval_plus_stochastic"]["spec_decode"]["tau"]
    score = math.sqrt(max(tg, 1e-6) * max(ts, 1e-6))
    table[str(k)] = {
        "greedy_tps": round(tg, 2),
        "stoch_tps": round(ts, 2),
        "greedy_tau": round(tau_g, 4),
        "stoch_tau": round(tau_s, 4),
        "greedy_ms_step": round(1000.0 * tau_g / max(tg, 1e-6), 3),
        "stoch_ms_step": round(1000.0 * tau_s / max(ts, 1e-6), 3),
        "geom_tps": round(score, 2),
    }
    if score > best_fixed_score:
        best_fixed_score, best_fixed = score, k
    if tg > best_greedy_tps:
        best_greedy_tps, best_greedy = tg, k
    if ts > best_stoch_tps:
        best_stoch_tps, best_stoch = ts, k
summary = {
    "best_k_fixed": best_fixed,
    "best_k_greedy": best_greedy,
    "best_k_stoch": best_stoch,
    "results": table,
}
(root / "k_sweep_summary.json").write_text(json.dumps(summary, indent=2))
print(f"[g1-eval-79k] k-sweep summary: {json.dumps(summary)}", file=sys.stderr)
print(f"{best_fixed} {best_greedy} {best_stoch}")
PY
)"
    echo "--- [G1-79K Eval 3/5] Locked B200 Showdown at Fixed k*=${BEST_K_FIXED} (HE+, MBPP+[:100], GSM8K[:50]) ---"
    python3 src/benchmark_vllm.py \
      --drive-root "${EXP_ROOT}" \
      --arm run_c_lilicorr \
      --draft-model "${G1_79K_EXPORT}" \
      --k "${BEST_K_FIXED}" \
      --concurrency 1 \
      --reasoning-effort "${REASONING_EFFORT}" \
      --max-tokens 12288 \
      --max-model-len 16384 \
      --max-num-batched-tokens 2048 \
      --gpu-memory-utilization 0.90 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --suites "humaneval_plus,mbpp_plus,ood_control" \
      --regime both \
      --suite-caps "mbpp_plus=100,ood_control=50" \
      --stochastic-reps 1 \
      --output-dir "${G1_79K_BENCH}/run_c_g1_79k_fixed_k${BEST_K_FIXED}" \
      --manage-server

    echo "--- [G1-79K Eval 4/5] Regime-Optimal k Showdowns (greedy k=${BEST_K_GREEDY}, stoch k=${BEST_K_STOCH}) ---"
    if [[ "${BEST_K_GREEDY}" != "${BEST_K_FIXED}" ]]; then
      echo ">>> Regime-Optimal Greedy Showdown at k=${BEST_K_GREEDY} <<<"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_79K_EXPORT}" \
        --k "${BEST_K_GREEDY}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime greedy \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps 1 \
        --output-dir "${G1_79K_BENCH}/run_c_g1_79k_greedy_k${BEST_K_GREEDY}" \
        --manage-server
    fi
    if [[ "${BEST_K_STOCH}" != "${BEST_K_FIXED}" ]]; then
      echo ">>> Regime-Optimal Stochastic Showdown at k=${BEST_K_STOCH} <<<"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G1_79K_EXPORT}" \
        --k "${BEST_K_STOCH}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus" \
        --regime stochastic \
        --suite-caps "mbpp_plus=100" \
        --stochastic-reps 1 \
        --output-dir "${G1_79K_BENCH}/run_c_g1_79k_stoch_k${BEST_K_STOCH}" \
        --manage-server
    fi

    echo "--- [G1-79K Eval 5/5] Compare G1-79K (fixed k*=${BEST_K_FIXED}) vs Archived B200 Run A & Run B ---"
    python3 src/compare_runs.py \
      --drive-root "${EXP_ROOT}" \
      --run-a "${EXP_ROOT}/benchmarks/opt1a_b200/run_a_ar" \
      --run-b "${EXP_ROOT}/benchmarks/opt1a_b200/run_b_dspark" \
      --run-c "${G1_79K_BENCH}/run_c_g1_79k_fixed_k${BEST_K_FIXED}" \
      --output-md "${G1_79K_BENCH}/comparison_report_fixed_k${BEST_K_FIXED}.md"
    echo "=== Option G1-79K Full Evaluation COMPLETE -> ${G1_79K_BENCH} (fixed=${BEST_K_FIXED}, greedy=${BEST_K_GREEDY}, stoch=${BEST_K_STOCH}) ==="
    ;;

  l1fix-train)
    # Tier 1 Surgical Layer-1 Repair: restore layers.1.* from bundled mtp.safetensors, freeze layers.1.*,
    # re-align layers.0/2 (lr=4e-5) + LiLiCorrHead (lr=1.2e-4) for 350 steps into isolated checkpoints_g1_79k_l1fix.
    L1FIX_INIT_FROM="${L1FIX_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export}"
    L1FIX_SUBDIR="${L1FIX_SUBDIR:-checkpoints_g1_79k_l1fix}"
    L1FIX_EXPORT="${EXP_ROOT}/${L1FIX_SUBDIR}/final_lilicorr_dspark3l_b16_export"
    if [[ ! -f "${L1FIX_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing 79K init-from export at ${L1FIX_INIT_FROM}" >&2
      exit 1
    fi
    echo "=== Tier 1 Surgical Layer-1 Repair (350 steps, restore+freeze layers.1, backbone_lr=4e-5, lilicorr_lr=1.2e-4) -> ${L1FIX_EXPORT} ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${L1FIX_SUBDIR}" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 4096 \
      --init-from "${L1FIX_INIT_FROM}" \
      --restore-layers-from-dspark 1 \
      --freeze-layers 1 \
      --backbone-lr 4e-5 \
      --lilicorr-lr 1.2e-4 \
      --max-prompts 100000 \
      --epochs 1 \
      --max-steps 350 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len 8192 \
      --ckpt-every 50 \
      --resume \
      "$@"

    echo "--- [L1-Fix] Verifying SHA256SUMS + bit-for-bit layers.1.* match against bundled mtp.safetensors ---"
    (cd "${L1FIX_EXPORT}" && sha256sum -c SHA256SUMS)
    PYTHONPATH=. python3 - "${L1FIX_EXPORT}/model.safetensors" "${EXP_ROOT}/hf_cache" <<'PY'
import sys
from pathlib import Path
import torch
from safetensors.torch import load_file
from src.train_lilicorr import resolve_dspark_mtp_path

exp_path = Path(sys.argv[1])
hf_home = Path(sys.argv[2])
mtp_path = resolve_dspark_mtp_path("auto", hf_home=hf_home)
exp_sd = load_file(str(exp_path), device="cpu")
mtp_sd = load_file(str(mtp_path), device="cpu")
l1_keys = sorted(k for k in mtp_sd if k.startswith("layers.1."))
assert l1_keys, "No layers.1.* keys found in mtp.safetensors"
for k in l1_keys:
    assert k in exp_sd, f"Missing {k} in export"
    assert torch.equal(exp_sd[k], mtp_sd[k]), f"Bit-for-bit mismatch on frozen {k}!"
print(f"[L1-Fix VERIFIED] All {len(l1_keys)} layers.1.* tensors match {mtp_path.name} bit-for-bit (BF16)!")
PY

    echo "--- [L1-Fix] Gate G5.1 Offline Verify (30 prompts, k in {7, 11, 15}) ---"
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${L1FIX_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/l1fix_g51_offline_verify.json"
    echo "=== Tier 1 Surgical Layer-1 Repair Training + G5.1 COMPLETE -> ${L1FIX_EXPORT} ==="
    ;;

  l1fix-eval)
    # Run C-only dual evaluation: Check 1 (256K long-context probe) + Check 2 (16K regression spot-check)
    L1FIX_SUBDIR="${L1FIX_SUBDIR:-checkpoints_g1_79k_l1fix}"
    L1FIX_EXPORT="${L1FIX_EXPORT:-${EXP_ROOT}/${L1FIX_SUBDIR}/final_lilicorr_dspark3l_b16_export}"
    L1FIX_BENCH="${L1FIX_BENCH:-${EXP_ROOT}/benchmarks/l1fix_diagnostic}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${L1FIX_BENCH}"

    if [[ ! -f "${L1FIX_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing Layer-1-fixed export at ${L1FIX_EXPORT}" >&2
      exit 1
    fi
    if [[ ! -f "${EXP_ROOT}/data/long_context_256k.jsonl" ]]; then
      echo "ERROR: Missing ${EXP_ROOT}/data/long_context_256k.jsonl" >&2
      exit 1
    fi

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    _check_vram_teardown_l1() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    # Check 1: 256K Long-Context Probe (Run C only: k=11 T=0+1, k=7 T=1)
    echo "=== [L1-Fix Check 1/2] 256K Long-Context Probe (Run C only, max_model_len=262144, max_tokens=4096) ==="
    for spec in "11:both:lc256k_k11" "7:stochastic:lc256k_stoch_k7"; do
      IFS=':' read -r kval reg outname <<< "${spec}"
      OUT_DIR="${L1FIX_BENCH}/${outname}"
      if [[ -f "${OUT_DIR}/summary.json" ]]; then
        echo "--- [L1-Fix] ${outname} already has summary.json; skipping ---"
        continue
      fi
      echo "--- [L1-Fix] Running ${outname} (k=${kval}, regime=${reg}) ---"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${L1FIX_EXPORT}" \
        --k "${kval}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 4096 \
        --max-model-len 262144 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "long_context_256k" \
        --regime "${reg}" \
        --stochastic-reps 1 \
        --warmup-prompts 4 \
        --output-dir "${OUT_DIR}" \
        --manage-server
      _check_vram_teardown_l1 "${outname}"
    done

    # Check 2: 16K Regression Spot-Check (Run C only: k=11 T=0+1 on HE+/MBPP+[:100]/GSM8K[:50], k=7 T=1 on HE+/MBPP+[:100])
    echo "=== [L1-Fix Check 2/2] 16K Regression Spot-Check (HE+, MBPP+[:100], GSM8K[:50], max_model_len=16384) ==="
    if [[ ! -f "${L1FIX_BENCH}/spot16k_k11/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${L1FIX_EXPORT}" \
        --k 11 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime both \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps 1 \
        --output-dir "${L1FIX_BENCH}/spot16k_k11" \
        --manage-server
      _check_vram_teardown_l1 "spot16k_k11"
    fi
    if [[ ! -f "${L1FIX_BENCH}/spot16k_stoch_k7/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${L1FIX_EXPORT}" \
        --k 7 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus" \
        --regime stochastic \
        --suite-caps "mbpp_plus=100" \
        --stochastic-reps 1 \
        --output-dir "${L1FIX_BENCH}/spot16k_stoch_k7" \
        --manage-server
      _check_vram_teardown_l1 "spot16k_stoch_k7"
    fi

    echo "--- [L1-Fix] Verifying token_accounting_ok <= 2% across all 4 Run C summaries ---"
    python3 - "${L1FIX_BENCH}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("lc256k_k11", "lc256k_stoch_k7", "spot16k_k11", "spot16k_stoch_k7"):
    s = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
    for sk, sv in s.get("suites", {}).items():
        ok = sv.get("token_accounting_ok", True)
        err = sv.get("token_accounting_rel_err", 0.0)
        print(f"  {name}/{sk}: acct_ok={ok} rel_err={err}")
        if not ok:
            raise SystemExit(f"Token accounting gate FAILED on {name}/{sk} (rel_err={err})")
print("[L1-Fix] All token accounting gates PASSED (<= 2%)!")
PY
    echo "=== Tier 1 Surgical Layer-1 Repair Dual Evaluation COMPLETE -> ${L1FIX_BENCH} ==="
    ;;

  l1fix-all)
    DONE_FLAG="" "$0" l1fix-train "$@"
    DONE_FLAG="" "$0" l1fix-eval
    ;;

  lc-v2-traces)
    # Phase A: Generate 3,000 long-context multi-file repo traces with Bundled DSpark into isolated traces_long_repo/
    LC_PROMPTS="${LC_PROMPTS:-${EXP_ROOT}/data/prompts_long_repo_3k.jsonl}"
    if [[ ! -f "${LC_PROMPTS}" ]]; then
      echo "ERROR: Missing curated 3K repo prompts at ${LC_PROMPTS}" >&2
      exit 1
    fi
    echo "=== LC-v2 Phase A: Generating 3,000 long-context repo traces (DSpark k=7, max_model_len=65536, max_tokens=8192, max_num_seqs=28) ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${LC_PROMPTS}" \
      --traces-subdir traces_long_repo \
      --max-prompts 3000 \
      --shard-size 128 \
      --max-model-len 65536 \
      --max-tokens 8192 \
      --max-num-seqs 28 \
      --max-num-batched-tokens 8192 \
      --kv-cache-dtype auto \
      --reasoning-effort "${REASONING_EFFORT}" \
      --temperature 1.0 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --use-dspark \
      --allow-unclosed-thinking \
      "$@"
    if command -v nvidia-smi >/dev/null 2>&1; then
      vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
      echo "Post-lc-v2-traces GPU VRAM used: ${vram_mib} MiB"
    fi
    echo "=== LC-v2 Phase A Trace Generation COMPLETE -> ${EXP_ROOT}/traces_long_repo ==="
    ;;

  lc-v2-dryrun)
    # Pre-Flight Gate G4.2-LC: 5-step dry-run at max_seq_len=32768 verifying peak VRAM < 140 GiB, 0 OOMs, 0 NaNs
    LC_INIT_FROM="${LC_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export}"
    DRY_ROOT="${LILICORR_LOCAL_WORK}/g42_lc_dryrun"
    rm -rf "${DRY_ROOT}"
    mkdir -p "${DRY_ROOT}/checkpoints" "${DRY_ROOT}/work"
    ln -sfn "${EXP_ROOT}/hf_cache" "${DRY_ROOT}/hf_cache"
    echo "=== LC-v2 Gate G4.2-LC: 5-step Dry-Run (max_seq_len=32768, teacher_max_model_len=65536, grad_checkpoint, 25/75 mixed replay) ==="
    LILICORR_LOCAL_WORK="${DRY_ROOT}/work" python3 src/train_lilicorr.py \
      --drive-root "${DRY_ROOT}" \
      --ckpt-subdir checkpoints \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo" \
      --extra-traces-ratio 0.25 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 65536 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${LC_INIT_FROM}" \
      --restore-layers-from-dspark 1 \
      --backbone-lr 4e-5 \
      --layer1-lr 2e-5 \
      --lilicorr-lr 1e-4 \
      --max-prompts 100000 \
      --epochs 1 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len 32768 \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --ckpt-every 0 \
      --dry-run-steps 5 \
      "$@"
    rm -rf "${DRY_ROOT}"
    echo "=== LC-v2 Gate G4.2-LC Dry-Run PASSED (<140 GiB, 0 NaNs, 0 OOMs) ==="
    ;;

  lc-v2-train)
    # Phase B: 400-step 25/75 mixed-replay continuation into isolated checkpoints_g1_79k_lc_v2/
    LC_INIT_FROM="${LC_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_p2/final_lilicorr_dspark3l_b16_export}"
    LC_SUBDIR="${LC_SUBDIR:-checkpoints_g1_79k_lc_v2}"
    LC_EXPORT="${EXP_ROOT}/${LC_SUBDIR}/final_lilicorr_dspark3l_b16_export"
    if [[ ! -f "${LC_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing flagship 79K init-from export at ${LC_INIT_FROM}" >&2
      exit 1
    fi
    echo "=== LC-v2 Phase B: 400-Step 25/75 Mixed-Replay Continuation (L1=2e-5, L0/2=4e-5, Head=1e-4, max_seq_len=32768) -> ${LC_EXPORT} ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${LC_SUBDIR}" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo" \
      --extra-traces-ratio 0.25 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 65536 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${LC_INIT_FROM}" \
      --restore-layers-from-dspark 1 \
      --backbone-lr 4e-5 \
      --layer1-lr 2e-5 \
      --lilicorr-lr 1e-4 \
      --max-prompts 100000 \
      --epochs 1 \
      --max-steps 400 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len 32768 \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --ckpt-every 100 \
      --resume \
      "$@"

    echo "--- [LC-v2] Verifying SHA256SUMS + Gate G5.1 Offline Verify ---"
    (cd "${LC_EXPORT}" && sha256sum -c SHA256SUMS)
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${LC_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/lc_v2_g51_offline_verify.json"
    echo "=== LC-v2 Phase B Training + G5.1 COMPLETE -> ${LC_EXPORT} ==="
    ;;

  lc-v2-eval)
    # Phase C: Run C-only dual evaluation (256K Long-Context Probe + 16K Regression Spot-Check)
    LC_SUBDIR="${LC_SUBDIR:-checkpoints_g1_79k_lc_v2}"
    LC_EXPORT="${LC_EXPORT:-${EXP_ROOT}/${LC_SUBDIR}/final_lilicorr_dspark3l_b16_export}"
    LC_BENCH="${LC_BENCH:-${EXP_ROOT}/benchmarks/lc_v2_400step}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${LC_BENCH}"

    if [[ ! -f "${LC_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-v2 export at ${LC_EXPORT}" >&2
      exit 1
    fi
    if [[ ! -f "${EXP_ROOT}/data/long_context_256k.jsonl" ]]; then
      echo "ERROR: Missing ${EXP_ROOT}/data/long_context_256k.jsonl" >&2
      exit 1
    fi

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    _check_vram_teardown_lcv2() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    echo "=== [LC-v2 Phase C 1/2] 256K Long-Context Probe (Run C only, max_model_len=262144, max_tokens=4096) ==="
    for spec in "11:both:lc256k_k11" "7:stochastic:lc256k_stoch_k7"; do
      IFS=':' read -r kval reg outname <<< "${spec}"
      OUT_DIR="${LC_BENCH}/${outname}"
      if [[ -f "${OUT_DIR}/summary.json" ]]; then
        echo "--- [LC-v2] ${outname} already has summary.json; skipping ---"
        continue
      fi
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${LC_EXPORT}" \
        --k "${kval}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 4096 \
        --max-model-len 262144 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "long_context_256k" \
        --regime "${reg}" \
        --stochastic-reps 1 \
        --warmup-prompts 4 \
        --output-dir "${OUT_DIR}" \
        --manage-server
      _check_vram_teardown_lcv2 "${outname}"
    done

    echo "=== [LC-v2 Phase C 2/2] 16K Regression Spot-Check (HE+, MBPP+[:100], GSM8K[:50], max_model_len=16384) ==="
    if [[ ! -f "${LC_BENCH}/spot16k_k11/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${LC_EXPORT}" \
        --k 11 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime both \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps 1 \
        --output-dir "${LC_BENCH}/spot16k_k11" \
        --manage-server
      _check_vram_teardown_lcv2 "spot16k_k11"
    fi
    if [[ ! -f "${LC_BENCH}/spot16k_stoch_k7/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${LC_EXPORT}" \
        --k 7 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus" \
        --regime stochastic \
        --suite-caps "mbpp_plus=100" \
        --stochastic-reps 1 \
        --output-dir "${LC_BENCH}/spot16k_stoch_k7" \
        --manage-server
      _check_vram_teardown_lcv2 "spot16k_stoch_k7"
    fi

    echo "--- [LC-v2] Verifying token_accounting_ok <= 2% across all 4 Run C summaries ---"
    python3 - "${LC_BENCH}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("lc256k_k11", "lc256k_stoch_k7", "spot16k_k11", "spot16k_stoch_k7"):
    s = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
    for sk, sv in s.get("suites", {}).items():
        ok = sv.get("token_accounting_ok", True)
        err = sv.get("token_accounting_rel_err", 0.0)
        print(f"  {name}/{sk}: acct_ok={ok} rel_err={err}")
        if not ok:
            raise SystemExit(f"Token accounting gate FAILED on {name}/{sk} (rel_err={err})")
print("[LC-v2] All token accounting gates PASSED (<= 2%)!")
PY
    echo "=== LC-v2 Phase C Dual Evaluation COMPLETE -> ${LC_BENCH} ==="
    ;;

  lc-v2-all)
    DONE_FLAG="" "$0" lc-v2-traces
    DONE_FLAG="" "$0" lc-v2-dryrun
    DONE_FLAG="" "$0" lc-v2-train
    DONE_FLAG="" "$0" lc-v2-eval
    ;;

  kl-g1-dryrun)
    # Gate G4.2-KL: 5-step 48K Inline Soft-KL dry-run (< 150 GiB VRAM, 0 NaNs, teacher_top1_match sanity check)
    KL_SUBDIR="${KL_SUBDIR:-checkpoints_g1_79k_kl_g1}"
    KL_INIT_FROM="${KL_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_lc_v2/export}"
    if [[ ! -f "${KL_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-v2 @ 400 init-from export at ${KL_INIT_FROM}" >&2
      exit 1
    fi
    if [[ ! -d "${EXP_ROOT}/traces_long_repo" ]]; then
      echo "ERROR: Missing archived 3K long-repo traces at ${EXP_ROOT}/traces_long_repo" >&2
      exit 1
    fi
    echo "=== Gate G4.2-KL: 5-step 48K Inline Soft-KL Dry-Run (backbone_kl=0.85, head_soft_ce=0.50, max_seq_len=49152) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${KL_SUBDIR}_dryrun" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo" \
      --extra-traces-ratio 0.25 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 65536 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${KL_INIT_FROM}" \
      --backbone-lr 3e-5 \
      --layer1-lr 1.5e-5 \
      --lilicorr-lr 8e-5 \
      --backbone-kl-alpha 0.85 \
      --head-soft-ce-alpha 0.5 \
      --max-prompts 100000 \
      --epochs 1 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 64 \
      --dynamo-cache-limit 64 \
      --max-seq-len 49152 \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --dry-run-steps 5 \
      "$@"
    echo "=== Gate G4.2-KL Dry-Run PASSED ==="
    ;;

  kl-g1-train)
    # Gate 1 Training: 300-step Inline Soft-KL + 48K window continuation from LC-v2 @ 400
    KL_SUBDIR="${KL_SUBDIR:-checkpoints_g1_79k_kl_g1}"
    KL_INIT_FROM="${KL_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_lc_v2/export}"
    KL_EXPORT="${EXP_ROOT}/${KL_SUBDIR}/final_lilicorr_dspark3l_b16_export"
    if [[ ! -f "${KL_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-v2 @ 400 init-from export at ${KL_INIT_FROM}" >&2
      exit 1
    fi
    if [[ ! -d "${EXP_ROOT}/traces_long_repo" ]]; then
      echo "ERROR: Missing archived 3K long-repo traces at ${EXP_ROOT}/traces_long_repo" >&2
      exit 1
    fi
    echo "=== Gate 1 Soft-KL Training: 300 Steps (L1=1.5e-5, L0/2=3e-5, Head=8e-5, KL=0.85/0.50, 48K) -> ${KL_EXPORT} ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${KL_SUBDIR}" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo" \
      --extra-traces-ratio 0.25 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 65536 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${KL_INIT_FROM}" \
      --backbone-lr 3e-5 \
      --layer1-lr 1.5e-5 \
      --lilicorr-lr 8e-5 \
      --backbone-kl-alpha 0.85 \
      --head-soft-ce-alpha 0.5 \
      --max-prompts 100000 \
      --epochs 1 \
      --max-steps 300 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 64 \
      --dynamo-cache-limit 64 \
      --max-seq-len 49152 \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --ckpt-every 100 \
      --resume \
      "$@"

    echo "--- [KL-G1] Verifying SHA256SUMS + Gate G5.1 Offline Verify ---"
    (cd "${KL_EXPORT}" && sha256sum -c SHA256SUMS)
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${KL_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/kl_g1_g51_offline_verify.json"
    echo "=== Gate 1 Soft-KL Training + G5.1 COMPLETE -> ${KL_EXPORT} ==="
    ;;

  kl-g1-eval)
    # Gate 1 Dual Evaluation (Run C-only): 256K Long-Context Probe + 16K Regression Spot-Check
    KL_SUBDIR="${KL_SUBDIR:-checkpoints_g1_79k_kl_g1}"
    KL_EXPORT="${KL_EXPORT:-${EXP_ROOT}/${KL_SUBDIR}/final_lilicorr_dspark3l_b16_export}"
    KL_BENCH="${KL_BENCH:-${EXP_ROOT}/benchmarks/kl_g1_300step}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${KL_BENCH}"

    if [[ ! -f "${KL_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing KL-G1 export at ${KL_EXPORT}" >&2
      exit 1
    fi
    if [[ ! -f "${EXP_ROOT}/data/long_context_256k.jsonl" ]]; then
      echo "ERROR: Missing ${EXP_ROOT}/data/long_context_256k.jsonl" >&2
      exit 1
    fi

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    _check_vram_teardown_klg1() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    echo "=== [KL-G1 Eval 1/2] 256K Long-Context Probe (Run C only, max_model_len=262144, max_tokens=4096) ==="
    for spec in "11:both:lc256k_k11" "7:stochastic:lc256k_stoch_k7"; do
      IFS=':' read -r kval reg outname <<< "${spec}"
      OUT_DIR="${KL_BENCH}/${outname}"
      if [[ -f "${OUT_DIR}/summary.json" ]]; then
        echo "--- [KL-G1] ${outname} already has summary.json; skipping ---"
        continue
      fi
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${KL_EXPORT}" \
        --k "${kval}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 4096 \
        --max-model-len 262144 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "long_context_256k" \
        --regime "${reg}" \
        --stochastic-reps 1 \
        --warmup-prompts 4 \
        --output-dir "${OUT_DIR}" \
        --manage-server
      _check_vram_teardown_klg1 "${outname}"
    done

    echo "=== [KL-G1 Eval 2/2] 16K Regression Spot-Check (HE+, MBPP+[:100], GSM8K[:50], max_model_len=16384) ==="
    if [[ ! -f "${KL_BENCH}/spot16k_k11/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${KL_EXPORT}" \
        --k 11 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime both \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps 1 \
        --output-dir "${KL_BENCH}/spot16k_k11" \
        --manage-server
      _check_vram_teardown_klg1 "spot16k_k11"
    fi
    if [[ ! -f "${KL_BENCH}/spot16k_stoch_k7/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${KL_EXPORT}" \
        --k 7 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus" \
        --regime stochastic \
        --suite-caps "mbpp_plus=100" \
        --stochastic-reps 1 \
        --output-dir "${KL_BENCH}/spot16k_stoch_k7" \
        --manage-server
      _check_vram_teardown_klg1 "spot16k_stoch_k7"
    fi

    echo "--- [KL-G1] Verifying token_accounting_ok <= 2% across all 4 Run C summaries ---"
    python3 - "${KL_BENCH}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("lc256k_k11", "lc256k_stoch_k7", "spot16k_k11", "spot16k_stoch_k7"):
    s = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
    for sk, sv in s.get("suites", {}).items():
        ok = sv.get("token_accounting_ok", True)
        err = sv.get("token_accounting_rel_err", 0.0)
        print(f"  {name}/{sk}: acct_ok={ok} rel_err={err}")
        if not ok:
            raise SystemExit(f"Token accounting gate FAILED on {name}/{sk} (rel_err={err})")
print("[KL-G1] All token accounting gates PASSED (<= 2%)!")
PY
    echo "=== Gate 1 Dual Evaluation COMPLETE -> ${KL_BENCH} ==="
    ;;

  kl-g1-all)
    DONE_FLAG="" "$0" kl-g1-dryrun
    DONE_FLAG="" "$0" kl-g1-train
    DONE_FLAG="" "$0" kl-g1-eval
    ;;

  lc-g2-traces)
    # Revised Gate 2 Phase A: Generate +5,000 fresh 20K-60K repo traces (DSpark k=7, max_model_len=73728)
    G2_PROMPTS="${G2_PROMPTS:-${EXP_ROOT}/data/prompts_long_repo_g2_5k.jsonl}"
    if [[ ! -f "${G2_PROMPTS}" ]]; then
      echo "ERROR: Missing curated 5K Gate-2 repo prompts at ${G2_PROMPTS}" >&2
      exit 1
    fi
    echo "=== Gate 2 Phase A: Generating +5,000 fresh 20K-60K repo traces (DSpark k=7, max_model_len=73728, max_tokens=8192, max_num_seqs=24) ==="
    python3 src/generate_traces.py \
      --drive-root "${EXP_ROOT}" \
      --prompts-path "${G2_PROMPTS}" \
      --traces-subdir traces_long_repo_g2 \
      --max-prompts 5000 \
      --shard-size 128 \
      --max-model-len 73728 \
      --max-tokens 8192 \
      --max-num-seqs 24 \
      --max-num-batched-tokens 8192 \
      --kv-cache-dtype auto \
      --reasoning-effort "${REASONING_EFFORT}" \
      --temperature 1.0 \
      --cudagraph-mode "${CUDAGRAPH_MODE}" \
      --use-dspark \
      --allow-unclosed-thinking \
      "$@"
    if command -v nvidia-smi >/dev/null 2>&1; then
      vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
      echo "Post-lc-g2-traces GPU VRAM used: ${vram_mib} MiB"
    fi
    echo "=== Gate 2 Phase A Trace Generation COMPLETE -> ${EXP_ROOT}/traces_long_repo_g2 ==="
    ;;

  lc-g2-dryrun)
    # Gate G4.2-G2: 5-step Pure Hard-CE dry-run over combined 8K long-repo pool + 79K short replay
    G2_SUBDIR="${G2_SUBDIR:-checkpoints_g1_79k_lc_g2}"
    G2_INIT_FROM="${G2_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_lc_v2/export}"
    G2_MAX_SEQ_LEN="${G2_MAX_SEQ_LEN:-57344}"
    if [[ ! -f "${G2_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-v2 @ 400 init-from export at ${G2_INIT_FROM}" >&2
      exit 1
    fi
    echo "=== Gate G4.2-G2: 5-step Pure Hard-CE Dry-Run (max_seq_len=${G2_MAX_SEQ_LEN}, teacher_max_model_len=73728, 30/70 8K-pool replay) ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${G2_SUBDIR}_dryrun" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo,${EXP_ROOT}/traces_long_repo_g2" \
      --extra-traces-ratio 0.30 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 73728 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${G2_INIT_FROM}" \
      --backbone-lr 3.5e-5 \
      --layer1-lr 1.5e-5 \
      --lilicorr-lr 1e-4 \
      --backbone-kl-alpha 0.0 \
      --head-soft-ce-alpha 0.0 \
      --max-prompts 100000 \
      --epochs 1 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len "${G2_MAX_SEQ_LEN}" \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --dry-run-steps 5 \
      "$@"
    echo "=== Gate G4.2-G2 Dry-Run PASSED (max_seq_len=${G2_MAX_SEQ_LEN}) ==="
    ;;

  lc-g2-train)
    # Revised Gate 2 Phase B: 600-step Pure Hard-CE 30/70 mixed replay (8K long-repo pool + 79K short)
    G2_SUBDIR="${G2_SUBDIR:-checkpoints_g1_79k_lc_g2}"
    G2_INIT_FROM="${G2_INIT_FROM:-${EXP_ROOT}/checkpoints_g1_79k_lc_v2/export}"
    G2_EXPORT="${EXP_ROOT}/${G2_SUBDIR}/final_lilicorr_dspark3l_b16_export"
    G2_MAX_SEQ_LEN="${G2_MAX_SEQ_LEN:-49152}"
    if [[ ! -f "${G2_INIT_FROM}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-v2 @ 400 init-from export at ${G2_INIT_FROM}" >&2
      exit 1
    fi
    echo "=== Gate 2 Phase B: 600-Step Pure Hard-CE 30/70 Mixed Replay (max_seq_len=${G2_MAX_SEQ_LEN}, L1=1.5e-5, L0/2=3.5e-5, Head=1e-4) -> ${G2_EXPORT} ==="
    python3 src/train_lilicorr.py \
      --drive-root "${EXP_ROOT}" \
      --ckpt-subdir "${G2_SUBDIR}" \
      --config configs/lilicorr_inkling2_dspark3l_b16.yaml \
      --traces-dir "${EXP_ROOT}/traces" \
      --extra-traces-dir "${EXP_ROOT}/traces_long_repo,${EXP_ROOT}/traces_long_repo_g2" \
      --extra-traces-ratio 0.30 \
      --teacher-mode "${TEACHER_MODE}" \
      --teacher-max-model-len 73728 \
      --teacher-max-num-seqs 2 \
      --teacher-max-num-batched-tokens 8192 \
      --init-from "${G2_INIT_FROM}" \
      --backbone-lr 3.5e-5 \
      --layer1-lr 1.5e-5 \
      --lilicorr-lr 1e-4 \
      --backbone-kl-alpha 0.0 \
      --head-soft-ce-alpha 0.0 \
      --max-prompts 100000 \
      --epochs 1 \
      --max-steps 600 \
      --micro-batch-size 2 \
      --grad-accum 32 \
      --num-anchors 256 \
      --lm-head-chunk-blocks 256 \
      --dynamo-cache-limit 64 \
      --max-seq-len "${G2_MAX_SEQ_LEN}" \
      --long-seq-threshold 8192 \
      --grad-checkpoint \
      --ckpt-every 150 \
      --resume \
      "$@"

    echo "--- [LC-G2] Verifying SHA256SUMS + Gate G5.1 Offline Verify ---"
    (cd "${G2_EXPORT}" && sha256sum -c SHA256SUMS)
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${G2_EXPORT}" \
      --num-prompts 30 \
      --k-values 7,11,15 \
      --output-json "${EXP_ROOT}/audits/lc_g2_g51_offline_verify.json"
    echo "=== Gate 2 Phase B Training + G5.1 COMPLETE -> ${G2_EXPORT} ==="
    ;;

  lc-g2-eval)
    # Revised Gate 2 Phase C: Run C-only dual evaluation (256K Long-Context Probe + 16K Regression Spot-Check)
    G2_SUBDIR="${G2_SUBDIR:-checkpoints_g1_79k_lc_g2}"
    G2_EXPORT="${G2_EXPORT:-${EXP_ROOT}/${G2_SUBDIR}/final_lilicorr_dspark3l_b16_export}"
    G2_BENCH="${G2_BENCH:-${EXP_ROOT}/benchmarks/lc_g2_600step}"
    export LILICORR_FAST_SERVING=1
    mkdir -p "${G2_BENCH}"

    if [[ ! -f "${G2_EXPORT}/model.safetensors" ]]; then
      echo "ERROR: Missing LC-G2 export at ${G2_EXPORT}" >&2
      exit 1
    fi
    if [[ ! -f "${EXP_ROOT}/data/long_context_256k.jsonl" ]]; then
      echo "ERROR: Missing ${EXP_ROOT}/data/long_context_256k.jsonl" >&2
      exit 1
    fi

    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check

    _check_vram_teardown_lcg2() {
      local label="$1"
      if command -v nvidia-smi >/dev/null 2>&1; then
        local vram_mib
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-${label} GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after ${label} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    }

    echo "=== [LC-G2 Eval 1/2] 256K Long-Context Probe (Run C only, max_model_len=262144, max_tokens=4096) ==="
    for spec in "11:both:lc256k_k11" "7:stochastic:lc256k_stoch_k7"; do
      IFS=':' read -r kval reg outname <<< "${spec}"
      OUT_DIR="${G2_BENCH}/${outname}"
      if [[ -f "${OUT_DIR}/summary.json" ]]; then
        echo "--- [LC-G2] ${outname} already has summary.json; skipping ---"
        continue
      fi
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G2_EXPORT}" \
        --k "${kval}" \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 4096 \
        --max-model-len 262144 \
        --max-num-batched-tokens 8192 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "long_context_256k" \
        --regime "${reg}" \
        --stochastic-reps 1 \
        --warmup-prompts 4 \
        --output-dir "${OUT_DIR}" \
        --manage-server
      _check_vram_teardown_lcg2 "${outname}"
    done

    echo "=== [LC-G2 Eval 2/2] 16K Regression Spot-Check (HE+, MBPP+[:100], GSM8K[:50], max_model_len=16384) ==="
    if [[ ! -f "${G2_BENCH}/spot16k_k11/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G2_EXPORT}" \
        --k 11 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus,ood_control" \
        --regime both \
        --suite-caps "mbpp_plus=100,ood_control=50" \
        --stochastic-reps 1 \
        --output-dir "${G2_BENCH}/spot16k_k11" \
        --manage-server
      _check_vram_teardown_lcg2 "spot16k_k11"
    fi
    if [[ ! -f "${G2_BENCH}/spot16k_stoch_k7/summary.json" ]]; then
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${G2_EXPORT}" \
        --k 7 \
        --concurrency 1 \
        --reasoning-effort "${REASONING_EFFORT}" \
        --max-tokens 12288 \
        --max-model-len 16384 \
        --max-num-batched-tokens 2048 \
        --gpu-memory-utilization 0.90 \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --suites "humaneval_plus,mbpp_plus" \
        --regime stochastic \
        --suite-caps "mbpp_plus=100" \
        --stochastic-reps 1 \
        --output-dir "${G2_BENCH}/spot16k_stoch_k7" \
        --manage-server
      _check_vram_teardown_lcg2 "spot16k_stoch_k7"
    fi

    echo "--- [LC-G2] Verifying token_accounting_ok <= 2% across all 4 Run C summaries ---"
    python3 - "${G2_BENCH}" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
for name in ("lc256k_k11", "lc256k_stoch_k7", "spot16k_k11", "spot16k_stoch_k7"):
    s = json.loads((root / name / "summary.json").read_text(encoding="utf-8"))
    for sk, sv in s.get("suites", {}).items():
        ok = sv.get("token_accounting_ok", True)
        err = sv.get("token_accounting_rel_err", 0.0)
        print(f"  {name}/{sk}: acct_ok={ok} rel_err={err}")
        if not ok:
            raise SystemExit(f"Token accounting gate FAILED on {name}/{sk} (rel_err={err})")
print("[LC-G2] All token accounting gates PASSED (<= 2%)!")
PY
    echo "=== Gate 2 Phase C Dual Evaluation COMPLETE -> ${G2_BENCH} ==="
    ;;

  lc-g2-all)
    DONE_FLAG="" "$0" lc-g2-traces
    DONE_FLAG="" "$0" lc-g2-dryrun
    DONE_FLAG="" "$0" lc-g2-train
    DONE_FLAG="" "$0" lc-g2-eval
    ;;

  offline-verify|verify)
    echo "=== Gate G5.1: 30-prompt offline verification harness ==="
    python3 src/offline_verify.py \
      --drive-root "${EXP_ROOT}" \
      --drafter-dir "${EXP_ROOT}/checkpoints/final_lilicorr_export" \
      --num-prompts 30 \
      "$@"
    ;;

  stage5-runc)
    K_VALUES="${K_VALUES:-7}"
    read -r -a K_LIST <<< "${K_VALUES}"
    echo "=== Stage 5: Run C Custom Coding LiLiCorr vLLM Benchmark (K_VALUES=${K_VALUES}, ${CUDAGRAPH_MODE}) ==="
    python3 patches/apply_vllm_lilicorr_patch.py --apply
    python3 patches/apply_vllm_lilicorr_patch.py --check
    has_output_dir=0
    for arg in "$@"; do
      if [[ "${arg}" == "--output-dir" || "${arg}" == --output-dir=* ]]; then
        has_output_dir=1
        break
      fi
    done
    for idx in "${!K_LIST[@]}"; do
      k="${K_LIST[${idx}]}"
      OUT_ARGS=()
      if (( ! has_output_dir )); then
        if [[ "${k}" == "7" ]]; then
          OUT_ARGS=(--output-dir "${EXP_ROOT}/benchmarks/run_c_lilicorr")
        else
          OUT_ARGS=(--output-dir "${EXP_ROOT}/benchmarks/run_c_lilicorr_k${k}")
        fi
      fi
      echo "--- Stage 5 Run C (k=${k}) ---"
      python3 src/benchmark_vllm.py \
        --drive-root "${EXP_ROOT}" \
        --arm run_c_lilicorr \
        --draft-model "${EXP_ROOT}/checkpoints/final_lilicorr_export" \
        --k "${k}" \
        --cudagraph-mode "${CUDAGRAPH_MODE}" \
        --manage-server \
        "${OUT_ARGS[@]}" \
        "$@"
      if (( idx + 1 < ${#K_LIST[@]} )) && command -v nvidia-smi >/dev/null 2>&1; then
        vram_mib="$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -n 1 | tr -d '[:space:]')"
        echo "Post-Run-C(k=${k}) GPU VRAM used: ${vram_mib} MiB"
        if [[ "${vram_mib}" =~ ^[0-9]+$ ]] && (( vram_mib > 500 )); then
          echo "ERROR: GPU VRAM did not tear down cleanly after Run C k=${k} (${vram_mib} MiB > 500 MiB)." >&2
          exit 1
        fi
      fi
    done
    ;;

  compare)
    echo "=== Stage 5: Compare Run A (AR) vs Run B (DSpark) vs Run C (LiLiCorr) ==="
    python3 src/compare_runs.py \
      --drive-root "${EXP_ROOT}" \
      "$@"
    ;;

  help|-h|--help)
    cat <<'EOF'
Usage: ./scripts/nebius_run.sh <command> [extra args...]

Commands (all write RC=<exit_code> to DONE_FLAG on EXIT):
  bootstrap         Install local-SSD venv, vLLM nightly cu130, transformers>=5.24, ModelOpt, FlashInfer kernels
  gate0             Run Stage 0 audit (env, vllm, taps, vram, resume)
  mix-90-10         Build stratified 90% coding / 10% general (chat+math) prompt JSONL
  gate05            Run ~20-min Gate 0.5 pre-flight (90/10 mix, 200-prompt AR vs DSpark A/B, 500-prompt pilot, 10-step train+resume dry-run)
  stage2-baselines  Run Stage 2 baselines (Run A AR + Run B Bundled DSpark)
  pilot             Run 500-prompt Gate G3.1 trace pilot (high@12288)
  traces-5k         Generate 5K traces (high@12288, max_model_len=16384, max_num_batched_tokens=2048, max_num_seqs=128)
  extract-5k        Extract Option C NVFP4 hidden-state chunks for 5K traces
  train-5k          Train 5K x 3 ep LiLiCorr drafter on RTX PRO 6000 (Gate 1: max_seq_len=8192, anchors=512, GBS=64)
  traces-25k        Generate 25K traces (Gate 2)
  extract-25k       Extract Option C NVFP4 hidden-state chunks for 25K traces
  gate2-train-ab    Run ~2-min pre-train-25k speed A/B (cb=64/dynamo=8 vs cb=512/dynamo=64, 80 micro-batches/arm)
  train-25k         Train 25K x 4 ep LiLiCorr drafter on RTX PRO 6000 (Gate 2: max_seq_len=8192, anchors=512, cb=512, dynamo=64, GBS=64)
  train-25k-b200    Train 25K x 4 ep on B200 (B=2, GA=32, teacher seqs=2/toks=4096, async ckpt every 50)
  train-71k-b200    Train full ~79K x 4 ep on B200 (B=2, GA=32, teacher seqs=2/toks=4096, async ckpt every 50)
  option1a-showdown Run locked single-SKU B200 A/B/C showdown (HE+, MBPP+[:100], GSM8K[:50], c=1, k=7) + compare
  reset-train-state Clear local SSD /tmp/lilicorr_work/checkpoints before a fresh step-0 training run
  traces-71k        Generate full ~78.9K (90/10) traces (Gate 3)
  offline-verify    Run 30-prompt offline verification harness (Gate G5.1; alias: verify)
  stage5-runc       Apply vLLM LiLiCorr patch & run Stage 5 Run C benchmark (set K_VALUES="3 5 7" for k-sweep)
  compare           Compare Run A vs Run B vs Run C benchmark metrics

Environment overrides:
  EXP_ROOT=/mnt/exp  PROMPTS_PATH=<auto 90/10 or 100k>  TEACHER_MODE=vllm_inline
  CUDAGRAPH_MODE=FULL_AND_PIECEWISE  REASONING_EFFORT=high  K_VALUES=7  ARM=<run_a_ar|run_b_dspark>
  LILICORR_CACHE_ROOT=~/.cache/lilicorr_sm_120  DONE_FLAG=/mnt/exp/logs/<cmd>.done
EOF
    ;;

  *)
    echo "ERROR: Unknown command '${cmd}'. Run '$0 --help' for usage." >&2
    exit 1
    ;;
esac
