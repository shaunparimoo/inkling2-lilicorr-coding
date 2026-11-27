# Coding-Specialized LiLiCorr Speculative Decoding Drafter for `thinkingmachines/Inkling-2-Mini`

Execution-ready codebase and 6-notebook Google Colab Pro+ (`colab-mcp`) orchestration suite for training, verifying, and benchmarking a coding-specialized **DFlash + 2-layer LiLiCorr** speculative decoding drafter against:

- **Run A (AR Baseline):** Pure autoregressive `thinkingmachines/Inkling-2-Mini` ($\tau \equiv 1.000$).
- **Run B (Official Bundled DSpark):** Bundled `mtp.safetensors` (`"method": "dspark"`, $k=7$, `"draft_sample_method": "probabilistic"`, `"enable_adaptive_verification": false`).
- **Run C (Custom Coding LiLiCorr):** Native vLLM V1 `DFlashSpeculator` + LiLiCorr correlator (`dflash_block_size = 8`, $k=7$).

See [docs/refined_experiment_plan.md](docs/refined_experiment_plan.md) for the complete cross-audited specification, Go/No-Go gates (`G0.1`–`G5.3`), and statistical protocol, and [configs/experiment.yaml](configs/experiment.yaml) for the single source of truth of all locked parameters.

## Locked Decisions

1. **Primary Target Milestone:** Execute through **Gate 2 (25K traces × 2 epochs, ~39.8h GPU / ~393 CUs)** before deciding on optional Gate 3 (100K traces).
2. **Hybrid Hardware Routing (`G4` + `H100` + `CPU High-RAM`):**
   - **CPU High-RAM (~0.2 CU/hr):** Stage 1 prompt curation, hydration, deduplication, and zero-hit decontamination.
   - **RTX PRO 6000 Blackwell (`G4`, `sm_120`, 96 GB, ~8.7 CU/hr):** Locked serving & trace-generation SKU across **Stages 0, 2 (Runs A & B), 3 (Pure AR traces), and 5 (Run C + diagnostics)** to guarantee zero cross-SKU numerical drift (native NVFP4) and strict A/B/C hardware parity.
   - **H100 SXM5 (`sm_90`, 80 GB, ~18.0 CU/hr):** Primary **Stage 4 Option A (HF BF16 Online)** training runtime (`B=2, grad_accum=64`, ~1.85× faster BF16 wall-clock), with automatic fallback to `G4` (`B=4, grad_accum=32`) or `G4` Option C (vLLM NVFP4 anchor-only ring buffer) per Gate `G0.4`.
3. **Draft Block Size & Sweep:** Locked `dflash_block_size = 8` ($k = 7$) for strict 1:1 parity with bundled DSpark; Stage 5 diagnostics sweep $k \in \{3, 5, 7\}$.
4. **Competitive Coding Dataset:** `nvidia/OpenCodeReasoning-2` (`split="python"` + `split="cpp"`, ungated `CC-BY-4.0`, hydrated from upstream TACO/APPS/CodeContests/CodeForces and deduplicated by unique problem ID before sampling).
5. **Numerics Contract:** Strict FP32 **soft-cap-before-mask**: `lm_head(h).float()` $\rightarrow$ `30.0 * tanh(x / 30.0)` $\rightarrow$ `x[..., 200058:] = -inf`, applied identically in Stage 4 chunked KL training (`chunk_size = 1024`) and Stage 5 `DFlashSpeculator`.

## 6-Notebook Colab MCP Workflow

All core logic lives in versioned scripts under `src/` and `tests/`; notebooks under `notebooks/` are thin 5-cell orchestration wrappers designed for `colab-mcp` resilience (non-blocking detached jobs, atomic JSON heartbeats, GPU-zero teardown, and 20-hour soft-stop watchdog):

| Notebook | Runtime SKU | Stage & Purpose |
| :--- | :--- | :--- |
| `00_setup_verify.ipynb` | `G4` (+ 10m `H100` `G0.4`) | Shared `cu128` (`sm_90`+`sm_120`) wheelhouse, live audit, tap parity (`G0.3`), kill-and-resume proof (`G0.5`) |
| `01_curate_prompts.ipynb` | `CPU High-RAM` | 100K prompt blend, `OpenCodeReasoning-2` hydration, MinHash dedup, zero-hit eval decontam (`G1.1`) |
| `02_baseline_eval.ipynb` | `G4` (locked) | Stage 2 baselines Run A (AR) & Run B (DSpark), canonical multi-turn/self-repair freeze (`G2.1`) |
| `03_generate_traces.ipynb` | `G4` (locked) | Stage 3 Pure AR offline vLLM trace generation into resumable 2,500-prompt Parquet+zstd shards (`G3.1`) |
| `04_train_lilicorr.ipynb` | `H100` (Option A) / `G4` | Stage 4 ModelOpt DFlash + LiLiCorr training, draft-only checkpoints (`< 10 GB`), HF export (`G4.1`–`G4.2`) |
| `05_vllm_eval.ipynb` | `G4` (locked) | Stage 5 pre-vLLM offline verification (`G5.1`), native vLLM `DFlashSpeculator` Run C (`G5.2`), paired bootstrap comparison (`G5.3`) |

## Security Note (`HF_TOKEN`)

- **Never** hardcode Hugging Face tokens (`hf_...`) or API keys in notebooks, scripts, configs, or git history.
- Store your approved `HF_TOKEN` (required for gated `nvidia/Nemotron-Post-Training-Dataset-v2`) in **Google Colab Secrets** under the key `HF_TOKEN`, or export `HF_TOKEN` in your local environment.
- `src/colab_ops.py:load_hf_token()` reads `os.environ["HF_TOKEN"]` or `google.colab.userdata.get("HF_TOKEN")` dynamically at runtime.

## Local Development & Tests

```bash
python3 -m pytest
```
