# Refined Experiment Handoff & Verification Playbook: Coding-Specialized LiLiCorr Speculative Decoding Drafter for `thinkingmachines/Inkling-2-Mini`

**Target Runtimes (Google Colab Pro+ via `colab-mcp`):**
* **Primary Serving / Trace-Gen GPU (`G4`):** 1× NVIDIA RTX PRO 6000 Blackwell Server Edition (`sm_120`, 96 GB GDDR7 ECC, 1,597 GB/s, ~503 TFLOPS BF16 / 2,000 TFLOPS native FP4, 48 vCPU, 176 GB RAM, ~253 GB NVMe, ~8.7 CU/hr, 24h cap)
* **Primary Stage 4 Option A Training GPU (`H100`):** 1× NVIDIA H100 SXM5 (`sm_90`, 80 GB HBM3 ECC, 3,350 GB/s, 989 TFLOPS BF16, 12 vCPU, 230 GB RAM, ~230 GB SSD, ~18.0 CU/hr, 24h cap)
* **Stage 1 Data Curation Runtime:** Colab **CPU High-RAM** (8 vCPU, ~51 GB RAM, ~0.2 CU/hr)  
**Persistent Root:** `/content/drive/MyDrive/inkling2_lilicorr_exp/` (requires $\ge 100\text{ GB}$ Google One plan; 15 GB free Drive will fail)  
**Status:** Execution-ready, cross-audited specification. Every stage includes runnable commands, MCP-safe Colab notebook patterns, failure-mode fallbacks, and binding Go/No-Go gates (`G0.1`–`G5.3`).

> [!IMPORTANT]
> **Locked Decisions (User-Confirmed):**
> 1. **Primary Target & Hardware Routing:** Execute to **Gate 2 Milestone (25K traces × 2 ep, ~39.8h GPU / ~393 CUs)** before deciding on Gate 3 (100K). Lock **Blackwell RTX PRO 6000 (`G4`, `sm_120`)** for all generation (Stage 3) & serving (Stages 2 & 5), **H100 (`sm_90`)** for Stage 4 Option A BF16 training, and **CPU High-RAM** for Stage 1.
> 2. **Storage & HF Access:** $\ge 100\text{ GB}$ Google Drive + `HF_TOKEN` stored in Colab Secrets with approved gated access to `nvidia/Nemotron-Post-Training-Dataset-v2`.
> 3. **Draft Block Size:** **`dflash_block_size = 8`** ($k = 7$, strict 1:1 parity with bundled DSpark; sweep $k \in \{3, 5, 7\}$ in Stage 5 diagnostics).
> 4. **Competitive Coding Dataset:** **`nvidia/OpenCodeReasoning-2`** (`split="python"` + `split="cpp"`, ungated `CC-BY-4.0`, swapped from v1 `nvidia/OpenCodeReasoning`).

---

## 1. Executive Critique Changelog (What Changed from Original Handoff & Why)

| # | Original Handoff Assumption | Bug / Blocker Caught | Binding Fix in This Playbook |
| :-: | :--- | :--- | :--- |
| **1** | Reasoning blocks use `<think>...</think>` delimiters | `Inkling-2-Mini` uses native special tokens (`<\|content_thinking\|>`, `<\|content_text\|>`, `<\|end_message\|>`) and `reasoning_effort` (default `high=0.9`); regex-stripping `</think>` or saving only `message.content` silently destroys reasoning alignment. | Enable `--reasoning-parser inkling` across Runs A/B/C; measure TTFT on first `delta.reasoning_content` or `delta.content`; feed `message.content` to EvalPlus; use `stop_token_ids=[CONTENT_TEXT_TOKEN_ID]` for causal split; store raw `prompt_token_ids` + `completion_token_ids` in Stage 3/4. |
| **2** | HF online training fits easily (~19.5 GB target + `B=4..8` full logits) | HF `transformers` dequantizes NVFP4/MXFP8 to BF16 (**19.5 GB $\rightarrow$ 52.8 GB**), and unchunked `[B, 4096, 201024]` FP32 logits cost **13.17 GB/tensor** (`B=4`) or **26.35 GB** (`B=8`) (**65.9–92.2 GB** peak) $\rightarrow$ guaranteed OOM. | Slice hidden states to sampled assistant anchor+block positions *before* `lm_head` **AND** chunk `lm_head` + FP32 soft-cap + KL/CE over `C=1024` tokens (`<3.5 GB`); set `use_cache=False`, delete ViT, use `B=2, grad_accum=64` on `H100` (or `B=4, grad_accum=32` fallback on `G4`); fallback to Option C anchor-only ring buffer on `G4` if Gate `G0.4` fails. |
| **3** | Apply soft-cap `30.0` and mask padded vocab `>= 200058` (order unspecified) | Masking to `-inf` *before* `30*tanh(x/30)` yields finite `-30.0` (leaking probability mass), and `tanh` in BF16 suffers severe quantization near saturation. | Enforce strict FP32 **soft-cap-before-mask**: `lm_head(h).float()` $\rightarrow$ `30.0 * tanh(x / 30.0)` $\rightarrow$ `x[..., 200058:] = -inf`, identically in Stage 4 training and Stage 5 `DFlashSpeculator`. |
| **4** | Run B DSpark: `{"method": "dspark", "num_speculative_tokens": 7}` | Omitting `"draft_sample_method": "probabilistic"` defaults to `"greedy"`, artificially depressing bundled DSpark's $\tau$ at `T=1.0`; unpinned adaptive verification confounds fixed-$k$ parity. | Lock Run B to `{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}` (matching Thinking Machines' official vLLM recipe). |
| **5** | Copy `Inkling2DSparkModel` to create `Inkling2LiLiCorrModel` | `Inkling2DSparkModel` is coupled to a sequential Markov RNN head + confidence head, whereas vLLM V1 already ships native LiLiCorr (`DFlashSpeculator` + `DFlashSlidingWindowManager`). | Use vLLM V1's native `lilicorr` / `DFlashSpeculator` stack and patch only the missing `Inkling2ForConditionalGeneration` touchpoints (`SupportsEagle3` taps `[5, 23, 41, 48]`, FP32 soft-cap+mask, BF16/FP32 correlator weights, CUDA graph capture). |
| **6** | 25% `OpenCodeReasoning` v1 (Python/C++) + 15% `Daring-Anteater` (multi-turn coding) | `OpenCodeReasoning` v1 is Python-only (`split_0` has only 28,319 unique problems); `OpenCodeReasoning-2` adds C++ (`python` ~1.42M + `cpp` ~1.1M, **34,799** unique problems) but leaves `question` blank/placeholder requiring upstream hydration; `Daring-Anteater` (~99.5K general chat) cannot yield 15.2K coding dialogues; `Nemotron-v2` is gated; severe LCB contamination risk. | Run Stage 1 on **CPU High-RAM** with rebalanced blend: 35% `Nemotron-v2` (`code`, requires `HF_TOKEN`) + **20% hydrated & deduped `nvidia/OpenCodeReasoning-2` (Python + C++)** + 25% `Magicoder-OSS-Instruct-75K` + 20% multi-turn (`m-a-p/Code-Feedback` + `Nemotron-v2` multi-turn). Enforce upstream hydration, pre-sampling dedup, and zero-hit decontamination. |
| **7** | Single-run `T=1.0` TPS/$\tau$/TTFT only (no `pass@1` or `T=0.0` parity) | High `<\|content_thinking\|>` trajectory variance confounds single-run `T=1.0` TPS/$\tau$; a buggy wrapper can report high $\tau$/TPS while silently corrupting outputs. | Dual-regime evaluation (**Greedy `T=0.0`** + **Stochastic `T=1.0`** multi-seed) with mandatory **EvalPlus `pass@1` losslessness gate**, `T=0.0` exact-match parity, paired prompt/cluster bootstrap 95% CIs, and pre-vLLM 30-prompt offline verification harness. |
| **8** | Implicit single-session budget, direct Drive writes, 10K JSONL shards, 500-step ckpts | Full 100K × 3 ep takes **~115–130 GPU hours on `G4`-only** (~96–104h hybrid `G4`+`H100`, 4–6 Colab sessions, ~1,000+ CUs); direct FUSE writes risk silent corruption; saving frozen target blows Drive quota (78–177 GB). | Enforce **Staged Scaling Gates** (Gate 0 Pilot $\rightarrow$ Gate 1 5K $\rightarrow$ Gate 2 25K × 2 ep full decision milestone [~39.8h hybrid `G4`+`H100`; ~45h w/ buffer] $\rightarrow$ optional Gate 3 100K [~96–104h hybrid]), 2,500-prompt Parquet+zstd shards, draft-only ckpts (`6.3 GB`, `limit=2`, every 100/250 steps), atomic NVMe$\rightarrow$Drive sync + `sha256`, and 20h soft-stop watchdog. |
| **9** | Unaligned `block_size` vs. $k$-sweep & unpinned bulk Stage 3 engine | LiLiCorr fixed slot embeddings enforce `k <= block_size - 1` ($k > 7$ crashes DSpark and `block_size=8` LiLiCorr); DSpark hurts throughput at high batch (`128–256`); `max_model_len=3072–4096` truncates `high`-effort reasoning traces. | Lock `dflash_block_size = 8` ($k=7$) for 1:1 DSpark parity and sweep $k \in \{3, 5, 7\}$. Run Stage 3 via Pure AR offline `vllm.LLM.generate` (`max_num_seqs=128–256`, NO DSpark, `max_tokens=6144`, `max_model_len=8192`), switching globally to `reasoning_effort="medium"` if pilot truncation $>15\%$. |
| **10** | Naive decoder pre-hook for `[5, 23, 41, 48]` | Visit 48 is post-final-`RMSNorm` (cannot be caught by decoder pre-hook); `Inkling2AttnRes` / rank-64 inter-pass controllers create boundary ambiguity; left-padding leaks into causal `conv1d`; exceptions corrupt visit counters. | Capture Visit 48 via post-hook on `language_model.norm`; reset counter in outer `language_model` pre-hook with `try/finally` assert `visit == 48`; enforce right-padding only; verify cosine similarity $\ge 0.999$ against vLLM native taps in Gate `G0.3`. |
| **11** | Unpinned LiveCodeBench, uncanonicalized multi-turn, no OOD control | Pooling LCB `code_generation` with `self_repair` conflates regimes; on-policy multi-turn drift breaks A/B/C comparability; coding specialization may hurt general chat/math. | Pin LCB `release_v6` post-cutoff (`code_generation` 150 vs. frozen `self_repair` 100 as separate rows); freeze canonical multi-turn histories from Run A (`--enable-prefix-caching` uniformly ON, server reset between suites); add OOD control (MT-Bench T1 + GSM8K). |

---

## 2. Fact-Check Ledger (`VERIFIED` vs. `STAGE-0-VERIFY`)

| Claim / Component | Status | Verified Detail or Mandatory Stage 0 Check |
| :--- | :---: | :--- |
| **`thinkingmachines/Inkling-2-Mini` architecture** | `VERIFIED` | Looped MoE (Nov 2026), 26.4B total / ~3.4–3.5B unique active (~5.4B effective across loops), 24 physical layers with `loop_config` (`core_start: 6`, `core_end: 18`, `num_passes: 3` = 48 visits), `Inkling2AttnRes`, gated rank-64 inter-pass controllers, short causal convs. |
| **Dimensions, vocab & soft-cap** | `VERIFIED` | `hidden_size: 2304`, `vocab_size: 201024`, `unpadded_vocab_size: 200058`, `final_logit_softcapping: 30.0`. *(Verify in Stage 0 whether keys sit top-level or under `config.text_config`.)* |
| **Reasoning parser & `reasoning_effort`** | `VERIFIED` | `--reasoning-parser inkling`; `reasoning_effort` levels: `none=0.0`, `minimal=0.1`, `low=0.2`, `medium=0.7`, `high=0.9` (default), `xhigh/max=0.99`. |
| **Exact Inkling special token IDs & multi-turn stripping** | `STAGE-0-VERIFY` | Inspect `tokenizer_config.json` and `chat_template.jinja` live to lock exact token IDs for `<\|content_thinking\|>`, `<\|content_text\|>`, `<\|end_message\|>` and confirm whether prior thinking blocks are stripped in multi-turn history. |
| **Bundled DSpark (`mtp.safetensors`)** | `VERIFIED` | Served via `--speculative-config '{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}'`. *(Verify `sm_120` kernel execution live in Gate `G0.2`.)* |
| **`NVIDIA/Model-Optimizer` LiLiCorr** | `VERIFIED` | `arXiv:2608.20530`, `dflash_architecture_config.projector_type: lilicorr`, `modelopt_recipes/general/speculative_decoding/lilicorr.yaml`. |
| **`hf_online_lilicorr.yaml` path & VLM loader support** | `STAGE-0-VERIFY` | `hf_online_lilicorr.yaml` was not found in public indices; inspect cloned `NVIDIA/Model-Optimizer` repo live for exact launcher YAML, loss weight keys, `AutoModelForMultimodalLM` support, and anchor-slicing before `lm_head`. |
| **vLLM V1 native `lilicorr` / `DFlashSpeculator`** | `VERIFIED` | Native `DFlashSpeculator` + `DFlashSlidingWindowManager`; `num_speculative_tokens <= block_size - 1`; `"draft_sample_method": "probabilistic"` auto-falls back to argmax at `T=0.0`. |
| **`DFlashSpeculator` soft-cap/mask & `Inkling2` `SupportsEagle3`** | `STAGE-0-VERIFY` | Inspect installed vLLM source (`vllm/v1/worker/gpu/spec_decode/dflash/speculator.py`, `vllm/config/speculative.py`, `vllm/models/inkling2/`) to confirm exact `method` string, `SupportsEagle3` taps, and whether `compute_logits` or raw `lm_head` is called. |
| **`nvidia/OpenCodeReasoning-2`** | `VERIFIED` | Public (`CC-BY-4.0`, **ungated**); ~2.5M rows across `split="python"` (~1.42M) and `split="cpp"` (~1.1M) derived from **34,799 unique problems** (TACO, APPS, CodeContests, CodeForces/open-r1). Raw `question` column is left blank/placeholder (`"-"`) and requires external hydration via `dataset`/`id` (e.g., `NVIDIA-NeMo/Skills` `prepare_questions.py`). |
| **`OpenCodeReasoning-2` live schema & hydration join** | `STAGE-0-VERIFY` | Verify exact `load_dataset("nvidia/OpenCodeReasoning-2", split="python"\|"cpp")` column names (`question`, `dataset`/`source`, `id`/`question_id`), upstream hydration join hit rate ($\ge 95\%$) against TACO/APPS/CodeContests/CodeForces, and exact post-hydration unique problem count before Stage 1 sampling. |
| **`nvidia/Daring-Anteater` vs. `m-a-p/Code-Feedback`** | `VERIFIED` | `Daring-Anteater` (~99.5K general chat) cannot yield 15.2K coding dialogues; replace with `m-a-p/Code-Feedback` (~66.4K Apache-2.0 multi-turn coding/debugging). |
| **`nvidia/Nemotron-Post-Training-Dataset-v2` (`code`)** | `VERIFIED` | **Gated** on Hugging Face (`"SFT"` config, `code` split ~175K rows); requires terms acceptance + `HF_TOKEN` before Stage 1. |
| **Colab `G4` vs. `H100` hardware & CU rates** | `VERIFIED` | `G4` (`RTX PRO 6000`, `sm_120`, 96 GB GDDR7, 1,597 GB/s, ~503 TFLOPS BF16 / 2,000 TFLOPS native FP4, ~8.7 CU/hr) vs. `H100` (`SXM5`, `sm_90`, 80 GB HBM3, 3,350 GB/s, 989 TFLOPS BF16, no native FP4 / Marlin W4A16 fallback, ~18.0 CU/hr). Both require `cu128` wheels + GPU-arch-isolated kernel caches. |

---

## 3. Objective, Experimental Arms & Locked Controls

### 3.1 Experimental Arms
All three arms serve `thinkingmachines/Inkling-2-Mini` on the exact same hardware, software versions, and locked server flags:

| Arm | Speculative Config (`--speculative-config`) | Role |
| :--- | :--- | :--- |
| **Run A (AR Baseline)** | *(None — speculative decoding disabled)* | Ground-truth lossless target distribution & throughput denominator ($\tau \equiv 1.000$). |
| **Run B (Official Bundled DSpark)** | `'{"method": "dspark", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic", "enable_adaptive_verification": false}'` | Official general-purpose bundled `mtp.safetensors` drafter (`draft_block_size = 8`, $k = 7$). |
| **Run C (Custom Coding LiLiCorr)** | `'{"method": "lilicorr", "model": "/content/work/final_lilicorr_export", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}'` | Custom coding-specialized DFlash + 2-layer LiLiCorr lattice correlator (`dflash_block_size = 8`, $k = 7$) via native vLLM V1 `DFlashSpeculator`. |

> [!NOTE]
> Verify in Stage 0 (`G0.2`) whether the installed vLLM build expects `"method": "lilicorr"` or `"method": "dflash"` with `"draft_speculator_method": "lilicorr"`. At `T=0.0`, `"probabilistic"` automatically falls back to argmax per vLLM docs (or pass `"greedy"` explicitly for `T=0.0` runs if Stage 0 inspection shows any divergence).

### 3.2 Locked vLLM Server Flags (100% Identical Across Runs A, B, and C)
```bash
vllm serve thinkingmachines/Inkling-2-Mini \
  --host 127.0.0.1 --port 8000 \
  --limit-mm-per-prompt '{"image": 0}' \
  --reasoning-parser inkling \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.85 \
  --enable-prefix-caching \
  --enable-chunked-prefill \
  --kv-cache-dtype auto \
  --compilation-config '{"cudagraph_mode": "PIECEWISE"}' \
  --disable-log-requests \
  --seed 42
```
* **CUDA Graphs:** Use identical `--compilation-config` (`PIECEWISE` or `FULL_AND_PIECEWISE` confirmed in Gate `G0.2`) across A, B, and C. **Never** run Run C with `--enforce-eager` while A/B use CUDA graphs (eager mode penalizes 48-visit looped MoE decode by 2×–4× at `c=1`).
* **Prefix Caching:** Keep `--enable-prefix-caching` **uniformly ON** across all arms and suites; restart/reset the vLLM server between benchmark suites so prior suites do not pollute KV cache state, and log `prefix_cache_hits / prefix_cache_queries` per turn.
* **Locked `reasoning_effort`:** Pin identically across Stages 2, 3, and 5 (`high = 0.9` default; switch globally to `medium = 0.7` only if Stage 3's 200-prompt pilot exceeds 15% truncation at `max_tokens=6144`).
* **Locked Block Size:** **`dflash_block_size = 8`** ($k = 7$, user-locked) for strict 1:1 parity with bundled DSpark; sweep $k \in \{3, 5, 7\}$ in Stage 5 diagnostics (never pass $k > 7$ to bundled DSpark or `block_size = 8` LiLiCorr).

---

## 4. Hardware Routing, Compute Budget, Environment & Colab MCP Operations

### 4.1 Optimal Per-Stage GPU Routing (CPU High-RAM vs. RTX PRO 6000 `G4` vs. `H100`)

> [!IMPORTANT]
> **Strict Serving Hardware-Lock Rule:** Runs A (AR), B (Bundled DSpark), and C (Custom LiLiCorr) **MUST** execute on the **exact same GPU SKU** (enforced by Cell-1 SKU assertions and `run_metadata.json` diff in `G2.1`/`G5.3`). Furthermore, **Stage 3 trace generation MUST match the Stage 2/5 serving SKU**: Blackwell native NVFP4 (`W4A4` E2M1 micro-block-16) and Hopper Marlin W4A16 (`W4A16` dequantized into BF16) are **not numerically equivalent**, so cross-SKU trace generation introduces off-policy logit drift that depresses $\tau$.

| Stage | Optimal Colab Runtime | Fallback Runtime | Rationale (VRAM, Kernels, Speed & CU Cost) |
| :--- | :--- | :--- | :--- |
| **Stage 0: Setup & Audit** | **`G4` (RTX PRO 6000, `sm_120`)** *(+ 10-min `H100` `G0.4` check)* | `H100` (`sm_90`) | Builds shared `cu128` wheelhouse (`sm_90` + `sm_120`), verifies native NVFP4 + DSpark CUDA graphs on `G4` (`G0.2`), and validates `H100` Stage 4 `B=2` VRAM headroom (`G0.4`). |
| **Stage 1: Data Curation & Decontam** | **CPU High-RAM** (~0.2 CU/hr) | Standard CPU | Zero GPU needed; 51 GB RAM handles MinHash LSH + 100K streaming at ~0.2 CUs total (vs. 8.7–18 CUs on GPU). |
| **Stage 2: Baselines (Runs A & B)** | **`G4` (RTX PRO 6000, `sm_120`)** *(Locked Primary)* | `H100` *(if `G0.2` fails `sm_120`)* | Native Blackwell NVFP4 Tensor Cores + 96 GB KV-cache headroom + 2.07× lower CU/hr (~8.7 vs. ~18.0 CU/hr). H100's Marlin W4A16 fallback rarely delivers >2× speedup to justify its 2.07× CU rate. |
| **Stage 3: Bulk On-Policy Traces** | **`G4` (RTX PRO 6000, `sm_120`)** *(Locked to Serving SKU)* | `H100` *(only if Stage 2/5 locked to `H100`)* | High-batch Pure AR (`max_num_seqs=128–256`) is compute + KV-capacity bound: `G4` has 2,000 TFLOPS native FP4, 96 GB VRAM (+25–30% more concurrent 8K sequences), 2×–3× better token/CU, and 0 numerical drift vs. Stage 5. |
| **Stage 4: Online Training (Option A — HF BF16)** | **`H100` (`sm_90`, 80 GB)** at `B=2, grad_accum=64` | **`G4`** at `B=4, grad_accum=32` *(if `H100` > 74 GB)* | HF teacher runs in **BF16** (52.8 GB weights; FP4 Tensor Cores unused). `H100` delivers **~1.97× BF16 TFLOPS** (989 vs. 503), **2.10× HBM3 bandwidth**, and mature `sm_90` FA3/ModelOpt kernels $\rightarrow$ **~1.85× faster wall-clock** at nearly identical CU cost (~1.05–1.10× CUs). Peak VRAM on `H100` at `B=2` is **~70.6 GB** (~9.0 GB headroom). |
| **Stage 4: Fallback (Option C — Ring Buffer)** | **`G4` (RTX PRO 6000, `sm_120`)** | — | If `G0.4` falls back to vLLM NVFP4 anchor extraction, `G4` runs native FP4 extraction (matching Stage 3/5) + fast drafter-only training at half the CU/hr of `H100`. |
| **Stage 5: Offline Verify, vLLM & Run C** | **`G4` (RTX PRO 6000, `sm_120`)** *(Locked to Stage 2 SKU)* | `H100` *(only if Stage 2 locked to `H100`)* | Strict same-SKU parity with Runs A & B (`G5.3` hard gate). |

### 4.2 Multi-Arch (`sm_120` + `sm_90`) Environment, Arch-Isolated Caches & `< 3`-Minute Bootstrap
* **Shared `cu128` Wheelhouse (`wheelhouse_cu128/`):** PyTorch `cu128` (`torch>=2.7/2.8+cu128`) ships fatbins supporting **both** Hopper (`sm_90`) and Blackwell (`sm_120`), allowing one Drive wheelhouse to bootstrap both `G4` and `H100` in `< 3 min`.
* **Kernel Compatibility Rules:** Do **not** force `sm_100a` datacenter Blackwell kernels on `G4` (`sm_120`). Use PyTorch `cu128` native SDPA (`cudnn`/`flash`) for ModelOpt training (FA3/SDPA on `H100` `sm_90`) and vLLM's built-in `FlashInfer` / `CUTLASS` kernels for serving.
* **Mandatory GPU-Arch-Keyed Caches (Prevents Cross-GPU Binary Poisoning):** Switching between `H100` (`sm_90`) and `G4` (`sm_120`) MUST isolate Triton, TorchInductor, vLLM `torch.compile`, and FlashInfer caches by compute capability:
```bash
# Session 1 (one-time wheelhouse build on G4):
pip install -q uv
mkdir -p /content/drive/MyDrive/inkling2_lilicorr_exp/wheelhouse_cu128
uv pip download --dest /content/drive/MyDrive/inkling2_lilicorr_exp/wheelhouse_cu128 \
  --extra-index-url https://download.pytorch.org/whl/cu128 \
  -r /content/drive/MyDrive/inkling2_lilicorr_exp/requirements.lock

# Every session (G4 or H100 — <3 min cold restore + arch-isolated caches):
pip install -q uv
uv pip install --system --no-index \
  --find-links /content/drive/MyDrive/inkling2_lilicorr_exp/wheelhouse_cu128 \
  -r /content/drive/MyDrive/inkling2_lilicorr_exp/requirements.lock
GPU_ARCH=$(python -c "import torch; m,n=torch.cuda.get_device_capability(0); print(f'sm_{m}{n}')")
python -c "import torch; archs=set(torch.cuda.get_arch_list()); assert {'sm_90','sm_120'}.issubset(archs), archs"
export TRITON_CACHE_DIR="/content/work/cache_${GPU_ARCH}/triton"
export TORCHINDUCTOR_CACHE_DIR="/content/work/cache_${GPU_ARCH}/inductor"
export VLLM_CACHE_ROOT="/content/work/cache_${GPU_ARCH}/vllm"
export FLASHINFER_WORKSPACE_BASE="/content/work/cache_${GPU_ARCH}/flashinfer"
export PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True"
```

### 4.3 Staged Scaling Milestones & Revised Wall-Clock / CU Budget (Hybrid `G4` + `H100` Routing)
Do **not** commit 100+ GPU hours blind. Routing Stage 4 Option A to **`H100`** (~18.0 CU/hr, ~1.85× faster BF16) while keeping Stages 0/2/3/5 on **`G4`** (~8.7 CU/hr) and Stage 1 on **CPU High-RAM** (~0.2 CU/hr) cuts total wall-clock time by **~4h at Gate 2** and **~15–22h at Gate 3** for only **~+2–4% total CUs**:

| Milestone / Stage | Scope & GPU Routing | Est. Wall-Clock (GPU hrs) | Cumulative GPU hrs | Colab Sessions | Est. CUs (Hybrid `G4`+`H100`) | Decision Gate |
| :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| **Gate 0: Setup & Stage 1** | Wheelhouse, audit, tap parity, resume proof (**G4**, ~2.5h) + 10-min `H100` `G0.4` check; 100K curation (**CPU High-RAM**, ~1h, 0.2 CU) | **2.7h** | 2.7h | Session 1A | ~25 | Pass `G0.1`–`G0.5` & `G1.1` |
| **Gate 1: 5K Signal Pilot** | 5K traces (**G4**, ~2h) + 1 ep train (**H100**, ~0.6h) + Offline Harness & mini-bench (**G4**, ~2.5h) | **5.1h** | 7.8h | Session 1B | ~50 | Confirm $\tau_{\text{lilicorr}} > \tau_{\text{dflash}}$ & competitive vs. DSpark |
| **Gate 2: Primary Target Milestone (25K × 2 ep)** | Stage 2 A+B (**G4**, 12.2h) + 20K traces (**G4**, 9h) + 25K×2 ep train (**H100**, **~4.3h** vs. 8h G4) + Stage 5 Run C (**G4**, 6.5h) | **~32.0h** | **~39.8h** *(~45h w/ buffer)* | Sessions 2–3 | ~318 *(~393 cum.)* | Statistically significant TPS & $\tau$ win over DSpark. **Primary target — STOP HERE if val-KL / $\tau$ saturated!** |
| **Gate 3: Full Scale (100K × 2–3 ep)** | *Optional (only if Gate 2 shows headroom):* +75K traces (**G4**, 35h, 2 sess) + 100K×2–3 ep train (**H100**, **~16.5–24.5h**, 1–2 sess vs. 31–46h G4) + Final Run C (**G4**, 4.7h) | **~56–64h** | **~96–104h** *(vs. 115–130h G4-only)* | Sessions 4–6 | ~642–786 *(~1,035–1,179 cum.)* | Paper-grade 100K final table |

### 4.4 Google Colab Notebook + `colab-mcp` Execution Architecture
Because `colab-mcp` (`open_colab_browser_connection`) connects the agent to a live Colab browser session over a local WebSocket (with 30–60s MCP tool timeouts and potential transient disconnects), **never execute long-running servers or multi-hour training/benchmarking synchronously in a foreground cell.**

1. **Thin-Notebook / Versioned-Script Pattern:** Store all real Python code in `/content/drive/MyDrive/inkling2_lilicorr_exp/src/*.py` (`colab_ops.py`, `stage0_inspect.py`, `curate_prompts.py`, `generate_traces.py`, `train_lilicorr.py`, `offline_verify.py`, `benchmark_vllm.py`, `compare_runs.py`) and `tests/test_inkling2_lilicorr.py`. Notebooks (`/content/drive/MyDrive/inkling2_lilicorr_exp/notebooks/`) contain only thin 5-cell orchestration wrappers:
   * `00_setup_verify.ipynb` (**G4** + brief **H100** `G0.4` check)
   * `01_curate_prompts.ipynb` (**CPU High-RAM**)
   * `02_baseline_eval.ipynb` (**G4** — locked serving SKU, Runs A & B)
   * `03_generate_traces.ipynb` (**G4** — locked serving SKU, Pure AR traces)
   * `04_train_lilicorr.ipynb` (**H100** Option A BF16, or **G4** Option C / VRAM fallback)
   * `05_vllm_eval.ipynb` (**G4** — locked serving SKU, offline harness + vLLM Run C + `compare_runs.py`)
2. **Cell-1 Runtime SKU Assertion Gate & Colab Secrets:** Every notebook's Cell 1 mounts Drive, pulls `HF_TOKEN` from Colab Secrets (`google.colab.userdata.get('HF_TOKEN')`, never hardcoded), configures `GPU_ARCH`-keyed caches, and halts immediately if attached to the wrong GPU:
   ```python
   import os, torch
   from google.colab import drive, userdata
   drive.mount("/content/drive", force_remount=False)
   EXPECTED_SKU = "RTX PRO 6000"  # "CPU" in 01, "H100" in 04 (Option A), "RTX PRO 6000" in 00/02/03/05
   gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
   assert EXPECTED_SKU in gpu_name, f"WRONG RUNTIME SKU! Expected {EXPECTED_SKU}, got {gpu_name}"
   os.environ["HF_TOKEN"] = userdata.get("HF_TOKEN")
   ```
3. **Non-Blocking Background `vllm serve` & GPU-Zero Teardown (`colab_ops.py`):**
   * Launch `vllm serve` via `subprocess.Popen(cmd, start_new_session=True, stdout=open("/content/logs/vllm_<arm>.log", "w"), stderr=subprocess.STDOUT)` and persist `pgid` to `/content/logs/vllm.pid`.
   * Poll `GET http://127.0.0.1:8000/health` in bounded `<= 20s` MCP-safe steps (checking `proc.poll() is None` to fast-fail with the last 40 log lines if vLLM exits).
   * Before switching arms (`Run A -> Run B`) or resetting prefix cache between suites, tear down cleanly via `os.killpg(pgid, signal.SIGTERM)` $\rightarrow$ 15s wait $\rightarrow$ `SIGKILL`, and **assert `nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits` `< 500 MiB`** before starting the next server.
4. **Detached Long-Running Jobs & Short Heartbeat Polling:**
   * Launch Stage 2/3/4/5 scripts detached (`nohup python src/<script>.py ... > /content/logs/<stage>.log 2>&1 < /dev/null & echo $! > /content/logs/<stage>.pid`).
   * Every long-running script writes an atomic JSON heartbeat (`/content/logs/<stage>_heartbeat.json` every 10 steps / 250 prompts) with `{pid, status, progress_pct, step_or_shard, tok_per_sec, vram_gb, elapsed_h, eta_h, last_drive_sync_utc}`.
   * A `< 2s` status-polling cell checks `kill -0 $PID`, prints `heartbeat.json`, `nvidia-smi` utilization/VRAM, and `tail -n 20 /content/logs/<stage>.log` — completely resilient to transient `colab-mcp` disconnects.
5. **Preventing Output Flooding & Async Event-Loop Collisions:**
   * Export `TQDM_DISABLE=1`, `HF_HUB_DISABLE_PROGRESS_BARS=1`, and `PYTHONUNBUFFERED=1` in all background scripts so ANSI progress bars never bloat `.ipynb` JSON or overflow MCP response limits.
   * Always run async `benchmark_vllm.py` in a standalone subprocess (`python src/benchmark_vllm.py ...`), never via `asyncio.run(...)` inside IPython's running event loop.

### 4.5 Google Drive Storage Budget & Atomic Sync Operations
| Artifact | Format | Persistent Drive Size | Hazard / Guardrail |
| :--- | :--- | :---: | :--- |
| Stage 0 Wheelhouse (`wheelhouse_cu128`, `sm_90`+`sm_120`) | `.whl` files | 3.5–4.5 GB | Enables `<3 min` cold session restore on both `G4` & `H100` |
| Stage 1 Prompts (100K + 200 held-out) | Parquet+zstd / JSONL | 0.05–0.15 GB | Keep `HF_HOME=/content/hf_cache` on local NVMe |
| Stage 3 Traces (100K, ~260M tok) | **Parquet + zstd** | 0.35–0.45 GB | 3–4× smaller than JSONL (1.2–1.5 GB); flush every 2,500 prompts |
| Stage 4 Checkpoints (**Draft-Only**, `limit=2`) | `safetensors` + FP32 AdamW | **12.6 GB** (2 × 6.3 GB) | **Hard assert `< 10 GB/ckpt`** — prevents catastrophic 26–59 GB target-weight save |
| Stage 4 Final Export (`final_lilicorr_export`) | BF16 `safetensors` | ~0.9 GB | Inference weights only |
| Stage 2 & 5 Benchmark Logs & Audits | JSONL + JSON + MD | ~0.1 GB | Per-problem append-only JSONL |
| **TOTAL Persistent Drive Required** | — | **~18–20 GB** | **Requires $\ge 100\text{ GB}$ Google One** (2 TB recommended; 15 GB free Drive fails) |

**Mandatory Atomic Local-NVMe $\rightarrow$ Drive Sync & 20-Hour Soft-Stop Watchdog:**
1. Perform **all** active I/O on local NVMe (`/content/work/`), never directly over Drive FUSE.
2. Before syncing any checkpoint, assert directory size `< 10 GB` (`du -sb`).
3. Sync atomically via checksum + hidden staging directory + atomic rename:
```bash
CKPT="step-0250"
LOCAL="/content/work/checkpoints/${CKPT}"
DRIVE="/content/drive/MyDrive/inkling2_lilicorr_exp/checkpoints"
[ "$(du -sb "$LOCAL" | cut -f1)" -lt 10737418240 ] || { echo "ERROR: ckpt >= 10 GB (target saved!)"; exit 1; }
(cd "$LOCAL" && sha256sum * > SHA256SUMS)
rsync -a --inplace "${LOCAL}/" "${DRIVE}/.staging_${CKPT}/"
sync
(cd "${DRIVE}/.staging_${CKPT}" && sha256sum -c SHA256SUMS)
mv "${DRIVE}/.staging_${CKPT}" "${DRIVE}/${CKPT}"
# Rotate: keep only the 2 most recent promoted checkpoints in Drive and local SSD
```
4. **20.0-Hour Soft-Stop Watchdog:** Every Stage 3/4 script monitors `time.monotonic() - SESSION_START`. At **20.0 hours** (4h margin before Colab Pro+'s 24h hard kill), it finishes the current shard/step, executes atomic Drive sync + `sha256sum -c`, writes `RESUME_STATE.json`, and exits `0`.

---

## 5. Target Model Architecture & Numerics Contract (`thinkingmachines/Inkling-2-Mini`)

### 5.1 Architectural Specifications
* **Backbone:** `Inkling2ForConditionalGeneration` — 26.4B total physical parameters / ~3.4–3.5B unique active MoE (~5.4B effective active across loops), mixed NVFP4/MXFP8 weights (~19.5–20 GB on disk; **~52.8 GB** if dequantized to BF16 in HF `transformers`).
* **Looped Decoder (24 Physical Layers $\rightarrow$ 48 Logical Visits):**
  * `loop_config`: `core_start: 6`, `core_end: 18`, `num_passes: 3`.
  * **Prelude (`layers[0..5]`):** Visits `0..5`.
  * **Loop Pass 1 (`layers[6..17]`):** Visits `6..17`.
  * **Loop Pass 2 (`layers[6..17]`):** Visits `18..29`.
  * **Loop Pass 3 (`layers[6..17]`):** Visits `30..41`.
  * **Coda (`layers[18..23]`):** Visits `42..47`.
  * **Post-Coda Final Norm:** Visit `48` (output of `language_model.norm` after `layers[23]`).
* **Special Subcomponents:** Block Attention Residuals (`Inkling2AttnRes`), gated rank-64 inter-pass controllers passing residual messages between passes, and custom GQA with **short causal convolutions (`conv1d`)** + per-pass KV caches/conv-states across all 48 visits.
* **Dimensions & Vocab:** `hidden_size = 2304`, `vocab_size = 201024`, `unpadded_vocab_size = 200058`, `final_logit_softcapping = 30.0`.
* **Native Special Tokens & Reasoning Effort:** `<|message_system|>`, `<|message_user|>`, `<|message_model|>`, `<|content_thinking|>`, `<|content_text|>`, `<|content_invoke_tool_json|>`, `<|end_message|>` (exact IDs locked in Gate `G0.2`). `reasoning_effort` defaults to `high = 0.9`.

### 5.2 Mandatory FP32 Soft-Cap-Before-Mask Numerics Contract
Apply this **exact** 3-step sequence identically to frozen teacher logits, student logits in Stage 4 (DFlash KL, LiLiCorr top-$K$, CE, distractor, hinge), and Stage 5 `DFlashSpeculator` inference:
```python
logits_fp32 = lm_head(hidden).float()                 # 1. Project & cast to FP32
logits_fp32 = 30.0 * torch.tanh(logits_fp32 / 30.0)   # 2. Soft-cap in FP32 (avoids BF16 tanh quantization)
logits_fp32[..., 200058:] = float("-inf")             # 3. Mask padded vocab AFTER soft-cap (prevents 30*tanh(-inf) = -30 leak)
```

### 5.3 Visit `[5, 23, 41, 48]` Hook Contract
| Tap Index | Logical Position | Hook Attachment Point |
| :---: | :--- | :--- |
| **5** | Input to `layers[5]` (end of prelude) | Pre-hook on decoder layer execution when `visit_idx == 5` |
| **23** | Input to `layers[11]` during Loop Pass 2 (`18 + (11 - 6)`) | Pre-hook on decoder layer execution when `visit_idx == 23` |
| **41** | Input to `layers[17]` during Loop Pass 3 (`30 + (17 - 6)`) | Pre-hook on decoder layer execution when `visit_idx == 41` |
| **48** | Post-final-`RMSNorm` hidden state after `layers[23]` | **Post-hook (`register_forward_hook`) on `language_model.norm`** |

**Hook Safety Rules:**
1. **Exception-Safe Reset:** Reset `state["visit"] = 0` and `state["taps"].clear()` in a pre-hook on the outer `language_model` module; assert `state["visit"] == 48` and `len(state["taps"]) == 4` in a `try/finally` post-hook.
2. **Freeze & Cache Controls:** Freeze all target weights (`requires_grad=False`), explicitly call `target.gradient_checkpointing_disable()`, execute target forward inside `torch.no_grad()` with `use_cache=False`, delete the vision encoder (`del model.vision_tower` / `model.visual` + `torch.cuda.empty_cache()`), and disable `torch.compile` on the hooked teacher.
3. **Right-Padding Only:** Causal `conv1d` over right-padded batches is invariant on real prefix tokens; left-padding leaks pad states into real tokens. Always right-pad (and verify via `test_right_padding_invariance`).
4. **Boundary Parity:** Verify in Gate `G0.3` that all 4 taps achieve **cosine similarity $\ge 0.999$** against vLLM's native DSpark/Inkling2 taps (proving exact placement relative to `Inkling2AttnRes` and rank-64 inter-pass controllers).

---

## 6. Detailed Execution Playbook (Stages 0–5)

### End-to-End Gated Pipeline & Fallback Flowchart

```mermaid
flowchart TD
    S0["Stage 0: Env, Wheelhouse & Live Inspection (G4 ~2.5h + 10m H100, ~2.7h)"] --> G0{"Gates G0.1-G0.5 Passed?"}
    G0 -- "No" --> FIX0["Fix sm_120 / Tap Boundary / Resume Bug"] --> S0
    G0 -- "Yes" --> S1["Stage 1: 100K Prompt Blend & Decontam (CPU High-RAM, ~1h)"]
    S1 --> G1_1{"Gate G1.1: 0 Contamination Hits?"}
    G1_1 -- "No" --> S1
    G1_1 -- "Yes" --> PILOT["Gate 1: 5K Signal Pilot (5K Traces G4 + 1ep Train H100 + Mini-Bench G4, ~5.1h)"]
    PILOT --> G1_SIG{"LiLiCorr tau > DFlash & Competitive vs DSpark?"}
    G1_SIG -- "No" --> DEBUG1["Debug Offline Harness / Recipe / Loss Weights"] --> PILOT
    G1_SIG -- "Yes" --> S2["Stage 2: Full Baselines Run A + Run B (G4, ~12.2h, 1 Session)"]
    S2 --> G2_1{"Gate G2.1: Parity, pass@1 & Accounting Pass?"}
    G2_1 -- "No" --> S2
    G2_1 -- "Yes" --> S3["Stage 3: Pure AR Bulk Trace Gen (2.5K Parquet+zstd Shards)"]
    S3 --> G3_1{"Gate G3.1: 200-Prompt Pilot Truncation <= 15%?"}
    G3_1 -- "No (>15% Trunc)" --> MED["Switch Globally to reasoning_effort=medium (0.7)"] --> S2
    G3_1 -- "Yes" --> PATH{"Gate G0.4 Teacher Path?"}
    PATH -- "Option A: H100 <= 74GB (or G4 <= 80GB)" --> S4A["Stage 4A: HF BF16 Online on H100 (B=2, ~1.85x faster) or G4 (B=4)"]
    PATH -- "Option C Fallback: OOM / < 2.5K tok/s" --> S4C["Stage 4C: vLLM NVFP4 Anchor-Only Ring Buffer on G4 (5K chunks)"]
    S4A --> G4{"Gates G4.1 pytest & G4.2 20-Step Dry Run + Export"}
    S4C --> G4
    G4 -- "Pass" --> M1["Gate 2 Milestone: 25K x 2 ep Train (H100, ~4.3h) + Stage 5 Run C (G4, ~6.5h)"]
    M1 --> G5{"Gates G5.1 Offline, G5.2 vLLM Parity, G5.3 Losslessness & CI"}
    G5 -- "Fail" --> FIX5["Patch vLLM DFlashSpeculator / Numerics"] --> M1
    G5 -- "Pass" --> SCALE{"Val-KL & tau Still Scaling?"}
    SCALE -- "Saturated (Stop)" --> FINAL["Publish Final A vs B vs C Comparison Table"]
    SCALE -- "Headroom Confirmed" --> M2["Gate 3 Optional Full Scale: +75K Traces + 100K x 2-3 ep + Final Run C"] --> FINAL
```

---

### Stage 0: Workspace, Multi-Arch (`sm_120`/`sm_90`) Wheelhouse & Live Architecture Audit (~2.7h GPU)

**Directory Layout:**
* Persistent Drive: `/content/drive/MyDrive/inkling2_lilicorr_exp/{wheelhouse_cu128,notebooks,src,tests,data,traces,checkpoints,benchmarks,patches,audits}`
* Ephemeral NVMe: `/content/work/{hf_cache,cache_${GPU_ARCH},traces,checkpoints,final_lilicorr_export}` and `/content/logs/` (set `export HF_HOME=/content/work/hf_cache`).

**Execution Steps:**
1. Mount Drive (`drive.mount('/content/drive')`), install `cu128` PyTorch + `vllm` + `transformers` + `evalplus` + `NVIDIA/Model-Optimizer`, and build the pinned `uv` wheelhouse (Section 4.2).
2. Run `stage0_inspect.py` to dump `/content/drive/MyDrive/inkling2_lilicorr_exp/audits/stage0_report.json`:
   * Inspect `thinkingmachines/Inkling-2-Mini`'s `config.json` (key nesting under `text_config` vs top-level, vision tower attribute name), `generation_config.json`, `tokenizer_config.json`, `chat_template.jinja` (exact IDs for `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`, and multi-turn stripping behavior), and `mtp.safetensors` header keys/shapes.
   * Clone `NVIDIA/Model-Optimizer` and inspect `modelopt_recipes/general/speculative_decoding/lilicorr.yaml`, `dflash.yaml`, `modelopt/torch/speculative/config.py`, and any launcher YAML (`hf_online_lilicorr.yaml` if present). Check whether `AutoModelForCausalLM` is hardcoded and whether `lm_head` slices anchors before projection.
   * Inspect installed vLLM source: `vllm/config/speculative.py` (exact `method` string `"lilicorr"` vs `"dflash"`), `vllm/models/inkling2/` (`SupportsEagle3` & visit `[5, 23, 41, 48]` boundary), and `vllm/v1/worker/gpu/spec_decode/dflash/speculator.py` (whether `compute_logits` or raw `lm_head` is called, and `block_size` slot-embedding slicing).
3. Smoke-serve `Inkling-2-Mini` with bundled DSpark (`"draft_sample_method": "probabilistic"`, `k=7`, `--reasoning-parser inkling`, `--limit-mm-per-prompt '{"image": 0}'`) on 5 coding prompts; verify Blackwell `sm_120` NVFP4/MXFP8 kernels, CUDA graph capture (`Graph capturing finished`), free VRAM, and $\tau > 2.0$.
4. Run **Cross-Engine Tap Parity** on one 128-token coding prompt comparing vLLM's native `[5, 23, 41, 48]` tensors against HF `Inkling2ForConditionalGeneration` hooks (Visit 48 post-`RMSNorm`).
5. Benchmark HF BF16 teacher (`use_cache=False`, ViT deleted, anchor-sliced + `C=1024` chunked `lm_head`) on **`H100`** (`B=2, L=4096`, 10-min primary check) and/or **`G4`** (`B=4, L=4096`, fallback check) to lock Stage 4 Teacher Path (Option A on `H100`/`G4` vs. Option C on `G4`) and `dflash_block_size = 8`.
6. Execute the **Kill-and-Resume Proof**: 10 Stage 4 steps $\rightarrow$ atomic Drive sync $\rightarrow$ `rm -rf /content/work/*` $\rightarrow$ restore & run steps 11–20; repeat 2-shard wipe (20 prompts, 2 shards of 10) for Stage 3.

**Stage 0 Verification & Go/No-Go Gates:**
* **`G0.1` (`sm_120`/`sm_90` Wheelhouse & Arch-Isolated Caches):** `{'sm_90', 'sm_120'}.issubset(set(torch.cuda.get_arch_list()))` is `True`; cold `wheelhouse_cu128` restore completes in `< 3 min`; `GPU_ARCH`-keyed cache env vars active.
* **`G0.2` (Inkling-2-Mini + DSpark Serve, Serving SKU Lock & MCP Teardown):** Exact special token IDs, `reasoning_effort`, and `method` string logged in `stage0_report.json`; CUDA graphs active (zero eager fallback); $\tau > 2.0$ on 5 smoke prompts; free VRAM $\ge 55\text{ GB}$ with `--limit-mm-per-prompt '{"image": 0}'`; background `vllm serve` teardown leaves GPU VRAM `< 500 MiB`. **Serving SKU Decision:** Lock **`G4` (`RTX PRO 6000`)** for Stages 2, 3, and 5 if passed; switch **ALL** of Stages 2, 3, and 5 to **`H100` (`sm_90`, Marlin W4A16)** only if `G4` hits unresolvable `sm_120` NVFP4/CUDA-graph kernel traps.
* **`G0.3` (Cross-Engine Tap Parity):** Exact shape `[1, 128, 2304]` × 4; per-tap **cosine similarity $\ge 0.999$** between HF hooks and vLLM native taps (DO NOT PROCEED if $< 0.99$).
* **`G0.4` (Teacher Path, Stage 4 GPU Selection & Block-Size Lock):** **GO Option A on `H100` (`B=2, grad_accum=64`)** if peak VRAM $\le 74\text{ GB}$ (~6+ GB headroom) AND throughput $\ge 6,000\text{ tok/s}$; fallback to **Option A on `G4` (`B=4, grad_accum=32`)** if `H100` $> 74\text{ GB}$ while `G4` $\le 80\text{ GB}$ & $\ge 3,500\text{ tok/s}$; **SWITCH to Option C on `G4` (vLLM NVFP4 Anchor-Only Ring Buffer)** if Option A hits errors, OOMs $> 85\text{ GB}$ on `G4`, or runs $< 2,500\text{ tok/s}$. Lock `dflash_block_size = 8` ($k=7$).
* **`G0.5` (Kill-and-Resume Proof):** Draft-only ckpt `< 10 GB`; `sha256sum -c` passes; step 11 resumes cleanly (no LR warmup reset, no epoch-0 replay, loss continuity `< 1e-3`); Stage 3 resume yields 0 duplicate prompt IDs.

---

### Stage 1: Curate, Deduplicate & Decontaminate 100K Coding Prompts (~1h on **CPU High-RAM Runtime**)

Run on a **CPU High-RAM Colab runtime** (~0.2 CU/hr, 0 GPU CUs burned). Authenticate with pre-approved `HF_TOKEN` from Colab Secrets for gated `nvidia/Nemotron-Post-Training-Dataset-v2`.

**Rebalanced 100K Prompt Blend** (`/content/drive/MyDrive/inkling2_lilicorr_exp/data/coding_prompts_100k.jsonl`):
* **35% (35,000):** `nvidia/Nemotron-Post-Training-Dataset-v2` (config `"SFT"`, split `"code"`, gated — authenticated via `HF_TOKEN`, deduplicated; prioritize diverse SWE/debugging tasks where metadata allows).
* **20% (20,000):** **`nvidia/OpenCodeReasoning-2`** (`CC-BY-4.0`, ungated; `split="python"` ~1.42M rows + `split="cpp"` ~1.1M rows, **34,799 unique problems** total). Because the raw `question` column is left blank/placeholder (`"-"`), hydrate problem statements first from upstream seed corpora (`TACO`, `APPS`, `CodeContests`, `open-r1/codeforces`) via `dataset`/`id` (matching `NVIDIA-NeMo/Skills` `recipes/opencodereasoning/scripts/prepare_questions.py`), deduplicate strictly by unique problem ID across `python` + `cpp` **before** sampling, and draw a balanced **~10,000 Python + ~10,000 C++** slice with explicit target-language prompt headers (e.g., Python vs. C++).
* **25% (25,000):** `ise-uiuc/Magicoder-OSS-Instruct-75K` (`train`, MIT; realistic function/library synthesis).
* **20% (20,000):** Multi-turn coding & debugging — primarily **`m-a-p/Code-Feedback`** (~66.4K Apache-2.0 multi-turn code + execution feedback), supplemented by verified multi-turn coding rows (`num_user_turns >= 2`) from `Nemotron-v2` (`code`) and verified coding-only slice of `Daring-Anteater`.

**Mandatory Hydration, Deduplication & Decontamination Order (Strictly BEFORE Stratified Sampling):**
1. **Hydrate `OpenCodeReasoning-2` Prompts (`STAGE-0-VERIFY` schema):** Join `split="python"` and `split="cpp"` rows to upstream `TACO`/`APPS`/`CodeContests`/`CodeForces` problem texts via `dataset`/`id`; drop any unresolved/blank/`"-"` rows and log join hit rate ($\ge 95\%$ expected) before normalization.
2. **Freeze Eval Corpus:** Extract all text fields from `evalplus/humanevalplus` (`prompt`, `entry_point`), `evalplus/mbppplus` (`prompt`, `test_list`), and `livecodebench/code_generation_lite` (`release_v6`: `question_title`, `question_content`, `starter_code`).
3. **Canonical Normalization:** Lowercase, Unicode NFKC, strip markdown fences/LaTeX boilerplate, collapse whitespace, strip common prompt wrappers.
4. **Internal Cross-Source Dedup:** Exact SHA-256 on normalized prompt (Turn-1 + full concatenated user turns) + MinHash LSH (128 perms, 5-word/13-char shingles, Jaccard $\ge 0.80$) across all 4 sources (including cross-split `python`/`cpp` dedup on `OpenCodeReasoning-2` unique problem IDs).
5. **Hard Eval Decontamination:** Drop any candidate matching any eval item on: (a) exact/normalized hash; (b) any shared 10-gram word span; (c) MinHash Jaccard $\ge 0.70$; or (d) exact substring match on `HumanEval+` `entry_point` + docstring signature or non-generic `LiveCodeBench` `question_title` ($\ge 3$ words).
6. **Carve Out `heldout_multiturn_200.jsonl` (`seed=42`):** Stratified by language/turn-count from the already deduplicated & decontaminated multi-turn coding pool; remove all 200 IDs from train and cross-check 0 overlap.
7. **Unified Schema (User Turns Only; Strip Dataset System Prompts & Assistant Turns):**
```json
{"id": "ocr2_cpp_00124", "source": "opencodereasoning2", "lang": "cpp", "num_turns": 1, "messages": [{"role": "user", "content": "..."}]}
```

**Stage 1 Verification & Go/No-Go Gate:**
* **`G1.1` (Zero-Contamination & Schema Proof):** `HF_TOKEN` streams `Nemotron-v2` cleanly; `OpenCodeReasoning-2` upstream hydration succeeds with 0 blank/`"-"` prompts, unique problem count $\le 34,799$, balanced Python + C++ split (~10K each), and 0 cross-split duplicate problem IDs before sampling; multi-turn pool yields $\ge 20,200$ clean coding dialogues ($\ge 2$ user turns); automated audit `/content/drive/MyDrive/inkling2_lilicorr_exp/data/decontam_audit.json` proves strictly **0** exact, 10-gram, and MinHash ($\ge 0.70$) hits across `{HumanEval+, MBPP+, LiveCodeBench release_v6, heldout_multiturn_200.jsonl}`; 0 residual assistant turns or stray system prompts.

---

### Stage 2: Baseline Benchmarks — Run A (AR) & Run B (DSpark) (~12.2h GPU, 1 Session)

Execute `benchmark_vllm.py` (full spec in Section 7) against **Run A (AR)** (~7.6h) and **Run B (Bundled DSpark)** (~4.4h + ~0.2h restarts = **~12.2h total**, fits inside 1 Colab G4 session with 20h soft-stop).
* **Canonical Multi-Turn & Self-Repair Freezing:** During Run A (`seed=42`), freeze:
  1. `heldout_multiturn_200_canonical.jsonl` (Run A's generated Turns $1 \dots T-1$ for all 200 conversations; evaluate first 100 convs × 3 turns in main schedule).
  2. `lcb_self_repair_100_canonical.jsonl` (100 frozen `(problem, buggy_code, execution_feedback)` inputs from LCB `release_v6` post-cutoff / Run A failures).
  Save both frozen files to `/content/drive/MyDrive/inkling2_lilicorr_exp/data/` before running Run B and Run C.
* **Per-Problem Crash Resumability:** Append every completed request immediately to Drive `requests.jsonl` so a disconnect loses at most 1 prompt.

**Stage 2 Verification & Go/No-Go Gate:**
* **`G2.1` (Baseline Parity & Metric Conservation):**
  * `T=0.0` exact token-ID match (Run B vs. Run A) $\ge 85\%$ (or divergent tokens confirmed near-tie logits $|\Delta| < 10^{-2}$).
  * EvalPlus `pass@1` (HumanEval+ & MBPP+, Base & Plus): $|\Delta| \le 1.5\%$ at `T=0.0` (McNemar $p > 0.05$); 95% bootstrap CI includes `0` at `T=1.0`.
  * Prometheus token accounting: $|(\Delta A + \Delta D) - \sum_i(L_i - 1)| / \sum_i(L_i - 1) \le 0.02$; Run A records $\tau \equiv 1.000$.
  * Run B Decode Speedup $> 1.3\times$ over Run A; CUDA graphs confirmed active on both runs; strictly **0** padded token IDs $\ge 200058$; `run_metadata.json` confirms identical `gpu_name` & `compute_capability` across Runs A & B (matching `G0.2` locked SKU) and clean `< 500 MiB` VRAM teardown between arms.

---

### Stage 3: On-Policy Trace Generation (Pure AR Offline vLLM, Resumable Parquet+zstd Shards)

**Engine Configuration (NO DSpark during Bulk Generation):**
* Use offline `vllm.LLM.generate` with **Pure AR** (`max_num_seqs=128–256`, `gpu_memory_utilization=0.90`, `enable_prefix_caching=True`, `limit_mm_per_prompt={"image": 0}`, `max_model_len=8192`, `max_tokens=6144`, `temperature=1.0`, locked `reasoning_effort`). *(Run a 5-minute pilot check comparing Pure AR `batch=128` vs. DSpark `batch=32` only to confirm AR wins at high batch.)*
* **Token-Exact Generation:** Render prompts via `processor.apply_chat_template(..., tokenize=True, add_generation_prompt=True, reasoning_effort=<locked>)`; generate with `skip_special_tokens=False` and save exact `prompt_token_ids` + `completion_token_ids` alongside parsed fields.
* **Multi-Turn Rules:** Cap at 4–6 turns; condition Turn $t$ strictly on 100% on-policy prior turns formatted per `chat_template.jinja`. If Turn $t$ fails (empty/loop/unclosed thinking), stop generating turns $t+1\dots$. If Stage 0 (`G0.2`) reveals `chat_template.jinja` strips prior `<|content_thinking|>` blocks from history, emit **one training trajectory per assistant turn** (capped so multi-turn turns $\le 20\%$ of total samples).
* **Sharding & Sync:** Flush **Parquet + zstd** every **2,500 prompts** (~10 MB/shard, ~1–1.5h of work) to `/content/work/traces/shard_XXXX.parquet` $\rightarrow$ `sha256sum` $\rightarrow$ atomic rename to `/content/drive/MyDrive/inkling2_lilicorr_exp/traces/`.
* **Quantitative Quality Filters:**
  * Drop if `completion_tokens < 4` or empty `<|content_text|>` on `finish_reason == "stop"` (must be `< 0.5%`).
  * Drop repetition loops (any 20-token n-gram repeating $\ge 4$ times consecutively, or `len(zlib.compress(text)) / len(text) < 0.12` for `completion_tokens >= 256`).
  * Drop & **hard-alert** on any `token_id >= 200058` or malformed `<|end_message|>` (must be strictly `0%`).
  * **Truncation Guardrail:** Do **not** silently drop $> 15\%$ truncated traces (`finish_reason == "length"`). If the 200-prompt pilot exceeds 15% truncation at `reasoning_effort="high"`, switch the entire experiment (Stages 2, 3, 5) to `reasoning_effort="medium"` (`0.7`).
* **Scaling Cadence:** Generate **5K** for Gate 1 (~2h) $\rightarrow$ **+20K** (25K total) for Gate 2 (~9h) $\rightarrow$ **+75K** (100K total, ~35h across 2 sessions) only if Gate 2 justifies Gate 3.

**Stage 3 Verification & Go/No-Go Gate:**
* **`G3.1` (200-Prompt Stratified Trace Pilot):**
  * Chat-template round-trip identity passes on 1 single-turn and 1 3-turn sample; 10-prompt smoke test confirms raw `<|content_thinking|>...<|content_text|>...<|end_message|>` structure.
  * Natural EOS rate (`finish_reason == "stop"`): **$\ge 85\%$ overall** and **$\ge 75\%$ on `OpenCodeReasoning-2`** (Python & C++).
  * Thinking-to-text transition (`<|content_thinking|>` $\rightarrow$ `<|content_text|>`): **$\ge 85\%$**.
  * Degenerate/loop/empty drop rate: **$< 3\%$**; padded token IDs (`>= 200058`): strictly **0**.

---

### Stage 4: Adapt ModelOpt & Train Coding LiLiCorr Drafter

**Architecture & Initialization:**
* Train **DFlash + 2-layer LiLiCorr correlator from scratch** (sharing frozen Inkling-2-Mini `embed_tokens` and `lm_head`; do not warm-start from `mtp.safetensors` unless Stage 0 confirms 1:1 layer/projection schema match).
* Config: `projector_type: lilicorr`, `hidden_size: 2304`, `target_layer_ids: [5, 23, 41, 48]`, `dflash_block_size: 8` ($k=7$), loss = `DFlash KL` (`decay` or `dpace` per `lilicorr.yaml`) + `ce_weight: 0.25` + `distractor_weight: 0.25` + **hinge loss enabled**.
* Optimizer & Schedule: AdamW ($\beta_1=0.9, \beta_2=0.95$, `weight_decay=0.01`, `max_grad_norm=1.0`), cosine LR with 3–5% linear warmup, peak LR `3e-4`–`6e-4` (verify against `lilicorr.yaml`). Global batch size = **128** (**`B=2, gradient_accumulation_steps=64`** on **H100 80 GB**; **`B=4, gradient_accumulation_steps=32`** on **G4 96 GB**).
  * Step budget: **195 steps/epoch** at 25K (391 steps for 2 ep); **781 steps/epoch** at 100K (1,562 for 2 ep, 2,344 for 3 ep).
* **Loss Masking:** Mask user/system prompt tokens (`-100`); **unmask all assistant tokens** (including `<|content_thinking|>`, `<|content_text|>`, `<|end_message|>`). Sample DFlash anchors strictly from unmasked assistant positions.

**Combined VRAM Control (H100 80 GB Primary vs. G4 96 GB Fallback):**
1. **Option A (Primary — HF BF16 Online Teacher on `H100` `sm_90` at `B=2, grad_accum=64`, ~70.6 GB peak / ~9.0 GB headroom; or `G4` `sm_120` at `B=4, grad_accum=32`, ~74.3 GB peak / ~21.7 GB headroom):**
   * Load via `AutoModelForMultimodalLM` / `Inkling2ForConditionalGeneration`, delete vision encoder, set `use_cache=False`, disable target gradient checkpointing, run target in `torch.no_grad()` with `[5, 23, 41, 48]` hooks (Section 5.3), and export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`.
   * **Double Logit-VRAM Fix:** (a) Slice hidden states to sampled assistant anchor+block positions (`P=512` $\rightarrow$ `1.65 GB` FP32, saving 8× `lm_head` FLOPs) **AND** (b) chunk the resulting `lm_head` + FP32 soft-cap-before-mask + KL/CE over `C = 1024` tokens (`< 3.5 GB` hard ceiling).
2. **Option C (Fallback — Chunked Anchor-Only Ring Buffer via vLLM NVFP4 on `G4` `sm_120`):**
   * Triggered automatically if Option A hits kernel errors, OOMs (`> 74 GB` on `H100` and `> 85 GB` on `G4`), or runs `< 2,500 tok/s`.
   * Process 5,000 sequences per chunk: vLLM NVFP4 (~20 GB on `G4` native FP4) extracts 4 taps × 512 anchor positions × 2304 in BF16 (~9.4 MB/seq $\implies$ **~47 GB** rolling on 253 GB local NVMe) $\rightarrow$ train drafter on chunk at 100K+ tok/s $\rightarrow$ delete chunk cache and advance.
* **Checkpointing & Export:** Save **draft-only** checkpoints (`~6.3 GB/ckpt`, hard assert `< 10 GB`, `save_total_limit=2`) every **100 steps** on 25K runs (every **250 steps** on 100K runs) via atomic NVMe$\rightarrow$Drive sync + 20h soft-stop watchdog. Export final BF16 inference weights via `scripts/export_hf_checkpoint.py` to `/content/drive/MyDrive/inkling2_lilicorr_exp/checkpoints/final_lilicorr_export/` (~0.9 GB).

**Stage 4 Verification & Go/No-Go Gates:**
* **`G4.1` (Unit Test Suite — `pytest tests/test_inkling2_lilicorr.py`):** 100% pass across 4 tests:
  1. `test_hook_lifecycle_and_safety`: `visit == 48`, `len(taps) == 4` across 3 shapes + mid-forward exception recovery; target frozen & no grad-ckpt.
  2. `test_right_padding_invariance`: unpadded vs. right-padded prefix taps `max_abs_diff < 1e-2`.
  3. `test_softcap_and_vocab_mask_math`: synthetic `±1000.0` logits $\rightarrow$ valid bounded in `[-30, 30]`, `softmax[..., 200058:].max() == 0.0`, 0 padded IDs in `topk`, exact `0.0` gradients on padded vocab.
  4. `test_loss_mask_and_anchor_sampling`: 100% anchors on assistant (incl. `<|content_thinking|>`) tokens, 0% on user prompt tokens.
* **`G4.2` (20-Step Dry Run & Export Schema):** Peak VRAM $\le 74\text{ GB}$ on `H100` (`B=2`) or $\le 85\text{ GB}$ on `G4` (`B=4`); 0 NaN/Inf in all loss terms & grad norms; steps 16–20 avg loss $<$ steps 1–5; exported `config.json` contains `projector_type: "lilicorr"`, `hidden_size: 2304`, `vocab_size: 201024`, `unpadded_vocab_size: 200058`, `final_logit_softcapping: 30.0`, `target_layer_ids: [5, 23, 41, 48]`, `dflash_block_size: 8`; all `.safetensors` finite and draft-only.

---

### Stage 5: Offline Verification, Native vLLM Integration & Final Benchmark (~4.7h Benchmark + ~2h Integration)

1. **Mandatory Pre-vLLM Offline Verification Harness (~150 lines PyTorch, `< 3 min`):**
   * Load HF target (`[5, 23, 41, 48]` hooks) + exported LiLiCorr checkpoint on **30 held-out prompts** (15 HumanEval+ + 15 multi-turn, 128 decode steps each, `T=0.0` and `T=1.0`).
   * Evaluate exact Leviathan et al. rejection sampling for **(a) DFlash-only** vs. **(b) DFlash + LiLiCorr** to decouple training bugs from vLLM plumbing bugs and establish ground-truth $\tau_{\text{offline}}$.
2. **Native vLLM V1 `DFlashSpeculator` Integration (Do NOT Copy `Inkling2DSparkModel`):**
   * Wire `--speculative-config '{"method": "lilicorr", "model": "/content/work/final_lilicorr_export", "num_speculative_tokens": 7, "draft_sample_method": "probabilistic"}'`.
   * Patch **only** the missing touchpoints audited in Stage 0:
     1. `ModelRegistry` & `SpeculativeConfig` schema parsing (`target_layer_ids`, `dflash_block_size`, `projector_type: "lilicorr"`).
     2. `Inkling2ForConditionalGeneration` `SupportsEagle3` / `aux_hidden_state_layers` returning exact visits `[5, 23, 41, 48]` (Visit 48 post-`RMSNorm`).
     3. `DFlashSpeculator` FP32 soft-cap (`30.0 * tanh(x/30.0)`) **before** `-inf` mask (`>= 200058`) prior to LiLiCorr top-$K$ lattice selection.
     4. Keep LiLiCorr weights in `bf16`/`fp32` (never inherit target NVFP4/MXFP8 quantization); confirm static CUDA graph capture (no `.item()` host syncs) and `DFlashSlidingWindowManager` KV-cache coexistence with `--enable-prefix-caching`.
   * Save all vLLM patches as reproducible `.patch` files under `/content/drive/MyDrive/inkling2_lilicorr_exp/patches/`.
3. **Final Head-to-Head Benchmark & Diagnostics (~4.7h):** Run `benchmark_vllm.py` on Run C + Stage 5 diagnostics ($k$-sweep, $c$-sweep, causal split) and generate the final paired-bootstrap comparison report via `compare_runs.py`.

**Stage 5 Verification & Go/No-Go Gates:**
* **`G5.1` (Pre-vLLM Offline Harness):** Strictly 0 padded token IDs (`>= 200058`) proposed; **$\tau_{\text{lilicorr}} > \tau_{\text{dflash}}$**; record ground-truth $\tau_{\text{offline}}$ and per-position $p_0 \dots p_6$.
* **`G5.2` (vLLM Parity, Latency, CUDA Graph & Prefix-Cache):**
  * Same 30 prompts in vLLM Run C (`T=0.0`): $|\tau_{\text{vllm}} - \tau_{\text{offline}}| \le 0.10$.
  * CUDA graphs vs. `--enforce-eager` (20 prompts): $\tau$ matches within $\pm 0.05$ AND CUDA-graphed TPS is strictly faster.
  * Multi-turn `--enable-prefix-caching` ON vs. OFF (10 convs, 3–5 turns): 0 CUDA/assert errors, 0 garbage tokens on turns 2–5.
  * 100-step decode profile: $t_{\text{lilicorr\_correlator}} < 0.5\text{ ms}$ (and $< 10\%$ of draft step).
* **`G5.3` (Final Losslessness & Statistical Win Gate):**
  * `T=0.0` exact-match $\ge 85\%$ & EvalPlus `pass@1` $|\Delta| \le 1.5\%$ (McNemar $p > 0.05$).
  * `T=1.0` EvalPlus `pass@1` 95% bootstrap CI includes `0` (point drop $\le 2.0\%$); 0 padded tokens; `run_metadata.json` config diff confirms identical `gpu_name` / `compute_capability` across Runs A, B, and C (strict same-SKU lock) and that only `--speculative-config` differs across A/B/C; clean `< 500 MiB` VRAM teardown verified between suites.
  * **Claim LiLiCorr win over DSpark ONLY IF** 95% paired bootstrap CI for $\text{TPS}_C / \text{TPS}_B$ strictly exceeds `1.0` AND $\Delta\tau = \tau_C - \tau_B$ strictly exceeds `0`.

---

## 7. Benchmarking & Statistical Rigor Specification (`benchmark_vllm.py`)

### 7.1 Right-Sized Dual-Regime Schedule (Stage 2: ~12.2h | Stage 5: ~4.7h)

| Suite / Regime | Prompts × Replicates (Gens) | Est. Tokens / Run | Run A (110 tok/s) | Run B (190 tok/s) | Run C (230 tok/s) | Purpose |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Regime 1: Greedy (`T=0.0`, `top_p=1.0`)** | | | | | | |
| HumanEval+ (full) | 164 × 1 (164) | 0.16M | 0.40h | 0.20h | 0.20h | Exact trajectory parity + `pass@1` |
| MBPP+ (full) | 378 × 1 (378) | 0.34M | 0.90h | 0.50h | 0.40h | Exact trajectory parity + `pass@1` |
| LCB `release_v6` `code_gen` (post-cutoff) | 150 pinned × 1 (150) | 0.38M | 1.00h | 0.60h | 0.50h | Post-cutoff competitive coding |
| LCB `self_repair` (frozen canonical) | 100 frozen × 1 (100) | 0.18M | 0.50h | 0.30h | 0.20h | Bug-fix / traceback regime (separate row) |
| Held-Out Multi-Turn (canonical) | 100 convs × 3t (300) | 0.36M | 0.90h | 0.50h | 0.40h | Turn-depth $\tau$ + prefix-cache TTFT |
| OOD Control (MT-Bench T1 + GSM8K) | (80 + 80) × 1 (160) | 0.13M | 0.30h | 0.20h | 0.20h | OOD regression guard ($\Delta\tau_{\text{OOD}}$) |
| **Regime 2: Default Stochastic (`T=1.0`)** | | | | | | |
| HumanEval+ (multi-seed) | 164 × **3** (492) | 0.54M | 1.40h | 0.80h | 0.70h | Production `T=1.0` + 95% bootstrap CI |
| MBPP+ (stratified multi-seed) | 150 × **2** (300) | 0.29M | 0.70h | 0.40h | 0.30h | Production `T=1.0` + `pass@1` CI |
| LCB `code_gen` | 100 × 1 (100) | 0.25M | 0.60h | 0.40h | 0.30h | Production `T=1.0` CP distribution |
| Held-Out Multi-Turn (canonical) | 100 convs × 3t (300) | 0.36M | 0.90h | 0.50h | 0.40h | Production `T=1.0` cluster bootstrap |
| *Main Suite Subtotals (Stage 2: A+B, Stage 5: C)* | *2,444 main gens/run* | *2.99M / run* | *7.60h* | *4.40h* | *3.60h* | *Stage 2 A+B = 12.0h (+0.2h restarts = ~12.2h)* |
| **Stage 5 Diagnostics (`T=0.0`, 50-prompt slice)** | | | | | | |
| $k$-sweep ($k \in \{3, 5\}$, $k=7$ reused) | 50 × 2 × 2 (200) | 0.24M | — | 0.20h | 0.20h | $\tau$-vs-TPS Pareto curve (never $k > 7$ on DSpark) |
| Concurrency mini-sweep ($c \in \{1, 4, 8\}$) | 50 × 3 runs | 0.18M | 0.15h | 0.15h | 0.10h | Batch scaling envelope |
| Causal Thinking vs. Code Split | 50 × 2 (B & C) | 0.12M | — | 0.15h | 0.15h | Uses `stop_token_ids=[CONTENT_TEXT_TOKEN_ID]` |
| **GRAND TOTAL** | **2,444 main + diag** | **~2.99M+ / run** | **7.75h** | **4.90h** | **4.05h** | **Stage 2: ~12.2h \| Stage 5 (C + diag): ~4.7h** |

### 7.2 Exact Metric Formulas & vLLM V1 Prometheus Instrumentation
Snapshot `GET http://127.0.0.1:8000/metrics` **after** 8 warmup prompts and server quiescence (`vllm:num_requests_running == 0`), and again at quiescence post-suite (and before/after every single request at `c=1`). Using deltas $\Delta = M_{\text{post}} - M_{\text{pre}}$ on `vllm:spec_decode_num_drafts_total` ($D$), `vllm:spec_decode_num_draft_tokens_total` ($P$), `vllm:spec_decode_num_accepted_tokens_total` ($A$), and `vllm:spec_decode_num_accepted_tokens_per_pos_total{position="j"}` ($A_j$):

* **Mean Acceptance Length ($\tau$, primary):** $\tau = 1 + \dfrac{\Delta A}{\Delta D} \in [1, k+1]$ *(includes guaranteed target bonus token; AR $\equiv 1.000$)*.
* **Draft Token Acceptance Rate ($\alpha$, secondary):** $\alpha = \dfrac{\Delta A}{\Delta P} \in [0, 1]$.
* **Per-Position Acceptance Curve ($p_j$):** $p_j = \dfrac{\Delta A_j}{\Delta D}$ for $j \in \{0, \dots, k-1\}$ *(diagnoses whether LiLiCorr sustains deeper positions $j \ge 3$ vs. DSpark)*.
* **Token Accounting Conservation Check:** Assert $\left|\dfrac{(\Delta A + \Delta D) - \sum_i(L_i - 1)}{\sum_i(L_i - 1)}\right| \le 0.02$.
* **TTFT (ms):** $t_{\text{first\_tok}} - t_{\text{sent}}$ measured on the **first non-empty `delta.reasoning_content` (or `delta.reasoning`) OR `delta.content` SSE chunk** (report Mean, P50, P95).
* **Aggregate Decode TPS (primary):** $\dfrac{\sum_i (L_i - 1)}{\sum_i (t_{\text{last},i} - t_{\text{first},i})}$ *(exclude $L_i \le 1$ from denominator and log count)*.
* **E2E Output TPS:** $\dfrac{\sum_i L_i}{\sum_i (t_{\text{last},i} - t_{\text{sent},i})}$.
* **TPOT (ms/tok):** $\dfrac{t_{\text{last},i} - t_{\text{first},i}}{L_i - 1} \times 1000$ *(use TPOT instead of raw chunk ITL, which is bimodal under bursty speculative SSE emissions)*.
* **Decode Speedup (`x`):** $\text{TPS}_{\text{decode,agg}}(\text{Run B or C}) / \text{TPS}_{\text{decode,agg}}(\text{Run A})$.

### 7.3 EvalPlus, Multi-Turn & `benchmark_vllm.py` Implementation Contract
* **EvalPlus Chat Mode & Reasoning Strip:** Use chat mode (`apply_chat_template`) with native EOS stop tokens only (never EvalPlus base-model stop strings like `\ndef `). With `--reasoning-parser inkling` enabled, feed parser-separated `message.content` (`post_think_text`) directly to `evalplus.sanitize` (never regex-strip `</think>`). Verify thinking closure via non-empty `content` after `reasoning_content` + a 20-prompt raw-token audit (`skip_special_tokens=False`).
* **6-Phase Execution Loop:** (1) Capture `/v1/models`, `/metrics`, `nvidia-smi`, CLI args, `generation_config.json` $\rightarrow$ `run_metadata.json`; (2) 8 warmup prompts (4 short, 4 long) + wait for quiescence; assert 1st timed TPOT $\le 1.25\times$ suite median; (3) pre-suite `/metrics`; (4) async streaming loop with `seed = seed_base + 1000 * rep + idx`, per-request `/metrics` at `c=1`, immediate append to `requests.jsonl`; (5) post-suite `/metrics` + `nvidia-smi`; (6) `summary.json` + EvalPlus `samples.jsonl`.
* **Per-Request `requests.jsonl` Schema (Key Fields):**
  `run_id`, `suite`, `task_id`, `turn_idx`, `replicate`, `seed`, `prompt_tokens`, `output_tokens`, `reasoning_tokens`, `content_tokens`, `finish_reason`, `has_content_after_reasoning`, `max_token_id`, `output_sha256`, `ttft_ms`, `decode_time_s`, `e2e_time_s`, `decode_tps`, `e2e_tps`, `tpot_ms`, `spec_drafts`, `spec_draft_tokens`, `spec_accepted_tokens`, `spec_accepted_per_pos`, `tau`, `alpha`, `prefix_cache_hits`, `prefix_cache_queries`, `reasoning_text`, `content_text`.
* **Paired Bootstrap (`compare_runs.py`):** Inner-join Runs A/B/C on `(suite, task_id, turn_idx, replicate)`; run $B = 10{,}000$ paired prompt-level resamples (**cluster-bootstrap by `conversation_id`** for multi-turn) to compute 95% CIs (`[P2.5, P97.5]`) for Speedup, $\text{TPS}_C/\text{TPS}_B$, $\Delta\tau$, $\Delta\text{TPOT}$, $\Delta\text{TTFT}$, and $\Delta\text{pass@1}$ (+ McNemar's test at `T=0.0`).

### 7.4 Final Comparison Table Template (Deliverable of Stage 5)

| Benchmark Suite (Regime) | Arm | Decode TPS (95% CI) | Speedup vs AR | Speedup vs DSpark | Mean $\tau$ (95% CI) | E2E TPS | TTFT P50 / P95 (ms) | EvalPlus `pass@1` (Base / Plus) |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **HumanEval+ (`T=0.0`)** | Run A (AR) / Run B (DSpark) / Run C (LiLiCorr) | — | 1.00× / — / — | — / 1.00× / — | 1.00 / — / — | — | — | — |
| **HumanEval+ (`T=1.0`, $R=3$)** | Run A / Run B / Run C | — | — | — | — | — | — | — |
| **MBPP+ (`T=0.0`)** | Run A / Run B / Run C | — | — | — | — | — | — | — |
| **MBPP+ (`T=1.0`, 150×$R=2$)** | Run A / Run B / Run C | — | — | — | — | — | — | — |
| **LCB `release_v6` `code_gen` (`T=0.0` / `T=1.0`)** | Run A / Run B / Run C | — | — | — | — | — | — | — |
| **LCB `self_repair` (`T=0.0`, 100 frozen)** | Run A / Run B / Run C | — | — | — | — | — | — | — |
| **Held-Out Multi-Turn (`T=0.0` / `T=1.0`, 100×3t)** | Run A / Run B / Run C | — | — | — | — | — | — | N/A |
| **OOD Control (MT-Bench T1 + GSM8K, `T=0.0`)** | Run A / Run B / Run C | — | — | — | — | — | — | N/A |
