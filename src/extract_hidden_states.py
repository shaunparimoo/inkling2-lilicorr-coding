#!/usr/bin/env python3
"""Option C: vLLM NVFP4+MXFP8 Teacher Hidden-State Extractor for Inkling-2-Mini.

Why Option C?
  HF `transformers 5.24.1` skips `quant_method: "modelopt"` (NVFP4+MXFP8), eating
  85.73 GiB VRAM and falling back to slow reference `causal_conv1d`.
  vLLM `0.34.1` loads native Blackwell NVFP4+MXFP8 `Inkling2LoopForConditionalGeneration`
  in ~3.0s at 17.6 GiB VRAM with native FlashInfer + Inkling2 ShortConv kernels.

Exact tap indexing (verified against live `vllm.models.inkling2.nvidia.loop.py`):
  - `Inkling-2-Mini` has 24 physical layers, loop core `[6, 18)` x 3 passes -> 48 logical
    visits indexed `0..47`.
  - Calling `model.set_aux_hidden_state_layers((5, 23, 41, 48))` captures:
      * visit 5:  AttnRes partial block entering prelude layer 5  (`[T, 2304]`)
      * visit 23: AttnRes partial block entering pass-1 layer 11 (`[T, 2304]`)
      * visit 41: AttnRes partial block entering pass-2 layer 17 (`[T, 2304]`)
      * visit 48 (`== num_layer_visits`): post-final-RMSNorm `out` right before `lm_head` (`[T, 2304]`)
  - Concatenated `target_hidden` has shape `[T, 4 * 2304] = [T, 9216]` BF16, and its last
    2304 channels (`target_hidden[..., -2304:]`) ARE the post-final-RMSNorm `base_hidden`
    (no duplicate storage required, `base_hidden_prenorm=False`).
  - A lightweight forward post-hook on `model.model` captures `(out, aux_list)` and
    unwraps the return value back to `out` so vLLM's non-speculative `GPUModelRunner`
    executes cleanly without monkey-patching vLLM internals.

Two usage modes:
  1. Inline teacher (`VllmInkling2Teacher`): imported by `src/train_lilicorr.py` under
     `--teacher-mode vllm_inline` (0 GB disk for hidden states, ~43 GiB peak VRAM on
     96 GiB RTX PRO 6000).
  2. Standalone / rolling chunk extractor CLI (`python3 src/extract_hidden_states.py`):
     extracts compact BF16 chunks (default 250 prompts/chunk, <= 20 GB peak disk on
     `/tmp/lilicorr_work/hidden_chunks`) + `teacher_shared_weights.safetensors` (~1.85 GB)
     for `--teacher-mode vllm_chunked` or `--teacher-mode offline_dir`.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_WORK,
    compute_dir_size_bytes,
    configure_arch_caches,
)
from src.numerics import (
    HIDDEN_SIZE,
    INKLING2_TAP_VISITS,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
)

LOGGER = logging.getLogger("extract_hidden_states")
SHARED_WEIGHTS_FILENAME = "teacher_shared_weights.safetensors"


def rms_norm_fp32(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    """Exact RMSNorm computed in FP32 and cast back to `x.dtype` (matches Inkling2RMSNorm)."""
    x_f32 = x.float()
    inv_rms = torch.rsqrt(x_f32.pow(2).mean(dim=-1, keepdim=True) + eps)
    out = x_f32 * inv_rms * weight.float()
    return out.to(dtype=x.dtype)


class SharedTargetWeights(nn.Module):
    """Frozen target `embed_tokens` + `embed_norm` + `lm_head` extracted from vLLM NVFP4 teacher.

    Total footprint: ~1.85 GiB in BF16 (201,024 x 2,304 embed + 201,024 x 2,304 lm_head).
    Eliminates any need to load the 85.7 GiB HF checkpoint during Stage 4 training.
    """

    def __init__(
        self,
        embed_tokens_weight: torch.Tensor,
        embed_norm_weight: torch.Tensor,
        lm_head_weight: torch.Tensor,
        rms_norm_eps: float = 1e-6,
    ) -> None:
        super().__init__()
        if embed_norm_weight.ndim == 2 and embed_norm_weight.shape[0] == 1:
            embed_norm_weight = embed_norm_weight.squeeze(0)
        self.register_buffer("embed_tokens_weight", embed_tokens_weight.detach().contiguous(), persistent=True)
        self.register_buffer("embed_norm_weight", embed_norm_weight.detach().contiguous(), persistent=True)
        self.register_buffer("lm_head_weight", lm_head_weight.detach().contiguous(), persistent=True)
        self.rms_norm_eps = float(rms_norm_eps)

    @property
    def vocab_size(self) -> int:
        return int(self.lm_head_weight.shape[0])

    @property
    def hidden_size(self) -> int:
        return int(self.lm_head_weight.shape[1])

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Return target-normalized token embeddings `embed_norm(embed_tokens(ids))`."""
        raw = F.embedding(input_ids, self.embed_tokens_weight)
        return rms_norm_fp32(raw, self.embed_norm_weight, eps=self.rms_norm_eps)

    def project_logits(self, hidden: torch.Tensor) -> torch.Tensor:
        """Project `[..., H]` hidden states through frozen `lm_head` -> `[..., V]`."""
        return F.linear(hidden.to(dtype=self.lm_head_weight.dtype), self.lm_head_weight)

    def project_candidate_logits(self, hidden: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
        """Project ONLY candidate `token_ids` (`[..., k]`) without materializing full vocab.

        Args:
            hidden: `[..., H]` post-final-RMSNorm hidden states.
            token_ids: `[..., k]` candidate vocabulary indices.

        Returns:
            Raw (pre-softcap) candidate logits `[..., k]` in FP32.
        """
        h = hidden.to(dtype=self.lm_head_weight.dtype)
        w = F.embedding(token_ids, self.lm_head_weight)  # [..., k, H]
        return torch.einsum("...h,...kh->...k", h, w).float()

    def save(self, path: Path) -> Path:
        from safetensors.torch import save_file

        path.parent.mkdir(parents=True, exist_ok=True)
        save_file(
            {
                "embed_tokens.weight": self.embed_tokens_weight.detach().cpu().contiguous(),
                "embed_norm.weight": self.embed_norm_weight.detach().cpu().contiguous(),
                "lm_head.weight": self.lm_head_weight.detach().cpu().contiguous(),
            },
            str(path),
            metadata={"rms_norm_eps": str(self.rms_norm_eps)},
        )
        return path

    @classmethod
    def load(cls, path: Path, device: torch.device | str = "cpu") -> SharedTargetWeights:
        from safetensors import safe_open
        from safetensors.torch import load_file

        rms_eps = 1e-6
        with safe_open(str(path), framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            if "rms_norm_eps" in meta:
                rms_eps = float(meta["rms_norm_eps"])

        tensors = load_file(str(path), device=str(device))
        return cls(
            embed_tokens_weight=tensors["embed_tokens.weight"],
            embed_norm_weight=tensors["embed_norm.weight"],
            lm_head_weight=tensors["lm_head.weight"],
            rms_norm_eps=rms_eps,
        )


def _extract_shared_weights_from_vllm_model(model: Any) -> SharedTargetWeights:
    """Clone `embed_tokens`, `embed_norm`, and `lm_head` from live vLLM Inkling2 model."""
    inner = getattr(model, "model", model)
    embed_w = inner.embed_tokens.weight.detach().clone()
    embed_norm_w = inner.embed_norm.weight.detach().clone()
    lm_head_w = model.lm_head.weight.detach().clone()
    eps = float(getattr(inner.embed_norm, "eps", 1e-6))
    return SharedTargetWeights(
        embed_tokens_weight=embed_w,
        embed_norm_weight=embed_norm_w,
        lm_head_weight=lm_head_w,
        rms_norm_eps=eps,
    )


def slice_hidden_window(hidden: torch.Tensor, start: int = 0, end: int | None = None) -> torch.Tensor:
    """Return a contiguous `[end - start, D]` slice from a `[L, D]` extracted hidden tensor."""
    seq_len = int(hidden.shape[0])
    s = max(0, int(start))
    e = seq_len if end is None else min(seq_len, int(end))
    if s >= e:
        raise ValueError(f"Invalid hidden window [{s}:{e}] for seq_len={seq_len}.")
    return hidden[s:e].contiguous()


class VllmInkling2Teacher:
    """In-process vLLM NVFP4+MXFP8 teacher capturing native `[5, 23, 41, 48]` aux hidden states.

    Requires `VLLM_ENABLE_V1_MULTIPROCESSING=0` so the EngineCore runs in-process and our
    post-hook on `Inkling2LoopModel` shares memory directly with zero IPC overhead.
    """

    def __init__(
        self,
        model_id: str = "thinkingmachines/Inkling-2-Mini",
        max_model_len: int = 16384,
        max_num_batched_tokens: int = 2048,
        max_num_seqs: int = 1,
        gpu_memory_utilization: float = 0.35,
        tap_visits: tuple[int, ...] = INKLING2_TAP_VISITS,
        seed: int = 42,
        enforce_eager: bool = True,
    ) -> None:
        # Must be set before importing/initializing vLLM V1 EngineCore
        os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] = "0"

        from vllm import LLM, SamplingParams

        self.model_id = model_id
        self.max_model_len = int(max_model_len)
        self.max_num_batched_tokens = int(max_num_batched_tokens)
        self.max_num_seqs = int(max_num_seqs)
        self.tap_visits = tuple(int(v) for v in tap_visits)
        self._recording = False
        self._target_seq_len: int = 0
        self._captured_tokens: int = 0
        self._capture_device: torch.device | str = "cpu"
        self._captured_chunks: list[torch.Tensor] = []
        self._hook_handle: Any = None
        self.shared_weights: SharedTargetWeights | None = None

        LOGGER.info(
            "Initializing vLLM NVFP4 teacher %s (max_model_len=%d, max_num_batched_tokens=%d, "
            "max_num_seqs=%d, gpu_mem_util=%.2f, eager=%s, taps=%s)",
            model_id,
            self.max_model_len,
            self.max_num_batched_tokens,
            self.max_num_seqs,
            gpu_memory_utilization,
            enforce_eager,
            self.tap_visits,
        )
        self.llm = LLM(
            model=model_id,
            max_model_len=self.max_model_len + 16,
            max_num_batched_tokens=self.max_num_batched_tokens,
            max_num_seqs=self.max_num_seqs,
            gpu_memory_utilization=float(gpu_memory_utilization),
            enable_prefix_caching=False,
            enforce_eager=bool(enforce_eager),
            limit_mm_per_prompt={"image": 0},
            trust_remote_code=True,
            seed=int(seed),
        )
        self._sampling_params = SamplingParams(
            max_tokens=1,
            temperature=0.0,
            detokenize=False,
            seed=int(seed),
        )
        self._attach_hook()

    def _attach_hook(self) -> None:
        captured_ref = self._captured_chunks
        teacher_self = self
        attached_flag = {"ok": False}

        def _setup_model(model: Any) -> None:
            if not hasattr(model, "set_aux_hidden_state_layers"):
                raise RuntimeError(
                    f"Loaded vLLM model {type(model).__name__} does not expose "
                    "`set_aux_hidden_state_layers`; expected Inkling2LoopForConditionalGeneration."
                )
            model.set_aux_hidden_state_layers(teacher_self.tap_visits)
            teacher_self.shared_weights = _extract_shared_weights_from_vllm_model(model)

            inner = model.model
            expected_taps = len(teacher_self.tap_visits)

            def _capture_and_unwrap(_module: nn.Module, _args: Any, output: Any) -> Any:
                if isinstance(output, tuple) and len(output) == 2:
                    out_hidden, aux_list = output
                    if teacher_self._recording and teacher_self._captured_tokens < teacher_self._target_seq_len:
                        if len(aux_list) != expected_taps:
                            raise RuntimeError(
                                f"Expected {expected_taps} aux hidden states for taps "
                                f"{teacher_self.tap_visits}, got {len(aux_list)}."
                            )
                        remaining = teacher_self._target_seq_len - teacher_self._captured_tokens
                        n_tok = int(aux_list[0].shape[0])
                        if n_tok > remaining:
                            cat = torch.cat([t[:remaining] for t in aux_list], dim=-1).detach()
                            teacher_self._captured_tokens += remaining
                        else:
                            cat = torch.cat(aux_list, dim=-1).detach()
                            teacher_self._captured_tokens += n_tok
                        captured_ref.append(cat.to(device=teacher_self._capture_device, dtype=torch.bfloat16))
                    # Unwrap back to single tensor so non-speculative GPUModelRunner succeeds
                    return out_hidden
                return output

            teacher_self._hook_handle = inner.register_forward_hook(_capture_and_unwrap)
            attached_flag["ok"] = True

        self.llm.apply_model(_setup_model)
        if not attached_flag["ok"] or self.shared_weights is None:
            raise RuntimeError(
                "vLLM teacher hook did not attach in-process. Verify "
                "VLLM_ENABLE_V1_MULTIPROCESSING=0 is active before vLLM initialization."
            )
        LOGGER.info(
            "Attached native Inkling2LoopModel aux hook for visits %s; extracted shared weights "
            "(vocab=%d, hidden=%d).",
            self.tap_visits,
            self.shared_weights.vocab_size,
            self.shared_weights.hidden_size,
        )

    @torch.no_grad()
    def extract_sequence(
        self,
        token_ids: list[int],
        out_device: torch.device | str = "cpu",
        pad_bucket: int = 256,
        pad_token_id: int = 199999,
    ) -> torch.Tensor:
        """Run 1 faithful NVFP4 prefill pass and return `[L, 4 * 2304]` BF16 target hidden states.

        Supports sequences up to `self.max_model_len` (default 16384; configurable to 32768/65536).
        Right-pads to a multiple of `pad_bucket` (default 256) so vLLM/Triton only ever sees
        8 prefill bucket sizes (256..2048), eliminating ~3.5s per-length JIT stalls (58x speedup)
        with zero causal leakage into positions `[0, seq_len)`.
        The last 2304 channels (`[:, -2304:]`) are the post-final-RMSNorm `out` (visit 48).
        """
        seq_len = len(token_ids)
        if seq_len == 0:
            raise ValueError("Cannot extract hidden states for empty token_ids.")
        if seq_len > self.max_model_len:
            token_ids = token_ids[: self.max_model_len]
            seq_len = len(token_ids)

        padded_ids = list(token_ids)
        if pad_bucket > 1:
            rem = seq_len % pad_bucket
            if rem != 0:
                pad_n = pad_bucket - rem
                if seq_len + pad_n <= self.max_model_len:
                    padded_ids.extend([int(pad_token_id)] * pad_n)
        run_len = len(padded_ids)

        self._captured_chunks.clear()
        self._capture_device = out_device
        self._target_seq_len = run_len
        self._captured_tokens = 0
        self._recording = True
        try:
            self.llm.generate(
                [{"prompt_token_ids": padded_ids}],
                self._sampling_params,
                use_tqdm=False,
            )
        finally:
            self._recording = False
            self._target_seq_len = 0
            self._captured_tokens = 0

        if not self._captured_chunks:
            raise RuntimeError(
                f"No aux hidden states captured during vLLM prefill for seq_len={seq_len}."
            )

        hidden = (
            self._captured_chunks[0]
            if len(self._captured_chunks) == 1
            else torch.cat(self._captured_chunks, dim=0)
        )
        self._captured_chunks.clear()

        expected_dim = len(self.tap_visits) * HIDDEN_SIZE
        if hidden.shape[0] < seq_len or hidden.shape[1] != expected_dim:
            raise RuntimeError(
                f"Captured hidden shape {tuple(hidden.shape)} incompatible with "
                f"expected (>={seq_len}, {expected_dim})."
            )
        hidden = hidden[:seq_len].contiguous()
        if not torch.isfinite(hidden).all():
            raise RuntimeError("Non-finite values detected in vLLM NVFP4 teacher hidden states!")
        return hidden

    @torch.no_grad()
    def extract_window(
        self,
        token_ids: list[int],
        window_start: int = 0,
        window_end: int | None = None,
        out_device: torch.device | str = "cpu",
    ) -> torch.Tensor:
        """Extract hidden states for `[window_start:window_end]` with full causal prefix context."""
        if window_end is not None and window_end < len(token_ids):
            token_ids = token_ids[:window_end]
        full_hidden = self.extract_sequence(token_ids, out_device=out_device)
        return slice_hidden_window(full_hidden, start=window_start, end=window_end)

    def close(self) -> None:
        if self._hook_handle is not None:
            try:
                self._hook_handle.remove()
            except Exception:
                pass
            self._hook_handle = None
        if hasattr(self, "llm") and self.llm is not None:
            try:
                del self.llm
            except Exception:
                pass
            self.llm = None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self) -> VllmInkling2Teacher:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()


def load_trace_slice(
    traces_dir: Path,
    start_idx: int = 0,
    max_prompts: int = 5000,
    max_seq_len: int = 16384,
) -> list[dict[str, Any]]:
    """Load `[start_idx : start_idx + max_prompts]` valid traces from Stage 3 Parquet shards."""
    import pyarrow.parquet as pq

    shard_paths = sorted(traces_dir.glob("shard_*.parquet"))
    if not shard_paths:
        shard_paths = sorted(traces_dir.glob("*.parquet"))
    if not shard_paths:
        raise FileNotFoundError(f"No Parquet trace shards found in {traces_dir}")

    records: list[dict[str, Any]] = []
    seen = 0
    end_idx = start_idx + max_prompts

    for shard in shard_paths:
        if seen >= end_idx:
            break
        table = pq.read_table(shard, columns=["prompt_token_ids", "completion_token_ids"])
        prompts = table["prompt_token_ids"].to_pylist()
        completions = table["completion_token_ids"].to_pylist()
        for p_ids, c_ids in zip(prompts, completions):
            if not p_ids or not c_ids:
                continue
            if max(c_ids) >= UNPADDED_VOCAB_SIZE:
                continue
            if seen >= start_idx and seen < end_idx:
                full_ids = (list(p_ids) + list(c_ids))[:max_seq_len]
                prompt_len = min(len(p_ids), len(full_ids))
                if len(full_ids) > prompt_len:
                    records.append(
                        {
                            "input_ids": full_ids,
                            "prompt_len": prompt_len,
                        }
                    )
            seen += 1
            if seen >= end_idx:
                break

    return records


def extract_chunk_to_file(
    teacher: VllmInkling2Teacher,
    records: list[dict[str, Any]],
    chunk_path: Path,
    max_disk_gb: float = 25.0,
) -> dict[str, Any]:
    """Extract a single chunk of trace records to `chunk_path` with disk-cap guard."""
    chunk_path.parent.mkdir(parents=True, exist_ok=True)
    current_gb = compute_dir_size_bytes(chunk_path.parent) / (1024**3)
    if current_gb >= max_disk_gb:
        raise RuntimeError(
            f"Disk safety cap reached in {chunk_path.parent}: {current_gb:.2f} GiB >= {max_disk_gb:.2f} GiB. "
            "Consume and delete older chunks before extracting more."
        )

    samples: list[dict[str, torch.Tensor]] = []
    total_tokens = 0
    t0 = time.monotonic()

    for rec in records:
        ids = rec["input_ids"]
        prompt_len = int(rec["prompt_len"])
        hidden = teacher.extract_sequence(ids, out_device="cpu")
        asst_mask = torch.zeros(len(ids), dtype=torch.bool)
        asst_mask[prompt_len:] = True
        samples.append(
            {
                "input_ids": torch.tensor(ids, dtype=torch.int32),
                "assistant_mask": asst_mask,
                "target_hidden": hidden,  # [L, 9216] BF16; last 2304 = visit 48 post-RMSNorm
            }
        )
        total_tokens += len(ids)

    tmp_path = chunk_path.with_suffix(".pt.tmp")
    torch.save(samples, tmp_path)
    tmp_path.replace(chunk_path)
    elapsed = max(1e-6, time.monotonic() - t0)
    size_mb = chunk_path.stat().st_size / (1024**2)

    return {
        "chunk_file": chunk_path.name,
        "num_samples": len(samples),
        "total_tokens": total_tokens,
        "size_mb": round(size_mb, 2),
        "elapsed_s": round(elapsed, 2),
        "tok_per_sec": round(total_tokens / elapsed, 1),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Option C: Extract vLLM NVFP4+MXFP8 teacher hidden states [5, 23, 41, 48] in disk-safe chunks."
    )
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=LOCAL_WORK / "hidden_chunks",
        help="Local SSD directory for rolling BF16 hidden-state chunks.",
    )
    parser.add_argument("--model-id", type=str, default="thinkingmachines/Inkling-2-Mini")
    parser.add_argument("--start-idx", type=int, default=0)
    parser.add_argument("--max-prompts", type=int, default=500)
    parser.add_argument("--chunk-prompts", type=int, default=250)
    parser.add_argument("--max-seq-len", type=int, default=16384)
    parser.add_argument("--max-num-batched-tokens", type=int, default=2048)
    parser.add_argument("--max-num-seqs", type=int, default=1)
    parser.add_argument("--max-disk-gb", type=float, default=25.0)
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.55)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    configure_arch_caches(LOCAL_WORK)

    traces_dir = args.traces_dir or (args.drive_root / "traces")
    records = load_trace_slice(
        traces_dir=traces_dir,
        start_idx=args.start_idx,
        max_prompts=args.max_prompts,
        max_seq_len=args.max_seq_len,
    )
    if not records:
        LOGGER.error("No valid traces found in %s for [%d:%d]", traces_dir, args.start_idx, args.start_idx + args.max_prompts)
        return 1

    args.output_dir.mkdir(parents=True, exist_ok=True)
    chunk_infos: list[dict[str, Any]] = []

    with VllmInkling2Teacher(
        model_id=args.model_id,
        max_model_len=args.max_seq_len,
        max_num_batched_tokens=args.max_num_batched_tokens,
        max_num_seqs=args.max_num_seqs,
        gpu_memory_utilization=args.gpu_memory_utilization,
        seed=args.seed,
    ) as teacher:
        assert teacher.shared_weights is not None
        shared_path = args.output_dir / SHARED_WEIGHTS_FILENAME
        teacher.shared_weights.save(shared_path)
        LOGGER.info("Saved shared target weights -> %s (%.2f MB)", shared_path, shared_path.stat().st_size / 1e6)

        for chunk_idx, offset in enumerate(range(0, len(records), args.chunk_prompts)):
            sub = records[offset : offset + args.chunk_prompts]
            chunk_path = args.output_dir / f"chunk_{chunk_idx:04d}.pt"
            info = extract_chunk_to_file(teacher, sub, chunk_path, max_disk_gb=args.max_disk_gb)
            chunk_infos.append(info)
            LOGGER.info(
                "Extracted %s: %d samples, %d tokens, %.1f MB (%.1f tok/s)",
                info["chunk_file"],
                info["num_samples"],
                info["total_tokens"],
                info["size_mb"],
                info["tok_per_sec"],
            )

    manifest = {
        "updated_utc": datetime.now(timezone.utc).isoformat(),
        "model_id": args.model_id,
        "tap_visits": list(INKLING2_TAP_VISITS),
        "hidden_size": HIDDEN_SIZE,
        "vocab_size": VOCAB_SIZE,
        "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
        "shared_weights": SHARED_WEIGHTS_FILENAME,
        "start_idx": args.start_idx,
        "num_prompts": len(records),
        "max_seq_len": args.max_seq_len,
        "chunks": chunk_infos,
    }
    (args.output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    LOGGER.info("Extraction complete: %d chunks in %s", len(chunk_infos), args.output_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
