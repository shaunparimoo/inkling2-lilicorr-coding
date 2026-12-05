#!/usr/bin/env python3
"""Stage 4: Option C vLLM NVFP4 Teacher + Real ModelOpt LiLiCorrModule Trainer.

Why Option C?
  HF `transformers 5.24.1` cannot natively load `quant_method: "modelopt"` NVFP4+MXFP8
  checkpoints (skips quantization, eats 85.73 GiB VRAM, falls back to slow Python
  `causal_conv1d`). Option C uses vLLM `0.34.1`'s native Blackwell NVFP4+MXFP8
  `Inkling2LoopForConditionalGeneration` (~17.6 GiB weights) to produce exact
  `[5, 23, 41, 48]` target hidden states (where visit 48 is post-final-RMSNorm `out`).

Supported `--teacher-mode` options:
  - `vllm_inline` (default): Instantiates `VllmInkling2Teacher(gpu_memory_utilization=0.35)`
    in-process (`VLLM_ENABLE_V1_MULTIPROCESSING=0`) in `torch.no_grad()` alongside
    `LiLiCorrModule`. Zero disk needed for hidden states; ~43 GiB peak VRAM on 96 GiB
    RTX PRO 6000.
  - `vllm_chunked`: Extracts rolling chunks (`--chunk-prompts 250`, peak disk <= 20 GiB
    on `/tmp/lilicorr_work/hidden_chunks`), shuts down vLLM, trains on each chunk, and
    deletes consumed chunks automatically (~15 GiB peak training VRAM).
  - `offline_dir`: Reads pre-extracted `chunk_*.pt` + `teacher_shared_weights.safetensors`
    from `--hidden-dir` (created by `src/extract_hidden_states.py`) without deleting them.

Training objective (exact ModelOpt `HFLiLiCorrModel` `margin` variant + Inkling-2-Mini numerics):
  - Real `modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrModule` (with a
    schema-identical `StandaloneLiLiCorrModule` fallback for CPU/unit-test environments).
  - Backbone DFlash loss (`origin_loss`): exponential position decay (`decay_factor=4.0`)
    cross-entropy over predicted slots `1..7` (`dflash_block_size=8`, `mask_token_id=200007`),
    with chunked `lm_head` (`--lm-head-chunk-blocks 64`) keeping peak logit VRAM `< 2 GiB`.
  - LiLiCorr candidate-lattice loss (`lilicorr_loss`, `candidate_topk=8`):
      `total_loss = origin_loss + 0.125 * L_ce + 0.125 * L_margin(2.0) + 0.25 * L_pen`
    with exact FP32 soft-cap-before-mask (`30.0 * tanh(x / 30.0)`, mask `>= 200058` to `-inf`).
  - FP32 master weights + BF16 CUDA autocast, draft-only checkpoints `< 10 GB` on
    `/mnt/exp/checkpoints/`, `SIGTERM` spot-preemption flush, deterministic `--resume`,
    and BF16 export matching the locked Stage 4 -> Stage 5 contract.
"""

from __future__ import annotations

import argparse
import gc
import hashlib
import json
import logging
import math
import os
import random
import shutil
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint as torch_checkpoint
from torch.utils.data import DataLoader, Dataset

# Allow running both as `python src/train_lilicorr.py` and `python -m src.train_lilicorr`
_REPO_ROOT = Path(__file__).resolve().parents[1]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from src.colab_ops import (
    DRIVE_ROOT,
    LOCAL_LOGS,
    LOCAL_WORK,
    SoftStopWatchdog,
    SpotPreemptionMonitor,
    atomic_sync_dir_to_drive,
    compute_dir_size_bytes,
    configure_arch_caches,
    write_heartbeat,
)
from src.extract_hidden_states import (
    SHARED_WEIGHTS_FILENAME,
    SharedTargetWeights,
    VllmInkling2Teacher,
    extract_chunk_to_file,
)
from src.numerics import (
    HIDDEN_SIZE,
    INKLING2_TAP_VISITS,
    LOGIT_SOFT_CAP,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
    apply_softcap_and_vocab_mask,
    assert_right_padded,
)

LOGGER = logging.getLogger("train_lilicorr")
MAX_CKPT_BYTES = 10 * 1024**3  # 10 GiB hard guard (prevents saving frozen target)

# Locked Inkling-2-Mini LiLiCorr draft geometry (Stage 4 -> Stage 5 contract)
DEFAULT_DRAFT_NUM_LAYERS = 5
DEFAULT_DRAFT_NUM_HEADS = 18
DEFAULT_DRAFT_NUM_KV_HEADS = 6
DEFAULT_DRAFT_HEAD_DIM = 128
DEFAULT_DRAFT_INTERMEDIATE_SIZE = 6144
DEFAULT_DRAFT_ROPE_THETA = 1000000.0
DEFAULT_DRAFT_MAX_POS = 131072
DEFAULT_DRAFT_RMS_NORM_EPS = 1e-6
DEFAULT_MASK_TOKEN_ID = 200007
DEFAULT_BLOCK_SIZE = 8


# ---------------------------------------------------------------------------
# Pure helper functions (importable for unit tests & Gate G4.1)
# ---------------------------------------------------------------------------


def load_yaml_config(path: str | Path) -> dict[str, Any]:
    """Load training YAML config using PyYAML."""
    import yaml

    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def build_assistant_loss_mask(
    prompt_len: int,
    completion_len: int,
    max_seq_len: int = 8192,
) -> tuple[int, torch.Tensor]:
    """Construct boolean mask that is True strictly on assistant completion tokens.

    All prompt tokens (system + user) are masked out (False -> -100 in labels).
    All assistant tokens (including `<|content_thinking|>`, `<|content_text|>`,
    and `<|end_message|>`) are unmasked (True).
    """
    total_len = min(prompt_len + completion_len, max_seq_len)
    mask = torch.zeros(total_len, dtype=torch.bool)
    if prompt_len < total_len:
        mask[prompt_len:total_len] = True
    return total_len, mask


def select_window_bounds(
    seq_len: int,
    max_seq_len: int,
    *,
    epoch: int = 0,
    sample_idx: int = 0,
    seed: int = 42,
    window_mode: str = "prefix_tail_50_50",
) -> tuple[int, int, str]:
    """Deterministically pick prefix `[:max_seq_len]` or tail `[-max_seq_len:]` (50/50) if `seq_len > max_seq_len`.

    Deterministic per `(seed, epoch, sample_idx)` using BLAKE2b so `--resume` reproduces
    identical windows regardless of `PYTHONHASHSEED`.
    """
    if seq_len <= max_seq_len:
        return 0, seq_len, "full"
    if window_mode == "prefix":
        return 0, max_seq_len, "prefix"
    if window_mode == "tail":
        return seq_len - max_seq_len, seq_len, "tail"
    digest = hashlib.blake2b(
        f"{int(seed)}:{int(epoch)}:{int(sample_idx)}".encode("utf-8"),
        digest_size=8,
    ).digest()
    use_tail = (int.from_bytes(digest, "little") & 1) == 1
    if use_tail:
        return seq_len - max_seq_len, seq_len, "tail"
    return 0, max_seq_len, "prefix"


def slice_sample_window(
    sample: dict[str, Any],
    max_seq_len: int = 8192,
    *,
    epoch: int = 0,
    sample_idx: int = 0,
    seed: int = 42,
    window_mode: str = "prefix_tail_50_50",
    teacher_max_model_len: int = 16384,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, Any]:
    """Slice a raw or pre-extracted sample with exact alignment across `input_ids`, `assistant_mask`, and `target_hidden`.

    Prompt tokens are accurately masked (`False`) even on tail windows that overlap the prompt.
    If a sampled `prefix` window has zero valid DFlash anchor positions (i.e. `prompt_len >= max_seq_len - block_size + 1`)
    while the tail window has valid anchors, forces `tail_forced` so long prompts are never wasted as zero-loss steps.
    """
    eff_teacher_cap = max(int(teacher_max_model_len), int(max_seq_len))
    if "input_ids" in sample and "assistant_mask" in sample:
        ids_raw = sample["input_ids"]
        full_ids = (
            ids_raw.tolist()[:eff_teacher_cap]
            if isinstance(ids_raw, torch.Tensor)
            else list(ids_raw)[:eff_teacher_cap]
        )
        full_mask = sample["assistant_mask"][: len(full_ids)].bool()
    else:
        prompt_ids = list(sample["prompt_token_ids"])
        comp_ids = list(sample["completion_token_ids"])
        full_ids = (prompt_ids + comp_ids)[:eff_teacher_cap]
        _, full_mask = build_assistant_loss_mask(
            len(prompt_ids), len(comp_ids), max_seq_len=len(full_ids)
        )

    start, end, mode = select_window_bounds(
        len(full_ids),
        max_seq_len,
        epoch=epoch,
        sample_idx=sample_idx,
        seed=seed,
        window_mode=window_mode,
    )
    if mode == "prefix" and len(full_ids) > max_seq_len:
        eff_bs = max(int(block_size), 1)
        prefix_anchor_end = max(start, end - eff_bs + 1)
        if not bool(full_mask[start:prefix_anchor_end].any().item()):
            tail_start = len(full_ids) - max_seq_len
            tail_end = len(full_ids)
            tail_anchor_end = max(tail_start, tail_end - eff_bs + 1)
            if bool(full_mask[tail_start:tail_anchor_end].any().item()):
                start, end, mode = tail_start, tail_end, "tail_forced"
    out: dict[str, Any] = {
        "window_ids": full_ids[start:end],
        "window_mask": full_mask[start:end],
        "window_start": start,
        "window_end": end,
        "window_mode": mode,
        # Strictly causal teacher only needs tokens up to `end`
        "teacher_ids": full_ids[:end],
    }
    if "target_hidden" in sample:
        out["target_hidden"] = sample["target_hidden"][start:end]
    return out


def sample_anchor_positions(
    assistant_mask: torch.Tensor,
    max_anchors: int = 512,
    block_size: int = 8,
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Sample DFlash anchor positions strictly from unmasked assistant tokens (legacy helper)."""
    if assistant_mask.ndim != 2:
        raise ValueError(f"Expected 2D assistant_mask [B, L], got shape {tuple(assistant_mask.shape)}")

    batch_size, seq_len = assistant_mask.shape
    max_anchor_count = max(1, max_anchors // max(1, block_size))
    sampled: list[torch.Tensor] = []

    for b in range(batch_size):
        valid_positions = torch.nonzero(assistant_mask[b], as_tuple=False).squeeze(-1)
        if seq_len > 1:
            valid_positions = valid_positions[valid_positions < seq_len - 1]
        if valid_positions.numel() == 0:
            valid_positions = torch.nonzero(assistant_mask[b], as_tuple=False).squeeze(-1)
        if valid_positions.numel() <= max_anchor_count:
            chosen = valid_positions
        else:
            perm = torch.randperm(valid_positions.numel(), generator=generator, device=valid_positions.device)
            chosen = valid_positions[perm[:max_anchor_count]].sort().values
        sampled.append(chosen)
    return sampled


def sample_dflash_anchors(
    loss_mask: torch.Tensor,
    block_size: int = DEFAULT_BLOCK_SIZE,
    num_anchors: int = 512,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """ModelOpt-exact random anchor sampling returning `(anchor_positions [B, N], block_keep_mask [B, N])`.

    Matches `HFDFlashModel._sample_anchor_positions` in `modelopt_hf_dflash.py`.
    """
    bsz, seq_len = loss_mask.shape
    device = loss_mask.device
    max_anchor = max(seq_len - block_size, 0)
    valid = loss_mask[:, : max_anchor + 1] > 0.5
    valid_counts = valid.sum(dim=1)
    max_valid = int(valid_counts.max().item()) if bsz > 0 else 0
    if max_valid <= 0:
        return (
            torch.zeros((bsz, 0), dtype=torch.long, device=device),
            torch.zeros((bsz, 0), dtype=torch.bool, device=device),
        )

    max_n = max(min(num_anchors, max_valid, max_anchor + 1), 1)
    cap = valid_counts.max().clamp(min=0, max=max_n)

    indices = torch.arange(max_anchor + 1, device=device).unsqueeze(0).expand(bsz, -1)
    fill = torch.tensor(seq_len + 1, device=device)
    masked_indices = torch.where(valid, indices, fill)

    random_vals = torch.rand((bsz, max_anchor + 1), device=device, generator=generator)
    random_vals = torch.where(valid, random_vals, torch.tensor(2.0, device=device))

    _, sorted_idx = random_vals.sort(dim=1)
    gathered = torch.gather(masked_indices, 1, sorted_idx)

    cols = torch.arange(max_n, device=device).unsqueeze(0)
    anchors = torch.where(cols < cap, gathered[:, :max_n], fill).sort(dim=1).values
    keep = cols < torch.minimum(valid_counts, cap).unsqueeze(1)
    anchors = torch.where(keep, anchors, torch.zeros((), dtype=torch.long, device=device))
    return anchors, keep


def collate_right_padded_batch(
    samples: list[dict[str, Any]],
    pad_token_id: int = 199999,
    max_seq_len: int = 8192,
    pad_to_multiple_of: int = DEFAULT_BLOCK_SIZE,
    *,
    epoch: int = 0,
    seed: int = 42,
    window_mode: str = "prefix_tail_50_50",
    teacher_max_model_len: int = 16384,
    block_size: int = DEFAULT_BLOCK_SIZE,
) -> dict[str, torch.Tensor]:
    """Right-pad variable-length trace samples with deterministic prefix/tail windowing."""
    seqs: list[list[int]] = []
    masks: list[torch.Tensor] = []
    teacher_seqs: list[list[int]] = []
    win_starts: list[int] = []
    sliced_hiddens: list[torch.Tensor] = []
    has_hidden = "target_hidden" in samples[0]

    for local_i, s in enumerate(samples):
        s_idx = int(s.get("sample_idx", local_i))
        sliced = slice_sample_window(
            s,
            max_seq_len=max_seq_len,
            epoch=epoch,
            sample_idx=s_idx,
            seed=seed,
            window_mode=window_mode,
            teacher_max_model_len=teacher_max_model_len,
            block_size=block_size,
        )
        seqs.append(sliced["window_ids"])
        masks.append(sliced["window_mask"])
        teacher_seqs.append(sliced["teacher_ids"])
        win_starts.append(int(sliced["window_start"]))
        if has_hidden:
            sliced_hiddens.append(sliced["target_hidden"])

    max_len = max(len(x) for x in seqs)
    if pad_to_multiple_of > 1 and (max_len % pad_to_multiple_of) != 0:
        max_len = ((max_len + pad_to_multiple_of - 1) // pad_to_multiple_of) * pad_to_multiple_of
    batch_size = len(seqs)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    assistant_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    seq_lens = torch.tensor([len(x) for x in seqs], dtype=torch.long)
    window_starts_t = torch.tensor(win_starts, dtype=torch.long)

    for i, (ids, amask) in enumerate(zip(seqs, masks)):
        length = len(ids)
        t_ids = torch.tensor(ids, dtype=torch.long)
        input_ids[i, :length] = t_ids
        attention_mask[i, :length] = 1
        assistant_mask[i, :length] = amask
        labels[i, :length] = torch.where(amask, t_ids, torch.full_like(t_ids, -100))

    assert_right_padded(attention_mask)
    batch: dict[str, torch.Tensor] = {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "assistant_mask": assistant_mask,
        "labels": labels,
        "seq_lens": seq_lens,
        "window_starts": window_starts_t,
    }

    if has_hidden:
        hidden_dim = int(sliced_hiddens[0].shape[-1])
        target_hidden = torch.zeros((batch_size, max_len, hidden_dim), dtype=torch.bfloat16)
        for i, h in enumerate(sliced_hiddens):
            target_hidden[i, : h.shape[0]] = h.to(torch.bfloat16)
        batch["target_hidden"] = target_hidden
    elif any(ws > 0 for ws in win_starts):
        max_t_len = max(len(x) for x in teacher_seqs)
        teacher_input_ids = torch.full((batch_size, max_t_len), pad_token_id, dtype=torch.long)
        teacher_seq_lens = torch.tensor([len(x) for x in teacher_seqs], dtype=torch.long)
        for i, t_seq in enumerate(teacher_seqs):
            teacher_input_ids[i, : len(t_seq)] = torch.tensor(t_seq, dtype=torch.long)
        batch["teacher_input_ids"] = teacher_input_ids
        batch["teacher_seq_lens"] = teacher_seq_lens

    return batch


def _resolve_arch_settings(cfg: dict[str, Any]) -> dict[str, Any]:
    """Resolve locked draft + LiLiCorr architecture settings from YAML config."""
    target_cfg = cfg.get("target_model", {})
    drafter_cfg = cfg.get("drafter", {})
    arch_cfg = drafter_cfg.get("dflash_architecture_config", {})

    hidden_size = int(target_cfg.get("hidden_size", HIDDEN_SIZE))
    num_layers = int(drafter_cfg.get("num_draft_layers", DEFAULT_DRAFT_NUM_LAYERS))
    num_heads = int(drafter_cfg.get("num_attention_heads", DEFAULT_DRAFT_NUM_HEADS))
    num_kv_heads = int(drafter_cfg.get("num_key_value_heads", DEFAULT_DRAFT_NUM_KV_HEADS))
    head_dim = int(drafter_cfg.get("head_dim", DEFAULT_DRAFT_HEAD_DIM))
    intermediate_size = int(drafter_cfg.get("intermediate_size", DEFAULT_DRAFT_INTERMEDIATE_SIZE))
    block_size = int(drafter_cfg.get("dflash_block_size", DEFAULT_BLOCK_SIZE))
    mask_token_id = int(drafter_cfg.get("dflash_mask_token_id", DEFAULT_MASK_TOKEN_ID))
    target_layer_ids = [int(v) for v in target_cfg.get("target_layer_ids", list(INKLING2_TAP_VISITS))]

    return {
        "hidden_size": hidden_size,
        "num_hidden_layers": num_layers,
        "num_attention_heads": num_heads,
        "num_key_value_heads": num_kv_heads,
        "head_dim": head_dim,
        "intermediate_size": intermediate_size,
        "hidden_act": "silu",
        "rms_norm_eps": float(drafter_cfg.get("rms_norm_eps", DEFAULT_DRAFT_RMS_NORM_EPS)),
        "rope_theta": float(drafter_cfg.get("rope_theta", DEFAULT_DRAFT_ROPE_THETA)),
        "max_position_embeddings": int(drafter_cfg.get("max_position_embeddings", DEFAULT_DRAFT_MAX_POS)),
        "attention_bias": False,
        "attention_dropout": 0.0,
        "tie_word_embeddings": False,
        "vocab_size": int(target_cfg.get("vocab_size", VOCAB_SIZE)),
        "unpadded_vocab_size": int(target_cfg.get("unpadded_vocab_size", UNPADDED_VOCAB_SIZE)),
        "final_logit_softcapping": float(target_cfg.get("final_logit_softcapping", LOGIT_SOFT_CAP)),
        "base_model_name_or_path": str(target_cfg.get("model_name_or_path", "thinkingmachines/Inkling-2-Mini")),
        "target_layer_ids": target_layer_ids,
        "backbone_type": str(drafter_cfg.get("backbone_type", "dflash")),
        "local_layer_ids": [int(i) for i in (drafter_cfg.get("local_layer_ids") or [])],
        "sliding_window_size": int(drafter_cfg.get("sliding_window_size", 0) or 0),
        "block_size": block_size,
        "num_speculative_tokens": int(drafter_cfg.get("num_speculative_tokens", block_size - 1)),
        "mask_token_id": mask_token_id,
        "projector_type": str(arch_cfg.get("projector_type", drafter_cfg.get("projector_type", "lilicorr"))),
        "lilicorr_candidate_topk": int(arch_cfg.get("lilicorr_candidate_topk", 8)),
        "lilicorr_hidden_size": int(arch_cfg.get("lilicorr_hidden_size", 1024)),
        "lilicorr_factor_dim": int(arch_cfg.get("lilicorr_factor_dim", 1024)),
        "lilicorr_num_layers": int(arch_cfg.get("lilicorr_num_layers", 2)),
        "lilicorr_num_heads": int(arch_cfg.get("lilicorr_num_heads", 8)),
        "lilicorr_mlp_ratio": float(arch_cfg.get("lilicorr_mlp_ratio", 2.0)),
        "lilicorr_logit_scale": float(arch_cfg.get("lilicorr_logit_scale", 8.0)),
        "lilicorr_vector_eps": float(arch_cfg.get("lilicorr_vector_eps", 1e-4)),
    }


def build_export_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the locked Stage 4 -> Stage 5 export `config.json` (matching vLLM LiLiCorr speculator)."""
    s = _resolve_arch_settings(cfg)
    dflash_config = {
        "projector_type": s["projector_type"],
        "backbone_type": s["backbone_type"],
        "target_layer_ids": list(s["target_layer_ids"]),
        "local_layer_ids": list(s["local_layer_ids"]),
        "sliding_window_size": s["sliding_window_size"],
        "mask_token_id": s["mask_token_id"],
        "block_size": s["block_size"],
        "sample_from_anchor": False,
        "lilicorr_candidate_topk": s["lilicorr_candidate_topk"],
        "lilicorr_hidden_size": s["lilicorr_hidden_size"],
        "lilicorr_factor_dim": s["lilicorr_factor_dim"],
        "lilicorr_num_layers": s["lilicorr_num_layers"],
        "lilicorr_num_heads": s["lilicorr_num_heads"],
        "lilicorr_mlp_ratio": s["lilicorr_mlp_ratio"],
        "lilicorr_logit_scale": s["lilicorr_logit_scale"],
        "lilicorr_vector_eps": s["lilicorr_vector_eps"],
    }
    return {
        "architectures": ["Inkling2LiLiCorrModel"],
        "model_type": "qwen3",
        "projector_type": s["projector_type"],
        "backbone_type": s["backbone_type"],
        "local_layer_ids": list(s["local_layer_ids"]),
        "sliding_window_size": s["sliding_window_size"],
        "hidden_size": s["hidden_size"],
        "num_hidden_layers": s["num_hidden_layers"],
        "num_draft_layers": s["num_hidden_layers"],
        "num_attention_heads": s["num_attention_heads"],
        "num_key_value_heads": s["num_key_value_heads"],
        "head_dim": s["head_dim"],
        "intermediate_size": s["intermediate_size"],
        "hidden_act": s["hidden_act"],
        "rms_norm_eps": s["rms_norm_eps"],
        "rope_theta": s["rope_theta"],
        "max_position_embeddings": s["max_position_embeddings"],
        "attention_bias": s["attention_bias"],
        "attention_dropout": s["attention_dropout"],
        "tie_word_embeddings": s["tie_word_embeddings"],
        "vocab_size": s["vocab_size"],
        "unpadded_vocab_size": s["unpadded_vocab_size"],
        "final_logit_softcapping": s["final_logit_softcapping"],
        "target_layer_ids": list(s["target_layer_ids"]),
        "eagle_aux_hidden_state_layer_ids": list(s["target_layer_ids"]),
        "block_size": s["block_size"],
        "dflash_block_size": s["block_size"],
        "num_speculative_tokens": s["num_speculative_tokens"],
        "mask_token_id": s["mask_token_id"],
        "dflash_mask_token_id": s["mask_token_id"],
        "sample_from_anchor": False,
        "lilicorr_candidate_topk": s["lilicorr_candidate_topk"],
        "lilicorr_hidden_size": s["lilicorr_hidden_size"],
        "lilicorr_factor_dim": s["lilicorr_factor_dim"],
        "lilicorr_num_layers": s["lilicorr_num_layers"],
        "lilicorr_num_heads": s["lilicorr_num_heads"],
        "lilicorr_mlp_ratio": s["lilicorr_mlp_ratio"],
        "lilicorr_logit_scale": s["lilicorr_logit_scale"],
        "lilicorr_vector_eps": s["lilicorr_vector_eps"],
        "dflash_config": dflash_config,
        "base_model_name_or_path": s["base_model_name_or_path"],
        "torch_dtype": "bfloat16",
    }


def validate_export_dir(export_dir: Path) -> dict[str, Any]:
    """Validate Gate G4.2 / G4.3 export schema and finite draft-only weights."""
    config_path = export_dir / "config.json"
    if not config_path.exists():
        raise FileNotFoundError(f"Missing export config.json at {config_path}")

    with open(config_path, "r", encoding="utf-8") as f:
        exp_cfg = json.load(f)

    required_values = {
        "projector_type": "lilicorr",
        "hidden_size": HIDDEN_SIZE,
        "vocab_size": VOCAB_SIZE,
        "unpadded_vocab_size": UNPADDED_VOCAB_SIZE,
        "final_logit_softcapping": LOGIT_SOFT_CAP,
        "target_layer_ids": list(INKLING2_TAP_VISITS),
        "dflash_mask_token_id": DEFAULT_MASK_TOKEN_ID,
    }
    for key, expected in required_values.items():
        actual = exp_cfg.get(key)
        if actual != expected:
            raise AssertionError(f"Export config mismatch for {key}: expected {expected!r}, got {actual!r}")

    block_size = int(exp_cfg.get("dflash_block_size", 0) or 0)
    if block_size not in (8, 16):
        raise AssertionError(f"Export config dflash_block_size must be 8 or 16, got {block_size!r}")
    backbone_type = str(exp_cfg.get("backbone_type", "dflash"))
    if backbone_type not in ("dflash", "dspark_3l"):
        raise AssertionError(f"Unsupported export backbone_type: {backbone_type!r}")
    if backbone_type == "dspark_3l":
        if int(exp_cfg.get("num_hidden_layers", 0)) != 3:
            raise AssertionError(f"dspark_3l export must have num_hidden_layers=3, got {exp_cfg.get('num_hidden_layers')!r}")
        if list(exp_cfg.get("local_layer_ids") or []) != [0, 2]:
            raise AssertionError(f"dspark_3l export must have local_layer_ids=[0, 2], got {exp_cfg.get('local_layer_ids')!r}")
        if int(exp_cfg.get("sliding_window_size", 0)) != 1024:
            raise AssertionError(f"dspark_3l export must have sliding_window_size=1024, got {exp_cfg.get('sliding_window_size')!r}")

    size_bytes = compute_dir_size_bytes(export_dir)
    if size_bytes >= MAX_CKPT_BYTES:
        raise AssertionError(f"Export dir {export_dir} is {size_bytes / 1e9:.2f} GB (>= 10 GB; target weights leaked!)")

    safetensor_files = sorted(export_dir.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {export_dir}")

    from safetensors.torch import load_file

    total_params = 0
    all_keys: set[str] = set()
    for sf in safetensor_files:
        tensors = load_file(str(sf), device="cpu")
        all_keys.update(tensors.keys())
        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                raise AssertionError(f"Non-finite weights detected in {sf.name}:{name}")
            if (
                "vision_tower" in name
                or "language_model.layers" in name
                or name in ("embed_tokens.weight", "lm_head.weight")
                or "rotary_emb" in name
            ):
                raise AssertionError(f"Unexpected/target tensor leaked into draft export: {name}")
            total_params += tensor.numel()

    if backbone_type == "dspark_3l":
        required_keys = (
            "fuse_weight",
            "mask_embed",
            "anchor_dflare_norm.weight",
            "norm.weight",
            "layers.0.dflare_norm.weight",
            "layers.0.self_attn.k_proj_ctx.weight",
            "layers.0.self_attn.v_proj_ctx.weight",
            "layers.0.self_attn.k_norm_ctx.weight",
            "lilicorr.token_proj.weight",
        )
        missing_req = [k for k in required_keys if k not in all_keys]
        if missing_req:
            raise AssertionError(f"dspark_3l export missing required weights: {missing_req}")

    return {
        "export_dir": str(export_dir),
        "backbone_type": backbone_type,
        "dflash_block_size": block_size,
        "size_bytes": size_bytes,
        "num_safetensor_files": len(safetensor_files),
        "total_draft_params": total_params,
        "config_verified": True,
    }


def _resolve_language_model_parts(model: Any) -> tuple[Any, Any, Any, Any]:
    """Legacy HF submodule resolver retained for unit-test compatibility."""
    candidates: list[Any] = []
    outer_model = getattr(model, "model", None)
    if outer_model is not None:
        if getattr(outer_model, "language_model", None) is not None:
            candidates.append(outer_model.language_model)
        candidates.append(outer_model)
    if getattr(model, "language_model", None) is not None:
        lm_direct = model.language_model
        if getattr(lm_direct, "model", None) is not None:
            candidates.append(lm_direct.model)
        candidates.append(lm_direct)
    candidates.append(model)

    lm = layers = norm = None
    for cand in candidates:
        c_layers = getattr(cand, "layers", None)
        c_norm = getattr(cand, "norm", None)
        if c_layers is not None and c_norm is not None:
            lm, layers, norm = cand, c_layers, c_norm
            break

    lm_head = getattr(model, "lm_head", None)
    if lm_head is None and outer_model is not None:
        lm_head = getattr(outer_model, "lm_head", None)
    if lm_head is None and lm is not None:
        lm_head = getattr(lm, "lm_head", None)
    if lm_head is None and hasattr(model, "get_output_embeddings"):
        lm_head = model.get_output_embeddings()

    if lm is None or layers is None or norm is None or lm_head is None:
        raise RuntimeError(
            f"Could not resolve Inkling-2-Mini submodules: layers={layers is not None}, "
            f"norm={norm is not None}, lm_head={lm_head is not None}"
        )
    return lm, layers, norm, lm_head


# ---------------------------------------------------------------------------
# Trace Parquet Dataset & Length-Bucketed Sampler
# ---------------------------------------------------------------------------


class ParquetTraceDataset(Dataset):
    """Loads Stage 3 Parquet+zstd trace shards (`prompt_token_ids`, `completion_token_ids`).

    Accepts either a single directory (`Path` / `str`) or a comma-separated string /
    sequence of directories so multiple trace pools (e.g. LC-v2 3K + Gate-2 5K) can be
    combined cleanly without copying files.
    """

    def __init__(self, traces_dir: Path | str | Sequence[Path | str], max_prompts: int = 25000) -> None:
        import pyarrow.parquet as pq

        if isinstance(traces_dir, (str, Path)):
            dir_list = [Path(p.strip()) for p in str(traces_dir).split(",") if p.strip()]
        else:
            dir_list = [Path(p) for p in traces_dir]
        if not dir_list:
            raise ValueError("Empty traces_dir specification")

        self.records: list[dict[str, Any]] = []
        shard_paths: list[Path] = []
        for d in dir_list:
            found = sorted(d.glob("shard_*.parquet"))
            if not found:
                found = sorted(d.glob("*.parquet"))
            if not found:
                raise FileNotFoundError(f"No Parquet trace shards found in {d}")
            shard_paths.extend(found)

        for shard in shard_paths:
            if len(self.records) >= max_prompts:
                break
            table = pq.read_table(shard, columns=["prompt_token_ids", "completion_token_ids"])
            prompts = table["prompt_token_ids"].to_pylist()
            completions = table["completion_token_ids"].to_pylist()
            for p_ids, c_ids in zip(prompts, completions):
                if len(self.records) >= max_prompts:
                    break
                if not p_ids or not c_ids:
                    continue
                if max(c_ids) >= UNPADDED_VOCAB_SIZE:
                    LOGGER.warning("Skipping trace with padded token ID >= %d", UNPADDED_VOCAB_SIZE)
                    continue
                self.records.append({"prompt_token_ids": p_ids, "completion_token_ids": c_ids})

        if not self.records:
            raise ValueError(f"Loaded 0 valid traces from {dir_list}")
        LOGGER.info(
            "Loaded %d trace trajectories from %d shard(s) across %d dir(s): %s",
            len(self.records),
            len(shard_paths),
            len(dir_list),
            ", ".join(str(d) for d in dir_list),
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        rec = self.records[idx]
        return {
            "sample_idx": idx,
            "prompt_token_ids": rec["prompt_token_ids"],
            "completion_token_ids": rec["completion_token_ids"],
        }

    def sample_lengths(self, max_seq_len: int = 8192) -> list[int]:
        return [
            min(len(r["prompt_token_ids"]) + len(r["completion_token_ids"]), max_seq_len)
            for r in self.records
        ]


class ChunkListDataset(Dataset):
    """In-memory dataset backed by a pre-extracted Option C hidden-state chunk (`chunk_XXXX.pt`)."""

    def __init__(self, samples: list[dict[str, Any]]) -> None:
        self.samples = samples

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        s = self.samples[idx]
        if "sample_idx" in s:
            return s
        return {**s, "sample_idx": idx}

    def sample_lengths(self, max_seq_len: int = 8192) -> list[int]:
        return [min(int(s["input_ids"].shape[0]), max_seq_len) for s in self.samples]


class LengthBucketBatchSampler:
    """Mega-batch length-bucketed batch sampler to minimize right-padding waste."""

    def __init__(
        self,
        lengths: list[int],
        batch_size: int,
        mega_batch_mult: int = 16,
        seed: int = 42,
    ) -> None:
        if batch_size <= 0:
            raise ValueError(f"batch_size must be positive, got {batch_size}")
        self.lengths = lengths
        self.batch_size = int(batch_size)
        self.mega_batch_size = max(self.batch_size, int(mega_batch_mult) * self.batch_size)
        self.seed = int(seed)
        self._epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def __len__(self) -> int:
        return math.ceil(len(self.lengths) / self.batch_size)

    def __iter__(self):
        rng = random.Random(self.seed + self._epoch)
        indices = list(range(len(self.lengths)))
        rng.shuffle(indices)

        batches: list[list[int]] = []
        for start in range(0, len(indices), self.mega_batch_size):
            mega = indices[start : start + self.mega_batch_size]
            mega.sort(key=lambda i: self.lengths[i], reverse=True)
            for b_start in range(0, len(mega), self.batch_size):
                batches.append(mega[b_start : b_start + self.batch_size])

        rng.shuffle(batches)
        yield from batches


class MixedTraceDataset(Dataset):
    """Combines primary short traces + extra long-context traces with disjoint index partitions."""

    def __init__(self, primary: ParquetTraceDataset, extra: ParquetTraceDataset) -> None:
        self.primary = primary
        self.extra = extra
        self.primary_count = len(primary)
        self.extra_count = len(extra)
        self.primary_indices = list(range(self.primary_count))
        self.extra_indices = list(range(self.primary_count, self.primary_count + self.extra_count))

    def __len__(self) -> int:
        return self.primary_count + self.extra_count

    def __getitem__(self, idx: int) -> dict[str, Any]:
        if idx < self.primary_count:
            item = dict(self.primary[idx])
            item["sample_idx"] = idx
            return item
        item = dict(self.extra[idx - self.primary_count])
        item["sample_idx"] = idx
        return item

    def sample_lengths(self, max_seq_len: int = 32768) -> list[int]:
        return self.primary.sample_lengths(max_seq_len=max_seq_len) + self.extra.sample_lengths(
            max_seq_len=max_seq_len
        )


class LengthAwareMixedBatchSampler:
    """Length-aware mixed short+long replay sampler with exact `global_batch_size` steps.

    Guarantees on every optimizer step:
      1. Exact `global_batch_size` samples per step (e.g. 64 = 16 extra + 48 primary at ratio=0.25).
      2. Every sample with `length > long_seq_threshold` (default 8192) is emitted as a singleton
         `B=1` micro-batch — never mixed with short samples and never padded to 32K.
      3. Samples with `length <= long_seq_threshold` are length-sorted within the step group and
         packed into `B=short_batch_size` (e.g. `B=2`) micro-batches.
    """

    def __init__(
        self,
        lengths: list[int],
        primary_indices: Sequence[int],
        extra_indices: Sequence[int],
        *,
        short_batch_size: int = 2,
        global_batch_size: int = 64,
        extra_ratio: float = 0.25,
        long_seq_threshold: int = 8192,
        seed: int = 42,
    ) -> None:
        if short_batch_size <= 0 or global_batch_size <= 0:
            raise ValueError(f"short_batch_size ({short_batch_size}) and global_batch_size ({global_batch_size}) must be > 0")
        if not (0.0 <= extra_ratio <= 1.0):
            raise ValueError(f"extra_ratio must be in [0.0, 1.0], got {extra_ratio}")
        if extra_ratio > 0.0 and len(extra_indices) == 0:
            raise ValueError("extra_ratio > 0 requires non-empty extra_indices")
        if extra_ratio < 1.0 and len(primary_indices) == 0:
            raise ValueError("extra_ratio < 1 requires non-empty primary_indices")

        self.lengths = list(lengths)
        self.primary_indices = list(primary_indices)
        self.extra_indices = list(extra_indices)
        self.short_batch_size = int(short_batch_size)
        self.global_batch_size = int(global_batch_size)
        self.extra_ratio = float(extra_ratio)
        self.long_seq_threshold = int(long_seq_threshold)
        self.seed = int(seed)
        self._epoch = 0

        self.n_extra_per_step = int(round(self.global_batch_size * self.extra_ratio))
        if self.extra_ratio > 0.0 and self.n_extra_per_step == 0:
            self.n_extra_per_step = 1
        self.n_primary_per_step = self.global_batch_size - self.n_extra_per_step

        if self.n_primary_per_step > 0:
            self.num_steps_per_epoch = max(1, len(self.primary_indices) // self.n_primary_per_step)
        else:
            self.num_steps_per_epoch = max(1, len(self.extra_indices) // self.n_extra_per_step)

    def set_epoch(self, epoch: int) -> None:
        self._epoch = int(epoch)

    def _build_batches(self) -> list[list[int]]:
        rng = random.Random(self.seed + self._epoch * 10007)
        prim_order = list(self.primary_indices)
        rng.shuffle(prim_order)

        # Cyclic reshuffled stream for extra (long-context) traces so every long trace is sampled uniformly
        extra_stream: list[int] = []
        extra_pass = 0
        total_extra_needed = self.num_steps_per_epoch * self.n_extra_per_step
        while len(extra_stream) < total_extra_needed and self.extra_indices:
            chunk = list(self.extra_indices)
            random.Random(self.seed + self._epoch * 10007 + 997 * extra_pass + 17).shuffle(chunk)
            extra_stream.extend(chunk)
            extra_pass += 1

        all_batches: list[list[int]] = []
        p_cursor = 0
        e_cursor = 0
        for _ in range(self.num_steps_per_epoch):
            step_ids: list[int] = []
            if self.n_primary_per_step > 0:
                if p_cursor + self.n_primary_per_step > len(prim_order):
                    break
                step_ids.extend(prim_order[p_cursor : p_cursor + self.n_primary_per_step])
                p_cursor += self.n_primary_per_step
            if self.n_extra_per_step > 0:
                step_ids.extend(extra_stream[e_cursor : e_cursor + self.n_extra_per_step])
                e_cursor += self.n_extra_per_step

            short_ids = [i for i in step_ids if self.lengths[i] <= self.long_seq_threshold]
            long_ids = [i for i in step_ids if self.lengths[i] > self.long_seq_threshold]
            short_ids.sort(key=lambda i: self.lengths[i], reverse=True)

            step_batches: list[list[int]] = [[i] for i in long_ids]
            for s_off in range(0, len(short_ids), self.short_batch_size):
                step_batches.append(short_ids[s_off : s_off + self.short_batch_size])
            rng.shuffle(step_batches)
            all_batches.extend(step_batches)
        return all_batches

    def __len__(self) -> int:
        return len(self._build_batches())

    def __iter__(self):
        yield from self._build_batches()


def unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap ``torch.compile`` (``_orig_mod``) wrappers before saving clean state_dicts."""
    return getattr(module, "_orig_mod", module)


# ---------------------------------------------------------------------------
# Real ModelOpt LiLiCorrModule Builder (+ Schema-Identical Standalone Fallback)
# ---------------------------------------------------------------------------


class _StandaloneRMSNorm(nn.Module):
    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x_f32 = x.float()
        var = x_f32.pow(2).mean(-1, keepdim=True)
        return (self.weight * (x_f32 * torch.rsqrt(var + self.variance_epsilon)).to(dtype))


def _apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: [B, H, S, D], cos/sin: [B, 1, S, D] — FP32 RoPE math matching vLLM `_qk_norm_rope_kernel`
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rot = torch.cat((-x2, x1), dim=-1)
    return ((xf * cos.float()) + (rot * sin.float())).to(dtype=orig_dtype)


class _StandaloneDFlashAttention(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = _StandaloneRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _StandaloneRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden.shape[1]

        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k_ctx = self.k_proj(target_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim)
        k_noise = self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        k = self.k_norm(torch.cat([k_ctx, k_noise], dim=1)).transpose(1, 2)

        v_ctx = self.v_proj(target_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim)
        v_noise = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).transpose(1, 2)

        q = _apply_rope(q, cos[:, :, ctx_len:, :], sin[:, :, ctx_len:, :])
        k = _apply_rope(k, cos, sin)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _StandaloneDFlashMLP(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _StandaloneDFlashLayer(nn.Module):
    def __init__(self, config: Any) -> None:
        super().__init__()
        self.input_layernorm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _StandaloneDFlashAttention(config)
        self.post_attention_layernorm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.mlp = _StandaloneDFlashMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states), target_hidden, cos, sin, attention_mask=attention_mask
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class _StandaloneLiLiCorrLayer(nn.Module):
    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float, rms_norm_eps: float) -> None:
        super().__init__()
        self.attn_norm = _StandaloneRMSNorm(hidden_size, eps=rms_norm_eps)
        self.attn = nn.MultiheadAttention(hidden_size, num_heads, batch_first=True, dropout=0.0)
        self.mlp_norm = _StandaloneRMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.SiLU(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(self, hidden_states: torch.Tensor, attention_bias: torch.Tensor) -> torch.Tensor:
        attn_in = self.attn_norm(hidden_states)
        attn_out, _ = self.attn(attn_in, attn_in, attn_in, attn_mask=attention_bias, need_weights=False)
        hidden_states = hidden_states + attn_out
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class _StandaloneLiLiCorrHead(nn.Module):
    """Exact replica of `modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrHead`."""

    def __init__(
        self,
        *,
        model_hidden_size: int,
        hidden_size: int,
        num_layers: int,
        num_heads: int,
        mlp_ratio: float,
        block_size: int,
        candidate_topk: int,
        factor_dim: int,
        rms_norm_eps: float,
        vector_eps: float,
        logit_scale: float,
    ) -> None:
        super().__init__()
        self.block_size = int(block_size)
        self.num_candidate_slots = self.block_size - 1
        self.candidate_topk = int(candidate_topk)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.factor_dim = int(factor_dim)
        self.vector_eps = float(vector_eps)
        self.logit_scale = float(logit_scale)

        self.token_proj = (
            nn.Identity() if model_hidden_size == hidden_size else nn.Linear(model_hidden_size, hidden_size)
        )
        self.pass_hidden_proj = nn.Linear(model_hidden_size, hidden_size)
        self.feature_mlp = nn.Sequential(
            nn.LayerNorm(5),
            nn.Linear(5, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.slot_embedding = nn.Parameter(torch.zeros(1, 1, self.num_candidate_slots, 1, hidden_size))
        self.rank_embedding = nn.Parameter(torch.zeros(1, 1, 1, self.candidate_topk, hidden_size))
        self.relative_slot_bias = nn.Parameter(torch.zeros(num_heads, 2 * self.block_size - 1))
        self.same_slot_bias = nn.Parameter(torch.zeros(num_heads))
        self.context_proj = nn.Linear(model_hidden_size, hidden_size)
        self.layers = nn.ModuleList(
            [_StandaloneLiLiCorrLayer(hidden_size, num_heads, mlp_ratio, rms_norm_eps) for _ in range(num_layers)]
        )
        self.output_norm = _StandaloneRMSNorm(hidden_size, eps=rms_norm_eps)
        self.anchor_norm = _StandaloneRMSNorm(hidden_size, eps=rms_norm_eps)
        self.factor_input_proj = nn.Linear(hidden_size * 3, hidden_size)
        self.out_head = nn.Linear(hidden_size, factor_dim)
        self.in_head = nn.Linear(hidden_size, factor_dim)
        self.anchor_out_head = nn.Linear(hidden_size, factor_dim)
        self.reset_factor_heads()

    def reset_factor_heads(self) -> None:
        for head in (self.out_head, self.in_head, self.anchor_out_head):
            nn.init.normal_(head.weight, std=0.02)
            nn.init.zeros_(head.bias)

    def compose_log_factors(
        self, *, start_scores: torch.Tensor, pair_scores: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        return self.logit_scale * start_scores.float(), self.logit_scale * pair_scores.float()

    def _attention_bias(
        self, batch_blocks: int, *, device: torch.device, dtype: torch.dtype, topk: int
    ) -> torch.Tensor:
        slot_ids = torch.arange(self.num_candidate_slots, device=device, dtype=torch.long).repeat_interleave(topk)
        rel = (slot_ids.view(-1, 1) - slot_ids.view(1, -1)).clamp(min=-(self.block_size - 1), max=self.block_size - 1)
        bias = self.relative_slot_bias[:, rel + self.block_size - 1]
        same_slot = slot_ids.view(-1, 1) == slot_ids.view(1, -1)
        bias = bias + same_slot.unsqueeze(0).to(dtype=bias.dtype) * self.same_slot_bias.view(-1, 1, 1)
        bias = bias.to(device=device, dtype=dtype)
        return (
            bias.unsqueeze(0)
            .expand(batch_blocks, -1, -1, -1)
            .reshape(batch_blocks * self.num_heads, bias.shape[-2], bias.shape[-1])
        )

    def forward(
        self,
        *,
        candidate_token_ids: torch.Tensor,
        candidate_log_probs: torch.Tensor,
        pass_hidden: torch.Tensor,
        embed_tokens: Any,
        anchor_hidden: torch.Tensor,
        anchor_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, n_blocks, n_slots, topk = candidate_token_ids.shape
        token_states = self.token_proj(embed_tokens(candidate_token_ids).detach())
        pass_states = self.pass_hidden_proj(pass_hidden).unsqueeze(-2)

        log_probs = candidate_log_probs.float()
        probs = log_probs.exp()
        logprob_gap = log_probs - log_probs.max(dim=-1, keepdim=True).values
        if topk == 1:
            rank_frac = torch.zeros_like(log_probs)
        else:
            rank_frac = (
                torch.arange(topk, device=log_probs.device, dtype=log_probs.dtype).view(1, 1, 1, topk)
                / float(topk - 1)
            ).expand_as(log_probs)
        is_top1 = torch.zeros_like(log_probs)
        is_top1[..., 0] = 1.0
        features = torch.stack([log_probs, probs, logprob_gap, rank_frac, is_top1], dim=-1)

        hidden_states = token_states + pass_states
        hidden_states = hidden_states + self.feature_mlp(features.to(dtype=token_states.dtype))
        hidden_states = hidden_states + self.slot_embedding.to(device=token_states.device, dtype=token_states.dtype)
        hidden_states = hidden_states + self.rank_embedding[:, :, :, :topk, :].to(
            device=token_states.device, dtype=token_states.dtype
        )
        hidden_states = hidden_states.reshape(bsz * n_blocks, n_slots * topk, token_states.shape[-1])

        anchor_state = self.context_proj(anchor_hidden.reshape(bsz * n_blocks, anchor_hidden.shape[-1]))
        if anchor_valid is not None:
            valid = anchor_valid.reshape(bsz * n_blocks).to(device=anchor_state.device, dtype=anchor_state.dtype)
            anchor_state = anchor_state * valid.unsqueeze(-1)

        attention_bias = self._attention_bias(
            bsz * n_blocks, device=hidden_states.device, dtype=hidden_states.dtype, topk=topk
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_bias=attention_bias)
        hidden_states = self.output_norm(hidden_states).reshape(bsz, n_blocks, n_slots, topk, -1)
        anchor_state = self.anchor_norm(anchor_state).reshape(bsz, n_blocks, -1)

        anchor_for_cand = anchor_state[:, :, None, None, :].expand_as(hidden_states)
        factor_hidden = F.silu(
            self.factor_input_proj(
                torch.cat([hidden_states, anchor_for_cand, hidden_states * anchor_for_cand], dim=-1)
            )
        )
        out_vec = F.normalize(self.out_head(factor_hidden), dim=-1, eps=self.vector_eps)
        in_vec = F.normalize(self.in_head(factor_hidden), dim=-1, eps=self.vector_eps)
        anchor_out = F.normalize(self.anchor_out_head(anchor_state), dim=-1, eps=self.vector_eps)

        start_scores = (anchor_out[:, :, None, :] * in_vec[:, :, 0, :, :]).sum(dim=-1)
        pair_scores = (out_vec[:, :, :-1, :, None, :] * in_vec[:, :, 1:, None, :, :]).sum(dim=-1)
        return start_scores, pair_scores


class StandaloneLiLiCorrModule(nn.Module):
    """Schema-identical pure-PyTorch fallback matching `modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrModule`."""

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.block_size = int(config.block_size)
        self.target_layer_ids = list(config.target_layer_ids)
        self.projector_type = getattr(config, "projector_type", "lilicorr")
        self.head_dim = int(config.head_dim)
        self.rope_theta = float(getattr(config, "rope_theta", DEFAULT_DRAFT_ROPE_THETA))
        self.gradient_checkpointing: bool = False

        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.layers = nn.ModuleList([_StandaloneDFlashLayer(config) for _ in range(config.num_hidden_layers)])
        self.norm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        head_hidden = int(getattr(config, "lilicorr_hidden_size", 0) or config.hidden_size)
        self.lilicorr = _StandaloneLiLiCorrHead(
            model_hidden_size=config.hidden_size,
            hidden_size=head_hidden,
            num_layers=int(config.lilicorr_num_layers),
            num_heads=int(config.lilicorr_num_heads),
            mlp_ratio=float(config.lilicorr_mlp_ratio),
            block_size=self.block_size,
            candidate_topk=int(config.lilicorr_candidate_topk),
            factor_dim=int(config.lilicorr_factor_dim),
            rms_norm_eps=float(config.rms_norm_eps),
            vector_eps=float(config.lilicorr_vector_eps),
            logit_scale=float(config.lilicorr_logit_scale),
        )
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("rotary_emb_inv_freq", inv_freq, persistent=False)

    def _maybe_init_rotary_emb(self, device: torch.device | None = None) -> None:
        if device is not None:
            self.rotary_emb_inv_freq = self.rotary_emb_inv_freq.to(device=device, dtype=torch.float32)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        return self.hidden_norm(self.fc(target_hidden))

    def build_anchor_rows(
        self, *, target_hidden: torch.Tensor, anchor_positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, capture_dim = target_hidden.shape
        indices = anchor_positions.to(target_hidden.device) - 1
        valid = (indices >= 0) & (indices < seq_len)
        safe_indices = indices.clamp(min=0, max=max(seq_len - 1, 0)).long()
        rows = torch.gather(target_hidden, 1, safe_indices.unsqueeze(-1).expand(-1, -1, capture_dim))
        anchor_hidden = self.project_target_hidden(rows)
        anchor_hidden = torch.where(valid.unsqueeze(-1), anchor_hidden, torch.zeros_like(anchor_hidden))
        return anchor_hidden.unsqueeze(2), valid.unsqueeze(-1)

    def score_lattice(
        self,
        *,
        candidate_token_ids: torch.Tensor,
        candidate_log_probs: torch.Tensor,
        pass_hidden: torch.Tensor,
        embed_tokens: Any,
        target_hidden: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_hidden, anchor_valid = self.build_anchor_rows(
            target_hidden=target_hidden, anchor_positions=anchor_positions
        )
        return self.lilicorr(
            candidate_token_ids=candidate_token_ids,
            candidate_log_probs=candidate_log_probs,
            pass_hidden=pass_hidden,
            embed_tokens=embed_tokens,
            anchor_hidden=anchor_hidden,
            anchor_valid=anchor_valid,
        )

    def forward(
        self,
        *,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        projected_ctx = self.project_target_hidden(target_hidden)
        with torch.amp.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = position_ids.float().unsqueeze(-1) * self.rotary_emb_inv_freq.to(
                device=position_ids.device, dtype=torch.float32
            )
            emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(1)  # [B, 1, S, D] FP32
            cos = emb.cos()
            sin = emb.sin()

        hidden_states = noise_embedding
        for layer in self.layers:
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states = torch_checkpoint(
                    layer,
                    hidden_states,
                    projected_ctx,
                    cos,
                    sin,
                    attention_mask,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, projected_ctx, cos, sin, attention_mask=attention_mask)
        return self.norm(hidden_states)


class _DSpark3LTrainAttention(nn.Module):
    """Training-time exact match to vLLM `Inkling2DraftSelfAttention` (separate ctx KV + SWA)."""

    def __init__(self, config: Any, is_local: bool) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.num_kv_heads = int(config.num_key_value_heads)
        self.head_dim = int(config.head_dim)
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.is_local = is_local

        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.k_proj_ctx = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj_ctx = nn.Linear(self.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        self.q_norm = _StandaloneRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = _StandaloneRMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm_ctx = _StandaloneRMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = context_hidden.shape[1]

        q = self.q_norm(self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)).transpose(1, 2)
        k_noise = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_noise = self.v_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        k_ctx = self.k_norm_ctx(
            self.k_proj_ctx(context_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_ctx = self.v_proj_ctx(context_hidden).view(bsz, ctx_len, self.num_kv_heads, self.head_dim).transpose(1, 2)

        q = _apply_rope(q, cos[:, :, ctx_len:, :], sin[:, :, ctx_len:, :])
        k_ctx = _apply_rope(k_ctx, cos[:, :, :ctx_len, :], sin[:, :, :ctx_len, :])
        k_noise = _apply_rope(k_noise, cos[:, :, ctx_len:, :], sin[:, :, ctx_len:, :])

        k = torch.cat([k_ctx, k_noise], dim=2)
        v = torch.cat([v_ctx, v_noise], dim=2)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, attn_mask=attention_mask, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _DSpark3LTrainLayer(nn.Module):
    def __init__(self, config: Any, is_local: bool) -> None:
        super().__init__()
        self.is_local = is_local
        self.input_layernorm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.dflare_norm = _StandaloneRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = _DSpark3LTrainAttention(config, is_local=is_local)
        self.mlp = _StandaloneDFlashMLP(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            self.input_layernorm(hidden_states), context_hidden, cos, sin, attention_mask=attention_mask
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DSpark3LLiLiCorrModule(nn.Module):
    """Option G1: Pre-trained DSpark-3L backbone (`mtp.safetensors`) + grafted 2L LiLiCorrHead.

    Matches `vllm/models/inkling2/nvidia/dspark.py` bit-for-bit on the 3-layer backbone
    (`fuse_weight [4,4]`, `mask_embed [2304]`, per-layer `dflare_norm`, separate
    `k_proj_ctx`/`v_proj_ctx`/`k_norm_ctx`, SWA-1024 on `local_layer_ids=[0, 2]`, global
    attention on layer 1, `norm`), while replacing `markov_head` with `LiLiCorrHead` and
    supporting `block_size=16` (`k in {3, 5, 7, 9, 11, 13, 15}`).
    """

    def __init__(self, config: Any) -> None:
        super().__init__()
        self.config = config
        self.backbone_type = "dspark_3l"
        self.block_size = int(config.block_size)
        self.target_layer_ids = list(config.target_layer_ids)
        self.local_layer_ids = [int(i) for i in (getattr(config, "local_layer_ids", None) or [0, 2])]
        self.sliding_window_size = int(getattr(config, "sliding_window_size", 1024) or 1024)
        self.projector_type = getattr(config, "projector_type", "lilicorr")
        self.hidden_size = int(config.hidden_size)
        self.head_dim = int(config.head_dim)
        self.rope_theta = float(getattr(config, "rope_theta", DEFAULT_DRAFT_ROPE_THETA))
        self.gradient_checkpointing: bool = False

        num_taps = len(self.target_layer_ids)
        self.fuse_weight = nn.Parameter(torch.zeros(int(config.num_hidden_layers) + 1, num_taps))
        self.mask_embed = nn.Parameter(torch.zeros(self.hidden_size))
        self.anchor_dflare_norm = _StandaloneRMSNorm(self.hidden_size, eps=config.rms_norm_eps)
        local_set = set(self.local_layer_ids)
        self.layers = nn.ModuleList(
            [_DSpark3LTrainLayer(config, is_local=(i in local_set)) for i in range(int(config.num_hidden_layers))]
        )
        self.norm = _StandaloneRMSNorm(self.hidden_size, eps=config.rms_norm_eps)

        head_hidden = int(getattr(config, "lilicorr_hidden_size", 0) or self.hidden_size)
        self.lilicorr = _StandaloneLiLiCorrHead(
            model_hidden_size=self.hidden_size,
            hidden_size=head_hidden,
            num_layers=int(config.lilicorr_num_layers),
            num_heads=int(config.lilicorr_num_heads),
            mlp_ratio=float(config.lilicorr_mlp_ratio),
            block_size=self.block_size,
            candidate_topk=int(config.lilicorr_candidate_topk),
            factor_dim=int(config.lilicorr_factor_dim),
            rms_norm_eps=float(config.rms_norm_eps),
            vector_eps=float(config.lilicorr_vector_eps),
            logit_scale=float(config.lilicorr_logit_scale),
        )
        inv_freq = 1.0 / (self.rope_theta ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim))
        self.register_buffer("rotary_emb_inv_freq", inv_freq, persistent=False)

    def _maybe_init_rotary_emb(self, device: torch.device | None = None) -> None:
        if device is not None:
            self.rotary_emb_inv_freq = self.rotary_emb_inv_freq.to(device=device, dtype=torch.float32)

    def mix_taps(self, target_hidden: torch.Tensor, row: int, norm: _StandaloneRMSNorm) -> torch.Tensor:
        alpha = F.softmax(self.fuse_weight.float(), dim=-1)[row]
        num_taps = len(self.target_layer_ids)
        taps = target_hidden.view(*target_hidden.shape[:-1], num_taps, self.hidden_size)
        mixed = (taps.float() * alpha.view(*([1] * (taps.ndim - 2)), num_taps, 1)).sum(dim=-2)
        return norm(mixed).to(dtype=target_hidden.dtype)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        return self.mix_taps(target_hidden, -1, self.anchor_dflare_norm)

    def build_anchor_rows(
        self, *, target_hidden: torch.Tensor, anchor_positions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, seq_len, capture_dim = target_hidden.shape
        indices = anchor_positions.to(target_hidden.device) - 1
        valid = (indices >= 0) & (indices < seq_len)
        safe_indices = indices.clamp(min=0, max=max(seq_len - 1, 0)).long()
        rows = torch.gather(target_hidden, 1, safe_indices.unsqueeze(-1).expand(-1, -1, capture_dim))
        anchor_hidden = self.project_target_hidden(rows)
        anchor_hidden = torch.where(valid.unsqueeze(-1), anchor_hidden, torch.zeros_like(anchor_hidden))
        return anchor_hidden.unsqueeze(2), valid.unsqueeze(-1)

    def score_lattice(
        self,
        *,
        candidate_token_ids: torch.Tensor,
        candidate_log_probs: torch.Tensor,
        pass_hidden: torch.Tensor,
        embed_tokens: Any,
        target_hidden: torch.Tensor,
        anchor_positions: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        anchor_hidden, anchor_valid = self.build_anchor_rows(
            target_hidden=target_hidden, anchor_positions=anchor_positions
        )
        return self.lilicorr(
            candidate_token_ids=candidate_token_ids,
            candidate_log_probs=candidate_log_probs,
            pass_hidden=pass_hidden,
            embed_tokens=embed_tokens,
            anchor_hidden=anchor_hidden,
            anchor_valid=anchor_valid,
        )

    def forward(
        self,
        *,
        noise_embedding: torch.Tensor,
        target_hidden: torch.Tensor,
        position_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        local_attention_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        with torch.amp.autocast(device_type=position_ids.device.type, enabled=False):
            freqs = position_ids.float().unsqueeze(-1) * self.rotary_emb_inv_freq.to(
                device=position_ids.device, dtype=torch.float32
            )
            emb = torch.cat([freqs, freqs], dim=-1).unsqueeze(1)  # [B, 1, S, D] FP32
            cos = emb.cos()
            sin = emb.sin()

        hidden_states = noise_embedding
        for i, layer in enumerate(self.layers):
            ctx_i = self.mix_taps(target_hidden, i, layer.dflare_norm).to(dtype=noise_embedding.dtype)
            mask_i = local_attention_mask if (layer.is_local and local_attention_mask is not None) else attention_mask
            if self.gradient_checkpointing and self.training and torch.is_grad_enabled():
                hidden_states = torch_checkpoint(
                    layer,
                    hidden_states,
                    ctx_i,
                    cos,
                    sin,
                    mask_i,
                    use_reentrant=False,
                )
            else:
                hidden_states = layer(hidden_states, ctx_i, cos, sin, attention_mask=mask_i)
        return self.norm(hidden_states)


def enable_dflash_gradient_checkpointing(drafter: nn.Module) -> int:
    """Enable activation checkpointing on the DFlash/DSpark backbone layers (Stage 4b hook; zero overhead when off).

    Works cleanly for real ModelOpt `LiLiCorrModule`, `StandaloneLiLiCorrModule`, and `DSpark3LLiLiCorrModule`.
    Returns the number of draft layers enabled for gradient checkpointing.
    """
    raw = unwrap_module(drafter)
    if isinstance(raw, (StandaloneLiLiCorrModule, DSpark3LLiLiCorrModule)):
        raw.gradient_checkpointing = True
        return len(raw.layers)

    if hasattr(raw, "gradient_checkpointing_enable") and callable(raw.gradient_checkpointing_enable):
        raw.gradient_checkpointing_enable()
        layers = getattr(raw, "layers", [])
        return len(layers)

    layers = getattr(raw, "layers", None)
    if layers is None:
        raise RuntimeError(f"Cannot enable gradient checkpointing: {type(raw).__name__} has no `.layers`.")

    wrapped = 0
    for layer in layers:
        if getattr(layer, "_lilicorr_grad_ckpt_wrapped", False):
            wrapped += 1
            continue
        orig_forward = layer.forward

        def _make_ckpt_forward(fn, mod):
            def _ckpt_forward(*args: Any, **kwargs: Any) -> Any:
                if mod.training and torch.is_grad_enabled():
                    return torch_checkpoint(fn, *args, use_reentrant=False, **kwargs)
                return fn(*args, **kwargs)

            return _ckpt_forward

        layer.forward = _make_ckpt_forward(orig_forward, layer)
        layer._lilicorr_grad_ckpt_wrapped = True
        wrapped += 1
    return wrapped


def build_optimizer_param_groups(
    drafter: nn.Module,
    *,
    backbone_lr: float = 6.0e-4,
    backbone_weight_decay: float = 0.0,
    lilicorr_lr: float = 1.5e-4,
    lilicorr_weight_decay: float = 0.01,
    layer1_lr: float | None = None,
) -> list[dict[str, Any]]:
    """Build split AdamW parameter groups per arXiv:2608.20530 (plus optional differential `--layer1-lr`).

    - DFlash/DSpark backbone params (`layers.0/2.*`, norms, embeddings): `lr=backbone_lr`
    - Optional Layer 1 global attention (`layers.1.*`) when `layer1_lr is not None`: `lr=layer1_lr`
    - LiLiCorr scoring head (`lilicorr.*` params): `lr=lilicorr_lr, weight_decay=0.01`
    """
    raw = unwrap_module(drafter)
    backbone_params: list[nn.Parameter] = []
    layer1_params: list[nn.Parameter] = []
    lilicorr_params: list[nn.Parameter] = []
    for name, param in raw.named_parameters():
        if not param.requires_grad:
            continue
        if name.startswith("lilicorr.") or ".lilicorr." in name:
            lilicorr_params.append(param)
        elif layer1_lr is not None and name.startswith("layers.1."):
            layer1_params.append(param)
        else:
            backbone_params.append(param)

    groups: list[dict[str, Any]] = []
    if backbone_params:
        groups.append(
            {
                "name": "dflash_backbone",
                "params": backbone_params,
                "lr": float(backbone_lr),
                "weight_decay": float(backbone_weight_decay),
            }
        )
    if layer1_params:
        groups.append(
            {
                "name": "dflash_layer1",
                "params": layer1_params,
                "lr": float(layer1_lr),
                "weight_decay": float(backbone_weight_decay),
            }
        )
    if lilicorr_params:
        groups.append(
            {
                "name": "lilicorr_head",
                "params": lilicorr_params,
                "lr": float(lilicorr_lr),
                "weight_decay": float(lilicorr_weight_decay),
            }
        )
    return groups


def load_init_weights_from_checkpoint(
    drafter: nn.Module,
    init_from: Path,
    device: torch.device | str = "cpu",
) -> Path:
    """Load draft-only weights from a prior Stage 4a checkpoint/export for warm-start (fresh optimizer/scheduler)."""
    from safetensors.torch import load_file

    init_path = Path(init_from)
    if init_path.is_dir():
        if (init_path / "drafter.safetensors").is_file():
            weight_file = init_path / "drafter.safetensors"
        elif (init_path / "model.safetensors").is_file():
            weight_file = init_path / "model.safetensors"
        else:
            raise FileNotFoundError(
                f"--init-from directory {init_path} contains neither drafter.safetensors nor model.safetensors."
            )
    elif init_path.is_file():
        weight_file = init_path
    else:
        raise FileNotFoundError(f"--init-from path does not exist: {init_path}")

    state = load_file(str(weight_file), device=str(device))
    if not state:
        raise RuntimeError(f"Empty safetensors state_dict in --init-from file: {weight_file}")

    raw = unwrap_module(drafter)
    # Cast loaded weights to match drafter's master dtype (FP32)
    target_dtype = next(raw.parameters()).dtype
    cast_state = {
        k: (v.to(device=device, dtype=target_dtype) if v.is_floating_point() else v.to(device=device))
        for k, v in state.items()
    }
    incompatible = raw.load_state_dict(cast_state, strict=False)
    missing = [k for k in incompatible.missing_keys if "rotary_emb" not in k]
    if missing:
        LOGGER.warning("--init-from missing keys (%d): %s", len(missing), missing[:8])
    if incompatible.unexpected_keys:
        LOGGER.warning("--init-from unexpected keys (%d): %s", len(incompatible.unexpected_keys), incompatible.unexpected_keys[:8])
    LOGGER.info("Initialized draft weights from %s (%d tensors; fresh optimizer/scheduler).", weight_file, len(cast_state))
    return weight_file


def resolve_dspark_mtp_path(mtp_arg: str | Path, hf_home: Path | None = None) -> Path:
    """Locate Inkling-2-Mini's bundled `mtp.safetensors` locally (supports `'auto'`)."""
    arg_str = str(mtp_arg)
    if arg_str != "auto":
        p = Path(arg_str)
        if not p.is_file():
            raise FileNotFoundError(f"--init-dspark-mtp file not found: {p}")
        return p

    roots = [
        hf_home,
        Path(os.environ.get("HF_HOME", "")) if os.environ.get("HF_HOME") else None,
        DRIVE_ROOT / "hf_cache",
    ]
    for root in roots:
        if root is None:
            continue
        snaps = sorted((root / "hub" / "models--thinkingmachines--Inkling-2-Mini" / "snapshots").glob("*"))
        for snap in reversed(snaps):
            cand = snap / "mtp.safetensors"
            if cand.is_file():
                return cand
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download("thinkingmachines/Inkling-2-Mini", "mtp.safetensors", local_files_only=True))


def load_dspark_mtp_weights(
    drafter: nn.Module,
    mtp_path: str | Path,
    device: torch.device | str = "cpu",
    hf_home: Path | None = None,
) -> Path:
    """Warm-start `DSpark3LLiLiCorrModule` 3-layer backbone from bundled `mtp.safetensors`.

    Maps `markov_head.dflare_norm.weight -> anchor_dflare_norm.weight`, drops unused
    `markov_head.{hidden_out,markov_w1,rnn_proj}.*`, leaves `lilicorr.*` freshly initialized,
    and asserts 100% of backbone tensors loaded cleanly.
    """
    from safetensors.torch import load_file

    resolved = resolve_dspark_mtp_path(mtp_path, hf_home=hf_home)
    raw = unwrap_module(drafter)
    if not isinstance(raw, DSpark3LLiLiCorrModule):
        raise ValueError(f"--init-dspark-mtp requires backbone_type='dspark_3l', got {type(raw).__name__}")

    state = load_file(str(resolved), device=str(device))
    target_dtype = next(raw.parameters()).dtype
    mapped: dict[str, torch.Tensor] = {}
    for k, v in state.items():
        if k == "markov_head.dflare_norm.weight":
            mapped["anchor_dflare_norm.weight"] = v.to(device=device, dtype=target_dtype)
        elif k.startswith("markov_head."):
            continue
        else:
            mapped[k] = v.to(device=device, dtype=target_dtype) if v.is_floating_point() else v.to(device=device)

    incompatible = raw.load_state_dict(mapped, strict=False)
    missing_backbone = [
        k for k in incompatible.missing_keys if not k.startswith("lilicorr.") and "rotary_emb" not in k
    ]
    if missing_backbone:
        raise RuntimeError(f"Failed to warm-start DSpark-3L backbone; missing keys: {missing_backbone}")
    if incompatible.unexpected_keys:
        raise RuntimeError(f"Unexpected keys when loading mtp.safetensors: {incompatible.unexpected_keys}")
    LOGGER.info(
        "Warm-started DSpark-3L backbone from %s (%d backbone tensors loaded; %d lilicorr head tensors freshly init).",
        resolved,
        len(mapped),
        sum(1 for k in incompatible.missing_keys if k.startswith("lilicorr.")),
    )
    return resolved


def freeze_backbone_parameters(drafter: nn.Module) -> tuple[int, int]:
    """Freeze all non-`lilicorr.*` parameters for Phase 1 head warmup; returns `(frozen_params, trainable_params)`."""
    raw = unwrap_module(drafter)
    frozen = 0
    trainable = 0
    for name, param in raw.named_parameters():
        is_head = name.startswith("lilicorr.") or ".lilicorr." in name
        param.requires_grad = is_head
        if is_head:
            trainable += param.numel()
        else:
            frozen += param.numel()
    LOGGER.info(
        "Phase 1 freeze-backbone active: frozen=%.2fM backbone params, trainable=%.2fM LiLiCorrHead params.",
        frozen / 1e6,
        trainable / 1e6,
    )
    return frozen, trainable


def parse_layer_index_list(spec: str | Sequence[int] | None) -> list[int]:
    """Parse comma/whitespace-separated non-negative layer indices (e.g. `'1'` or `'0,2'`)."""
    if spec is None:
        return []
    if not isinstance(spec, str):
        indices = sorted({int(x) for x in spec})
        if any(i < 0 for i in indices):
            raise ValueError(f"Layer indices must be non-negative, got {indices}")
        return indices
    cleaned = spec.replace(",", " ").strip()
    if not cleaned:
        return []
    indices_set: set[int] = set()
    for tok in cleaned.split():
        val = int(tok)
        if val < 0:
            raise ValueError(f"Layer index must be non-negative, got {val}")
        indices_set.add(val)
    return sorted(indices_set)


def freeze_layer_parameters(drafter: nn.Module, layer_indices: Sequence[int]) -> tuple[int, int]:
    """Freeze all parameters inside specified backbone layers (`layers.<idx>.*`).

    Must be called before `build_optimizer_param_groups` so frozen layer parameters are
    excluded from optimizer state and receive zero gradient/weight-decay updates.
    Returns `(newly_or_already_frozen_in_layers, total_trainable_params)`.
    """
    indices = parse_layer_index_list(layer_indices)
    if not indices:
        raw = unwrap_module(drafter)
        return 0, sum(p.numel() for p in raw.parameters() if p.requires_grad)

    raw = unwrap_module(drafter)
    layers_mod = getattr(raw, "layers", None)
    if layers_mod is None:
        raise ValueError(f"Cannot freeze layers on {type(raw).__name__}: module has no `.layers` attribute.")
    num_layers = len(layers_mod)
    for idx in indices:
        if idx < 0 or idx >= num_layers:
            raise ValueError(f"--freeze-layers index {idx} out of range for num_layers={num_layers}.")

    prefixes = tuple(f"layers.{idx}." for idx in indices)
    frozen_in_layers = 0
    trainable = 0
    for name, param in raw.named_parameters():
        if any(name.startswith(p) for p in prefixes):
            param.requires_grad = False
            frozen_in_layers += param.numel()
        elif param.requires_grad:
            trainable += param.numel()
    if frozen_in_layers == 0:
        raise RuntimeError(f"freeze_layer_parameters({indices}) matched 0 parameters on {type(raw).__name__}.")
    LOGGER.info(
        "Layer freeze active (--freeze-layers %s): frozen=%.2fM params in layers %s, remaining trainable=%.2fM params.",
        ",".join(str(i) for i in indices),
        frozen_in_layers / 1e6,
        indices,
        trainable / 1e6,
    )
    return frozen_in_layers, trainable


def restore_dspark_layers_from_mtp(
    drafter: nn.Module,
    mtp_path: str | Path,
    layer_indices: Sequence[int],
    device: torch.device | str = "cpu",
    hf_home: Path | None = None,
) -> tuple[Path, int]:
    """Restore specified `layers.<idx>.*` weights from bundled `mtp.safetensors` after `--init-from`.

    Verifies 100% parameter coverage for every requested layer (zero missing/unexpected keys)
    and casts cleanly into the drafter's master dtype (FP32) so BF16 export matches
    `mtp.safetensors` bit-for-bit.
    """
    from safetensors.torch import load_file

    indices = parse_layer_index_list(layer_indices)
    if not indices:
        raise ValueError("restore_dspark_layers_from_mtp requires at least one layer index.")

    raw = unwrap_module(drafter)
    if not isinstance(raw, DSpark3LLiLiCorrModule):
        raise ValueError(
            f"--restore-layers-from-dspark requires backbone_type='dspark_3l', got {type(raw).__name__}"
        )
    num_layers = len(raw.layers)
    for idx in indices:
        if idx < 0 or idx >= num_layers:
            raise ValueError(
                f"--restore-layers-from-dspark index {idx} out of range for num_layers={num_layers}."
            )

    resolved = resolve_dspark_mtp_path(mtp_path, hf_home=hf_home)
    mtp_state = load_file(str(resolved), device=str(device))
    prefixes = tuple(f"layers.{idx}." for idx in indices)
    filtered: dict[str, torch.Tensor] = {}
    for k, v in mtp_state.items():
        if any(k.startswith(p) for p in prefixes):
            filtered[k] = v

    expected_keys = sorted(
        name for name, _ in raw.named_parameters() if any(name.startswith(p) for p in prefixes)
    )
    missing = sorted(set(expected_keys) - set(filtered.keys()))
    unexpected = sorted(set(filtered.keys()) - set(expected_keys))
    if missing or unexpected:
        raise RuntimeError(
            f"Layer restore key mismatch for layers {indices} from {resolved}: "
            f"missing={missing}, unexpected={unexpected}"
        )

    param_map = dict(raw.named_parameters())
    restored_numel = 0
    with torch.no_grad():
        for k in expected_keys:
            p = param_map[k]
            src = filtered[k]
            if src.shape != p.shape:
                raise RuntimeError(
                    f"Shape mismatch restoring {k} from {resolved}: mtp={tuple(src.shape)} vs model={tuple(p.shape)}"
                )
            p.copy_(src.to(device=p.device, dtype=p.dtype))
            restored_numel += p.numel()

    LOGGER.info(
        "Restored DSpark-3L layers %s from %s (%d tensors, %.2fM params; bit-for-bit BF16 match).",
        indices,
        resolved,
        len(expected_keys),
        restored_numel / 1e6,
    )
    return resolved, len(expected_keys)


def skip_resumed_batches(batch_iter: Any, skip_batches: int):
    """Yield batches from `batch_iter` after skipping the first `skip_batches` already-processed batches."""
    skipped = 0
    for batch in batch_iter:
        if skipped < skip_batches:
            skipped += 1
            continue
        yield batch


def build_dflash_qwen3_config(cfg: dict[str, Any]) -> Any:
    """Build the Qwen3Config carrying all DFlash + LiLiCorr architecture fields."""
    s = _resolve_arch_settings(cfg)
    config_kwargs = {
        "hidden_size": s["hidden_size"],
        "num_hidden_layers": s["num_hidden_layers"],
        "num_attention_heads": s["num_attention_heads"],
        "num_key_value_heads": s["num_key_value_heads"],
        "head_dim": s["head_dim"],
        "intermediate_size": s["intermediate_size"],
        "hidden_act": s["hidden_act"],
        "rms_norm_eps": s["rms_norm_eps"],
        "rope_theta": s["rope_theta"],
        "max_position_embeddings": s["max_position_embeddings"],
        "attention_bias": s["attention_bias"],
        "attention_dropout": s["attention_dropout"],
        "vocab_size": s["vocab_size"],
        "tie_word_embeddings": s["tie_word_embeddings"],
    }
    try:
        from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

        dflash_cfg = Qwen3Config(**config_kwargs)
        rope_params = getattr(dflash_cfg, "rope_parameters", None)
        if isinstance(rope_params, dict):
            rope_params["rope_theta"] = s["rope_theta"]
    except Exception:
        dflash_cfg = SimpleNamespace(**config_kwargs)

    dflash_cfg.block_size = s["block_size"]
    dflash_cfg.backbone_type = s["backbone_type"]
    dflash_cfg.local_layer_ids = list(s["local_layer_ids"])
    dflash_cfg.sliding_window_size = s["sliding_window_size"]
    dflash_cfg.target_layer_ids = list(s["target_layer_ids"])
    dflash_cfg.mask_token_id = s["mask_token_id"]
    dflash_cfg.projector_type = s["projector_type"]
    dflash_cfg.attention_sink_bias = False
    dflash_cfg.lilicorr_candidate_topk = s["lilicorr_candidate_topk"]
    dflash_cfg.lilicorr_hidden_size = s["lilicorr_hidden_size"]
    dflash_cfg.lilicorr_factor_dim = s["lilicorr_factor_dim"]
    dflash_cfg.lilicorr_num_layers = s["lilicorr_num_layers"]
    dflash_cfg.lilicorr_num_heads = s["lilicorr_num_heads"]
    dflash_cfg.lilicorr_mlp_ratio = s["lilicorr_mlp_ratio"]
    dflash_cfg.lilicorr_logit_scale = s["lilicorr_logit_scale"]
    dflash_cfg.lilicorr_vector_eps = s["lilicorr_vector_eps"]
    return dflash_cfg


def build_drafter_module(cfg: dict[str, Any]) -> nn.Module:
    """Instantiate DSpark-3L graft (`backbone_type='dspark_3l'`) or ModelOpt 5L `LiLiCorrModule`."""
    dflash_cfg = build_dflash_qwen3_config(cfg)
    if getattr(dflash_cfg, "backbone_type", "dflash") == "dspark_3l":
        module = DSpark3LLiLiCorrModule(dflash_cfg)
        LOGGER.info(
            "Instantiated DSpark3LLiLiCorrModule (layers=%d, heads=%d/%d, mlp=%d, local=%s, swa=%d, block_size=%d, topk=%d).",
            dflash_cfg.num_hidden_layers,
            dflash_cfg.num_attention_heads,
            dflash_cfg.num_key_value_heads,
            dflash_cfg.intermediate_size,
            dflash_cfg.local_layer_ids,
            dflash_cfg.sliding_window_size,
            dflash_cfg.block_size,
            dflash_cfg.lilicorr_candidate_topk,
        )
        return module
    try:
        from modelopt.torch.speculative.plugins.modeling_lilicorr import LiLiCorrModule

        module = LiLiCorrModule(dflash_cfg)
        LOGGER.info(
            "Instantiated real NVIDIA ModelOpt LiLiCorrModule (layers=%d, hidden=%d, topk=%d, factor_dim=%d).",
            dflash_cfg.num_hidden_layers,
            dflash_cfg.hidden_size,
            dflash_cfg.lilicorr_candidate_topk,
            dflash_cfg.lilicorr_factor_dim,
        )
        return module
    except ImportError as exc:
        LOGGER.warning(
            "ModelOpt LiLiCorrModule unavailable (%s); using schema-identical StandaloneLiLiCorrModule.",
            exc,
        )
        return StandaloneLiLiCorrModule(dflash_cfg)


# ---------------------------------------------------------------------------
# Exact ModelOpt DFlash + LiLiCorr Training Objective (with FP32 Soft-Cap)
# ---------------------------------------------------------------------------


def _build_draft_attention_mask(
    seq_len: int,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    block_size: int,
    dtype: torch.dtype,
    device: torch.device,
    sliding_window_size: int | None = None,
) -> torch.Tensor:
    """Dense additive SDPA mask `[B, 1, N*bs, L + N*bs]` matching `HFDFlashModel._draft_mask_mod` (plus optional SWA)."""
    bsz, n_blocks = anchor_positions.shape
    q_len = n_blocks * block_size
    kv_len = seq_len + q_len

    q_idx = torch.arange(q_len, device=device).view(1, 1, -1, 1)
    kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, -1)
    q_block = q_idx // block_size  # [1, 1, Q, 1]
    anchors = anchor_positions[:, None, :, None]  # [B, 1, N, 1]
    keep = block_keep_mask[:, None, :, None]  # [B, 1, N, 1]

    q_anchor = anchors.gather(2, q_block.expand(bsz, 1, q_len, 1))
    q_keep = keep.gather(2, q_block.expand(bsz, 1, q_len, 1))

    is_ctx = kv_idx < seq_len
    ctx_ok = is_ctx & (kv_idx < q_anchor)
    if sliding_window_size is not None and sliding_window_size > 0:
        ctx_ok = ctx_ok & (kv_idx >= (q_anchor - int(sliding_window_size)))
    draft_ok = (~is_ctx) & (q_block == (kv_idx - seq_len) // block_size)
    visible = (ctx_ok | draft_ok) & q_keep

    attn_mask = torch.zeros((bsz, 1, q_len, kv_len), device=device, dtype=dtype)
    attn_mask.masked_fill_(~visible, torch.finfo(dtype).min)
    return attn_mask


def compute_modelopt_lilicorr_loss(
    *,
    drafter: nn.Module,
    shared_weights: SharedTargetWeights,
    input_ids: torch.Tensor,
    assistant_mask: torch.Tensor,
    target_hidden: torch.Tensor,
    block_size: int = DEFAULT_BLOCK_SIZE,
    mask_token_id: int = DEFAULT_MASK_TOKEN_ID,
    num_anchors: int = 512,
    decay_factor: float = 4.0,
    w_ce: float = 0.125,
    w_margin: float = 0.125,
    w_pen: float = 0.25,
    margin: float = 2.0,
    soft_cap: float = LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
    lm_head_chunk_blocks: int = 512,
    backbone_kl_alpha: float = 0.0,
    head_soft_ce_alpha: float = 0.0,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Exact ModelOpt `HFLiLiCorrModel` training step with Inkling-2-Mini FP32 soft-cap-before-mask.

    Chunks `lm_head` + FP32 soft-cap-before-mask + single `F.log_softmax` (reused for NLL
    and candidate top-k log-probs) across anchor blocks (`lm_head_chunk_blocks=512`
    eliminates redundant checkpoint recompute at `num_anchors=512` while smaller values
    enable activation checkpointing automatically), remaining mathematically identical to
    unchunked computation.

    Uses `base_hidden = target_hidden[..., -HIDDEN_SIZE:]` (visit 48 post-final-RMSNorm)
    to compute candidate-only teacher logits for the distractor penalty `L_pen` without
    materializing a full `[N, 201024]` teacher logit tensor.
    """
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    raw_drafter = unwrap_module(drafter)
    head = raw_drafter.lilicorr
    topk = head.candidate_topk
    num_slots = block_size - 1

    loss_mask = assistant_mask.float()
    anchor_positions, block_keep_mask = sample_dflash_anchors(
        loss_mask, block_size=block_size, num_anchors=num_anchors, generator=generator
    )
    n_blocks = anchor_positions.shape[1]
    if n_blocks == 0 or not block_keep_mask.any():
        zero = sum(
            (p.reshape(-1)[0] * 0.0 for p in drafter.parameters() if p.requires_grad),
            torch.zeros((), device=device, dtype=torch.float32),
        )
        return zero, {"total_loss": 0.0, "origin_loss": 0.0, "lilicorr_loss": 0.0, "num_valid_blocks": 0}

    # 1. Build noise embeddings (anchor at slot 0; learned mask_embed for DSpark-3L or mask_token_id for DFlash)
    valid_anchors = anchor_positions.clamp(0, seq_len - 1)
    anchor_tokens = torch.gather(input_ids, 1, valid_anchors)
    is_dspark_3l = isinstance(raw_drafter, DSpark3LLiLiCorrModule)
    if is_dspark_3l:
        with torch.no_grad():
            anchor_embeds = shared_weights.embed_input_ids(anchor_tokens)  # [B, N, H]
        mask_vec = raw_drafter.mask_embed.to(device=device, dtype=anchor_embeds.dtype)
        anchor_slot = torch.where(
            block_keep_mask.unsqueeze(-1),
            anchor_embeds,
            mask_vec.view(1, 1, -1).expand_as(anchor_embeds),
        )
        mask_slots = mask_vec.view(1, 1, 1, -1).expand(bsz, n_blocks, block_size - 1, -1)
        noise_embedding = torch.cat([anchor_slot.unsqueeze(2), mask_slots], dim=2).reshape(
            bsz, n_blocks * block_size, -1
        )
    else:
        noise_ids = torch.full((bsz, n_blocks * block_size), mask_token_id, dtype=torch.long, device=device)
        block_starts = torch.arange(n_blocks, device=device) * block_size
        batch_idx = torch.arange(bsz, device=device).unsqueeze(1).expand(bsz, n_blocks)
        noise_ids[batch_idx, block_starts.unsqueeze(0).expand(bsz, -1)] = torch.where(
            block_keep_mask,
            anchor_tokens,
            torch.tensor(mask_token_id, dtype=torch.long, device=device),
        )
        with torch.no_grad():
            noise_embedding = shared_weights.embed_input_ids(noise_ids)

    # 2. Position IDs & dense additive attention mask (plus SWA mask for DSpark-3L local layers)
    ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
    offsets = torch.arange(block_size, device=device).view(1, 1, -1)
    draft_pos = (anchor_positions.unsqueeze(-1) + offsets).view(bsz, -1)
    full_pos = torch.cat([ctx_pos, draft_pos], dim=1)

    mask_dtype = torch.bfloat16 if device.type == "cuda" else torch.float32
    attn_mask = _build_draft_attention_mask(
        seq_len, anchor_positions, block_keep_mask, block_size, mask_dtype, device
    )
    local_attn_mask = (
        _build_draft_attention_mask(
            seq_len,
            anchor_positions,
            block_keep_mask,
            block_size,
            mask_dtype,
            device,
            sliding_window_size=raw_drafter.sliding_window_size,
        )
        if is_dspark_3l and raw_drafter.sliding_window_size > 0
        else None
    )

    # 3. Draft backbone forward (BF16 autocast on CUDA; FP32 master weights)
    use_amp = device.type == "cuda"
    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        if is_dspark_3l:
            draft_hidden = drafter(
                noise_embedding=noise_embedding,
                target_hidden=target_hidden,
                position_ids=full_pos,
                attention_mask=attn_mask,
                local_attention_mask=local_attn_mask,
            )
        else:
            draft_hidden = drafter(
                noise_embedding=noise_embedding,
                target_hidden=target_hidden,
                position_ids=full_pos,
                attention_mask=attn_mask,
            )

    # 4. Block targets & exponential position weights (ModelOpt dflash_losses.py)
    unclamped = anchor_positions.unsqueeze(-1) + offsets  # [B, N, bs]
    inside = unclamped < seq_len
    target_positions = unclamped.clamp(min=0, max=seq_len - 1)
    target_ids = torch.gather(input_ids.unsqueeze(1).expand(-1, n_blocks, -1), 2, target_positions)
    pos_mask = (
        block_keep_mask.unsqueeze(-1).expand(-1, -1, block_size).float()
        * inside.float()
        * (offsets >= 1).float()
        * torch.gather(loss_mask.unsqueeze(1).expand(-1, n_blocks, -1), 2, target_positions)
    )

    # Backbone DFlash loss weights: slot 0 always has pos_mask == 0, so only slots 1..bs-1 contribute
    if decay_factor > 0.0:
        pos_weights = pos_mask * torch.exp(-(offsets - 1).clamp(min=0).float() / decay_factor)
    else:
        pos_weights = pos_mask
    slot_pos_weights = pos_weights[:, :, 1:]  # [B, N, num_slots]
    weight_sum = slot_pos_weights.sum() + 1e-6

    # 5. Chunked shared lm_head + mandatory FP32 soft-cap-before-mask + CE/Soft-KL + top-k candidates
    valid_vocab = min(shared_weights.vocab_size, unpadded_vocab_size)
    ground_truth = target_ids[:, :, 1:].clamp(max=valid_vocab - 1)  # [B, N, num_slots]
    draft_slots = draft_hidden.view(bsz, n_blocks, block_size, -1)[:, :, 1:, :]  # [B, N, num_slots, H]

    kl_alpha = float(backbone_kl_alpha)
    head_soft_alpha = float(head_soft_ce_alpha)
    if not (0.0 <= kl_alpha <= 1.0):
        raise ValueError(f"backbone_kl_alpha must be in [0.0, 1.0], got {kl_alpha}")
    if not (0.0 <= head_soft_alpha <= 1.0):
        raise ValueError(f"head_soft_ce_alpha must be in [0.0, 1.0], got {head_soft_alpha}")

    # Visit 48 (last H channels of target_hidden) is post-final-RMSNorm base_hidden.
    # Next-token teacher logits for label at `label_pos` live at `pred_pos = label_pos - 1`.
    need_pred_h = kl_alpha > 0.0 or w_pen > 0.0 or head_soft_alpha > 0.0
    pred_h_all: torch.Tensor | None = None
    if need_pred_h:
        with torch.no_grad():
            hidden_dim = shared_weights.hidden_size
            base_hidden = target_hidden[..., -hidden_dim:].detach()  # [B, L, H]
            pred_pos = (target_positions[:, :, 1:] - 1).clamp(min=0, max=seq_len - 1)  # [B, N, num_slots]
            gather_idx = pred_pos.reshape(bsz, -1, 1).expand(-1, -1, hidden_dim)
            pred_h_all = torch.gather(base_hidden, 1, gather_idx).view(
                bsz, n_blocks, num_slots, hidden_dim
            )

    def _lm_head_chunk_fn(
        h_chunk: torch.Tensor,
        t_chunk: torch.Tensor,
        w_chunk: torch.Tensor,
        pred_h_chunk: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        raw_chunk = shared_weights.project_logits(h_chunk)
        soft_chunk = apply_softcap_and_vocab_mask(
            raw_chunk, soft_cap=soft_cap, unpadded_vocab_size=unpadded_vocab_size
        )
        logits_chunk = soft_chunk[..., :valid_vocab]  # [B, C, num_slots, valid_vocab], FP32
        log_probs_chunk = F.log_softmax(logits_chunk, dim=-1)
        hard_ce_chunk = F.nll_loss(
            log_probs_chunk.reshape(-1, valid_vocab),
            t_chunk.reshape(-1),
            reduction="none",
        )
        if kl_alpha > 0.0:
            assert pred_h_chunk is not None
            with torch.no_grad():
                tgt_raw = shared_weights.project_logits(pred_h_chunk.detach())
                tgt_soft = apply_softcap_and_vocab_mask(
                    tgt_raw, soft_cap=soft_cap, unpadded_vocab_size=unpadded_vocab_size
                )[..., :valid_vocab]
                tgt_probs = F.softmax(tgt_soft, dim=-1)
                valid_w_mask = (w_chunk > 0.0).float()
                t_match_num = ((tgt_soft.argmax(dim=-1) == t_chunk).float() * valid_w_mask).sum()
                t_match_den = valid_w_mask.sum()
                del tgt_raw, tgt_soft
            kl_ce_chunk = -(tgt_probs * log_probs_chunk).sum(dim=-1).reshape(-1)
            del tgt_probs
            ce_chunk = kl_alpha * kl_ce_chunk + (1.0 - kl_alpha) * hard_ce_chunk
        else:
            ce_chunk = hard_ce_chunk
            t_match_num = h_chunk.new_zeros((), dtype=torch.float32)
            t_match_den = h_chunk.new_zeros((), dtype=torch.float32)
        ce_sum_chunk = (ce_chunk * w_chunk.reshape(-1)).sum()
        with torch.no_grad():
            _, cand_ids_chunk = torch.topk(log_probs_chunk.detach(), k=topk, dim=-1)
        cand_lp_chunk = torch.gather(log_probs_chunk, -1, cand_ids_chunk)
        return ce_sum_chunk, cand_ids_chunk, cand_lp_chunk, t_match_num, t_match_den

    chunk_size = int(lm_head_chunk_blocks) if lm_head_chunk_blocks and lm_head_chunk_blocks > 0 else n_blocks
    use_chunk_ckpt = chunk_size < n_blocks and torch.is_grad_enabled() and draft_slots.requires_grad

    ce_sums: list[torch.Tensor] = []
    cand_ids_chunks: list[torch.Tensor] = []
    cand_lp_chunks: list[torch.Tensor] = []
    t_match_nums: list[torch.Tensor] = []
    t_match_dens: list[torch.Tensor] = []
    for blk_start in range(0, n_blocks, chunk_size):
        blk_end = min(blk_start + chunk_size, n_blocks)
        h_c = draft_slots[:, blk_start:blk_end, :, :]
        t_c = ground_truth[:, blk_start:blk_end, :]
        w_c = slot_pos_weights[:, blk_start:blk_end, :]
        p_c = pred_h_all[:, blk_start:blk_end, :, :] if (kl_alpha > 0.0 and pred_h_all is not None) else None
        if use_chunk_ckpt:
            ce_s, c_ids, c_lp, tm_n, tm_d = torch_checkpoint(
                _lm_head_chunk_fn, h_c, t_c, w_c, p_c, use_reentrant=False
            )
        else:
            ce_s, c_ids, c_lp, tm_n, tm_d = _lm_head_chunk_fn(h_c, t_c, w_c, p_c)
        ce_sums.append(ce_s)
        cand_ids_chunks.append(c_ids)
        cand_lp_chunks.append(c_lp)
        t_match_nums.append(tm_n.detach())
        t_match_dens.append(tm_d.detach())

    origin_loss = torch.stack(ce_sums).sum() / weight_sum
    teacher_top1_match = (
        float((torch.stack(t_match_nums).sum() / torch.stack(t_match_dens).sum().clamp_min(1.0)).item())
        if kl_alpha > 0.0
        else 0.0
    )

    # 6. LiLiCorr candidate-lattice reranker loss (exact `HFLiLiCorrModel._compute_lilicorr_loss`)
    batch_blocks = bsz * n_blocks
    gt_flat = ground_truth.reshape(batch_blocks, num_slots)
    slot_mask = pos_mask[:, :, 1:] > 0.5
    valid_block = slot_mask.all(dim=-1).reshape(batch_blocks, 1)

    candidate_ids = torch.cat(cand_ids_chunks, dim=1).reshape(batch_blocks, num_slots, topk)
    candidate_log_probs = torch.cat(cand_lp_chunks, dim=1).reshape(batch_blocks, num_slots, topk)

    with torch.no_grad():
        gt_hits = candidate_ids == gt_flat.unsqueeze(-1)
        gt_in_slot = gt_hits.any(dim=-1)
        gt_indices = gt_hits.long().argmax(dim=-1)

    with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        start_scores, pair_scores = raw_drafter.score_lattice(
            candidate_token_ids=candidate_ids.view(bsz, n_blocks, num_slots, topk),
            candidate_log_probs=candidate_log_probs.view(bsz, n_blocks, num_slots, topk),
            pass_hidden=draft_slots,
            embed_tokens=shared_weights.embed_input_ids,
            target_hidden=target_hidden,
            anchor_positions=anchor_positions,
        )
    log_start, log_pair = head.compose_log_factors(start_scores=start_scores, pair_scores=pair_scores)
    log_start = log_start.reshape(batch_blocks, topk)
    log_pair = log_pair.reshape(batch_blocks, max(num_slots - 1, 0), topk, topk)

    forced_prefix = gt_in_slot.long().cumprod(dim=-1).bool()
    neg_inf = torch.finfo(log_start.dtype).min
    node_potentials: list[torch.Tensor] = []
    ce_slots: list[torch.Tensor] = []
    gap_slots: list[torch.Tensor] = []
    node = log_start

    for slot in range(num_slots):
        if slot > 0:
            previous = gt_indices[:, slot - 1]
            node = torch.gather(
                log_pair[:, slot - 1, :, :],
                1,
                previous.view(-1, 1, 1).expand(-1, 1, topk),
            ).squeeze(1)
        gt_col = gt_indices[:, slot : slot + 1]
        node_potentials.append(node)
        ce_slots.append(-torch.gather(F.log_softmax(node, dim=-1), 1, gt_col).squeeze(-1))
        z_gt = torch.gather(node, 1, gt_col).squeeze(-1)
        if topk == 1:
            gap_slots.append(torch.zeros_like(z_gt))
        else:
            z_runner_up = node.scatter(1, gt_col, neg_inf).max(dim=-1).values
            gap_slots.append(z_gt - z_runner_up)

    cross_entropy = torch.stack(ce_slots, dim=-1)
    gap = torch.stack(gap_slots, dim=-1)
    supervised = forced_prefix.to(dtype=cross_entropy.dtype) * valid_block.to(dtype=cross_entropy.dtype)
    denominator = supervised.sum().clamp_min(1.0)

    potentials = torch.stack(node_potentials, dim=1)  # [batch_blocks, num_slots, topk]
    cand_target_logits: torch.Tensor | None = None
    if w_pen > 0.0 or head_soft_alpha > 0.0:
        assert pred_h_all is not None
        with torch.no_grad():
            pred_h_flat = pred_h_all.reshape(batch_blocks, num_slots, shared_weights.hidden_size)
            cand_target_raw = shared_weights.project_candidate_logits(pred_h_flat, candidate_ids)
            cand_target_logits = soft_cap * torch.tanh(cand_target_raw / soft_cap)

    if head_soft_alpha > 0.0:
        assert cand_target_logits is not None
        with torch.no_grad():
            cand_target_probs = F.softmax(cand_target_logits.float(), dim=-1)
        head_log_probs = F.log_softmax(potentials.float(), dim=-1)
        soft_ce_head = -(cand_target_probs * head_log_probs).sum(dim=-1)
        blended_head_ce = (
            head_soft_alpha * soft_ce_head.to(dtype=cross_entropy.dtype)
            + (1.0 - head_soft_alpha) * cross_entropy
        )
        ce_loss = (blended_head_ce * supervised).sum() / denominator
    else:
        ce_loss = (cross_entropy * supervised).sum() / denominator
    lilicorr_loss = w_ce * ce_loss

    margin_loss = ce_loss.new_zeros(())
    if w_margin > 0.0 and topk > 1:
        hinge = torch.relu(margin - gap)
        margin_loss = (hinge * supervised).sum() / denominator
        lilicorr_loss = lilicorr_loss + w_margin * margin_loss

    penalty_loss = ce_loss.new_zeros(())
    if w_pen > 0.0:
        assert cand_target_logits is not None
        head_probs = F.log_softmax(potentials.float(), dim=-1).exp()
        with torch.no_grad():
            gt_target_logit = cand_target_logits.gather(2, gt_indices.unsqueeze(-1))
            rejection_weight = (gt_target_logit - cand_target_logits).clamp_min(0.0)
        per_slot_pen = (head_probs * rejection_weight).sum(dim=-1)
        penalty_loss = (per_slot_pen * supervised).sum() / denominator
        lilicorr_loss = lilicorr_loss + w_pen * penalty_loss

    total_loss = origin_loss + lilicorr_loss

    # 7. Detached lattice diagnostics (exact ModelOpt `_lattice_metrics` greedy walk)
    with torch.no_grad():
        current = log_start.argmax(dim=-1)
        selected = [current]
        for slot in range(1, num_slots):
            trans = torch.gather(
                log_pair[:, slot - 1, :, :], 1, current.view(-1, 1, 1).expand(-1, 1, topk)
            ).squeeze(1)
            current = trans.argmax(dim=-1)
            selected.append(current)
        selected_indices = torch.stack(selected, dim=-1)
        selected_ids = torch.gather(candidate_ids, 2, selected_indices.unsqueeze(-1)).squeeze(-1)

        def _prefix_len(matches: torch.Tensor) -> torch.Tensor:
            return matches.long().cumprod(dim=-1).sum(dim=-1).float()

        block_w = valid_block.reshape(bsz, n_blocks).float()
        block_cnt = block_w.sum().clamp_min(1.0)
        sel_pref = (_prefix_len(selected_ids.view(bsz, n_blocks, num_slots) == ground_truth) * block_w).sum() / block_cnt
        top1_pref = (_prefix_len(candidate_ids[:, :, 0].view(bsz, n_blocks, num_slots) == ground_truth) * block_w).sum() / block_cnt
        ora_pref = (_prefix_len(gt_in_slot.view(bsz, n_blocks, num_slots)) * block_w).sum() / block_cnt
        spread = (
            (log_start.float().std(dim=-1).mean() + log_pair.float().std(dim=(-2, -1)).mean()) / 2.0
            if topk > 1 and log_pair.numel() > 0
            else torch.zeros((), device=device)
        )
        metrics = {
            "total_loss": float(total_loss.detach().item()),
            "origin_loss": float(origin_loss.detach().item()),
            "lilicorr_loss": float(lilicorr_loss.detach().item()),
            "lilicorr_ce": float(ce_loss.detach().item()),
            "lilicorr_margin": float(margin_loss.detach().item()),
            "lilicorr_penalty": float(penalty_loss.detach().item()),
            "lilicorr_selected_prefix": float(sel_pref.item()),
            "lilicorr_top1_prefix": float(top1_pref.item()),
            "lilicorr_selected_minus_top1": float((sel_pref - top1_pref).item()),
            "lilicorr_oracle_prefix": float(ora_pref.item()),
            "lilicorr_logfactor_spread": float(spread.item()),
            "teacher_top1_match": float(teacher_top1_match),
            "num_valid_blocks": int(valid_block.sum().item()),
        }

    return total_loss, metrics


# ---------------------------------------------------------------------------
# Draft-Only Checkpointing, Resume & BF16 Export
# ---------------------------------------------------------------------------


def _clean_draft_state_dict(drafter: nn.Module, dtype: torch.dtype | None = None) -> dict[str, torch.Tensor]:
    """Return unwrapped draft-only state_dict excluding rotary_emb buffers and target weights."""
    raw = unwrap_module(drafter)
    out: dict[str, torch.Tensor] = {}
    for k, v in raw.state_dict().items():
        if "rotary_emb" in k or k in ("embed_tokens.weight", "lm_head.weight"):
            continue
        t = v.detach().cpu()
        if dtype is not None and t.is_floating_point():
            t = t.to(dtype)
        out[k] = t.contiguous()
    return out


class AsyncDriveSyncer:
    """Single-worker background NVMe -> Drive (virtiofs) checkpoint syncer.

    Eliminates synchronous virtiofs copy stalls (~135s per 4 GB checkpoint) during training
    while preserving strict ordering, atomic Drive promotion, and exception propagation.
    """

    def __init__(self) -> None:
        self._thread: threading.Thread | None = None
        self._error: BaseException | None = None
        self._last_dest: Path | None = None
        self._last_sync_utc: str = ""
        self._lock = threading.Lock()

    def _raise_if_failed(self) -> None:
        if self._error is not None:
            err = self._error
            self._error = None
            raise RuntimeError(f"Async Drive checkpoint sync failed: {err}") from err

    def wait(self) -> Path | None:
        """Block until any in-flight background sync finishes and re-raise errors."""
        t = self._thread
        if t is not None:
            t.join()
            self._thread = None
        self._raise_if_failed()
        return self._last_dest

    @property
    def last_sync_utc(self) -> str:
        with self._lock:
            return self._last_sync_utc

    def submit(
        self,
        *,
        local_dir: Path,
        drive_parent: Path,
        name: str,
        max_bytes: int,
        keep_latest: int,
        local_ckpt_root: Path,
        size_bytes: int,
    ) -> None:
        """Wait for any prior sync, then launch background sync & post-sync local pruning."""
        self.wait()

        def _worker() -> None:
            t0 = time.monotonic()
            try:
                dest = atomic_sync_dir_to_drive(
                    local_dir=local_dir,
                    drive_parent=drive_parent,
                    name=name,
                    max_bytes=max_bytes,
                    keep_latest=keep_latest,
                )
                existing_local = sorted(
                    [d for d in local_ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step-")],
                    key=lambda p: p.name,
                )
                while len(existing_local) > keep_latest:
                    old_dir = existing_local.pop(0)
                    if old_dir != local_dir:
                        shutil.rmtree(old_dir, ignore_errors=True)
                utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
                with self._lock:
                    self._last_dest = dest
                    self._last_sync_utc = utc
                LOGGER.info(
                    "Async Drive sync finished %s (%.2f MB in %.1fs) -> %s",
                    name,
                    size_bytes / 1e6,
                    time.monotonic() - t0,
                    dest,
                )
            except BaseException as exc:  # noqa: BLE001
                self._error = exc
                LOGGER.error("Async Drive sync failed for %s: %s", name, exc)

        self._thread = threading.Thread(target=_worker, name=f"ckpt-sync-{name}", daemon=False)
        self._thread.start()


def save_draft_only_checkpoint(
    drafter: nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Any,
    global_step: int,
    epoch: int,
    samples_seen: int,
    local_ckpt_root: Path,
    drive_ckpt_root: Path,
    keep_latest: int = 2,
    samples_seen_in_epoch: int = 0,
    batch_idx_in_epoch: int = 0,
    async_syncer: AsyncDriveSyncer | None = None,
) -> Path:
    """Save ONLY drafter weights + optimizer/scheduler state + mid-epoch cursor and sync atomically to Drive."""
    from safetensors.torch import save_file

    ckpt_name = f"step-{global_step:05d}"
    local_ckpt_dir = local_ckpt_root / ckpt_name
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    draft_state = _clean_draft_state_dict(drafter, dtype=None)
    save_file(draft_state, str(local_ckpt_dir / "drafter.safetensors"))

    state_meta = {
        "global_step": int(global_step),
        "epoch": int(epoch),
        "samples_seen": int(samples_seen),
        "samples_seen_in_epoch": int(samples_seen_in_epoch),
        "batch_idx_in_epoch": int(batch_idx_in_epoch),
    }
    (local_ckpt_dir / "trainer_state.json").write_text(
        json.dumps(state_meta, indent=2) + "\n", encoding="utf-8"
    )

    torch.save(
        {
            **state_meta,
            "optimizer": optimizer.state_dict(),
            "scheduler": scheduler.state_dict() if scheduler is not None else None,
            "rng_cpu": torch.get_rng_state(),
            "rng_cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
            "py_rng": random.getstate(),
        },
        local_ckpt_dir / "trainer_state.pt",
    )

    size_bytes = compute_dir_size_bytes(local_ckpt_dir)
    if size_bytes >= MAX_CKPT_BYTES:
        raise RuntimeError(
            f"Checkpoint {local_ckpt_dir} size {size_bytes / 1e9:.2f} GB >= 10 GB hard guard! "
            "Frozen target weights may have been accidentally included."
        )

    if async_syncer is not None:
        async_syncer.submit(
            local_dir=local_ckpt_dir,
            drive_parent=drive_ckpt_root,
            name=ckpt_name,
            max_bytes=MAX_CKPT_BYTES,
            keep_latest=keep_latest,
            local_ckpt_root=local_ckpt_root,
            size_bytes=size_bytes,
        )
        LOGGER.info(
            "Saved draft-only checkpoint %s (%.2f MB) on NVMe; queued async Drive sync -> %s",
            ckpt_name,
            size_bytes / 1e6,
            drive_ckpt_root / ckpt_name,
        )
        return drive_ckpt_root / ckpt_name

    drive_dest = atomic_sync_dir_to_drive(
        local_dir=local_ckpt_dir,
        drive_parent=drive_ckpt_root,
        name=ckpt_name,
        max_bytes=MAX_CKPT_BYTES,
        keep_latest=keep_latest,
    )

    existing_local = sorted(
        [d for d in local_ckpt_root.iterdir() if d.is_dir() and d.name.startswith("step-")],
        key=lambda p: p.name,
    )
    while len(existing_local) > keep_latest:
        shutil.rmtree(existing_local.pop(0), ignore_errors=True)

    LOGGER.info("Saved draft-only checkpoint %s (%.2f MB) -> %s", ckpt_name, size_bytes / 1e6, drive_dest)
    return drive_dest


def find_latest_checkpoint(drive_ckpt_root: Path, local_ckpt_root: Path) -> Path | None:
    """Locate the newest verified step-* checkpoint across Drive and local NVMe."""
    candidates: list[Path] = []
    for root in (drive_ckpt_root, local_ckpt_root):
        if root.exists():
            for d in root.iterdir():
                if d.is_dir() and d.name.startswith("step-") and (d / "drafter.safetensors").exists():
                    candidates.append(d)
    if not candidates:
        return None
    candidates.sort(key=lambda p: p.name)
    return candidates[-1]


def export_bf16_drafter(
    drafter: nn.Module,
    cfg: dict[str, Any],
    local_work_dir: Path,
    drive_ckpt_root: Path,
) -> dict[str, Any]:
    """Export final BF16 inference weights and validate Gate G4.2 / G4.3 schema."""
    from safetensors.torch import save_file

    export_name = cfg.get("checkpointing", {}).get("export_dir_name", "final_lilicorr_export")
    local_export_dir = local_work_dir / export_name
    if local_export_dir.exists():
        shutil.rmtree(local_export_dir)
    local_export_dir.mkdir(parents=True, exist_ok=True)

    bf16_state = _clean_draft_state_dict(drafter, dtype=torch.bfloat16)
    save_file(bf16_state, str(local_export_dir / "model.safetensors"))

    exp_cfg = build_export_config(cfg)
    with open(local_export_dir / "config.json", "w", encoding="utf-8") as f:
        json.dump(exp_cfg, f, indent=2)

    audit = validate_export_dir(local_export_dir)
    drive_dest = atomic_sync_dir_to_drive(
        local_dir=local_export_dir,
        drive_parent=drive_ckpt_root,
        name=export_name,
        max_bytes=MAX_CKPT_BYTES,
    )
    audit["drive_export_dir"] = str(drive_dest)
    LOGGER.info("Exported & verified BF16 LiLiCorr drafter -> %s (%.2f MB)", drive_dest, audit["size_bytes"] / 1e6)
    return audit


# ---------------------------------------------------------------------------
# Main Option C Training Loop
# ---------------------------------------------------------------------------


def resolve_lm_head_chunk_blocks(
    cli_val: int | None,
    cfg: dict[str, Any] | None = None,
    default: int = 512,
) -> int:
    """Resolve `lm_head_chunk_blocks` with CLI > YAML `loss.lm_head_chunk_blocks` > default (512)."""
    if cli_val is not None:
        return int(cli_val)
    yaml_val = (cfg or {}).get("loss", {}).get("lm_head_chunk_blocks")
    if yaml_val is not None:
        return int(yaml_val)
    return int(default)


def configure_dynamo_cache_limits(
    cache_size_limit: int = 64,
    accumulated_limit: int | None = None,
) -> tuple[int, int]:
    """Raise `torch._dynamo` cache limits before `torch.compile(dynamic=True)` to avoid recompile fallbacks."""
    limit = max(8, int(cache_size_limit))
    accum = max(64, int(accumulated_limit) if accumulated_limit is not None else limit * 2)
    dynamo = getattr(torch, "_dynamo", None)
    dynamo_cfg = getattr(dynamo, "config", None)
    if dynamo_cfg is not None:
        dynamo_cfg.cache_size_limit = limit
        if hasattr(dynamo_cfg, "accumulated_cache_size_limit"):
            dynamo_cfg.accumulated_cache_size_limit = accum
    return limit, accum


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Option C vLLM NVFP4 Teacher + ModelOpt LiLiCorr Trainer")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "lilicorr_inkling2_mini.yaml")
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument(
        "--teacher-mode",
        choices=["vllm_inline", "vllm_chunked", "offline_dir"],
        default="vllm_inline",
        help="Option C teacher backend: vllm_inline (0 GB disk), vllm_chunked (rolling <=20 GB), offline_dir.",
    )
    parser.add_argument(
        "--hidden-dir",
        type=Path,
        default=LOCAL_WORK / "hidden_chunks",
        help="Directory for vllm_chunked rolling shards or pre-extracted offline_dir chunks.",
    )
    parser.add_argument("--chunk-prompts", type=int, default=250, help="Prompts per rolling chunk in vllm_chunked mode.")
    parser.add_argument("--max-disk-gb", type=float, default=25.0, help="Hard disk cap for rolling chunks.")
    parser.add_argument(
        "--teacher-gpu-mem-util",
        type=float,
        default=0.35,
        help="vLLM gpu_memory_utilization for vllm_inline mode (0.35 ~ 33 GiB on 96 GiB RTX PRO 6000).",
    )
    parser.add_argument(
        "--teacher-max-model-len",
        type=int,
        default=16384,
        help="vLLM teacher max_model_len (default 16384; supports 32768/65536 for Stage 4b).",
    )
    parser.add_argument(
        "--teacher-max-num-seqs",
        type=int,
        default=1,
        help="vLLM teacher max_num_seqs in vllm_inline mode (default 1; set 2 for B200 B=2 preset).",
    )
    parser.add_argument(
        "--teacher-max-num-batched-tokens",
        type=int,
        default=2048,
        help="vLLM teacher max_num_batched_tokens in vllm_inline mode (default 2048; set 4096 for B200 B=2 preset).",
    )
    parser.add_argument("--max-prompts", type=int, default=25000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--max-seq-len", type=int, default=8192, help="Training sequence window length (50/50 prefix/tail).")
    parser.add_argument("--micro-batch-size", type=int, default=1)
    parser.add_argument("--grad-accum", type=int, default=64)
    parser.add_argument("--num-anchors", type=int, default=512, help="DFlash anchor blocks per sequence (matches ModelOpt dflash.yaml).")
    parser.add_argument(
        "--lm-head-chunk-blocks",
        type=int,
        default=None,
        help="Anchor blocks per lm_head+softcap+log_softmax chunk (default: YAML loss.lm_head_chunk_blocks or 512).",
    )
    parser.add_argument(
        "--dynamo-cache-limit",
        type=int,
        default=64,
        help="torch._dynamo.config.cache_size_limit when torch.compile is enabled (accumulated limit = max(64, 2x)).",
    )
    parser.add_argument("--ckpt-every", type=int, default=50)
    parser.add_argument(
        "--no-async-ckpt",
        action="store_true",
        help="Disable background NVMe->Drive checkpoint sync (force synchronous virtiofs sync).",
    )
    parser.add_argument("--no-length-bucket", action="store_true", help="Disable length-bucketed batching")
    parser.add_argument("--no-compile-drafter", action="store_true", help="Disable torch.compile on drafter")
    parser.add_argument(
        "--grad-checkpoint",
        action="store_true",
        help="Enable activation checkpointing on the 5 DFlash layers (Stage 4b hook; zero overhead when off).",
    )
    parser.add_argument(
        "--init-from",
        type=Path,
        default=None,
        help="Initialize draft weights from a prior Stage 4a checkpoint/export with fresh optimizer & scheduler.",
    )
    parser.add_argument(
        "--init-dspark-mtp",
        type=str,
        default=None,
        help="Warm-start DSpark-3L backbone from bundled mtp.safetensors (pass explicit path or 'auto').",
    )
    parser.add_argument(
        "--freeze-backbone",
        action="store_true",
        help="Phase 1 warmup: freeze all non-lilicorr.* backbone parameters and train ONLY LiLiCorrHead.",
    )
    parser.add_argument(
        "--freeze-layers",
        type=str,
        default="",
        help="Comma-separated backbone layer indices to freeze (e.g. '1' to freeze global Layer 1 in DSpark-3L).",
    )
    parser.add_argument(
        "--restore-layers-from-dspark",
        type=str,
        default="",
        help="Comma-separated DSpark-3L layer indices to restore from mtp.safetensors after --init-from (e.g. '1').",
    )
    parser.add_argument(
        "--restore-dspark-mtp",
        type=str,
        default="auto",
        help="Path to bundled mtp.safetensors for --restore-layers-from-dspark (default: 'auto').",
    )
    parser.add_argument("--backbone-lr", type=float, default=None, help="Optional override for YAML optimizer.lr")
    parser.add_argument(
        "--layer1-lr",
        type=float,
        default=None,
        help="Optional differential LR for global Layer 1 (`layers.1.*`), keeping layers 0/2 at --backbone-lr.",
    )
    parser.add_argument("--lilicorr-lr", type=float, default=None, help="Optional override for YAML optimizer.lilicorr_lr")
    parser.add_argument(
        "--backbone-kl-alpha",
        type=float,
        default=0.0,
        help="Inline Soft-KL blend weight for backbone orig_loss (0.0 = pure hard CE; e.g. 0.85 for Gate 1 Soft-KL).",
    )
    parser.add_argument(
        "--head-soft-ce-alpha",
        type=float,
        default=0.0,
        help="Candidate-space Soft-KL blend weight for LiLiCorrHead CE loss (0.0 = pure hard CE; e.g. 0.5 for Gate 1).",
    )
    parser.add_argument(
        "--extra-traces-dir",
        type=str,
        default=None,
        help="Optional second Parquet traces directory (or comma-separated list of directories) for mixed replay.",
    )
    parser.add_argument(
        "--extra-traces-ratio",
        type=float,
        default=0.0,
        help="Fraction of each global batch drawn from --extra-traces-dir (e.g. 0.25 for 25/75 mixed replay).",
    )
    parser.add_argument(
        "--extra-max-prompts",
        type=int,
        default=100000,
        help="Max trajectories loaded from --extra-traces-dir.",
    )
    parser.add_argument(
        "--long-seq-threshold",
        type=int,
        default=8192,
        help="Sequence-length threshold above which length-aware batching forces B=1 micro-batches (default 8192).",
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=0,
        help="Optional optimizer step cap (e.g. 180 for Phase 1 head warmup); saves final ckpt & exports cleanly.",
    )
    parser.add_argument(
        "--ckpt-subdir",
        type=str,
        default="checkpoints",
        help="Checkpoint subdirectory under --drive-root and LOCAL_WORK (default: 'checkpoints').",
    )
    parser.add_argument("--dry-run-steps", type=int, default=0, help="If >0 (e.g. 20), run Gate G4.2 dry-run check")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    return parser.parse_args(argv)


def _iter_inline_batches(
    dataset: ParquetTraceDataset | MixedTraceDataset,
    batch_size: int,
    max_seq_len: int,
    epoch: int,
    seed: int,
    use_length_bucket: bool,
    *,
    window_mode: str = "prefix_tail_50_50",
    teacher_max_model_len: int = 16384,
    block_size: int = DEFAULT_BLOCK_SIZE,
    global_batch_size: int = 64,
    extra_ratio: float = 0.0,
    long_seq_threshold: int = 8192,
):
    collate = lambda b: collate_right_padded_batch(  # noqa: E731
        b,
        max_seq_len=max_seq_len,
        pad_to_multiple_of=block_size,
        epoch=epoch,
        seed=seed,
        window_mode=window_mode,
        teacher_max_model_len=teacher_max_model_len,
        block_size=block_size,
    )
    if isinstance(dataset, MixedTraceDataset) or (max_seq_len > long_seq_threshold and batch_size > 1):
        lengths = dataset.sample_lengths(max_seq_len=max_seq_len)
        if isinstance(dataset, MixedTraceDataset):
            p_idx = dataset.primary_indices
            e_idx = dataset.extra_indices
            ratio = float(extra_ratio)
        else:
            p_idx = list(range(len(dataset)))
            e_idx = []
            ratio = 0.0
        sampler = LengthAwareMixedBatchSampler(
            lengths=lengths,
            primary_indices=p_idx,
            extra_indices=e_idx,
            short_batch_size=batch_size,
            global_batch_size=global_batch_size,
            extra_ratio=ratio,
            long_seq_threshold=long_seq_threshold,
            seed=seed,
        )
        sampler.set_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=0,
            collate_fn=collate,
        )
    elif use_length_bucket:
        sampler = LengthBucketBatchSampler(
            lengths=dataset.sample_lengths(max_seq_len=max_seq_len),
            batch_size=batch_size,
            mega_batch_mult=16,
            seed=seed,
        )
        sampler.set_epoch(epoch)
        loader = DataLoader(
            dataset,
            batch_sampler=sampler,
            num_workers=0,
            collate_fn=collate,
        )
    else:
        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        loader = DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=True,
            generator=gen,
            num_workers=0,
            collate_fn=collate,
        )
    yield from loader


def main(argv: list[str] | None = None) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(name)s: %(message)s")
    args = parse_args(argv)
    configure_arch_caches(LOCAL_WORK)

    cfg = load_yaml_config(args.config)
    seed = int(cfg.get("experiment", {}).get("seed", 42))
    random.seed(seed)
    torch.manual_seed(seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if torch.cuda.is_available():
        torch.set_float32_matmul_precision("high")

    drive_ckpt_root = args.drive_root / args.ckpt_subdir
    local_ckpt_root = LOCAL_WORK / args.ckpt_subdir
    local_ckpt_root.mkdir(parents=True, exist_ok=True)
    heartbeat_path = LOCAL_LOGS / "stage4_train_heartbeat.json"

    # FP32 master weights on drafter (compute stays BF16 under CUDA autocast)
    drafter = build_drafter_module(cfg).to(device=device, dtype=torch.float32)
    if hasattr(drafter, "_maybe_init_rotary_emb"):
        try:
            drafter._maybe_init_rotary_emb(device=device)
        except TypeError:
            # transformers>=5.24 removed the `device=` kwarg from Qwen3RotaryEmbedding.__init__
            from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

            rotary_cfg = getattr(drafter, "_rotary_config", getattr(drafter, "config", None))
            drafter.rotary_emb = Qwen3RotaryEmbedding(config=rotary_cfg).to(device=device)

    if args.export_only:
        latest = find_latest_checkpoint(drive_ckpt_root, local_ckpt_root)
        if latest is None:
            raise FileNotFoundError(f"No checkpoint found in {drive_ckpt_root} or {local_ckpt_root} for --export-only")
        from safetensors.torch import load_file

        unwrap_module(drafter).load_state_dict(
            load_file(str(latest / "drafter.safetensors"), device=str(device)), strict=False
        )
        audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
        print(json.dumps(audit, indent=2))
        return 0

    traces_dir = args.traces_dir or (args.drive_root / "traces")
    data_cfg = cfg.get("data", {})
    max_seq_len = int(args.max_seq_len if args.max_seq_len is not None else data_cfg.get("max_seq_len", 8192))
    teacher_max_model_len = max(
        int(args.teacher_max_model_len if args.teacher_max_model_len is not None else data_cfg.get("teacher_max_model_len", 16384)),
        max_seq_len,
    )
    window_mode = str(data_cfg.get("window_mode", "prefix_tail_50_50"))
    target_model_id = str(cfg.get("target_model", {}).get("model_name_or_path", "thinkingmachines/Inkling-2-Mini"))

    # Load trace dataset (for vllm_inline / vllm_chunked) or locate offline chunks
    trace_dataset: ParquetTraceDataset | MixedTraceDataset | None = None
    offline_chunks: list[Path] = []
    target_global_batch_size = max(1, int(args.micro_batch_size) * int(args.grad_accum))
    if args.teacher_mode in ("vllm_inline", "vllm_chunked"):
        primary_ds = ParquetTraceDataset(traces_dir=traces_dir, max_prompts=args.max_prompts)
        if args.extra_traces_dir is not None and float(args.extra_traces_ratio) > 0.0:
            extra_ds = ParquetTraceDataset(traces_dir=args.extra_traces_dir, max_prompts=args.extra_max_prompts)
            trace_dataset = MixedTraceDataset(primary=primary_ds, extra=extra_ds)
            n_extra_step = max(1, int(round(target_global_batch_size * float(args.extra_traces_ratio))))
            n_prim_step = max(0, target_global_batch_size - n_extra_step)
            steps_per_ep = (
                max(1, len(primary_ds) // n_prim_step) if n_prim_step > 0 else max(1, len(extra_ds) // n_extra_step)
            )
            num_samples = steps_per_ep * target_global_batch_size
            LOGGER.info(
                "Mixed replay active: primary=%d (%s) + extra=%d (%s) | ratio=%.2f -> %d primary + %d extra = GBS %d "
                "(B=1 for seq_len>%d, B=%d for <=%d).",
                len(primary_ds),
                traces_dir,
                len(extra_ds),
                args.extra_traces_dir,
                float(args.extra_traces_ratio),
                n_prim_step,
                n_extra_step,
                target_global_batch_size,
                args.long_seq_threshold,
                args.micro_batch_size,
                args.long_seq_threshold,
            )
        else:
            trace_dataset = primary_ds
            num_samples = len(trace_dataset)
    else:
        offline_chunks = sorted(args.hidden_dir.glob("chunk_*.pt"))
        if not offline_chunks:
            raise FileNotFoundError(f"No chunk_*.pt files found in {args.hidden_dir} for --teacher-mode offline_dir")
        manifest_path = args.hidden_dir / "manifest.json"
        if manifest_path.exists():
            num_samples = int(json.loads(manifest_path.read_text(encoding="utf-8")).get("num_prompts", len(offline_chunks) * 250))
        else:
            num_samples = len(offline_chunks) * args.chunk_prompts

    total_opt_steps = max(1, math.ceil(num_samples / target_global_batch_size) * args.epochs)
    if args.max_steps > 0:
        total_opt_steps = min(total_opt_steps, args.max_steps)
    if args.dry_run_steps > 0:
        total_opt_steps = min(total_opt_steps, args.dry_run_steps)

    freeze_layer_ids = parse_layer_index_list(args.freeze_layers)
    restore_layer_ids = parse_layer_index_list(args.restore_layers_from_dspark)

    if args.freeze_backbone:
        freeze_backbone_parameters(drafter)
    if freeze_layer_ids:
        freeze_layer_parameters(drafter, freeze_layer_ids)

    # Split AdamW parameter groups (exact arXiv:2608.20530 recipe or CLI overrides + optional --layer1-lr):
    opt_cfg = cfg.get("optimizer", {})
    backbone_lr_val = float(args.backbone_lr if args.backbone_lr is not None else opt_cfg.get("lr", 6.0e-4))
    lilicorr_lr_val = float(args.lilicorr_lr if args.lilicorr_lr is not None else opt_cfg.get("lilicorr_lr", 1.5e-4))
    layer1_lr_val = float(args.layer1_lr) if args.layer1_lr is not None else None
    param_groups = build_optimizer_param_groups(
        drafter,
        backbone_lr=backbone_lr_val,
        backbone_weight_decay=float(opt_cfg.get("weight_decay", 0.0)),
        lilicorr_lr=lilicorr_lr_val,
        lilicorr_weight_decay=float(opt_cfg.get("lilicorr_weight_decay", 0.01)),
        layer1_lr=layer1_lr_val,
    )
    LOGGER.info(
        "Optimizer param groups: %s",
        ", ".join(f"{g['name']}(lr={g['lr']:.2e}, params={sum(p.numel() for p in g['params'])/1e6:.2f}M)" for g in param_groups),
    )
    adamw_kwargs: dict[str, Any] = {
        "betas": tuple(opt_cfg.get("betas", [0.9, 0.95])),
        "eps": float(opt_cfg.get("eps", 1e-8)),
    }
    if torch.cuda.is_available():
        try:
            optimizer = torch.optim.AdamW(param_groups, fused=True, **adamw_kwargs)
            LOGGER.info("Using fused CUDA AdamW optimizer (split param groups, FP32 master weights).")
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)
    else:
        optimizer = torch.optim.AdamW(param_groups, **adamw_kwargs)

    warmup_steps = max(1, int(total_opt_steps * float(opt_cfg.get("warmup_ratio", 0.04))))
    min_lr_ratio = float(opt_cfg.get("min_lr_ratio", 0.1))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = min(1.0, float(step - warmup_steps) / max(1.0, float(total_opt_steps - warmup_steps)))
        return min_lr_ratio + 0.5 * (1.0 - min_lr_ratio) * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)

    start_step = 0
    start_epoch = 0
    samples_seen = 0
    resume_skip_batches = 0
    resume_skip_samples = 0
    resumed_from_ckpt = False
    if args.resume:
        latest = find_latest_checkpoint(drive_ckpt_root, local_ckpt_root)
        if latest is not None:
            from safetensors.torch import load_file

            LOGGER.info("Resuming from draft-only checkpoint: %s", latest)
            unwrap_module(drafter).load_state_dict(
                load_file(str(latest / "drafter.safetensors"), device=str(device)), strict=False
            )
            state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            if state.get("scheduler") is not None:
                scheduler.load_state_dict(state["scheduler"])
            json_state_path = latest / "trainer_state.json"
            json_meta = (
                json.loads(json_state_path.read_text(encoding="utf-8"))
                if json_state_path.is_file()
                else {}
            )
            start_step = int(json_meta.get("global_step", state["global_step"]))
            start_epoch = int(json_meta.get("epoch", state["epoch"]))
            samples_seen = int(json_meta.get("samples_seen", state.get("samples_seen", 0)))
            resume_skip_samples = int(
                json_meta.get("samples_seen_in_epoch", state.get("samples_seen_in_epoch", 0))
            )
            resume_skip_batches = int(
                json_meta.get("batch_idx_in_epoch", state.get("batch_idx_in_epoch", 0))
            )
            if state.get("rng_cpu") is not None:
                torch.set_rng_state(state["rng_cpu"])
            if state.get("py_rng") is not None:
                random.setstate(state["py_rng"])
            resumed_from_ckpt = True
            LOGGER.info(
                "Resume state: step=%d, epoch=%d, samples_seen=%d, skip_batches_in_epoch=%d, skip_samples_in_epoch=%d",
                start_step,
                start_epoch,
                samples_seen,
                resume_skip_batches,
                resume_skip_samples,
            )

    if not resumed_from_ckpt:
        if args.init_from is not None:
            load_init_weights_from_checkpoint(drafter, args.init_from, device=device)
        elif args.init_dspark_mtp is not None:
            load_dspark_mtp_weights(
                drafter,
                args.init_dspark_mtp,
                device=device,
                hf_home=args.drive_root / "hf_cache",
            )
        if restore_layer_ids:
            restore_dspark_layers_from_mtp(
                drafter,
                args.restore_dspark_mtp,
                restore_layer_ids,
                device=device,
                hf_home=args.drive_root / "hf_cache",
            )

    use_grad_checkpoint = bool(args.grad_checkpoint or cfg.get("training", {}).get("grad_checkpoint", False))
    if use_grad_checkpoint:
        n_ckpt_layers = enable_dflash_gradient_checkpointing(drafter)
        LOGGER.info("Enabled gradient checkpointing on %d DFlash layers (--grad-checkpoint).", n_ckpt_layers)

    if torch.cuda.is_available() and not args.no_compile_drafter and hasattr(torch, "compile"):
        try:
            cache_limit, accum_limit = configure_dynamo_cache_limits(args.dynamo_cache_limit)
            drafter = torch.compile(drafter, dynamic=True)
            LOGGER.info(
                "Compiled LiLiCorr drafter with torch.compile(dynamic=True) "
                "(dynamo cache_size_limit=%d, accumulated_cache_size_limit=%d).",
                cache_limit,
                accum_limit,
            )
        except Exception as exc:
            LOGGER.warning("torch.compile(drafter) unavailable (%s); continuing eager.", exc)

    # Resolve teacher + shared target weights (~1.85 GiB BF16)
    inline_teacher: VllmInkling2Teacher | None = None
    shared_weights: SharedTargetWeights | None = None
    if args.teacher_mode == "vllm_inline":
        inline_teacher = VllmInkling2Teacher(
            model_id=target_model_id,
            max_model_len=teacher_max_model_len,
            max_num_batched_tokens=max(int(args.teacher_max_num_batched_tokens), 1),
            max_num_seqs=max(int(args.teacher_max_num_seqs), 1),
            gpu_memory_utilization=args.teacher_gpu_mem_util,
            seed=seed,
        )
        assert inline_teacher.shared_weights is not None
        shared_weights = inline_teacher.shared_weights.to(device)
    elif args.teacher_mode == "offline_dir":
        shared_path = args.hidden_dir / SHARED_WEIGHTS_FILENAME
        if not shared_path.exists():
            raise FileNotFoundError(f"Missing {shared_path} in --hidden-dir")
        shared_weights = SharedTargetWeights.load(shared_path, device=device)

    loss_cfg = cfg.get("loss", {})
    drafter_cfg = cfg.get("drafter", {})
    block_size = int(drafter_cfg.get("dflash_block_size", DEFAULT_BLOCK_SIZE))
    mask_token_id = int(drafter_cfg.get("dflash_mask_token_id", DEFAULT_MASK_TOKEN_ID))
    decay_factor = float(loss_cfg.get("dflash_loss_decay_factor", 4.0))
    w_ce = float(loss_cfg.get("dflash_lilicorr_w_ce", 0.125))
    w_margin = float(loss_cfg.get("dflash_lilicorr_w_margin", 0.125))
    w_pen = float(loss_cfg.get("dflash_lilicorr_w_pen", 0.25))
    margin_val = float(loss_cfg.get("dflash_lilicorr_margin", 2.0))
    lm_head_chunk_blocks = resolve_lm_head_chunk_blocks(args.lm_head_chunk_blocks, cfg)
    max_grad_norm = float(opt_cfg.get("max_grad_norm", 1.0))
    keep_latest = int(cfg.get("checkpointing", {}).get("limit", 2))
    watchdog = SoftStopWatchdog(max_hours=float(cfg.get("training", {}).get("soft_stop_hours", 20.0)))
    preemption = SpotPreemptionMonitor().install()
    async_syncer: AsyncDriveSyncer | None = None if args.no_async_ckpt else AsyncDriveSyncer()

    global_step = start_step
    step_losses: list[float] = []
    tokens_processed = 0
    t_start = time.monotonic()
    last_drive_sync_utc = ""
    soft_stopped = False

    _TRACKED_METRIC_KEYS = (
        "origin_loss",
        "lilicorr_loss",
        "lilicorr_selected_prefix",
        "lilicorr_top1_prefix",
        "lilicorr_oracle_prefix",
        "teacher_top1_match",
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    def _run_batch_stream(
        batch_iter,
        epoch_idx: int,
        shared_w: SharedTargetWeights,
        skip_batches: int = 0,
    ) -> int:
        """Consume a batch stream, skipping `skip_batches` already-processed batches; returns remaining skips."""
        nonlocal global_step, samples_seen, tokens_processed, last_drive_sync_utc, soft_stopped
        nonlocal micro_in_accum, samples_in_accum, accum_loss_t, step_tokens_t, last_metrics
        nonlocal accum_metrics_sum, accum_valid_micros
        nonlocal batch_idx_in_epoch, samples_seen_in_epoch

        remaining_skips = int(skip_batches)
        for batch in batch_iter:
            if remaining_skips > 0:
                remaining_skips -= 1
                continue

            if preemption.preempted:
                # Roll back cursor by unfinished grad-accum micro-batches so resume never drops or double-trains
                safe_batch_idx = max(0, batch_idx_in_epoch - micro_in_accum)
                safe_samples_in_epoch = max(0, samples_seen_in_epoch - samples_in_accum)
                safe_samples_seen = max(0, samples_seen - samples_in_accum)
                LOGGER.warning("Spot preemption signal (%s) received mid-step; flushing checkpoint.", preemption.received_signal)
                if async_syncer is not None:
                    async_syncer.wait()
                save_draft_only_checkpoint(
                    drafter=drafter,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch_idx,
                    samples_seen=safe_samples_seen,
                    local_ckpt_root=local_ckpt_root,
                    drive_ckpt_root=drive_ckpt_root,
                    keep_latest=keep_latest,
                    samples_seen_in_epoch=safe_samples_in_epoch,
                    batch_idx_in_epoch=safe_batch_idx,
                    async_syncer=None,
                )
                (drive_ckpt_root / "RESUME_STATE.json").write_text(
                    json.dumps(
                        {
                            "status": "preempted",
                            "signal": preemption.received_signal,
                            "global_step": global_step,
                            "epoch": epoch_idx,
                            "samples_seen": safe_samples_seen,
                            "samples_seen_in_epoch": safe_samples_in_epoch,
                            "batch_idx_in_epoch": safe_batch_idx,
                            "elapsed_hours": watchdog.elapsed_hours(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                soft_stopped = True
                return 0

            input_ids = batch["input_ids"].to(device, non_blocking=True)
            attention_mask = batch["attention_mask"].to(device, non_blocking=True)
            assistant_mask = batch["assistant_mask"].to(device, non_blocking=True)
            assert_right_padded(attention_mask)
            bsz, seq_len = input_ids.shape

            if "target_hidden" in batch:
                target_hidden = batch["target_hidden"].to(device=device, dtype=torch.bfloat16, non_blocking=True)
            else:
                assert inline_teacher is not None
                seq_lens = batch["seq_lens"].tolist()
                hidden_rows = torch.zeros((bsz, seq_len, len(INKLING2_TAP_VISITS) * HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
                if "teacher_input_ids" in batch:
                    t_ids = batch["teacher_input_ids"]
                    t_lens = batch["teacher_seq_lens"].tolist()
                    w_starts = batch["window_starts"].tolist()
                    for b_i, (tlen, wstart, slen) in enumerate(zip(t_lens, w_starts, seq_lens)):
                        tok_list = t_ids[b_i, :tlen].tolist()
                        hidden_rows[b_i, :slen] = inline_teacher.extract_window(
                            tok_list, window_start=wstart, window_end=wstart + slen, out_device=device
                        )
                else:
                    for b_i, slen in enumerate(seq_lens):
                        tok_list = input_ids[b_i, :slen].tolist()
                        hidden_rows[b_i, :slen] = inline_teacher.extract_sequence(tok_list, out_device=device)
                target_hidden = hidden_rows

            total_loss, last_metrics = compute_modelopt_lilicorr_loss(
                drafter=drafter,
                shared_weights=shared_w,
                input_ids=input_ids,
                assistant_mask=assistant_mask,
                target_hidden=target_hidden,
                block_size=block_size,
                mask_token_id=mask_token_id,
                num_anchors=args.num_anchors,
                decay_factor=decay_factor,
                w_ce=w_ce,
                w_margin=w_margin,
                w_pen=w_pen,
                margin=margin_val,
                lm_head_chunk_blocks=lm_head_chunk_blocks,
                backbone_kl_alpha=float(args.backbone_kl_alpha),
                head_soft_ce_alpha=float(args.head_soft_ce_alpha),
            )

            loss_weight = float(bsz) / float(target_global_batch_size)
            loss_scaled = total_loss * loss_weight
            loss_scaled.backward()
            accum_loss_t.add_(loss_scaled.detach().float())
            step_tokens_t.add_(attention_mask.sum())
            if last_metrics.get("num_valid_blocks", 1) > 0 and "lilicorr_selected_prefix" in last_metrics:
                for mk in _TRACKED_METRIC_KEYS:
                    accum_metrics_sum[mk] = accum_metrics_sum.get(mk, 0.0) + float(last_metrics.get(mk, 0.0)) * float(bsz)
                accum_valid_micros += bsz
            micro_in_accum += 1
            samples_in_accum += bsz
            samples_seen += bsz
            samples_seen_in_epoch += bsz
            batch_idx_in_epoch += 1

            if samples_in_accum < target_global_batch_size:
                continue

            accum_loss = float(accum_loss_t.item())
            tokens_processed += int(step_tokens_t.item())
            if accum_valid_micros > 0:
                step_metrics = {k: v / float(accum_valid_micros) for k, v in accum_metrics_sum.items()}
            else:
                step_metrics = dict(last_metrics)
            accum_metrics_sum.clear()
            accum_valid_micros = 0
            grad_norm = float(torch.nn.utils.clip_grad_norm_(drafter.parameters(), max_grad_norm).item())
            if not math.isfinite(accum_loss) or not math.isfinite(grad_norm):
                raise RuntimeError(f"Non-finite loss ({accum_loss}) or grad_norm ({grad_norm}) at step {global_step}")

            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            global_step += 1
            step_losses.append(accum_loss)
            micro_in_accum = 0
            samples_in_accum = 0
            accum_loss_t.zero_()
            step_tokens_t.zero_()

            elapsed_s = max(1e-6, time.monotonic() - t_start)
            vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0

            if global_step % 5 == 0 or global_step == 1:
                lrs = scheduler.get_last_lr()
                lr_str = "/".join(f"{lr:.2e}" for lr in lrs)
                kl_suffix = (
                    f" teacher_top1_match={step_metrics.get('teacher_top1_match', 0.0):.4f}"
                    if float(args.backbone_kl_alpha) > 0.0
                    else ""
                )
                LOGGER.info(
                    "step=%d/%d loss=%.4f (orig=%.4f lili=%.4f) pref=%.2f (top1=%.2f ora=%.2f)%s "
                    "grad=%.3f lr=%s tok/s=%.0f vram=%.2fGB",
                    global_step,
                    total_opt_steps,
                    step_losses[-1],
                    step_metrics.get("origin_loss", 0.0),
                    step_metrics.get("lilicorr_loss", 0.0),
                    step_metrics.get("lilicorr_selected_prefix", 0.0),
                    step_metrics.get("lilicorr_top1_prefix", 0.0),
                    step_metrics.get("lilicorr_oracle_prefix", 0.0),
                    kl_suffix,
                    grad_norm,
                    lr_str,
                    tokens_processed / elapsed_s,
                    vram_gb,
                )
                if float(args.backbone_kl_alpha) > 0.0 and (global_step == 1 or global_step % 50 == 0):
                    LOGGER.info(
                        "[KL Alignment Check] step=%d teacher_top1_match=%.4f (backbone_kl_alpha=%.2f head_soft_ce_alpha=%.2f)",
                        global_step,
                        step_metrics.get("teacher_top1_match", 0.0),
                        float(args.backbone_kl_alpha),
                        float(args.head_soft_ce_alpha),
                    )

            if global_step % 10 == 0 or global_step == total_opt_steps:
                pct = 100.0 * global_step / max(1, total_opt_steps)
                eta_h = (elapsed_s / max(1, global_step - start_step)) * max(0, total_opt_steps - global_step) / 3600.0
                sync_utc = (async_syncer.last_sync_utc or last_drive_sync_utc) if async_syncer is not None else last_drive_sync_utc
                write_heartbeat(
                    heartbeat_path,
                    {
                        "pid": os.getpid(),
                        "status": "running",
                        "teacher_mode": args.teacher_mode,
                        "progress_pct": round(pct, 2),
                        "step_or_shard": global_step,
                        "total_steps": total_opt_steps,
                        "loss": round(step_losses[-1], 5),
                        "selected_prefix": round(step_metrics.get("lilicorr_selected_prefix", 0.0), 4),
                        "top1_prefix": round(step_metrics.get("lilicorr_top1_prefix", 0.0), 4),
                        "grad_norm": round(grad_norm, 5),
                        "tok_per_sec": round(tokens_processed / elapsed_s, 1),
                        "vram_gb": round(vram_gb, 2),
                        "elapsed_h": round(elapsed_s / 3600.0, 3),
                        "eta_h": round(eta_h, 3),
                        "last_drive_sync_utc": sync_utc,
                    },
                )

            if args.ckpt_every > 0 and global_step % args.ckpt_every == 0:
                save_draft_only_checkpoint(
                    drafter=drafter,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch_idx,
                    samples_seen=samples_seen,
                    local_ckpt_root=local_ckpt_root,
                    drive_ckpt_root=drive_ckpt_root,
                    keep_latest=keep_latest,
                    samples_seen_in_epoch=samples_seen_in_epoch,
                    batch_idx_in_epoch=batch_idx_in_epoch,
                    async_syncer=async_syncer,
                )
                if async_syncer is None:
                    last_drive_sync_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

            if args.dry_run_steps > 0 and global_step >= args.dry_run_steps:
                return 0
            if args.max_steps > 0 and global_step >= args.max_steps:
                LOGGER.info("Reached --max-steps=%d; stopping training cleanly.", args.max_steps)
                return 0

            if watchdog.should_stop() or preemption.preempted:
                stop_tag = "preempted" if preemption.preempted else "soft_stopped"
                LOGGER.warning("Stop triggered (%s) at %.2fh; syncing checkpoint & exiting cleanly.", stop_tag, watchdog.elapsed_hours())
                if async_syncer is not None:
                    async_syncer.wait()
                save_draft_only_checkpoint(
                    drafter=drafter,
                    optimizer=optimizer,
                    scheduler=scheduler,
                    global_step=global_step,
                    epoch=epoch_idx,
                    samples_seen=samples_seen,
                    local_ckpt_root=local_ckpt_root,
                    drive_ckpt_root=drive_ckpt_root,
                    keep_latest=keep_latest,
                    samples_seen_in_epoch=samples_seen_in_epoch,
                    batch_idx_in_epoch=batch_idx_in_epoch,
                    async_syncer=None,
                )
                (drive_ckpt_root / "RESUME_STATE.json").write_text(
                    json.dumps(
                        {
                            "status": stop_tag,
                            "global_step": global_step,
                            "epoch": epoch_idx,
                            "samples_seen": samples_seen,
                            "samples_seen_in_epoch": samples_seen_in_epoch,
                            "batch_idx_in_epoch": batch_idx_in_epoch,
                            "elapsed_hours": watchdog.elapsed_hours(),
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
                soft_stopped = True
                return 0
        return remaining_skips

    try:
        drafter.train()
        optimizer.zero_grad(set_to_none=True)
        micro_in_accum = 0
        samples_in_accum = 0
        accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        step_tokens_t = torch.zeros((), device=device, dtype=torch.int64)
        last_metrics: dict[str, float] = {}
        accum_metrics_sum: dict[str, float] = {}
        accum_valid_micros = 0
        batch_idx_in_epoch = 0
        samples_seen_in_epoch = 0

        for epoch in range(start_epoch, args.epochs):
            if epoch == start_epoch and resume_skip_batches > 0:
                skip_this_epoch = resume_skip_batches
                batch_idx_in_epoch = resume_skip_batches
                samples_seen_in_epoch = resume_skip_samples
                resume_skip_batches = 0
                resume_skip_samples = 0
                LOGGER.info(
                    "Mid-epoch resume in epoch %d: skipping %d already-processed batches (%d samples).",
                    epoch,
                    skip_this_epoch,
                    samples_seen_in_epoch,
                )
            else:
                skip_this_epoch = 0
                batch_idx_in_epoch = 0
                samples_seen_in_epoch = 0

            if args.teacher_mode == "vllm_inline":
                assert trace_dataset is not None and shared_weights is not None
                _run_batch_stream(
                    _iter_inline_batches(
                        trace_dataset,
                        args.micro_batch_size,
                        max_seq_len,
                        epoch,
                        seed,
                        not args.no_length_bucket,
                        window_mode=window_mode,
                        teacher_max_model_len=teacher_max_model_len,
                        block_size=block_size,
                        global_batch_size=target_global_batch_size,
                        extra_ratio=float(args.extra_traces_ratio),
                        long_seq_threshold=int(args.long_seq_threshold),
                    ),
                    epoch,
                    shared_weights,
                    skip_batches=skip_this_epoch,
                )
            elif args.teacher_mode == "offline_dir":
                assert shared_weights is not None
                for chunk_path in offline_chunks:
                    samples = torch.load(chunk_path, map_location="cpu", weights_only=False)
                    ds = ChunkListDataset(samples)
                    sampler = LengthBucketBatchSampler(
                        ds.sample_lengths(max_seq_len=max_seq_len),
                        batch_size=args.micro_batch_size,
                        seed=seed + epoch,
                    )
                    loader = DataLoader(
                        ds,
                        batch_sampler=sampler,
                        num_workers=0,
                        collate_fn=lambda b, ep=epoch: collate_right_padded_batch(
                            b,
                            max_seq_len=max_seq_len,
                            pad_to_multiple_of=block_size,
                            epoch=ep,
                            seed=seed,
                            window_mode=window_mode,
                            teacher_max_model_len=teacher_max_model_len,
                            block_size=block_size,
                        ),
                    )
                    skip_this_epoch = _run_batch_stream(loader, epoch, shared_weights, skip_batches=skip_this_epoch)
                    del samples, ds, loader
                    gc.collect()
                    if soft_stopped or (args.dry_run_steps > 0 and global_step >= args.dry_run_steps):
                        break
            else:
                # vllm_chunked: extract rolling chunk -> close vLLM -> train -> delete chunk (<= 20 GB disk)
                assert trace_dataset is not None
                args.hidden_dir.mkdir(parents=True, exist_ok=True)
                shared_path = args.hidden_dir / SHARED_WEIGHTS_FILENAME
                rng = random.Random(seed + epoch)
                all_indices = list(range(len(trace_dataset)))
                rng.shuffle(all_indices)

                for c_idx, offset in enumerate(range(0, len(all_indices), args.chunk_prompts)):
                    sub_idx = all_indices[offset : offset + args.chunk_prompts]
                    chunk_records = []
                    for i in sub_idx:
                        rec = trace_dataset[i]
                        full_ids = (list(rec["prompt_token_ids"]) + list(rec["completion_token_ids"]))[:teacher_max_model_len]
                        p_len = min(len(rec["prompt_token_ids"]), len(full_ids))
                        if len(full_ids) > p_len:
                            chunk_records.append({"input_ids": full_ids, "prompt_len": p_len, "sample_idx": i})

                    chunk_batches = math.ceil(len(chunk_records) / max(1, args.micro_batch_size))
                    if skip_this_epoch >= chunk_batches:
                        skip_this_epoch -= chunk_batches
                        continue

                    chunk_path = args.hidden_dir / f"rolling_e{epoch}_c{c_idx:04d}.pt"
                    with VllmInkling2Teacher(
                        model_id=target_model_id,
                        max_model_len=teacher_max_model_len,
                        max_num_batched_tokens=2048,
                        max_num_seqs=1,
                        gpu_memory_utilization=0.55,
                        seed=seed,
                    ) as chunk_teacher:
                        if not shared_path.exists():
                            assert chunk_teacher.shared_weights is not None
                            chunk_teacher.shared_weights.save(shared_path)
                        info = extract_chunk_to_file(
                            chunk_teacher, chunk_records, chunk_path, max_disk_gb=args.max_disk_gb
                        )
                        LOGGER.info("Rolling chunk %s extracted: %s", chunk_path.name, info)

                    if shared_weights is None:
                        shared_weights = SharedTargetWeights.load(shared_path, device=device)

                    samples = torch.load(chunk_path, map_location="cpu", weights_only=False)
                    ds = ChunkListDataset(samples)
                    sampler = LengthBucketBatchSampler(
                        ds.sample_lengths(max_seq_len=max_seq_len),
                        batch_size=args.micro_batch_size,
                        seed=seed + epoch + c_idx,
                    )
                    loader = DataLoader(
                        ds,
                        batch_sampler=sampler,
                        num_workers=0,
                        collate_fn=lambda b, ep=epoch: collate_right_padded_batch(
                            b,
                            max_seq_len=max_seq_len,
                            pad_to_multiple_of=block_size,
                            epoch=ep,
                            seed=seed,
                            window_mode=window_mode,
                            teacher_max_model_len=teacher_max_model_len,
                            block_size=block_size,
                        ),
                    )
                    skip_this_epoch = _run_batch_stream(loader, epoch, shared_weights, skip_batches=skip_this_epoch)
                    del samples, ds, loader
                    chunk_path.unlink(missing_ok=True)
                    gc.collect()
                    if soft_stopped or (args.dry_run_steps > 0 and global_step >= args.dry_run_steps):
                        break

            if soft_stopped or (args.dry_run_steps > 0 and global_step >= args.dry_run_steps) or (args.max_steps > 0 and global_step >= args.max_steps):
                break

        # Gate G4.2 dry-run report
        if args.dry_run_steps > 0:
            peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            vram_limit = 150.0 if "B200" in gpu_name else (74.0 if "H100" in gpu_name else 80.0)
            first_avg = sum(step_losses[: min(5, len(step_losses))]) / max(1, min(5, len(step_losses)))
            last_avg = sum(step_losses[-min(5, len(step_losses)) :]) / max(1, min(5, len(step_losses)))
            g42_report = {
                "gate": "G4.2",
                "teacher_mode": args.teacher_mode,
                "steps_completed": len(step_losses),
                "first_5_avg_loss": first_avg,
                "last_5_avg_loss": last_avg,
                "loss_decreased": last_avg < first_avg,
                "peak_vram_gb": round(peak_vram_gb, 2),
                "vram_limit_gb": vram_limit,
                "vram_within_limit": peak_vram_gb <= vram_limit,
            }
            if peak_vram_gb > vram_limit:
                raise RuntimeError(f"Gate G4.2 FAILED: peak VRAM {peak_vram_gb:.2f} GB > {vram_limit} GB on {gpu_name}")
            if async_syncer is not None:
                async_syncer.wait()
            export_audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
            g42_report["export_audit"] = export_audit
            print(json.dumps(g42_report, indent=2))
            return 0

        if not soft_stopped:
            if async_syncer is not None:
                async_syncer.wait()
            save_draft_only_checkpoint(
                drafter=drafter,
                optimizer=optimizer,
                scheduler=scheduler,
                global_step=global_step,
                epoch=args.epochs,
                samples_seen=samples_seen,
                local_ckpt_root=local_ckpt_root,
                drive_ckpt_root=drive_ckpt_root,
                keep_latest=keep_latest,
                samples_seen_in_epoch=0,
                batch_idx_in_epoch=0,
                async_syncer=None,
            )
            audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
            write_heartbeat(
                heartbeat_path,
                {
                    "pid": os.getpid(),
                    "status": "completed",
                    "teacher_mode": args.teacher_mode,
                    "progress_pct": 100.0,
                    "step_or_shard": global_step,
                    "export_audit": audit,
                },
            )
    finally:
        if async_syncer is not None:
            async_syncer.wait()
        preemption.uninstall()
        if inline_teacher is not None:
            inline_teacher.close()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
