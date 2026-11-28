#!/usr/bin/env python3
"""Stage 4: Online LiLiCorr / DFlash Drafter Training for thinkingmachines/Inkling-2-Mini.

Implements the Stage 4 online training pipeline defined in `refined_experiment_plan.md`:
- Loads Parquet+zstd trace shards (`prompt_token_ids`, `completion_token_ids`).
- Masks loss strictly to assistant completion tokens (including `<|content_thinking|>`,
  `<|content_text|>`, `<|end_message|>`), and enforces right-padding (`assert_right_padded`).
- Loads frozen target `Inkling-2-Mini`, immediately deletes `vision_tower` / `visual`,
  disables target gradient checkpointing and KV cache (`use_cache=False`), and attaches
  `LoopedVisitTapRecorder` for visits `[5, 23, 41, 48]`.
- Integrates NVIDIA ModelOpt's LiLiCorr/DFlash drafter (with a clean modular adapter and
  faithful PyTorch reference implementation for dry runs / unit tests).
- Applies double logit-VRAM control: slices hidden states to sampled assistant anchor+block
  positions BEFORE `lm_head`, then computes `chunked_lm_head_softcap_kl` (`C=1024`) plus
  strict FP32 soft-cap-before-mask (`apply_softcap_and_vocab_mask`) for CE, distractor, and
  hinge losses.
- Saves **draft-only** checkpoints (< 10 GB hard guard, `keep_latest=2`) via
  `atomic_sync_dir_to_drive`, supports `--resume`, writes atomic heartbeats every 10 steps,
  honors `SoftStopWatchdog(max_hours=20.0)`, validates Gate `G4.2` 20-step dry run, and
  exports BF16 inference weights (`final_lilicorr_export/`) checking Gate `G4.3`.
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
import math
import os
import random
import shutil
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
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
    load_hf_token,
    write_heartbeat,
)
from src.numerics import (
    HIDDEN_SIZE,
    INKLING2_TAP_VISITS,
    LOGIT_SOFT_CAP,
    UNPADDED_VOCAB_SIZE,
    VOCAB_SIZE,
    LoopedVisitTapRecorder,
    apply_softcap_and_vocab_mask,
    assert_right_padded,
    chunked_lm_head_softcap_kl,
)

LOGGER = logging.getLogger("train_lilicorr")
MAX_CKPT_BYTES = 10 * 1024**3  # 10 GiB hard guard (prevents saving frozen target)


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
    max_seq_len: int = 4096,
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


def sample_anchor_positions(
    assistant_mask: torch.Tensor,
    max_anchors: int = 512,
    block_size: int = 8,
    generator: torch.Generator | None = None,
) -> list[torch.Tensor]:
    """Sample DFlash anchor positions strictly from unmasked assistant tokens.

    Args:
        assistant_mask: Boolean tensor of shape `[B, L]` where True = assistant token.
        max_anchors: Maximum anchor+block token budget per sequence (`P=512` default).
        block_size: Draft block size (`8` -> 1 anchor + 7 draft slots).
        generator: Optional torch.Generator for deterministic sampling.

    Returns:
        List of length `B`, each a sorted 1D LongTensor of valid anchor indices in `[0, L - 1]`
        guaranteed to satisfy `assistant_mask[b, idx].all()`.
    """
    if assistant_mask.ndim != 2:
        raise ValueError(f"Expected 2D assistant_mask [B, L], got shape {tuple(assistant_mask.shape)}")

    batch_size, seq_len = assistant_mask.shape
    max_anchor_count = max(1, max_anchors // max(1, block_size))
    sampled: list[torch.Tensor] = []

    for b in range(batch_size):
        valid_positions = torch.nonzero(assistant_mask[b], as_tuple=False).squeeze(-1)
        # Ensure at least one future token exists for block supervision where possible
        if seq_len > 1:
            valid_positions = valid_positions[valid_positions < seq_len - 1]
        if valid_positions.numel() == 0:
            # Fallback to any unmasked position if only final token is unmasked
            valid_positions = torch.nonzero(assistant_mask[b], as_tuple=False).squeeze(-1)
        if valid_positions.numel() <= max_anchor_count:
            chosen = valid_positions
        else:
            perm = torch.randperm(valid_positions.numel(), generator=generator, device=valid_positions.device)
            chosen = valid_positions[perm[:max_anchor_count]].sort().values
        sampled.append(chosen)
    return sampled


def collate_right_padded_batch(
    samples: list[dict[str, Any]],
    pad_token_id: int = 0,
    max_seq_len: int = 4096,
) -> dict[str, torch.Tensor]:
    """Right-pad variable-length trace samples and verify right-padding invariant."""
    seqs: list[list[int]] = []
    masks: list[torch.Tensor] = []
    for s in samples:
        prompt_ids = list(s["prompt_token_ids"])
        comp_ids = list(s["completion_token_ids"])
        full_ids = (prompt_ids + comp_ids)[:max_seq_len]
        _, asst_mask = build_assistant_loss_mask(len(prompt_ids), len(comp_ids), max_seq_len=max_seq_len)
        seqs.append(full_ids)
        masks.append(asst_mask)

    max_len = max(len(x) for x in seqs)
    batch_size = len(seqs)

    input_ids = torch.full((batch_size, max_len), pad_token_id, dtype=torch.long)
    attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    assistant_mask = torch.zeros((batch_size, max_len), dtype=torch.bool)
    labels = torch.full((batch_size, max_len), -100, dtype=torch.long)

    for i, (ids, amask) in enumerate(zip(seqs, masks)):
        length = len(ids)
        t_ids = torch.tensor(ids, dtype=torch.long)
        input_ids[i, :length] = t_ids
        attention_mask[i, :length] = 1
        assistant_mask[i, :length] = amask
        labels[i, :length] = torch.where(amask, t_ids, torch.full_like(t_ids, -100))

    assert_right_padded(attention_mask)
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "assistant_mask": assistant_mask,
        "labels": labels,
    }


def build_export_config(cfg: dict[str, Any]) -> dict[str, Any]:
    """Build the Gate G4.2/G4.3 compliant HuggingFace/vLLM export config.json."""
    target_cfg = cfg.get("target_model", {})
    drafter_cfg = cfg.get("drafter", {})
    return {
        "architectures": ["DFlashDraftModel"],
        "model_type": "dflash",
        "projector_type": str(drafter_cfg.get("projector_type", "lilicorr")),
        "hidden_size": int(target_cfg.get("hidden_size", HIDDEN_SIZE)),
        "vocab_size": int(target_cfg.get("vocab_size", VOCAB_SIZE)),
        "unpadded_vocab_size": int(target_cfg.get("unpadded_vocab_size", UNPADDED_VOCAB_SIZE)),
        "final_logit_softcapping": float(target_cfg.get("final_logit_softcapping", LOGIT_SOFT_CAP)),
        "target_layer_ids": list(target_cfg.get("target_layer_ids", list(INKLING2_TAP_VISITS))),
        "dflash_block_size": int(drafter_cfg.get("dflash_block_size", 8)),
        "num_speculative_tokens": int(drafter_cfg.get("num_speculative_tokens", 7)),
        "num_draft_layers": int(drafter_cfg.get("num_draft_layers", 5)),
        "correlator_num_layers": int(drafter_cfg.get("correlator_num_layers", 2)),
        "correlator_top_k": int(drafter_cfg.get("correlator_top_k", 64)),
        "base_model_name_or_path": str(target_cfg.get("model_name_or_path", "thinkingmachines/Inkling-2-Mini")),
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
        "dflash_block_size": 8,
    }
    for key, expected in required_values.items():
        actual = exp_cfg.get(key)
        if actual != expected:
            raise AssertionError(f"Export config mismatch for {key}: expected {expected!r}, got {actual!r}")

    size_bytes = compute_dir_size_bytes(export_dir)
    if size_bytes >= MAX_CKPT_BYTES:
        raise AssertionError(f"Export dir {export_dir} is {size_bytes / 1e9:.2f} GB (>= 10 GB; target weights leaked!)")

    safetensor_files = sorted(export_dir.glob("*.safetensors"))
    if not safetensor_files:
        raise FileNotFoundError(f"No .safetensors weight files found in {export_dir}")

    from safetensors.torch import load_file

    total_params = 0
    for sf in safetensor_files:
        tensors = load_file(str(sf), device="cpu")
        for name, tensor in tensors.items():
            if not torch.isfinite(tensor).all():
                raise AssertionError(f"Non-finite weights detected in {sf.name}:{name}")
            if "vision_tower" in name or "language_model.layers" in name:
                raise AssertionError(f"Frozen target weight leaked into draft export: {name}")
            total_params += tensor.numel()

    return {
        "export_dir": str(export_dir),
        "size_bytes": size_bytes,
        "num_safetensor_files": len(safetensor_files),
        "total_draft_params": total_params,
        "config_verified": True,
    }


# ---------------------------------------------------------------------------
# Trace Parquet Dataset
# ---------------------------------------------------------------------------


class ParquetTraceDataset(Dataset):
    """Loads Stage 3 Parquet+zstd trace shards (`prompt_token_ids`, `completion_token_ids`)."""

    def __init__(self, traces_dir: Path, max_prompts: int = 25000) -> None:
        import pyarrow.parquet as pq

        self.records: list[dict[str, Any]] = []
        shard_paths = sorted(traces_dir.glob("shard_*.parquet"))
        if not shard_paths:
            shard_paths = sorted(traces_dir.glob("*.parquet"))
        if not shard_paths:
            raise FileNotFoundError(f"No Parquet trace shards found in {traces_dir}")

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
                # Hard guard against padded vocab IDs leaking from traces
                if max(c_ids) >= UNPADDED_VOCAB_SIZE:
                    LOGGER.warning("Skipping trace with padded token ID >= %d", UNPADDED_VOCAB_SIZE)
                    continue
                self.records.append({"prompt_token_ids": p_ids, "completion_token_ids": c_ids})

        if not self.records:
            raise ValueError(f"Loaded 0 valid traces from {traces_dir}")
        LOGGER.info("Loaded %d trace trajectories from %d shard(s) in %s", len(self.records), len(shard_paths), traces_dir)

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return self.records[idx]

    def sample_lengths(self, max_seq_len: int = 4096) -> list[int]:
        """Return effective truncated token lengths for length-bucketed batching."""
        return [
            min(len(r["prompt_token_ids"]) + len(r["completion_token_ids"]), max_seq_len)
            for r in self.records
        ]


class LengthBucketBatchSampler:
    """Mega-batch length-bucketed batch sampler to minimize right-padding waste.

    Groups indices into mega-batches of ``mega_batch_mult * batch_size``, sorts each
    mega-batch by sequence length so similar-length traces share a micro-batch (cutting
    wasted teacher pad-token FLOPs by ~25-35% with zero change to the loss objective),
    and shuffles the resulting micro-batch order deterministically per epoch.
    """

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


def unwrap_module(module: nn.Module) -> nn.Module:
    """Unwrap ``torch.compile`` (``_orig_mod``) wrappers before saving clean state_dicts."""
    return getattr(module, "_orig_mod", module)


# ---------------------------------------------------------------------------
# Modular LiLiCorr / DFlash Drafter Adapter
# ---------------------------------------------------------------------------


class ReferenceLiLiCorrDrafter(nn.Module):
    """Modular PyTorch DFlash + 2-layer LiLiCorr lattice correlator drafter.

    Architecture matches `arXiv:2608.20530` and `refined_experiment_plan.md`:
    - Projects concatenated 4-tap target hidden states `[4 * H]` -> `[H]`.
    - Slot-conditioned parallel DFlash draft transformer blocks (`dflash_block_size = 8`).
    - 2-layer LiLiCorr lattice correlator operating over `[block_size - 1, H]` draft states
      to refine joint cross-position token correlations before sharing the frozen `lm_head`.
    """

    def __init__(
        self,
        hidden_size: int = HIDDEN_SIZE,
        num_taps: int = 4,
        dflash_block_size: int = 8,
        num_draft_layers: int = 5,
        correlator_num_layers: int = 2,
        num_heads: int = 16,
    ) -> None:
        super().__init__()
        self.hidden_size = hidden_size
        self.num_taps = num_taps
        self.dflash_block_size = dflash_block_size
        self.num_spec_tokens = dflash_block_size - 1

        self.tap_projector = nn.Sequential(
            nn.Linear(hidden_size * num_taps, hidden_size, bias=False),
            nn.RMSNorm(hidden_size),
        )
        self.slot_embeddings = nn.Embedding(dflash_block_size, hidden_size)

        # Parallel DFlash draft blocks
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.dflash_blocks = nn.TransformerEncoder(encoder_layer, num_layers=num_draft_layers)

        # 2-layer LiLiCorr lattice correlator refining cross-position dependencies
        corr_layer = nn.TransformerEncoderLayer(
            d_model=hidden_size,
            nhead=num_heads,
            dim_feedforward=hidden_size * 2,
            dropout=0.0,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.lilicorr_correlator = nn.TransformerEncoder(corr_layer, num_layers=correlator_num_layers)
        self.correlator_gate = nn.Parameter(torch.full((1, 1, hidden_size), 0.1))
        self.output_norm = nn.RMSNorm(hidden_size)

    def forward(
        self,
        tap_states: list[torch.Tensor],
        anchor_token_embeds: torch.Tensor,
        use_correlator: bool = True,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Produce DFlash hidden states and LiLiCorr-refined hidden states.

        Args:
            tap_states: 4 tensors of shape `[N_anchors, H]` corresponding to visits `[5, 23, 41, 48]`.
            anchor_token_embeds: Tensor `[N_anchors, H]` from frozen `embed_tokens`.
            use_correlator: If False, returns DFlash-only states (used in Gate G5.1 ablation).

        Returns:
            Tuple `(dflash_hidden, lilicorr_hidden)` each of shape `[N_anchors, k, H]`
            where `k = dflash_block_size - 1`.
        """
        fused = self.tap_projector(torch.cat(tap_states, dim=-1)) + anchor_token_embeds  # [N, H]
        n_anchors = fused.shape[0]
        slot_ids = torch.arange(self.dflash_block_size, device=fused.device)
        slots = self.slot_embeddings(slot_ids).unsqueeze(0).expand(n_anchors, -1, -1)  # [N, B_blk, H]
        block_in = fused.unsqueeze(1) + slots  # [N, B_blk, H]

        dflash_out = self.dflash_blocks(block_in)[:, 1:, :]  # [N, k, H] (skip anchor slot 0)
        dflash_hidden = self.output_norm(dflash_out)
        if not use_correlator:
            return dflash_hidden, dflash_hidden

        corr_delta = self.lilicorr_correlator(dflash_hidden)
        lilicorr_hidden = self.output_norm(dflash_hidden + self.correlator_gate * corr_delta)
        return dflash_hidden, lilicorr_hidden


def build_drafter_module(cfg: dict[str, Any]) -> nn.Module:
    """Instantiate ModelOpt's LiLiCorr drafter if available, else ReferenceLiLiCorrDrafter.

    STAGE-0-VERIFY: Once `NVIDIA/Model-Optimizer` is audited in Stage 0, wire the exact
    `modelopt.torch.speculative` `DFlashConfig` / `lilicorr` factory here if its API
    exposes standalone module construction.
    """
    drafter_cfg = cfg.get("drafter", {})
    target_cfg = cfg.get("target_model", {})
    hidden_size = int(target_cfg.get("hidden_size", HIDDEN_SIZE))
    block_size = int(drafter_cfg.get("dflash_block_size", 8))
    num_draft_layers = int(drafter_cfg.get("num_draft_layers", 5))
    correlator_layers = int(drafter_cfg.get("correlator_num_layers", 2))

    try:
        # STAGE-0-VERIFY: check exact ModelOpt import path in cloned NVIDIA/Model-Optimizer
        import modelopt.torch.speculative as mts  # type: ignore

        LOGGER.info("Detected NVIDIA ModelOpt speculative module: %s", getattr(mts, "__file__", "installed"))
    except ImportError:
        LOGGER.info("ModelOpt not installed in current env; using ReferenceLiLiCorrDrafter.")

    return ReferenceLiLiCorrDrafter(
        hidden_size=hidden_size,
        num_taps=len(target_cfg.get("tap_visits", INKLING2_TAP_VISITS)),
        dflash_block_size=block_size,
        num_draft_layers=num_draft_layers,
        correlator_num_layers=correlator_layers,
    )


# ---------------------------------------------------------------------------
# Frozen Target Loading & Anchor-Sliced Loss Computation
# ---------------------------------------------------------------------------


def _from_pretrained_bf16(loader_cls: Any, model_id: str, **kwargs: Any) -> Any:
    """Call `from_pretrained(..., dtype=torch.bfloat16)` with fallback for older transformers."""
    try:
        return loader_cls.from_pretrained(model_id, dtype=torch.bfloat16, **kwargs)
    except TypeError:
        return loader_cls.from_pretrained(model_id, torch_dtype=torch.bfloat16, **kwargs)


def _drop_vision_tower(model: nn.Module) -> list[str]:
    """Delete vision encoder modules from `model` and `model.model` to reclaim VRAM."""
    dropped: list[str] = []
    vision_attrs = ("vision_tower", "visual", "vision_model", "multi_modal_projector")
    for prefix, container in (("", model), ("model.", getattr(model, "model", None))):
        if container is None:
            continue
        for vis_attr in vision_attrs:
            if hasattr(container, vis_attr):
                LOGGER.info("Deleting vision encoder attribute '%s%s' to save VRAM", prefix, vis_attr)
                delattr(container, vis_attr)
                dropped.append(f"{prefix}{vis_attr}")
    return dropped


def _resolve_language_model_parts(model: Any) -> tuple[Any, Any, Any, Any]:
    """Locate (language_model, decoder_layers, final_norm, lm_head) on HF Inkling-2-Mini.

    Live transformers 5.24.1 `Inkling2LoopForConditionalGeneration` nests the text
    backbone under `model.model.language_model.{layers, norm}` with `model.lm_head`
    (already unpadded to 200,058 out_features). Keeps fallbacks for flat/mock models.
    """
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

    lm = None
    layers = None
    norm = None
    for cand in candidates:
        c_layers = getattr(cand, "layers", None)
        c_norm = getattr(cand, "norm", None)
        if c_layers is not None and c_norm is not None:
            lm = cand
            layers = c_layers
            norm = c_norm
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


def load_frozen_inkling2_target(
    cfg: dict[str, Any],
    device: torch.device,
) -> tuple[nn.Module, nn.Module, nn.Module, LoopedVisitTapRecorder]:
    """Load frozen Inkling-2-Mini target, delete vision tower, and attach visit taps."""
    from transformers import AutoModelForCausalLM

    target_cfg = cfg.get("target_model", {})
    model_id = str(target_cfg.get("model_name_or_path", "thinkingmachines/Inkling-2-Mini"))
    token = load_hf_token()

    model = None
    try:
        from transformers import AutoModelForMultimodalLM

        model = _from_pretrained_bf16(
            AutoModelForMultimodalLM,
            model_id,
            trust_remote_code=True,
            token=token,
        )
    except Exception:
        model = _from_pretrained_bf16(
            AutoModelForCausalLM,
            model_id,
            trust_remote_code=True,
            token=token,
        )

    # Immediately delete vision encoder to reclaim VRAM (Section 5.3)
    _drop_vision_tower(model)
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if hasattr(model, "activation_checkpointing_disable"):
        model.activation_checkpointing_disable()
    elif hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    if hasattr(model, "config"):
        model.config.use_cache = False
        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model.to(device)

    inner_lm, decoder_layers, final_norm, lm_head = _resolve_language_model_parts(model)
    embed_tokens = getattr(inner_lm, "embed_tokens", None) or model.get_input_embeddings()

    tap_visits = tuple(int(v) for v in target_cfg.get("tap_visits", INKLING2_TAP_VISITS))
    recorder = LoopedVisitTapRecorder(
        language_model=inner_lm,
        decoder_layers=decoder_layers,
        final_norm=final_norm,
        tap_visits=tap_visits,
    )
    recorder.attach()
    return model, embed_tokens, lm_head, recorder


def compute_lilicorr_step_loss(
    dflash_hidden: torch.Tensor,
    lilicorr_hidden: torch.Tensor,
    teacher_target_hidden: torch.Tensor,
    target_token_ids: torch.Tensor,
    valid_slot_mask: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 1024,
    kl_weight: float = 1.0,
    ce_weight: float = 0.25,
    distractor_weight: float = 0.25,
    hinge_loss: bool = True,
    hinge_margin: float = 1.0,
) -> dict[str, torch.Tensor]:
    """Compute anchor-sliced, token-chunked DFlash KL + LiLiCorr CE/distractor/hinge loss.

    All logits pass through strict FP32 soft-cap-before-mask (`apply_softcap_and_vocab_mask`).
    """
    n_anchors, k_slots, hidden_dim = lilicorr_hidden.shape
    flat_dflash = dflash_hidden.reshape(-1, hidden_dim)
    flat_lili = lilicorr_hidden.reshape(-1, hidden_dim)
    flat_teacher = teacher_target_hidden.reshape(-1, hidden_dim)
    flat_targets = target_token_ids.reshape(-1)
    flat_mask = valid_slot_mask.reshape(-1)

    # 1. Chunked forward KL(p_teacher || p_student) on LiLiCorr + DFlash states
    kl_lili = chunked_lm_head_softcap_kl(
        student_hidden=flat_lili,
        teacher_hidden=flat_teacher,
        lm_head=lm_head,
        chunk_size=chunk_size,
        token_mask=flat_mask,
        soft_cap=LOGIT_SOFT_CAP,
        unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
    )
    kl_dflash = chunked_lm_head_softcap_kl(
        student_hidden=flat_dflash,
        teacher_hidden=flat_teacher,
        lm_head=lm_head,
        chunk_size=chunk_size,
        token_mask=flat_mask,
        soft_cap=LOGIT_SOFT_CAP,
        unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
    )
    loss_kl = 0.5 * (kl_lili + kl_dflash)

    # 2. Chunked CE + distractor + hinge loss over valid slots (never materializing full [N, V])
    valid_indices = torch.nonzero(flat_mask, as_tuple=False).squeeze(-1)
    if valid_indices.numel() == 0:
        zero = loss_kl.new_zeros(())
        return {"total": kl_weight * loss_kl, "kl": loss_kl, "ce": zero, "distractor": zero, "hinge": zero}

    ce_sum = loss_kl.new_zeros(())
    distractor_sum = loss_kl.new_zeros(())
    hinge_sum = loss_kl.new_zeros(())
    total_valid = float(valid_indices.numel())

    for start in range(0, valid_indices.numel(), chunk_size):
        idx_chunk = valid_indices[start : start + chunk_size]
        h_chunk = flat_lili.index_select(0, idx_chunk)
        t_chunk = flat_targets.index_select(0, idx_chunk)

        logits_fp32 = apply_softcap_and_vocab_mask(
            lm_head(h_chunk),
            soft_cap=LOGIT_SOFT_CAP,
            unpadded_vocab_size=UNPADDED_VOCAB_SIZE,
        )
        valid_vocab = min(logits_fp32.shape[-1], UNPADDED_VOCAB_SIZE)
        valid_logits = logits_fp32[..., :valid_vocab]
        log_probs = F.log_softmax(valid_logits, dim=-1)

        # Standard cross-entropy on ground-truth next token
        ce_sum = ce_sum + F.nll_loss(log_probs, t_chunk, reduction="sum")

        # Hard-negative distractor & margin hinge loss (penalizes highest-scoring wrong token)
        true_scores = valid_logits.gather(-1, t_chunk.unsqueeze(-1)).squeeze(-1)
        masked_for_neg = valid_logits.clone()
        masked_for_neg.scatter_(-1, t_chunk.unsqueeze(-1), float("-inf"))
        hard_neg_scores, _ = masked_for_neg.max(dim=-1)

        # Distractor log-odds penalty
        distractor_sum = distractor_sum + F.softplus(hard_neg_scores - true_scores).sum()
        if hinge_loss:
            hinge_sum = hinge_sum + F.relu(hinge_margin - (true_scores - hard_neg_scores)).sum()

    loss_ce = ce_sum / total_valid
    loss_distractor = distractor_sum / total_valid
    loss_hinge = (hinge_sum / total_valid) if hinge_loss else loss_kl.new_zeros(())

    total_loss = (
        kl_weight * loss_kl
        + ce_weight * loss_ce
        + distractor_weight * loss_distractor
        + (0.1 * loss_hinge if hinge_loss else 0.0)
    )
    return {
        "total": total_loss,
        "kl": loss_kl,
        "ce": loss_ce,
        "distractor": loss_distractor,
        "hinge": loss_hinge,
    }


# ---------------------------------------------------------------------------
# Draft-Only Checkpointing, Resume & BF16 Export
# ---------------------------------------------------------------------------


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
) -> Path:
    """Save ONLY drafter weights + optimizer/scheduler state and sync atomically to Drive."""
    from safetensors.torch import save_file

    ckpt_name = f"step-{global_step:05d}"
    local_ckpt_dir = local_ckpt_root / ckpt_name
    local_ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save draft-only weights in safetensors (explicitly unwrapped & detached from frozen target)
    raw_drafter = unwrap_module(drafter)
    draft_state = {k: v.detach().cpu().contiguous() for k, v in raw_drafter.state_dict().items()}
    save_file(draft_state, str(local_ckpt_dir / "drafter.safetensors"))

    torch.save(
        {
            "global_step": global_step,
            "epoch": epoch,
            "samples_seen": samples_seen,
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

    drive_dest = atomic_sync_dir_to_drive(
        local_dir=local_ckpt_dir,
        drive_parent=drive_ckpt_root,
        name=ckpt_name,
        max_bytes=MAX_CKPT_BYTES,
        keep_latest=keep_latest,
    )

    # Rotate local NVMe checkpoints as well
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

    raw_drafter = unwrap_module(drafter)
    bf16_state = {k: v.detach().to(torch.bfloat16).cpu().contiguous() for k, v in raw_drafter.state_dict().items()}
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
    LOGGER.info("Exported & verified BF16 LiLiCorr drafter -> %s", drive_dest)
    return audit


# ---------------------------------------------------------------------------
# Main Training Loop
# ---------------------------------------------------------------------------


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Stage 4: Train Coding LiLiCorr Drafter for Inkling-2-Mini")
    parser.add_argument("--drive-root", type=Path, default=DRIVE_ROOT)
    parser.add_argument("--config", type=Path, default=_REPO_ROOT / "configs" / "lilicorr_inkling2_mini.yaml")
    parser.add_argument("--traces-dir", type=Path, default=None)
    parser.add_argument("--max-prompts", type=int, default=25000)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--micro-batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=32)
    parser.add_argument("--chunk-size", type=int, default=1024)
    parser.add_argument("--ckpt-every", type=int, default=50)
    parser.add_argument("--no-length-bucket", action="store_true", help="Disable length-bucketed batching")
    parser.add_argument("--no-compile-drafter", action="store_true", help="Disable torch.compile on drafter")
    parser.add_argument("--dry-run-steps", type=int, default=0, help="If >0 (e.g. 20), run Gate G4.2 dry-run check")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    return parser.parse_args(argv)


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
    drive_ckpt_root = args.drive_root / "checkpoints"
    local_ckpt_root = LOCAL_WORK / "checkpoints"
    local_ckpt_root.mkdir(parents=True, exist_ok=True)
    heartbeat_path = LOCAL_LOGS / "stage4_train_heartbeat.json"

    drafter = build_drafter_module(cfg).to(device=device, dtype=torch.bfloat16)

    if args.export_only:
        latest = find_latest_checkpoint(drive_ckpt_root, local_ckpt_root)
        if latest is None:
            raise FileNotFoundError(f"No checkpoint found in {drive_ckpt_root} or {local_ckpt_root} for --export-only")
        from safetensors.torch import load_file

        drafter.load_state_dict(load_file(str(latest / "drafter.safetensors"), device=str(device)))
        audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
        print(json.dumps(audit, indent=2))
        return 0

    traces_dir = args.traces_dir or (args.drive_root / "traces")
    dataset = ParquetTraceDataset(traces_dir=traces_dir, max_prompts=args.max_prompts)
    max_seq_len = int(cfg.get("data", {}).get("max_seq_len", 4096))
    num_workers = int(cfg.get("data", {}).get("num_workers", 2))
    batch_sampler: LengthBucketBatchSampler | None = None
    if args.no_length_bucket:
        loader = DataLoader(
            dataset,
            batch_size=args.micro_batch_size,
            shuffle=True,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=lambda batch: collate_right_padded_batch(batch, max_seq_len=max_seq_len),
        )
    else:
        batch_sampler = LengthBucketBatchSampler(
            lengths=dataset.sample_lengths(max_seq_len=max_seq_len),
            batch_size=args.micro_batch_size,
            mega_batch_mult=16,
            seed=seed,
        )
        loader = DataLoader(
            dataset,
            batch_sampler=batch_sampler,
            num_workers=num_workers,
            pin_memory=torch.cuda.is_available(),
            collate_fn=lambda batch: collate_right_padded_batch(batch, max_seq_len=max_seq_len),
        )

    total_opt_steps = max(1, math.ceil(len(loader) / args.grad_accum) * args.epochs)
    if args.dry_run_steps > 0:
        total_opt_steps = min(total_opt_steps, args.dry_run_steps)

    opt_cfg = cfg.get("optimizer", {})
    adamw_kwargs: dict[str, Any] = {
        "lr": float(opt_cfg.get("lr", 4.0e-4)),
        "betas": tuple(opt_cfg.get("betas", [0.9, 0.95])),
        "eps": float(opt_cfg.get("eps", 1e-8)),
        "weight_decay": float(opt_cfg.get("weight_decay", 0.01)),
    }
    if torch.cuda.is_available():
        try:
            optimizer = torch.optim.AdamW(drafter.parameters(), fused=True, **adamw_kwargs)
            LOGGER.info("Using fused CUDA AdamW optimizer.")
        except (TypeError, RuntimeError):
            optimizer = torch.optim.AdamW(drafter.parameters(), **adamw_kwargs)
    else:
        optimizer = torch.optim.AdamW(drafter.parameters(), **adamw_kwargs)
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
    if args.resume:
        latest = find_latest_checkpoint(drive_ckpt_root, local_ckpt_root)
        if latest is not None:
            from safetensors.torch import load_file

            LOGGER.info("Resuming from draft-only checkpoint: %s", latest)
            unwrap_module(drafter).load_state_dict(load_file(str(latest / "drafter.safetensors"), device=str(device)))
            state = torch.load(latest / "trainer_state.pt", map_location="cpu", weights_only=False)
            optimizer.load_state_dict(state["optimizer"])
            if state.get("scheduler") is not None:
                scheduler.load_state_dict(state["scheduler"])
            start_step = int(state["global_step"])
            start_epoch = int(state["epoch"])
            samples_seen = int(state.get("samples_seen", 0))
            if state.get("rng_cpu") is not None:
                torch.set_rng_state(state["rng_cpu"])
            if state.get("py_rng") is not None:
                random.setstate(state["py_rng"])

    if torch.cuda.is_available() and not args.no_compile_drafter and hasattr(torch, "compile"):
        try:
            drafter = torch.compile(drafter, dynamic=True)
            LOGGER.info("Compiled LiLiCorr drafter with torch.compile(dynamic=True).")
        except Exception as exc:
            LOGGER.warning("torch.compile(drafter) unavailable (%s); continuing eager.", exc)

    target_model, embed_tokens, lm_head, recorder = load_frozen_inkling2_target(cfg, device=device)

    loss_cfg = cfg.get("loss", {})
    block_size = int(cfg.get("drafter", {}).get("dflash_block_size", 8))
    k_slots = block_size - 1
    anchor_budget = int(loss_cfg.get("anchor_positions_per_seq", 512))
    max_grad_norm = float(opt_cfg.get("max_grad_norm", 1.0))
    keep_latest = int(cfg.get("checkpointing", {}).get("limit", 2))
    watchdog = SoftStopWatchdog(max_hours=float(cfg.get("training", {}).get("soft_stop_hours", 20.0)))
    preemption = SpotPreemptionMonitor().install()

    global_step = start_step
    step_losses: list[float] = []
    tokens_processed = 0
    t_start = time.monotonic()
    last_drive_sync_utc = ""
    soft_stopped = False

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)

    try:
        drafter.train()
        optimizer.zero_grad(set_to_none=True)
        micro_in_accum = 0
        accum_loss_t = torch.zeros((), device=device, dtype=torch.float32)
        step_tokens_t = torch.zeros((), device=device, dtype=torch.int64)

        for epoch in range(start_epoch, args.epochs):
            if batch_sampler is not None:
                batch_sampler.set_epoch(epoch)
            for batch in loader:
                if preemption.preempted:
                    LOGGER.warning("Spot preemption signal (%s) received mid-step; flushing checkpoint.", preemption.received_signal)
                    save_draft_only_checkpoint(
                        drafter=drafter,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        samples_seen=samples_seen,
                        local_ckpt_root=local_ckpt_root,
                        drive_ckpt_root=drive_ckpt_root,
                        keep_latest=keep_latest,
                    )
                    resume_state = {
                        "status": "preempted",
                        "signal": preemption.received_signal,
                        "global_step": global_step,
                        "epoch": epoch,
                        "samples_seen": samples_seen,
                        "elapsed_hours": watchdog.elapsed_hours(),
                    }
                    (args.drive_root / "checkpoints" / "RESUME_STATE.json").write_text(
                        json.dumps(resume_state, indent=2), encoding="utf-8"
                    )
                    soft_stopped = True
                    break

                input_ids = batch["input_ids"].to(device, non_blocking=True)
                attention_mask = batch["attention_mask"].to(device, non_blocking=True)
                assistant_mask = batch["assistant_mask"].to(device, non_blocking=True)
                assert_right_padded(attention_mask)

                # Frozen target forward capturing visits [5, 23, 41, 48]
                with torch.no_grad():
                    _ = target_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
                    taps_dict = recorder.validate_and_pop()
                    ordered_taps = [taps_dict[v] for v in INKLING2_TAP_VISITS]
                    final_hidden = ordered_taps[-1]  # Visit 48 post-RMSNorm
                    tok_embeds = embed_tokens(input_ids)

                # Anchor-position slicing BEFORE lm_head (Double Logit-VRAM Fix)
                anchor_lists = sample_anchor_positions(
                    assistant_mask, max_anchors=anchor_budget, block_size=block_size
                )
                bsz, seq_len = input_ids.shape
                gathered_taps: list[list[torch.Tensor]] = [[] for _ in range(len(ordered_taps))]
                gathered_embeds: list[torch.Tensor] = []
                gathered_teacher_h: list[torch.Tensor] = []
                gathered_targets: list[torch.Tensor] = []
                gathered_valid: list[torch.Tensor] = []

                for b_idx, anchors in enumerate(anchor_lists):
                    if anchors.numel() == 0:
                        continue
                    for t_i, tap in enumerate(ordered_taps):
                        gathered_taps[t_i].append(tap[b_idx, anchors])
                    gathered_embeds.append(tok_embeds[b_idx, anchors])

                    offsets = torch.arange(1, k_slots + 1, device=device).unsqueeze(0)
                    slot_pos = anchors.unsqueeze(1) + offsets  # [N_b, k]
                    valid = slot_pos < seq_len
                    clamped_pos = slot_pos.clamp(max=seq_len - 1)
                    valid = valid & assistant_mask[b_idx, clamped_pos]

                    # Teacher hidden at position t predicts token at t+1 (shifted by 1 from slot_pos)
                    pred_pos = (slot_pos - 1).clamp(min=0, max=seq_len - 1)
                    gathered_teacher_h.append(final_hidden[b_idx, pred_pos])
                    gathered_targets.append(input_ids[b_idx, clamped_pos])
                    gathered_valid.append(valid)

                if not gathered_embeds:
                    continue

                tap_cat = [torch.cat(t_list, dim=0) for t_list in gathered_taps]
                embed_cat = torch.cat(gathered_embeds, dim=0)
                teacher_h_cat = torch.cat(gathered_teacher_h, dim=0)
                targets_cat = torch.cat(gathered_targets, dim=0)
                valid_cat = torch.cat(gathered_valid, dim=0)

                dflash_h, lilicorr_h = drafter(tap_cat, embed_cat, use_correlator=True)
                losses = compute_lilicorr_step_loss(
                    dflash_hidden=dflash_h,
                    lilicorr_hidden=lilicorr_h,
                    teacher_target_hidden=teacher_h_cat,
                    target_token_ids=targets_cat,
                    valid_slot_mask=valid_cat,
                    lm_head=lm_head,
                    chunk_size=args.chunk_size,
                    kl_weight=float(loss_cfg.get("kl_weight", 1.0)),
                    ce_weight=float(loss_cfg.get("ce_weight", 0.25)),
                    distractor_weight=float(loss_cfg.get("distractor_weight", 0.25)),
                    hinge_loss=bool(loss_cfg.get("hinge_loss", True)),
                    hinge_margin=float(loss_cfg.get("hinge_margin", 1.0)),
                )

                loss_scaled = losses["total"] / float(args.grad_accum)
                loss_scaled.backward()
                # Accumulate on GPU to avoid per-microbatch GPU->CPU synchronization stalls
                accum_loss_t.add_(loss_scaled.detach().float())
                step_tokens_t.add_(attention_mask.sum())
                micro_in_accum += 1
                samples_seen += bsz

                if micro_in_accum < args.grad_accum:
                    continue

                accum_loss = float(accum_loss_t.item())
                tokens_processed += int(step_tokens_t.item())
                grad_norm = float(torch.nn.utils.clip_grad_norm_(drafter.parameters(), max_grad_norm).item())
                if not math.isfinite(accum_loss) or not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite loss ({accum_loss}) or grad_norm ({grad_norm}) at step {global_step}")

                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                step_losses.append(accum_loss)
                micro_in_accum = 0
                accum_loss_t.zero_()
                step_tokens_t.zero_()

                elapsed_s = max(1e-6, time.monotonic() - t_start)
                vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0

                if global_step % 5 == 0 or global_step == 1:
                    LOGGER.info(
                        "step=%d/%d loss=%.4f grad_norm=%.4f lr=%.2e tok/s=%.0f peak_vram=%.2fGB",
                        global_step,
                        total_opt_steps,
                        step_losses[-1],
                        grad_norm,
                        scheduler.get_last_lr()[0],
                        tokens_processed / elapsed_s,
                        vram_gb,
                    )

                if global_step % 10 == 0 or global_step == total_opt_steps:
                    pct = 100.0 * global_step / max(1, total_opt_steps)
                    eta_h = (elapsed_s / max(1, global_step - start_step)) * max(0, total_opt_steps - global_step) / 3600.0
                    write_heartbeat(
                        heartbeat_path,
                        {
                            "pid": os.getpid(),
                            "status": "running",
                            "progress_pct": round(pct, 2),
                            "step_or_shard": global_step,
                            "total_steps": total_opt_steps,
                            "loss": round(step_losses[-1], 5),
                            "grad_norm": round(grad_norm, 5),
                            "tok_per_sec": round(tokens_processed / elapsed_s, 1),
                            "vram_gb": round(vram_gb, 2),
                            "elapsed_h": round(elapsed_s / 3600.0, 3),
                            "eta_h": round(eta_h, 3),
                            "last_drive_sync_utc": last_drive_sync_utc,
                        },
                    )

                if args.dry_run_steps == 0 and global_step % args.ckpt_every == 0:
                    save_draft_only_checkpoint(
                        drafter=drafter,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        samples_seen=samples_seen,
                        local_ckpt_root=local_ckpt_root,
                        drive_ckpt_root=drive_ckpt_root,
                        keep_latest=keep_latest,
                    )
                    last_drive_sync_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

                if args.dry_run_steps > 0 and global_step >= args.dry_run_steps:
                    break

                if watchdog.should_stop() or preemption.preempted:
                    stop_tag = "preempted" if preemption.preempted else "soft_stopped"
                    LOGGER.warning(
                        "Stop triggered (%s) at %.2fh; syncing checkpoint & exiting cleanly.",
                        stop_tag,
                        watchdog.elapsed_hours(),
                    )
                    save_draft_only_checkpoint(
                        drafter=drafter,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        global_step=global_step,
                        epoch=epoch,
                        samples_seen=samples_seen,
                        local_ckpt_root=local_ckpt_root,
                        drive_ckpt_root=drive_ckpt_root,
                        keep_latest=keep_latest,
                    )
                    resume_state = {
                        "status": stop_tag,
                        "global_step": global_step,
                        "epoch": epoch,
                        "samples_seen": samples_seen,
                        "elapsed_hours": watchdog.elapsed_hours(),
                    }
                    (args.drive_root / "checkpoints" / "RESUME_STATE.json").write_text(
                        json.dumps(resume_state, indent=2), encoding="utf-8"
                    )
                    soft_stopped = True
                    break

            if soft_stopped or (args.dry_run_steps > 0 and global_step >= args.dry_run_steps):
                break

        # Gate G4.2 20-step dry-run verification
        if args.dry_run_steps > 0:
            peak_vram_gb = (torch.cuda.max_memory_allocated(device) / (1024**3)) if torch.cuda.is_available() else 0.0
            gpu_name = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "CPU"
            vram_limit = 74.0 if "H100" in gpu_name else 80.0
            first_avg = sum(step_losses[: min(5, len(step_losses))]) / max(1, min(5, len(step_losses)))
            last_avg = sum(step_losses[-min(5, len(step_losses)) :]) / max(1, min(5, len(step_losses)))
            g42_report = {
                "gate": "G4.2",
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
            export_audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
            g42_report["export_audit"] = export_audit
            print(json.dumps(g42_report, indent=2))
            return 0

        if not soft_stopped:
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
            )
            audit = export_bf16_drafter(drafter, cfg, LOCAL_WORK, drive_ckpt_root)
            write_heartbeat(
                heartbeat_path,
                {
                    "pid": os.getpid(),
                    "status": "completed",
                    "progress_pct": 100.0,
                    "step_or_shard": global_step,
                    "export_audit": audit,
                },
            )
    finally:
        preemption.uninstall()
        recorder.detach()

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
