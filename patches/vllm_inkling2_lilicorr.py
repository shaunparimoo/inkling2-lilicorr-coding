# SPDX-License-Identifier: Apache-2.0
"""vLLM 0.34.1+ LiLiCorr Speculative Decoding Integration for thinkingmachines/Inkling-2-Mini.

Implements exact serving-side parity with NVIDIA ModelOpt's ``LiLiCorrModule`` /
``LiLiCorrHead`` (``modelopt/torch/speculative/plugins/modeling_lilicorr.py``) and
``HFLiLiCorrModel`` greedy left-to-right path commitment, integrated into vLLM's
``DFlashSpeculator`` + ``DFlashCudaGraphManager`` so Run C runs under the exact
same ``FULL_AND_PIECEWISE`` CUDA graph mode as Run A (AR) and Run B (DSpark).

Key invariants enforced:
1. Native Inkling-2-Mini looped hidden-state tap extraction at visits ``[5, 23, 41, 48]``
   via ``Inkling2LoopForConditionalGeneration.set_aux_hidden_state_layers``.
2. Strict FP32 soft-cap-before-mask (``30.0 * tanh(x / 30.0)`` then mask ``>= 200058``
   to ``-inf``) on frozen target ``lm_head`` outputs so padded token IDs are never proposed.
3. Exact 2-layer bidirectional candidate-lattice reranker (``LiLiCorrHead``) with
   L2-normalized cosine start/pair factors scaled by fixed ``logit_scale`` (8.0).
4. Supports arbitrary ``num_speculative_tokens`` k in ``{3, 5, 7}`` within ``block_size=8``
   and both greedy (``T=0.0``) and probabilistic (``T=1.0``) lossless verification.
5. Core PyTorch modules (``LiLiCorrHead``, ``StandaloneInkling2LiLiCorrDraft``,
   ``rerank_draft_tokens``) have zero vLLM import requirement so Gate G5.1
   ``src/offline_verify.py`` and CPU unit tests can verify exact numerical parity.
"""

from __future__ import annotations

import json
import math
import os
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

# ---------------------------------------------------------------------------
# Inkling-2-Mini & LiLiCorr Constants
# ---------------------------------------------------------------------------

INKLING2_HIDDEN_SIZE = 2304
INKLING2_VOCAB_SIZE = 201024
INKLING2_UNPADDED_VOCAB_SIZE = 200058
INKLING2_LOGIT_SOFT_CAP = 30.0
INKLING2_TAP_VISITS = (5, 23, 41, 48)
INKLING2_MASK_TOKEN_ID = 200007
INKLING2_BLOCK_SIZE = 8

# Per-candidate input features in exact ModelOpt order:
#   [log_probs, probs, logprob_gap, rank_frac, is_top1]
_NUM_CANDIDATE_FEATURES = 5


# ---------------------------------------------------------------------------
# Strict FP32 Soft-Cap-Before-Mask Numerics Contract
# ---------------------------------------------------------------------------


def apply_softcap_and_vocab_mask(
    logits: torch.Tensor,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Apply Inkling-2-Mini's mandatory FP32 soft-cap-before-mask contract.

    1. Cast to FP32.
    2. Apply ``soft_cap * tanh(x / soft_cap)``.
    3. Mask padded indices ``[..., unpadded_vocab_size:]`` to ``-inf`` *after*
       soft-capping (avoiding ``30 * tanh(-inf) = -30`` probability leakage).
    """
    x = logits.float()
    if soft_cap is not None and soft_cap > 0.0:
        x = soft_cap * torch.tanh(x / soft_cap)
    vocab_dim = x.shape[-1]
    if unpadded_vocab_size < vocab_dim:
        pad_mask = torch.arange(vocab_dim, device=x.device) >= unpadded_vocab_size
        x = x.masked_fill(pad_mask, float("-inf"))
    return x


# ---------------------------------------------------------------------------
# Pure PyTorch RMSNorm & Exact ModelOpt LiLiCorrHead / LiLiCorrLayer
# ---------------------------------------------------------------------------


class LiLiCorrRMSNorm(nn.Module):
    """Exact Qwen3RMSNorm math (FP32 variance, single ``weight`` parameter)."""

    def __init__(self, hidden_size: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.variance_epsilon = float(eps)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        x = hidden_states.to(torch.float32)
        variance = x.pow(2).mean(-1, keepdim=True)
        x = x * torch.rsqrt(variance + self.variance_epsilon)
        return self.weight * x.to(input_dtype)


class LiLiCorrLayer(nn.Module):
    """One bidirectional attention layer over the ``slots x topk`` candidate lattice.

    Matches ``modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrLayer``
    line-for-line, including exact submodule names (``attn_norm``, ``attn``,
    ``mlp_norm``, ``mlp``).
    """

    def __init__(
        self,
        hidden_size: int,
        num_heads: int,
        mlp_ratio: float,
        rms_norm_eps: float,
    ) -> None:
        super().__init__()
        if hidden_size % num_heads != 0:
            raise ValueError(
                f"LiLiCorr hidden_size={hidden_size} must be divisible by num_heads={num_heads}."
            )
        self.attn_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.attn = nn.MultiheadAttention(
            hidden_size, num_heads, batch_first=True, dropout=0.0
        )
        self.mlp_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_size, int(hidden_size * mlp_ratio)),
            nn.SiLU(),
            nn.Linear(int(hidden_size * mlp_ratio), hidden_size),
        )

    def forward(
        self, hidden_states: torch.Tensor, attention_bias: torch.Tensor
    ) -> torch.Tensor:
        attn_input = self.attn_norm(hidden_states)
        attn_output, _ = self.attn(
            attn_input,
            attn_input,
            attn_input,
            attn_mask=attention_bias,
            need_weights=False,
        )
        hidden_states = hidden_states + attn_output
        return hidden_states + self.mlp(self.mlp_norm(hidden_states))


class LiLiCorrHead(nn.Module):
    """Anchor-conditioned candidate-lattice chain scorer.

    Matches ``modelopt.torch.speculative.plugins.modeling_lilicorr.LiLiCorrHead``
    line-for-line in parameter names, tensor shapes, and forward math, while also
    allowing serving any ``1 <= n_slots <= block_size - 1`` (supporting
    ``num_speculative_tokens`` k in ``{3, 5, 7}`` from a ``block_size=8`` checkpoint)
    and running cleanly inside CUDA graphs (zero host syncs).
    """

    def __init__(
        self,
        *,
        model_hidden_size: int = INKLING2_HIDDEN_SIZE,
        hidden_size: int = 1024,
        num_layers: int = 2,
        num_heads: int = 8,
        mlp_ratio: float = 2.0,
        block_size: int = INKLING2_BLOCK_SIZE,
        candidate_topk: int = 8,
        factor_dim: int = 1024,
        rms_norm_eps: float = 1e-6,
        vector_eps: float = 1.0e-4,
        logit_scale: float = 8.0,
    ) -> None:
        super().__init__()
        if block_size < 2:
            raise ValueError(f"LiLiCorr block_size must be >= 2, got {block_size}.")
        if candidate_topk < 1:
            raise ValueError(
                f"LiLiCorr candidate_topk must be >= 1, got {candidate_topk}."
            )
        if num_layers <= 0:
            raise ValueError(f"LiLiCorr num_layers must be positive, got {num_layers}.")
        if factor_dim <= 0:
            raise ValueError(f"LiLiCorr factor_dim must be positive, got {factor_dim}.")
        if not 0.0 < vector_eps < 0.5:
            raise ValueError(
                f"LiLiCorr vector_eps must be in (0, 0.5), got {vector_eps}."
            )
        if logit_scale <= 0.0:
            raise ValueError(
                f"LiLiCorr logit_scale must be positive, got {logit_scale}."
            )

        self.model_hidden_size = int(model_hidden_size)
        self.block_size = int(block_size)
        self.num_candidate_slots = self.block_size - 1
        self.candidate_topk = int(candidate_topk)
        self.hidden_size = int(hidden_size)
        self.num_heads = int(num_heads)
        self.mlp_ratio = float(mlp_ratio)
        self.factor_dim = int(factor_dim)
        self.vector_eps = float(vector_eps)
        self.logit_scale = float(logit_scale)

        self.token_proj: nn.Module = (
            nn.Identity()
            if model_hidden_size == hidden_size
            else nn.Linear(model_hidden_size, hidden_size)
        )
        self.pass_hidden_proj = nn.Linear(model_hidden_size, hidden_size)
        self.feature_mlp = nn.Sequential(
            nn.LayerNorm(_NUM_CANDIDATE_FEATURES),
            nn.Linear(_NUM_CANDIDATE_FEATURES, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.slot_embedding = nn.Parameter(
            torch.zeros(1, 1, self.num_candidate_slots, 1, hidden_size)
        )
        self.rank_embedding = nn.Parameter(
            torch.zeros(1, 1, 1, self.candidate_topk, hidden_size)
        )
        self.relative_slot_bias = nn.Parameter(
            torch.zeros(num_heads, 2 * self.block_size - 1)
        )
        self.same_slot_bias = nn.Parameter(torch.zeros(num_heads))
        self.context_proj = nn.Linear(model_hidden_size, hidden_size)

        self.layers = nn.ModuleList(
            [
                LiLiCorrLayer(
                    hidden_size=hidden_size,
                    num_heads=num_heads,
                    mlp_ratio=mlp_ratio,
                    rms_norm_eps=rms_norm_eps,
                )
                for _ in range(num_layers)
            ]
        )
        self.output_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
        self.anchor_norm = LiLiCorrRMSNorm(hidden_size, eps=rms_norm_eps)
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
        """Scale cosine factors in ``[-1, 1]`` by fixed ``logit_scale`` in FP32."""
        return (
            self.logit_scale * start_scores.float(),
            self.logit_scale * pair_scores.float(),
        )

    def _attention_bias(
        self,
        batch_blocks: int,
        *,
        device: torch.device,
        dtype: torch.dtype,
        n_slots: int,
        topk: int,
    ) -> torch.Tensor:
        slot_ids = torch.arange(n_slots, device=device, dtype=torch.long).repeat_interleave(
            topk
        )
        rel = (slot_ids.view(-1, 1) - slot_ids.view(1, -1)).clamp(
            min=-(self.block_size - 1), max=self.block_size - 1
        )
        bias = self.relative_slot_bias[:, rel + self.block_size - 1]
        same_slot = slot_ids.view(-1, 1) == slot_ids.view(1, -1)
        bias = bias + same_slot.unsqueeze(0).to(dtype=bias.dtype) * self.same_slot_bias.view(
            -1, 1, 1
        )
        bias = bias.to(device=device, dtype=dtype)
        return (
            bias.unsqueeze(0)
            .expand(batch_blocks, -1, -1, -1)
            .reshape(batch_blocks * self.num_heads, bias.shape[-2], bias.shape[-1])
        )

    def _project_anchor(
        self,
        *,
        anchor_hidden: torch.Tensor,
        anchor_valid: torch.Tensor | None,
        bsz: int,
        n_blocks: int,
    ) -> torch.Tensor:
        expected = (bsz, n_blocks, 1)
        if tuple(anchor_hidden.shape[:3]) != expected:
            raise ValueError(
                f"anchor_hidden must be {expected} + [dim], got {tuple(anchor_hidden.shape)}."
            )
        anchor_state = self.context_proj(
            anchor_hidden.reshape(bsz * n_blocks, anchor_hidden.shape[-1])
        )
        if anchor_valid is not None:
            valid = anchor_valid.reshape(bsz * n_blocks).to(
                device=anchor_state.device, dtype=anchor_state.dtype
            )
            anchor_state = anchor_state * valid.unsqueeze(-1)
        return anchor_state

    def forward(
        self,
        *,
        candidate_token_ids: torch.Tensor,
        candidate_log_probs: torch.Tensor,
        pass_hidden: torch.Tensor,
        embed_tokens: nn.Module,
        anchor_hidden: torch.Tensor,
        anchor_valid: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Score the candidate lattice, returning ``(start_scores, pair_scores)``."""
        if candidate_token_ids.ndim != 4:
            raise ValueError(
                "candidate_token_ids must be [batch, blocks, slots, k], got "
                f"{tuple(candidate_token_ids.shape)}."
            )
        bsz, n_blocks, n_slots, topk = candidate_token_ids.shape
        if not (1 <= n_slots <= self.num_candidate_slots) or not (
            1 <= topk <= self.candidate_topk
        ):
            raise ValueError(
                f"lattice slots={n_slots}, k={topk} incompatible with "
                f"max_slots={self.num_candidate_slots}, trained_k={self.candidate_topk}."
            )
        if candidate_log_probs.shape != candidate_token_ids.shape:
            raise ValueError(
                f"candidate_log_probs {tuple(candidate_log_probs.shape)} != "
                f"candidate_token_ids {tuple(candidate_token_ids.shape)}."
            )
        if pass_hidden.shape[:3] != (bsz, n_blocks, n_slots):
            raise ValueError(
                f"pass_hidden must be [batch, blocks, slots, dim], got {tuple(pass_hidden.shape)}."
            )

        token_states = self.token_proj(embed_tokens(candidate_token_ids).detach())
        pass_states = self.pass_hidden_proj(pass_hidden).unsqueeze(-2)

        log_probs = candidate_log_probs.float()
        probs = log_probs.exp()
        logprob_gap = log_probs - log_probs.max(dim=-1, keepdim=True).values
        if topk == 1:
            rank_frac = torch.zeros_like(log_probs)
        else:
            rank_frac = (
                torch.arange(topk, device=log_probs.device, dtype=log_probs.dtype).view(
                    1, 1, 1, topk
                )
                / float(topk - 1)
            ).expand_as(log_probs)
        is_top1 = torch.zeros_like(log_probs)
        is_top1[..., 0] = 1.0
        features = torch.stack(
            [log_probs, probs, logprob_gap, rank_frac, is_top1], dim=-1
        )

        hidden_states = token_states + pass_states
        hidden_states = hidden_states + self.feature_mlp(
            features.to(dtype=token_states.dtype)
        )
        hidden_states = hidden_states + self.slot_embedding[:, :, :n_slots, :, :].to(
            device=token_states.device, dtype=token_states.dtype
        )
        hidden_states = hidden_states + self.rank_embedding[:, :, :, :topk, :].to(
            device=token_states.device, dtype=token_states.dtype
        )
        hidden_states = hidden_states.reshape(
            bsz * n_blocks, n_slots * topk, token_states.shape[-1]
        )

        anchor_state = self._project_anchor(
            anchor_hidden=anchor_hidden,
            anchor_valid=anchor_valid,
            bsz=bsz,
            n_blocks=n_blocks,
        )
        attention_bias = self._attention_bias(
            bsz * n_blocks,
            device=hidden_states.device,
            dtype=hidden_states.dtype,
            n_slots=n_slots,
            topk=topk,
        )
        for layer in self.layers:
            hidden_states = layer(hidden_states, attention_bias=attention_bias)
        hidden_states = self.output_norm(hidden_states).reshape(
            bsz, n_blocks, n_slots, topk, -1
        )
        anchor_state = self.anchor_norm(anchor_state).reshape(bsz, n_blocks, -1)

        anchor_for_candidate = anchor_state[:, :, None, None, :].expand_as(hidden_states)
        factor_hidden = F.silu(
            self.factor_input_proj(
                torch.cat(
                    [
                        hidden_states,
                        anchor_for_candidate,
                        hidden_states * anchor_for_candidate,
                    ],
                    dim=-1,
                )
            )
        )
        out_vec = F.normalize(
            self.out_head(factor_hidden), dim=-1, eps=self.vector_eps
        )
        in_vec = F.normalize(
            self.in_head(factor_hidden), dim=-1, eps=self.vector_eps
        )
        anchor_out = F.normalize(
            self.anchor_out_head(anchor_state), dim=-1, eps=self.vector_eps
        )

        start_scores = (anchor_out[:, :, None, :] * in_vec[:, :, 0, :, :]).sum(dim=-1)
        pair_scores = (
            out_vec[:, :, :-1, :, None, :] * in_vec[:, :, 1:, None, :, :]
        ).sum(dim=-1)
        return start_scores, pair_scores


# ---------------------------------------------------------------------------
# Exact Greedy & Probabilistic Left-to-Right Path Commitment
# ---------------------------------------------------------------------------


def greedy_commit_lattice_path(
    *,
    log_start: torch.Tensor,
    log_pair: torch.Tensor,
    candidate_ids: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Exact ModelOpt greedy left-to-right lattice decode.

    Matches ``HFLiLiCorrModel._lattice_metrics`` (``modelopt_hf_lilicorr.py``
    lines 551-560) line-for-line.

    Args:
        log_start: ``[B, K]`` FP32 log-potentials for slot 0.
        log_pair: ``[B, slots - 1, K, K]`` FP32 transition log-potentials.
        candidate_ids: ``[B, slots, K]`` LongTensor of candidate token IDs.

    Returns:
        ``(selected_ids [B, slots], selected_indices [B, slots], node_potentials [B, slots, K])``.
    """
    _, n_slots, topk = candidate_ids.shape
    current = log_start.argmax(dim=-1)  # [B]
    selected = [current]
    node_potentials = [log_start]
    for slot in range(1, n_slots):
        transition = torch.gather(
            log_pair[:, slot - 1, :, :],
            1,
            current.view(-1, 1, 1).expand(-1, 1, topk),
        ).squeeze(1)
        node_potentials.append(transition)
        current = transition.argmax(dim=-1)
        selected.append(current)
    selected_indices = torch.stack(selected, dim=-1)  # [B, slots]
    selected_ids = torch.gather(
        candidate_ids, 2, selected_indices.unsqueeze(-1)
    ).squeeze(-1)
    return selected_ids, selected_indices, torch.stack(node_potentials, dim=1)


def rerank_draft_tokens(
    *,
    lilicorr_head: LiLiCorrHead,
    draft_logits: torch.Tensor,
    pass_hidden: torch.Tensor,
    anchor_hidden: torch.Tensor,
    embed_tokens: nn.Module,
    soft_cap: float = INKLING2_LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
    topk: int | None = None,
    anchor_valid: torch.Tensor | None = None,
    temperature: float | torch.Tensor = 0.0,
    generator: torch.Generator | None = None,
) -> dict[str, torch.Tensor]:
    """End-to-end LiLiCorr candidate extraction, lattice scoring, and path commitment.

    CUDA-graph safe when ``temperature`` is a float (or tensor) with greedy decode,
    and supports both ``T=0.0`` (exact greedy left-to-right) and ``T>0.0``
    (stochastic sequential sampling over conditional lattice log-potentials,
    returning exact conditional draft logits for lossless Leviathan et al.
    rejection sampling).

    Args:
        lilicorr_head: Trained ``LiLiCorrHead`` module.
        draft_logits: Raw or pre-capped logits ``[B, slots, V]`` from target ``lm_head``.
        pass_hidden: Draft backbone hidden states ``[B, slots, H]``.
        anchor_hidden: Projected target anchor hidden state ``[B, H]`` or ``[B, 1, H]``.
        embed_tokens: Frozen target embedding table.
        soft_cap: Inkling-2-Mini logit soft-cap (``30.0``).
        unpadded_vocab_size: Unpadded vocab boundary (``200058``).
        topk: Candidate lattice width (defaults to ``lilicorr_head.candidate_topk``).
        anchor_valid: Optional ``[B, 1, 1]`` validity mask.
        temperature: ``0.0`` for greedy, ``> 0.0`` for stochastic sampling.
        generator: Optional ``torch.Generator`` for reproducible offline sampling.
    """
    bsz, n_slots, _ = draft_logits.shape
    k_cand = int(topk or lilicorr_head.candidate_topk)

    capped_logits = apply_softcap_and_vocab_mask(
        draft_logits,
        soft_cap=soft_cap,
        unpadded_vocab_size=unpadded_vocab_size,
    )
    valid_vocab = min(capped_logits.shape[-1], unpadded_vocab_size)
    valid_logits = capped_logits[..., :valid_vocab]

    candidate_logits, candidate_ids = torch.topk(valid_logits, k=k_cand, dim=-1)
    log_denom = torch.logsumexp(valid_logits, dim=-1, keepdim=True)
    candidate_log_probs = candidate_logits - log_denom

    if anchor_hidden.ndim == 2:
        anchor_4d = anchor_hidden[:, None, None, :]
    elif anchor_hidden.ndim == 3:
        anchor_4d = anchor_hidden[:, None, :, :]
    else:
        anchor_4d = anchor_hidden

    start_scores, pair_scores = lilicorr_head(
        candidate_token_ids=candidate_ids.unsqueeze(1),
        candidate_log_probs=candidate_log_probs.unsqueeze(1),
        pass_hidden=pass_hidden.unsqueeze(1),
        embed_tokens=embed_tokens,
        anchor_hidden=anchor_4d,
        anchor_valid=anchor_valid,
    )
    log_start, log_pair = lilicorr_head.compose_log_factors(
        start_scores=start_scores, pair_scores=pair_scores
    )
    log_start_2d = log_start.reshape(bsz, k_cand)
    log_pair_4d = log_pair.reshape(bsz, max(n_slots - 1, 0), k_cand, k_cand)

    is_greedy = isinstance(temperature, (int, float)) and float(temperature) <= 0.0
    if is_greedy:
        selected_ids, selected_indices, node_potentials = greedy_commit_lattice_path(
            log_start=log_start_2d,
            log_pair=log_pair_4d,
            candidate_ids=candidate_ids,
        )
    else:
        temp_val = float(temperature) if isinstance(temperature, (int, float)) else 1.0
        selected_list: list[torch.Tensor] = []
        pot_list: list[torch.Tensor] = []
        node = log_start_2d
        for slot in range(n_slots):
            if slot > 0:
                prev = selected_list[-1]
                node = torch.gather(
                    log_pair_4d[:, slot - 1, :, :],
                    1,
                    prev.view(-1, 1, 1).expand(-1, 1, k_cand),
                ).squeeze(1)
            pot_list.append(node)
            probs = F.softmax(node / max(temp_val, 1e-6), dim=-1)
            picked = torch.multinomial(probs, num_samples=1, generator=generator).squeeze(-1)
            selected_list.append(picked)
        selected_indices = torch.stack(selected_list, dim=-1)
        selected_ids = torch.gather(
            candidate_ids, 2, selected_indices.unsqueeze(-1)
        ).squeeze(-1)
        node_potentials = torch.stack(pot_list, dim=1)

    return {
        "draft_tokens": selected_ids,
        "selected_indices": selected_indices,
        "candidate_ids": candidate_ids,
        "candidate_log_probs": candidate_log_probs,
        "log_start": log_start_2d,
        "log_pair": log_pair_4d,
        "node_potentials": node_potentials,
        "capped_logits": capped_logits,
    }


def scatter_lattice_conditional_logits(
    *,
    candidate_ids: torch.Tensor,
    node_potentials: torch.Tensor,
    vocab_size: int = INKLING2_VOCAB_SIZE,
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Build dense ``[B, slots, V]`` FP32 conditional logits from lattice potentials.

    Non-candidate tokens and all padded tokens ``>= unpadded_vocab_size`` receive
    ``-inf`` so softmax / rejection sampling has exact support over the top-k lattice.
    """
    bsz, n_slots, _ = candidate_ids.shape
    out = torch.full(
        (bsz, n_slots, vocab_size),
        float("-inf"),
        dtype=torch.float32,
        device=candidate_ids.device,
    )
    out.scatter_(2, candidate_ids.long(), node_potentials.float())
    if unpadded_vocab_size < vocab_size:
        out[..., unpadded_vocab_size:] = float("-inf")
    return out


# ---------------------------------------------------------------------------
# Checkpoint Config Parsing (Supports Both ModelOpt & train_lilicorr.py Formats)
# ---------------------------------------------------------------------------


@dataclass
class Inkling2LiLiCorrSpec:
    """Normalized draft architecture spec parsed from exported ``config.json``."""

    hidden_size: int = INKLING2_HIDDEN_SIZE
    num_hidden_layers: int = 5
    num_attention_heads: int = 18
    num_key_value_heads: int = 6
    head_dim: int = 128
    intermediate_size: int = 6144
    rms_norm_eps: float = 1e-6
    rope_theta: float = 1_000_000.0
    max_position_embeddings: int = 131072
    vocab_size: int = INKLING2_VOCAB_SIZE
    unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE
    final_logit_softcapping: float = INKLING2_LOGIT_SOFT_CAP
    target_layer_ids: tuple[int, ...] = INKLING2_TAP_VISITS
    dflash_block_size: int = INKLING2_BLOCK_SIZE
    dflash_mask_token_id: int = INKLING2_MASK_TOKEN_ID
    lilicorr_candidate_topk: int = 8
    lilicorr_hidden_size: int = 1024
    lilicorr_factor_dim: int = 1024
    lilicorr_num_layers: int = 2
    lilicorr_num_heads: int = 8
    lilicorr_mlp_ratio: float = 2.0
    lilicorr_logit_scale: float = 8.0
    lilicorr_vector_eps: float = 1.0e-4
    fc_bias: bool = False
    backbone_type: str = "dflash"
    local_layer_ids: tuple[int, ...] = ()
    sliding_window_size: int = 0
    extra: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_dict(cls, raw: Mapping[str, Any]) -> Inkling2LiLiCorrSpec:
        dflash_cfg = raw.get("dflash_config") or {}
        arch_cfg = raw.get("dflash_architecture_config") or {}

        def _get(key: str, default: Any, *aliases: str) -> Any:
            for src in (arch_cfg, dflash_cfg, raw):
                if isinstance(src, Mapping):
                    for k in (key, *aliases):
                        if k in src and src[k] is not None:
                            return src[k]
            return default

        hidden_size = int(_get("hidden_size", INKLING2_HIDDEN_SIZE))
        head_dim = int(_get("head_dim", 128))
        default_heads = max(1, hidden_size // head_dim)
        num_heads = int(_get("num_attention_heads", default_heads))
        num_kv_heads = int(_get("num_key_value_heads", min(6, num_heads)))
        taps = tuple(
            int(v)
            for v in _get(
                "target_layer_ids",
                list(INKLING2_TAP_VISITS),
                "eagle_aux_hidden_state_layer_ids",
            )
        )
        return cls(
            hidden_size=hidden_size,
            num_hidden_layers=int(_get("num_hidden_layers", 5, "num_draft_layers")),
            num_attention_heads=num_heads,
            num_key_value_heads=num_kv_heads,
            head_dim=head_dim,
            intermediate_size=int(_get("intermediate_size", hidden_size * 8 // 3)),
            rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
            rope_theta=float(_get("rope_theta", 1_000_000.0)),
            max_position_embeddings=int(_get("max_position_embeddings", 131072)),
            vocab_size=int(_get("vocab_size", INKLING2_VOCAB_SIZE)),
            unpadded_vocab_size=int(
                _get("unpadded_vocab_size", INKLING2_UNPADDED_VOCAB_SIZE)
            ),
            final_logit_softcapping=float(
                _get("final_logit_softcapping", INKLING2_LOGIT_SOFT_CAP)
            ),
            target_layer_ids=taps,
            dflash_block_size=int(
                _get("dflash_block_size", INKLING2_BLOCK_SIZE, "block_size")
            ),
            dflash_mask_token_id=int(
                _get("dflash_mask_token_id", INKLING2_MASK_TOKEN_ID, "mask_token_id")
            ),
            lilicorr_candidate_topk=int(
                _get("lilicorr_candidate_topk", 8, "correlator_top_k")
            ),
            lilicorr_hidden_size=int(_get("lilicorr_hidden_size", 1024)),
            lilicorr_factor_dim=int(_get("lilicorr_factor_dim", 1024)),
            lilicorr_num_layers=int(
                _get("lilicorr_num_layers", 2, "correlator_num_layers")
            ),
            lilicorr_num_heads=int(_get("lilicorr_num_heads", 8)),
            lilicorr_mlp_ratio=float(_get("lilicorr_mlp_ratio", 2.0)),
            lilicorr_logit_scale=float(_get("lilicorr_logit_scale", 8.0)),
            lilicorr_vector_eps=float(_get("lilicorr_vector_eps", 1.0e-4)),
            fc_bias=bool(_get("fc_bias", False)),
            backbone_type=str(_get("backbone_type", "dflash")),
            local_layer_ids=tuple(int(i) for i in (_get("local_layer_ids", ()) or ())),
            sliding_window_size=int(_get("sliding_window_size", 0) or 0),
        )

    @classmethod
    def from_dir(cls, checkpoint_dir: str | Path) -> Inkling2LiLiCorrSpec:
        cfg_path = Path(checkpoint_dir) / "config.json"
        with open(cfg_path, "r", encoding="utf-8") as f:
            return cls.from_dict(json.load(f))


# ---------------------------------------------------------------------------
# Standalone Pure-PyTorch DFlash Backbone + LiLiCorr Draft (For Gate G5.1 Parity)
# ---------------------------------------------------------------------------


def _apply_rotary_pos_emb(
    x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor
) -> torch.Tensor:
    """Apply standard half-rotated RoPE to ``[B, H, S, D]`` in FP32 math."""
    orig_dtype = x.dtype
    xf = x.float()
    half = xf.shape[-1] // 2
    x1, x2 = xf[..., :half], xf[..., half:]
    rotated = torch.cat([-x2, x1], dim=-1)
    return ((xf * cos.float()) + (rotated * sin.float())).to(dtype=orig_dtype)


def _build_rope_cos_sin(
    positions: torch.Tensor,
    head_dim: int,
    theta: float,
    dtype: torch.dtype,
) -> tuple[torch.Tensor, torch.Tensor]:
    with torch.amp.autocast(device_type=positions.device.type, enabled=False):
        inv_freq = 1.0 / (
            theta ** (torch.arange(0, head_dim, 2, device=positions.device, dtype=torch.float32) / head_dim)
        )
        freqs = positions.float().unsqueeze(-1) * inv_freq
        emb = torch.cat([freqs, freqs], dim=-1)
        cos = emb.cos().unsqueeze(1)
        sin = emb.sin().unsqueeze(1)
    return cos, sin


class _StandaloneDFlashAttention(nn.Module):
    """DFlash KV-injection bidirectional block attention (exact ModelOpt math)."""

    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = spec.num_key_value_heads
        self.head_dim = spec.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads

        self.q_proj = nn.Linear(
            spec.hidden_size, self.num_heads * self.head_dim, bias=False
        )
        self.k_proj = nn.Linear(
            spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.v_proj = nn.Linear(
            spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False
        )
        self.o_proj = nn.Linear(
            self.num_heads * self.head_dim, spec.hidden_size, bias=False
        )
        self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_states: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = context_states.shape[1]

        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k_q = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_q = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        k_ctx = self.k_norm(
            self.k_proj(context_states).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            )
        ).transpose(1, 2)
        v_ctx = self.v_proj(context_states).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = _apply_rotary_pos_emb(q, q_cos, q_sin)
        k_q = _apply_rotary_pos_emb(k_q, q_cos, q_sin)
        k_ctx = _apply_rotary_pos_emb(k_ctx, ctx_cos, ctx_sin)

        k = torch.cat([k_ctx, k_q], dim=2)
        v = torch.cat([v_ctx, v_q], dim=2)

        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, -1)
        return self.o_proj(out)


class _StandaloneDFlashMLP(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.up_proj = nn.Linear(spec.hidden_size, spec.intermediate_size, bias=False)
        self.down_proj = nn.Linear(spec.intermediate_size, spec.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class _StandaloneDFlashLayer(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.input_layernorm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = LiLiCorrRMSNorm(
            spec.hidden_size, eps=spec.rms_norm_eps
        )
        self.self_attn = _StandaloneDFlashAttention(spec)
        self.mlp = _StandaloneDFlashMLP(spec)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_states: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        x = self.input_layernorm(hidden_states)
        x = self.self_attn(x, context_states, q_cos, q_sin, ctx_cos, ctx_sin)
        hidden_states = residual + x
        residual = hidden_states
        x = self.post_attention_layernorm(hidden_states)
        return residual + self.mlp(x)


class _StandaloneDSparkAttention(nn.Module):
    """Exact PyTorch replica of ``Inkling2DraftSelfAttention`` (separate ctx KV + SWA)."""

    def __init__(self, spec: Inkling2LiLiCorrSpec, is_local: bool) -> None:
        super().__init__()
        self.num_heads = spec.num_attention_heads
        self.num_kv_heads = spec.num_key_value_heads
        self.head_dim = spec.head_dim
        self.num_kv_groups = self.num_heads // self.num_kv_heads
        self.is_local = is_local
        self.sliding_window_size = int(spec.sliding_window_size) if is_local else 0

        self.q_proj = nn.Linear(spec.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.k_proj_ctx = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj_ctx = nn.Linear(spec.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, spec.hidden_size, bias=False)
        self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
        self.k_norm_ctx = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = context_hidden.shape[1]

        if self.is_local and self.sliding_window_size > 0 and ctx_len > self.sliding_window_size:
            context_hidden = context_hidden[:, -self.sliding_window_size :, :]
            ctx_cos = ctx_cos[:, :, -self.sliding_window_size :, :]
            ctx_sin = ctx_sin[:, :, -self.sliding_window_size :, :]
            ctx_len = context_hidden.shape[1]

        q = self.q_norm(
            self.q_proj(hidden_states).view(bsz, q_len, self.num_heads, self.head_dim)
        ).transpose(1, 2)
        k_q = self.k_norm(
            self.k_proj(hidden_states).view(bsz, q_len, self.num_kv_heads, self.head_dim)
        ).transpose(1, 2)
        v_q = self.v_proj(hidden_states).view(
            bsz, q_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        k_ctx = self.k_norm_ctx(
            self.k_proj_ctx(context_hidden).view(
                bsz, ctx_len, self.num_kv_heads, self.head_dim
            )
        ).transpose(1, 2)
        v_ctx = self.v_proj_ctx(context_hidden).view(
            bsz, ctx_len, self.num_kv_heads, self.head_dim
        ).transpose(1, 2)

        q = _apply_rotary_pos_emb(q, q_cos, q_sin)
        k_q = _apply_rotary_pos_emb(k_q, q_cos, q_sin)
        k_ctx = _apply_rotary_pos_emb(k_ctx, ctx_cos, ctx_sin)

        k = torch.cat([k_ctx, k_q], dim=2)
        v = torch.cat([v_ctx, v_q], dim=2)
        if self.num_kv_groups > 1:
            k = k.repeat_interleave(self.num_kv_groups, dim=1)
            v = v.repeat_interleave(self.num_kv_groups, dim=1)

        out = F.scaled_dot_product_attention(q, k, v, is_causal=False)
        out = out.transpose(1, 2).contiguous().view(bsz, q_len, self.num_heads * self.head_dim)
        return self.o_proj(out)


class _StandaloneDSparkLayer(nn.Module):
    def __init__(self, spec: Inkling2LiLiCorrSpec, is_local: bool) -> None:
        super().__init__()
        self.input_layernorm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.post_attention_layernorm = LiLiCorrRMSNorm(
            spec.hidden_size, eps=spec.rms_norm_eps
        )
        self.dflare_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.self_attn = _StandaloneDSparkAttention(spec, is_local=is_local)
        self.mlp = _StandaloneDFlashMLP(spec)

    def forward(
        self,
        hidden_states: torch.Tensor,
        context_hidden: torch.Tensor,
        q_cos: torch.Tensor,
        q_sin: torch.Tensor,
        ctx_cos: torch.Tensor,
        ctx_sin: torch.Tensor,
    ) -> torch.Tensor:
        residual = hidden_states
        h = self.self_attn(
            self.input_layernorm(hidden_states),
            context_hidden,
            q_cos,
            q_sin,
            ctx_cos,
            ctx_sin,
        )
        hidden_states = residual + h
        residual = hidden_states
        return residual + self.mlp(self.post_attention_layernorm(hidden_states))


class StandaloneInkling2LiLiCorrDraft(nn.Module):
    """Standalone pure-PyTorch DFlash (5L) or DSpark (3L) + LiLiCorr draft model.

    Used by Gate G5.1 ``src/offline_verify.py`` and CPU parity tests to verify exact
    numerical equivalence against the vLLM serving path.
    """

    def __init__(self, spec: Inkling2LiLiCorrSpec) -> None:
        super().__init__()
        self.spec = spec
        num_taps = len(spec.target_layer_ids)
        if spec.backbone_type == "dspark_3l":
            local_set = set(spec.local_layer_ids)
            self.fuse_weight = nn.Parameter(
                torch.zeros(spec.num_hidden_layers + 1, num_taps)
            )
            self.mask_embed = nn.Parameter(torch.zeros(spec.hidden_size))
            self.anchor_dflare_norm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.layers = nn.ModuleList(
                [
                    _StandaloneDSparkLayer(spec, is_local=(i in local_set))
                    for i in range(spec.num_hidden_layers)
                ]
            )
        else:
            self.fc = nn.Linear(
                num_taps * spec.hidden_size, spec.hidden_size, bias=spec.fc_bias
            )
            self.hidden_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.layers = nn.ModuleList(
                [_StandaloneDFlashLayer(spec) for _ in range(spec.num_hidden_layers)]
            )
        self.norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
        self.lilicorr = LiLiCorrHead(
            model_hidden_size=spec.hidden_size,
            hidden_size=spec.lilicorr_hidden_size,
            num_layers=spec.lilicorr_num_layers,
            num_heads=spec.lilicorr_num_heads,
            mlp_ratio=spec.lilicorr_mlp_ratio,
            block_size=spec.dflash_block_size,
            candidate_topk=spec.lilicorr_candidate_topk,
            factor_dim=spec.lilicorr_factor_dim,
            rms_norm_eps=spec.rms_norm_eps,
            vector_eps=spec.lilicorr_vector_eps,
            logit_scale=spec.lilicorr_logit_scale,
        )

    def mix_taps(
        self, target_hidden: torch.Tensor, row: int, norm: LiLiCorrRMSNorm
    ) -> torch.Tensor:
        alpha = F.softmax(self.fuse_weight.float(), dim=-1)[row]
        num_taps = len(self.spec.target_layer_ids)
        taps = target_hidden.view(*target_hidden.shape[:-1], num_taps, self.spec.hidden_size)
        mixed = (taps.float() * alpha.view(*([1] * (taps.ndim - 2)), num_taps, 1)).sum(dim=-2)
        return norm(mixed).to(dtype=target_hidden.dtype)

    def project_target_hidden(self, target_hidden: torch.Tensor) -> torch.Tensor:
        if self.spec.backbone_type == "dspark_3l":
            return self.mix_taps(target_hidden, -1, self.anchor_dflare_norm)
        return self.hidden_norm(self.fc(target_hidden))

    def forward_backbone(
        self,
        *,
        context_target_hidden: torch.Tensor,
        query_embeds: torch.Tensor,
        context_positions: torch.Tensor | None = None,
        query_positions: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run DFlash/DSpark feature fusion + bidirectional cross-attention backbone."""
        bsz, ctx_len, _ = context_target_hidden.shape
        q_len = query_embeds.shape[1]
        device = query_embeds.device
        dtype = query_embeds.dtype

        if context_positions is None:
            context_positions = (
                torch.arange(ctx_len, device=device).unsqueeze(0).expand(bsz, -1)
            )
        if query_positions is None:
            query_positions = (
                torch.arange(ctx_len, ctx_len + q_len, device=device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
        ctx_cos, ctx_sin = _build_rope_cos_sin(
            context_positions, self.spec.head_dim, self.spec.rope_theta, dtype
        )
        q_cos, q_sin = _build_rope_cos_sin(
            query_positions, self.spec.head_dim, self.spec.rope_theta, dtype
        )

        x = query_embeds
        if self.spec.backbone_type == "dspark_3l":
            for i, layer in enumerate(self.layers):
                ctx_i = self.mix_taps(context_target_hidden, i, layer.dflare_norm).to(dtype=dtype)
                x = layer(x, ctx_i, q_cos, q_sin, ctx_cos, ctx_sin)
            projected_ctx = self.mix_taps(
                context_target_hidden, -1, self.anchor_dflare_norm
            ).to(dtype=dtype)
            return self.norm(x), projected_ctx

        projected_ctx = self.project_target_hidden(context_target_hidden)
        for layer in self.layers:
            x = layer(x, projected_ctx, q_cos, q_sin, ctx_cos, ctx_sin)
        return self.norm(x), projected_ctx

    def draft_step(
        self,
        *,
        context_target_hidden: torch.Tensor,
        bonus_token_ids: torch.Tensor,
        embed_tokens: nn.Module,
        lm_head: nn.Module,
        embed_norm: nn.Module | None = None,
        num_speculative_tokens: int = 7,
        use_correlator: bool = True,
        temperature: float = 0.0,
        generator: torch.Generator | None = None,
    ) -> dict[str, torch.Tensor]:
        """Draft ``k`` tokens from context taps + committed bonus token.

        Uses ``embed_norm(embed_tokens(ids))`` when ``embed_norm`` is provided,
        matching ``Inkling2Model.embed_input_ids`` in both training and serving.
        """
        bsz = bonus_token_ids.shape[0]
        device = bonus_token_ids.device
        k = int(num_speculative_tokens)
        if not (1 <= k <= self.spec.dflash_block_size - 1):
            raise ValueError(
                f"num_speculative_tokens={k} must be in [1, {self.spec.dflash_block_size - 1}]"
            )

        def _embed_fn(token_ids: torch.Tensor) -> torch.Tensor:
            emb = embed_tokens(token_ids)
            return embed_norm(emb) if embed_norm is not None else emb

        if self.spec.backbone_type == "dspark_3l":
            anchor_emb = _embed_fn(bonus_token_ids.view(bsz, 1).long())
            mask_emb = (
                self.mask_embed.to(device=device, dtype=anchor_emb.dtype)
                .view(1, 1, -1)
                .expand(bsz, k, -1)
            )
            query_embeds = torch.cat([anchor_emb, mask_emb], dim=1)
        else:
            mask_ids = torch.full(
                (bsz, k), self.spec.dflash_mask_token_id, dtype=torch.long, device=device
            )
            query_ids = torch.cat([bonus_token_ids.view(bsz, 1).long(), mask_ids], dim=1)
            query_embeds = _embed_fn(query_ids)

        draft_hidden, projected_ctx = self.forward_backbone(
            context_target_hidden=context_target_hidden,
            query_embeds=query_embeds,
        )
        slot_hidden = draft_hidden[:, 1 : k + 1, :]  # [B, k, H]
        raw_logits = lm_head(slot_hidden)
        capped_logits = apply_softcap_and_vocab_mask(
            raw_logits,
            soft_cap=self.spec.final_logit_softcapping,
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
        )

        if not use_correlator:
            valid_logits = capped_logits[..., : self.spec.unpadded_vocab_size]
            if temperature <= 0.0:
                draft_tokens = torch.argmax(valid_logits, dim=-1)
            else:
                probs = F.softmax(valid_logits / temperature, dim=-1)
                draft_tokens = torch.multinomial(
                    probs.reshape(-1, probs.shape[-1]),
                    num_samples=1,
                    generator=generator,
                ).view(bsz, k)
            return {
                "draft_tokens": draft_tokens,
                "draft_logits": capped_logits,
                "slot_hidden": slot_hidden,
            }

        anchor_hidden = projected_ctx[:, -1, :]  # Last committed target row
        reranked = rerank_draft_tokens(
            lilicorr_head=self.lilicorr,
            draft_logits=raw_logits,
            pass_hidden=slot_hidden,
            anchor_hidden=anchor_hidden,
            embed_tokens=_embed_fn,
            soft_cap=self.spec.final_logit_softcapping,
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
            temperature=temperature,
            generator=generator,
        )
        cond_logits = scatter_lattice_conditional_logits(
            candidate_ids=reranked["candidate_ids"],
            node_potentials=reranked["node_potentials"],
            vocab_size=raw_logits.shape[-1],
            unpadded_vocab_size=self.spec.unpadded_vocab_size,
        )
        reranked["draft_logits"] = cond_logits
        reranked["slot_hidden"] = slot_hidden
        return reranked

    @staticmethod
    def normalize_state_dict_keys(
        raw_state: Mapping[str, torch.Tensor],
    ) -> dict[str, torch.Tensor]:
        """Strip optional ``dflash_module.`` / ``model.`` prefixes for clean loading."""
        cleaned: dict[str, torch.Tensor] = {}
        for k, v in raw_state.items():
            name = k
            for prefix in ("dflash_module.", "draft_model.", "model."):
                if name.startswith(prefix):
                    name = name[len(prefix) :]
            if name.startswith(("embed_tokens.", "lm_head.")):
                continue
            cleaned[name] = v
        return cleaned


# ---------------------------------------------------------------------------
# vLLM 0.34.1+ Serving Integration (Guarded for Non-vLLM Environments)
# ---------------------------------------------------------------------------

try:
    from transformers.configuration_utils import PreTrainedConfig
    from vllm.config import VllmConfig
    from vllm.distributed import (
        get_tensor_model_parallel_world_size,
        tensor_model_parallel_all_gather,
    )
    from vllm.model_executor.layers.attention import Attention
    from vllm.model_executor.layers.linear import (
        MergedColumnParallelLinear,
        QKVParallelLinear,
        RowParallelLinear,
    )
    from vllm.model_executor.layers.rotary_embedding import get_rope
    from vllm.model_executor.model_loader.weight_utils import default_weight_loader
    from vllm.platforms import current_platform
    from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig
    from vllm.v1.worker.gpu.spec_decode.dflash.speculator import DFlashSpeculator
    from vllm.v1.worker.gpu.spec_decode.dflash.utils import load_dflash_model
    from vllm.v1.worker.gpu.spec_decode.speculator_config import (
        register_speculative_method,
    )

    _VLLM_AVAILABLE = True
except Exception:  # pragma: no cover - local CPU/macOS without vLLM
    _VLLM_AVAILABLE = False


if _VLLM_AVAILABLE:

    class Inkling2LiLiCorrConfig(PreTrainedConfig):
        """HuggingFace / vLLM draft config for Inkling-2-Mini LiLiCorr checkpoints."""

        model_type = "inkling2_lilicorr"

        def __init__(
            self,
            *,
            hidden_size: int = INKLING2_HIDDEN_SIZE,
            num_hidden_layers: int = 5,
            num_attention_heads: int = 18,
            num_key_value_heads: int = 6,
            head_dim: int = 128,
            intermediate_size: int = 6144,
            rms_norm_eps: float = 1e-6,
            rope_theta: float = 1_000_000.0,
            max_position_embeddings: int = 131072,
            vocab_size: int = INKLING2_VOCAB_SIZE,
            unpadded_vocab_size: int = INKLING2_UNPADDED_VOCAB_SIZE,
            final_logit_softcapping: float = INKLING2_LOGIT_SOFT_CAP,
            target_layer_ids: list[int] | None = None,
            dflash_block_size: int = INKLING2_BLOCK_SIZE,
            dflash_mask_token_id: int = INKLING2_MASK_TOKEN_ID,
            dflash_architecture_config: dict[str, Any] | None = None,
            dflash_config: dict[str, Any] | None = None,
            **kwargs: Any,
        ) -> None:
            merged = {
                "hidden_size": hidden_size,
                "num_hidden_layers": num_hidden_layers,
                "num_attention_heads": num_attention_heads,
                "num_key_value_heads": num_key_value_heads,
                "head_dim": head_dim,
                "intermediate_size": intermediate_size,
                "rms_norm_eps": rms_norm_eps,
                "rope_theta": rope_theta,
                "max_position_embeddings": max_position_embeddings,
                "vocab_size": vocab_size,
                "unpadded_vocab_size": unpadded_vocab_size,
                "final_logit_softcapping": final_logit_softcapping,
                "target_layer_ids": target_layer_ids or list(INKLING2_TAP_VISITS),
                "dflash_block_size": dflash_block_size,
                "dflash_mask_token_id": dflash_mask_token_id,
                "dflash_architecture_config": dflash_architecture_config or {},
                "dflash_config": dflash_config or {},
                **kwargs,
            }
            spec = Inkling2LiLiCorrSpec.from_dict(merged)
            self.hidden_size = spec.hidden_size
            self.num_hidden_layers = spec.num_hidden_layers
            self.num_attention_heads = spec.num_attention_heads
            self.num_key_value_heads = spec.num_key_value_heads
            self.head_dim = spec.head_dim
            self.intermediate_size = spec.intermediate_size
            self.rms_norm_eps = spec.rms_norm_eps
            self.rope_theta = spec.rope_theta
            self.max_position_embeddings = spec.max_position_embeddings
            self.padded_vocab_size = spec.vocab_size
            self.vocab_size = spec.vocab_size
            self.unpadded_vocab_size = spec.unpadded_vocab_size
            self.final_logit_softcapping = spec.final_logit_softcapping
            self.target_layer_ids = list(spec.target_layer_ids)
            # vLLM's get_eagle3_aux_layers_from_config reads this field to configure
            # Inkling2LoopForConditionalGeneration.set_aux_hidden_state_layers([5,23,41,48]).
            self.eagle_aux_hidden_state_layer_ids = list(spec.target_layer_ids)
            self.dflash_block_size = spec.dflash_block_size
            self.block_size = spec.dflash_block_size
            self.dflash_mask_token_id = spec.dflash_mask_token_id
            self.mask_token_id = spec.dflash_mask_token_id
            self.sample_from_anchor = False
            self.is_causal = False
            self.dflash_config = {
                "target_layer_ids": list(spec.target_layer_ids),
                "mask_token_id": spec.dflash_mask_token_id,
                "block_size": spec.dflash_block_size,
                "sample_from_anchor": False,
            }
            self.dflash_architecture_config = {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": spec.lilicorr_candidate_topk,
                "lilicorr_hidden_size": spec.lilicorr_hidden_size,
                "lilicorr_factor_dim": spec.lilicorr_factor_dim,
                "lilicorr_num_layers": spec.lilicorr_num_layers,
                "lilicorr_num_heads": spec.lilicorr_num_heads,
                "lilicorr_mlp_ratio": spec.lilicorr_mlp_ratio,
                "lilicorr_logit_scale": spec.lilicorr_logit_scale,
                "lilicorr_vector_eps": spec.lilicorr_vector_eps,
            }
            self.lilicorr_spec = spec
            kwargs.setdefault("architectures", ["Inkling2LiLiCorrModel"])
            super().__init__(tie_word_embeddings=False, **kwargs)

    try:
        from vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2_config import (
            Inkling2LiLiCorrSpeculatorConfig,
        )
    except ImportError:

        class Inkling2LiLiCorrSpeculatorConfig(DFlashSpeculatorConfig):  # type: ignore[no-redef]
            """vLLM SpeculatorConfig for ``method="lilicorr"`` on Inkling-2-Mini."""

            base_method = "dflash"
            speculator_class = (
                "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2.Inkling2LiLiCorrSpeculator"
            )
            uses_target_hidden_states = True
            parallel_drafting = True
            projects_context_kv = True

            @classmethod
            def matches(cls, spec: Any) -> bool:
                if spec.draft_model_config is None:
                    return False
                hf_cfg = spec.draft_model_config.hf_config
                proj = getattr(hf_cfg, "projector_type", None)
                dflash_cfg = getattr(hf_cfg, "dflash_config", None) or {}
                arch_cfg = getattr(hf_cfg, "dflash_architecture_config", None) or {}
                if (
                    proj == "lilicorr"
                    or dflash_cfg.get("projector_type") == "lilicorr"
                    or arch_cfg.get("projector_type") == "lilicorr"
                ):
                    return True
                archs = set(getattr(hf_cfg, "architectures", None) or ())
                return bool(archs & {"Inkling2LiLiCorrModel", "LiLiCorrDraftModel"})

            @classmethod
            def adapt_draft_model_config(cls, spec: Any) -> None:
                super().adapt_draft_model_config(spec)
                hf_cfg = spec.draft_model_config.hf_config
                dflash_cfg = dict(getattr(hf_cfg, "dflash_config", None) or {})
                dflash_cfg.setdefault("causal", False)
                hf_cfg.dflash_config = dflash_cfg
                if getattr(hf_cfg, "is_causal", None) is None:
                    hf_cfg.is_causal = False
                if not getattr(hf_cfg, "eagle_aux_hidden_state_layer_ids", None):
                    taps = (
                        getattr(hf_cfg, "target_layer_ids", None)
                        or dflash_cfg.get("target_layer_ids")
                        or list(INKLING2_TAP_VISITS)
                    )
                    hf_cfg.eagle_aux_hidden_state_layer_ids = list(taps)
                if current_platform.is_device_capability_family(120):
                    # Match Inkling2DSparkSpeculatorConfig: keep draft KV cache in BF16 on SM120.
                    if spec.kv_cache_dtype is None:
                        spec.kv_cache_dtype = "auto"
                    elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                        raise ValueError(
                            "Inkling2 LiLiCorr on SM120 requires BF16 draft KV cache."
                        )

    class _VLLMDFlashAttention(nn.Module):
        """vLLM-paged DFlash bidirectional attention for FULL CUDA graph capture."""

        def __init__(
            self, spec: Inkling2LiLiCorrSpec, prefix: str
        ) -> None:
            super().__init__()
            tp_size = get_tensor_model_parallel_world_size()
            self.head_dim = spec.head_dim
            self.num_heads = spec.num_attention_heads // tp_size
            self.num_kv_heads = spec.num_key_value_heads // tp_size
            self.q_size = self.num_heads * self.head_dim
            self.kv_size = self.num_kv_heads * self.head_dim

            self.qkv_proj = QKVParallelLinear(
                spec.hidden_size,
                self.head_dim,
                spec.num_attention_heads,
                spec.num_key_value_heads,
                bias=False,
                prefix=f"{prefix}.qkv_proj",
            )
            self.o_proj = RowParallelLinear(
                spec.num_attention_heads * self.head_dim,
                spec.hidden_size,
                bias=False,
                prefix=f"{prefix}.o_proj",
            )
            self.q_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
            self.k_norm = LiLiCorrRMSNorm(self.head_dim, eps=spec.rms_norm_eps)
            try:
                self.rotary_emb = get_rope(
                    self.head_dim,
                    max_position=spec.max_position_embeddings,
                    rope_parameters={
                        "rope_type": "default",
                        "rope_theta": spec.rope_theta,
                    },
                    is_neox_style=True,
                )
            except TypeError:
                self.rotary_emb = get_rope(
                    self.head_dim,
                    rotary_dim=self.head_dim,
                    max_position=spec.max_position_embeddings,
                    base=spec.rope_theta,
                    is_neox_style=True,
                )
            attn_kwargs: dict[str, Any] = {
                "num_kv_heads": self.num_kv_heads,
                "prefix": f"{prefix}.attn",
            }
            force_triton = os.environ.get("LILICORR_FORCE_TRITON_ATTN", "0") == "1"
            if force_triton or current_platform.is_device_capability_family(120):
                try:
                    from vllm.v1.attention.backends.triton_attn import (
                        TritonAttentionBackend,
                    )

                    # On SM120 (Blackwell RTX PRO 6000) + CUDA 13.0 driver 580,
                    # vLLM's FA2 non-causal varlen_fwd kernel hits PTX version
                    # mismatch; TritonAttentionBackend compiles natively for SM120,
                    # supports non-causal DFlash attention, and has ALWAYS CUDA
                    # graph support (FULL_AND_PIECEWISE). On SM100 (B200), let
                    # vLLM select native FLASH_ATTN (FlashAttention-4) unless
                    # LILICORR_FORCE_TRITON_ATTN=1 is set.
                    attn_kwargs["attn_backend"] = TritonAttentionBackend
                except Exception:
                    pass
            self.attn = Attention(
                self.num_heads,
                self.head_dim,
                self.head_dim**-0.5,
                **attn_kwargs,
            )

        def store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            slot_mapping: torch.Tensor | None,
        ) -> None:
            qkv, _ = self.qkv_proj(context_states)
            q_unused, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim)).reshape(
                -1, self.kv_size
            )
            # Pass disjoint q_unused and k so in-place CUDA RoPE never rotates k twice.
            _, k = self.rotary_emb(context_positions, q_unused, k)
            if slot_mapping is not None and self.attn.kv_cache.numel() > 0:
                self.attn.impl.do_kv_cache_update(
                    self.attn,
                    k.view(-1, self.num_kv_heads, self.head_dim),
                    v.view(-1, self.num_kv_heads, self.head_dim),
                    self.attn.kv_cache,
                    slot_mapping,
                )

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            qkv, _ = self.qkv_proj(hidden_states)
            q, k, v = qkv.split([self.q_size, self.kv_size, self.kv_size], dim=-1)
            q = self.q_norm(q.reshape(-1, self.num_heads, self.head_dim)).reshape(
                -1, self.q_size
            )
            k = self.k_norm(k.reshape(-1, self.num_kv_heads, self.head_dim)).reshape(
                -1, self.kv_size
            )
            q, k = self.rotary_emb(positions, q, k)
            attn_out = self.attn(q, k, v)
            out, _ = self.o_proj(attn_out)
            return out

    class _VLLMDFlashMLP(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.gate_up_proj = MergedColumnParallelLinear(
                spec.hidden_size,
                [spec.intermediate_size, spec.intermediate_size],
                bias=False,
                prefix=f"{prefix}.gate_up_proj",
            )
            self.down_proj = RowParallelLinear(
                spec.intermediate_size,
                spec.hidden_size,
                bias=False,
                prefix=f"{prefix}.down_proj",
            )

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            gate_up, _ = self.gate_up_proj(x)
            gate, up = gate_up.chunk(2, dim=-1)
            out, _ = self.down_proj(F.silu(gate) * up)
            return out

    class _VLLMDFlashLayer(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.input_layernorm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.post_attention_layernorm = LiLiCorrRMSNorm(
                spec.hidden_size, eps=spec.rms_norm_eps
            )
            self.self_attn = _VLLMDFlashAttention(spec, f"{prefix}.self_attn")
            self.mlp = _VLLMDFlashMLP(spec, f"{prefix}.mlp")

        def forward(
            self, positions: torch.Tensor, hidden_states: torch.Tensor
        ) -> torch.Tensor:
            residual = hidden_states
            x = self.self_attn(positions, self.input_layernorm(hidden_states))
            hidden_states = residual + x
            residual = hidden_states
            return residual + self.mlp(self.post_attention_layernorm(hidden_states))

    class _VLLMDFlashDecoder(nn.Module):
        def __init__(self, spec: Inkling2LiLiCorrSpec, prefix: str) -> None:
            super().__init__()
            self.spec = spec
            num_taps = len(spec.target_layer_ids)
            self.fc = nn.Linear(
                num_taps * spec.hidden_size, spec.hidden_size, bias=spec.fc_bias
            )
            self.hidden_norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.layers = nn.ModuleList(
                [
                    _VLLMDFlashLayer(spec, f"{prefix}.layers.{i}")
                    for i in range(spec.num_hidden_layers)
                ]
            )
            self.norm = LiLiCorrRMSNorm(spec.hidden_size, eps=spec.rms_norm_eps)
            self.embed_tokens: nn.Module | None = None
            self.embed_norm: nn.Module | None = None

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            """Normalized target embeddings matching ``Inkling2Model.embed_input_ids``."""
            assert self.embed_tokens is not None
            orig_shape = input_ids.shape
            emb = self.embed_tokens(input_ids.reshape(-1))
            if self.embed_norm is not None:
                emb = self.embed_norm(emb)
            return emb.reshape(*orig_shape, -1)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if inputs_embeds is None:
                x = self.embed_input_ids(input_ids)
            else:
                x = inputs_embeds
            for layer in self.layers:
                x = layer(positions, x)
            return self.norm(x)

    class _VLLMDSpark3LDecoder(nn.Module):
        """Native vLLM SM100 DSpark-3L backbone (FA4 + SWA-1024 + fused FlashInfer/Triton ops).

        Reuses ``Inkling2DraftLayer``, ``_RMSNorm``, ``all_reduce_add_rmsnorm``, and
        ``mix_rmsnorm`` directly from ``vllm.models.inkling2.nvidia.dspark`` so our grafted
        DSpark-3L + LiLiCorr model inherits Bundled DSpark's full SM100 kernel speed across
        any ``k in {3, 5, 7, 9, 11, 13, 15}`` (``draft_block_size = k + 1 <= 21``).
        """

        def __init__(
            self,
            spec: Inkling2LiLiCorrSpec,
            *,
            draft_block_size: int,
            max_model_len: int,
            prefix: str,
        ) -> None:
            super().__init__()
            from types import SimpleNamespace

            from vllm.models.inkling2.nvidia.dspark import (
                Inkling2DraftLayer,
                _RMSNorm,
                all_reduce_add_rmsnorm,
            )
            from vllm.models.inkling2.nvidia.ops.dspark import mix_rmsnorm

            self.spec = spec
            self.draft_block_size = int(draft_block_size)
            self._all_reduce_add_rmsnorm = all_reduce_add_rmsnorm
            self._mix_rmsnorm = mix_rmsnorm

            dspark_cfg = SimpleNamespace(
                hidden_size=spec.hidden_size,
                num_hidden_layers=spec.num_hidden_layers,
                num_attention_heads=spec.num_attention_heads,
                num_key_value_heads=spec.num_key_value_heads,
                head_dim=spec.head_dim,
                intermediate_size=spec.intermediate_size,
                rms_norm_eps=spec.rms_norm_eps,
                rope_theta=spec.rope_theta,
                local_layer_ids=list(spec.local_layer_ids),
                sliding_window_size=spec.sliding_window_size,
                draft_block_size=self.draft_block_size,
                target_layer_ids=list(spec.target_layer_ids),
            )
            local_set = set(spec.local_layer_ids)
            self.layers = nn.ModuleList(
                [
                    Inkling2DraftLayer(
                        dspark_cfg, i in local_set, f"{prefix}.layers.{i}"
                    )
                    for i in range(spec.num_hidden_layers)
                ]
            )
            self.norm = _RMSNorm(spec.hidden_size, spec.rms_norm_eps)
            self.anchor_dflare_norm = _RMSNorm(spec.hidden_size, spec.rms_norm_eps)
            self.fuse_weight = nn.Parameter(
                torch.zeros(spec.num_hidden_layers + 1, len(spec.target_layer_ids)),
                requires_grad=False,
            )
            self.mask_embed = nn.Parameter(
                torch.zeros(spec.hidden_size), requires_grad=False
            )
            self.register_buffer(
                "fuse_alpha", torch.empty_like(self.fuse_weight), persistent=False
            )
            self.cos_sin_cache = get_rope(
                spec.head_dim,
                max_position=max_model_len,
                rope_parameters={"rope_type": "default", "rope_theta": spec.rope_theta},
                dtype=torch.float32,
            ).cos_sin_cache
            self.embed_tokens: nn.Module | None = None
            self.embed_norm: nn.Module | None = None

        def mix(self, features: torch.Tensor, row: int, norm: Any) -> torch.Tensor:
            targets = features.view(features.shape[0], -1, self.spec.hidden_size)
            return self._mix_rmsnorm(targets, self.fuse_alpha[row], norm.weight, norm.eps)

        def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
            assert self.embed_tokens is not None
            orig_shape = input_ids.shape
            emb = self.embed_tokens(input_ids.reshape(-1))
            if self.embed_norm is not None:
                emb = self.embed_norm(emb)
            return emb.reshape(*orig_shape, -1)

        def embed_block(self, input_ids: torch.Tensor) -> torch.Tensor:
            assert self.embed_tokens is not None and self.embed_norm is not None
            block = self.draft_block_size
            ids = input_ids.view(-1, block)
            x = self.mask_embed.expand(ids.shape[0], block, -1).clone()
            x[:, 0] = self.embed_norm(self.embed_tokens(ids[:, 0].contiguous()))
            return x.view(-1, self.spec.hidden_size)

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            x = self.embed_block(input_ids) if inputs_embeds is None else inputs_embeds
            residual = None
            for layer in self.layers:
                x, residual = layer(positions, x, residual, self.cos_sin_cache)
            assert residual is not None
            return self._all_reduce_add_rmsnorm(x, residual, self.norm)

    class Inkling2LiLiCorrModel(nn.Module):
        """vLLM draft model implementing DFlash (5L) or DSpark (3L) backbone + LiLiCorr head."""

        speculator_config_class = Inkling2LiLiCorrSpeculatorConfig
        has_own_embed_tokens = False
        has_own_lm_head = False
        draft_id_to_target_id = None

        _stacked = (
            (".q_proj.", ".qkv_proj.", "q"),
            (".k_proj.", ".qkv_proj.", "k"),
            (".v_proj.", ".qkv_proj.", "v"),
            (".k_proj_ctx.", ".kv_proj_ctx.", 0),
            (".v_proj_ctx.", ".kv_proj_ctx.", 1),
            (".gate_proj.", ".gate_up_proj.", 0),
            (".up_proj.", ".gate_up_proj.", 1),
        )

        def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
            super().__init__()
            assert vllm_config.speculative_config is not None
            hf_cfg = vllm_config.speculative_config.draft_model_config.hf_config
            raw_dict = (
                hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else vars(hf_cfg)
            )
            self.spec = Inkling2LiLiCorrSpec.from_dict(raw_dict)
            self.config = hf_cfg
            self.is_dspark_3l = self.spec.backbone_type == "dspark_3l"

            num_spec = vllm_config.speculative_config.num_speculative_tokens
            if not (1 <= num_spec <= self.spec.dflash_block_size - 1):
                raise ValueError(
                    f"Inkling2 LiLiCorr requires 1 <= num_speculative_tokens <= "
                    f"{self.spec.dflash_block_size - 1}, got {num_spec}."
                )

            if self.is_dspark_3l:
                self.model: nn.Module = _VLLMDSpark3LDecoder(
                    self.spec,
                    draft_block_size=num_spec + 1,
                    max_model_len=vllm_config.model_config.max_model_len,
                    prefix=f"{prefix}model",
                )
            else:
                self.model = _VLLMDFlashDecoder(self.spec, f"{prefix}model")
            self.lilicorr = LiLiCorrHead(
                model_hidden_size=self.spec.hidden_size,
                hidden_size=self.spec.lilicorr_hidden_size,
                num_layers=self.spec.lilicorr_num_layers,
                num_heads=self.spec.lilicorr_num_heads,
                mlp_ratio=self.spec.lilicorr_mlp_ratio,
                block_size=self.spec.dflash_block_size,
                candidate_topk=self.spec.lilicorr_candidate_topk,
                factor_dim=self.spec.lilicorr_factor_dim,
                rms_norm_eps=self.spec.rms_norm_eps,
                vector_eps=self.spec.lilicorr_vector_eps,
                logit_scale=self.spec.lilicorr_logit_scale,
            )
            self.lm_head: nn.Module | None = None

        @torch.no_grad()
        def refresh_derived_weights(self) -> None:
            if self.is_dspark_3l:
                self.model.fuse_alpha.copy_(
                    torch.softmax(self.model.fuse_weight.float(), dim=-1)
                )

        def attach_target(self, target_model: nn.Module) -> None:
            """Share the target's ``embed_norm`` and refresh derived DSpark buffers."""
            target_inner = getattr(target_model, "model", target_model)
            self.model.embed_norm = getattr(target_inner, "embed_norm", None)
            self.refresh_derived_weights()

        def get_draft_kv_cache_layer_names(self) -> list[str]:
            return [layer.self_attn.attn.layer_name for layer in self.model.layers]

        def get_draft_attn_causal(self) -> list[bool]:
            return [False] * len(self.model.layers)

        def combine_hidden_states(self, hidden_states: torch.Tensor) -> torch.Tensor:
            if self.is_dspark_3l:
                return hidden_states
            return self.model.hidden_norm(self.model.fc(hidden_states))

        def compute_anchor_hidden(self, rows: torch.Tensor) -> torch.Tensor:
            if self.is_dspark_3l:
                return self.model.mix(rows, -1, self.model.anchor_dflare_norm)
            return rows

        def precompute_and_store_context_kv(
            self,
            context_states: torch.Tensor,
            context_positions: torch.Tensor,
            context_slot_mappings: torch.Tensor | list[torch.Tensor | None] | None = None,
        ) -> None:
            for i, layer in enumerate(self.model.layers):
                if isinstance(context_slot_mappings, list):
                    slots = context_slot_mappings[i]
                else:
                    slots = context_slot_mappings
                if self.is_dspark_3l:
                    ctx_i = self.model.mix(context_states, i, layer.dflare_norm)
                    layer.self_attn.store_context_kv(
                        ctx_i, context_positions, self.model.cos_sin_cache, slots
                    )
                else:
                    layer.self_attn.store_context_kv(
                        context_states, context_positions, slots
                    )

        def forward(
            self,
            input_ids: torch.Tensor,
            positions: torch.Tensor,
            inputs_embeds: torch.Tensor | None = None,
        ) -> torch.Tensor:
            return self.model(input_ids, positions, inputs_embeds)

        def compute_raw_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            """Project hidden states through frozen target ``lm_head`` (pre-softcap)."""
            assert self.lm_head is not None
            raw = F.linear(hidden_states, self.lm_head.weight)
            if get_tensor_model_parallel_world_size() > 1:
                raw = tensor_model_parallel_all_gather(raw)
            return raw

        def compute_softcapped_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
            raw = self.compute_raw_logits(hidden_states)
            return apply_softcap_and_vocab_mask(
                raw,
                soft_cap=self.spec.final_logit_softcapping,
                unpadded_vocab_size=self.spec.unpadded_vocab_size,
            )

        def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
            params = dict(self.named_parameters())
            loaded: set[str] = set()
            for raw_name, weight in weights:
                name = raw_name
                for prefix in ("dflash_module.", "draft_model."):
                    if name.startswith(prefix):
                        name = name[len(prefix) :]
                if name.startswith(("embed_tokens.", "lm_head.", "model.embed_tokens.")):
                    continue
                if not name.startswith(("model.", "lilicorr.")):
                    name = f"model.{name}"

                shard = None
                for old, new, shard_id in self._stacked:
                    if old in name:
                        name, shard = name.replace(old, new), shard_id
                        break

                if name not in params:
                    continue
                param = params[name]
                if shard is None:
                    getattr(param, "weight_loader", default_weight_loader)(param, weight)
                else:
                    param.weight_loader(param, weight, shard)
                loaded.add(name)
            return loaded

    class Inkling2LiLiCorrSpeculator(DFlashSpeculator):
        """vLLM ``DFlashSpeculator`` subclass with exact LiLiCorr lattice reranking.

        Captures the entire draft step (context fusion -> anchor gather -> context KV
        store -> DFlash backbone -> FP32 soft-cap-before-mask -> LiLiCorr 2-layer
        lattice reranker -> greedy/probabilistic path commitment) inside vLLM's
        ``FULL_AND_PIECEWISE`` CUDA graph manager with zero host synchronization.
        """

        _speculator_name = "Inkling2 LiLiCorr"

        def __init__(self, vllm_config: VllmConfig, device: torch.device) -> None:
            super().__init__(vllm_config, device)
            assert not self.sample_from_anchor
            hf_cfg = self.draft_model_config.hf_config
            raw_dict = (
                hf_cfg.to_dict() if hasattr(hf_cfg, "to_dict") else vars(hf_cfg)
            )
            draft_spec = Inkling2LiLiCorrSpec.from_dict(raw_dict)
            self._is_dspark_3l = draft_spec.backbone_type == "dspark_3l"
            if self._is_dspark_3l:
                # Match Inkling2DSparkSpeculator: store raw 4-tap target features eagerly;
                # each draft layer mixes them via mix_rmsnorm inside the FULL CUDA graph.
                self.hidden_states = torch.zeros(
                    self.max_num_tokens,
                    len(draft_spec.target_layer_ids) * draft_spec.hidden_size,
                    dtype=self.dtype,
                    device=device,
                )
                self._aux_staging = None
            self._num_rejected = torch.zeros(
                self.max_num_reqs, dtype=torch.int32, device=device
            )
            self._step_cols = (
                torch.arange(
                    self.num_speculative_steps, dtype=torch.int32, device=device
                )
                .unsqueeze(1)
                .expand(self.num_speculative_steps, self.max_num_reqs)
                .contiguous()
            )
            self.anchor_hidden = torch.zeros(
                self.max_num_reqs,
                self.hidden_size,
                dtype=self.dtype,
                device=device,
            )

        def load_draft_model(
            self,
            target_model: nn.Module,
            target_attn_layer_names: set[str],
        ) -> nn.Module:
            model = load_dflash_model(target_model, self.vllm_config)
            target_lm = (
                target_model.get_language_model()
                if hasattr(target_model, "get_language_model")
                else target_model
            )
            if hasattr(model, "attach_target"):
                model.attach_target(target_lm)
            return model

        def prepare_context_anchor(
            self,
            num_reqs: int,
            query_start_loc: torch.Tensor,
            num_rejected: torch.Tensor | None,
        ) -> None:
            """Gather each request's projected target anchor row inside FULL CUDA graph."""
            assert num_rejected is not None
            ends = query_start_loc[1 : num_reqs + 1] - num_rejected[:num_reqs]
            anchor_idx = (ends - 1).clamp_min(0).long()
            rows = self.hidden_states[anchor_idx]
            self.anchor_hidden[:num_reqs].copy_(self.model.compute_anchor_hidden(rows))

        def _generate_draft(
            self,
            num_reqs: int,
            num_tokens_padded: int,
            attn_metadata: dict[str, Any] | None,
            slot_mappings: dict[str, torch.Tensor] | None,
            num_tokens_across_dp: torch.Tensor | None,
            cudagraph_runtime_mode: Any = None,
        ) -> None:
            from vllm.config.compilation import CUDAGraphMode

            if cudagraph_runtime_mode is None:
                cudagraph_runtime_mode = CUDAGraphMode.NONE

            last_hidden_states = self._run_model(
                num_tokens_padded,
                attn_metadata,
                slot_mappings,
                num_tokens_across_dp,
                cudagraph_runtime_mode,
            )
            n_spec = self.num_speculative_steps
            num_sample = num_reqs * n_spec
            sample_hidden = last_hidden_states[self.sample_indices[:num_sample]].view(
                num_reqs, n_spec, -1
            )

            raw_logits = self.model.compute_raw_logits(sample_hidden)
            assert self.model.model.embed_tokens is not None

            # Exact LiLiCorr 2-layer lattice scoring (single FP32 soft-cap-before-mask
            # inside rerank_draft_tokens). Runs purely on GPU tensors -> FULL CG safe.
            reranked = rerank_draft_tokens(
                lilicorr_head=self.model.lilicorr,
                draft_logits=raw_logits,
                pass_hidden=sample_hidden,
                anchor_hidden=self.anchor_hidden[:num_reqs],
                embed_tokens=self.model.model.embed_input_ids,
                soft_cap=self.model.spec.final_logit_softcapping,
                unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                temperature=0.0,
            )

            if self.draft_logits is None:
                self.draft_tokens[:num_reqs] = reranked["draft_tokens"]
                return

            # Probabilistic (T > 0) / greedy (T = 0) target verification path:
            # sequentially condition each slot on the actually sampled token and
            # write exact sparse lattice logits via vLLM's CUDA-graph-safe sampler
            # so rejection sampling is lossless. Compatible with both DraftLogitsCache
            # (newer vLLM nightly) and raw Tensor draft_logits (older vLLM nightly).
            draft_logits_values = (
                self.draft_logits.values
                if hasattr(self.draft_logits, "values")
                else self.draft_logits
            )
            draft_logits_row_mapping = getattr(self.draft_logits, "row_mapping", None)
            cand_ids = reranked["candidate_ids"]  # [num_reqs, n_spec, K]
            log_start = reranked["log_start"]  # [num_reqs, K]
            log_pair = reranked["log_pair"]  # [num_reqs, n_spec - 1, K, K]
            k_cand = cand_ids.shape[-1]
            vocab_size = draft_logits_values.shape[-1]
            logits_dtype = draft_logits_values.dtype
            idx_map = self.sample_idx_mapping[:num_sample].view(num_reqs, n_spec)
            sample_pos = self.sample_pos[:num_sample].view(num_reqs, n_spec)
            valid_rows = idx_map >= 0
            safe_idx = idx_map.clamp_min(0)
            has_sample_logits = hasattr(self, "_sample_logits")
            gumbel_sample_fn = None
            if not has_sample_logits:
                try:
                    from vllm.v1.worker.gpu.sample.gumbel import gumbel_sample as _gs

                    gumbel_sample_fn = _gs
                except Exception:
                    gumbel_sample_fn = None

            node = log_start
            for s in range(n_spec):
                step_logits = scatter_lattice_conditional_logits(
                    candidate_ids=cand_ids[:, s : s + 1, :],
                    node_potentials=node.unsqueeze(1),
                    vocab_size=vocab_size,
                    unpadded_vocab_size=self.model.spec.unpadded_vocab_size,
                ).squeeze(1).to(dtype=logits_dtype)
                if has_sample_logits:
                    sampled_tok = self._sample_logits(
                        step_logits, idx_map[:, s], sample_pos[:, s], s
                    )
                    self.draft_tokens[:num_reqs, s] = sampled_tok
                    prev_idx = (
                        (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1))
                        .long()
                        .argmax(dim=-1)
                    )
                elif gumbel_sample_fn is not None:
                    gumbel_kwargs: dict[str, Any] = {
                        "apply_temperature": True,
                        "is_drafting": True,
                        "logits_cache": draft_logits_values,
                        "logits_cache_col": self._step_cols[s, :num_reqs],
                        "use_fp64": getattr(self, "use_fp64_gumbel", False),
                    }
                    if draft_logits_row_mapping is not None:
                        gumbel_kwargs["logits_cache_row_mapping"] = (
                            draft_logits_row_mapping
                        )
                    sampled_tok = gumbel_sample_fn(
                        step_logits,
                        idx_map[:, s],
                        self.temperature,
                        self.seeds,
                        sample_pos[:, s] - 1,
                        **gumbel_kwargs,
                    )
                    self.draft_tokens[:num_reqs, s] = sampled_tok
                    prev_idx = (
                        (cand_ids[:, s, :] == sampled_tok.unsqueeze(-1))
                        .long()
                        .argmax(dim=-1)
                    )
                else:
                    existing = draft_logits_values[safe_idx[:, s], s]
                    updated = torch.where(
                        valid_rows[:, s].unsqueeze(-1), step_logits, existing
                    )
                    draft_logits_values[safe_idx[:, s], s] = updated
                    prev_idx = reranked["selected_indices"][:, s]
                    self.draft_tokens[:num_reqs, s] = reranked["draft_tokens"][:, s]
                if s + 1 < n_spec:
                    node = torch.gather(
                        log_pair[:, s, :, :],
                        1,
                        prev_idx.view(-1, 1, 1).expand(-1, 1, k_cand),
                    ).squeeze(1)

    def register_vllm_lilicorr() -> None:
        """Idempotently register ``method="lilicorr"`` and ``Inkling2LiLiCorrModel`` in vLLM."""
        register_speculative_method("lilicorr", Inkling2LiLiCorrSpeculatorConfig)
        try:
            from transformers import AutoConfig

            AutoConfig.register(
                "inkling2_lilicorr", Inkling2LiLiCorrConfig, exist_ok=True
            )
        except Exception:
            pass
        try:
            from vllm.model_executor.models.registry import ModelRegistry

            ModelRegistry.register_model(
                "Inkling2LiLiCorrModel", Inkling2LiLiCorrModel
            )
            ModelRegistry.register_model(
                "LiLiCorrDraftModel", Inkling2LiLiCorrModel
            )
        except Exception:
            pass

else:

    def register_vllm_lilicorr() -> None:  # pragma: no cover
        raise RuntimeError(
            "vLLM is not installed in the current Python environment; "
            "cannot register Inkling2LiLiCorrSpeculator."
        )
