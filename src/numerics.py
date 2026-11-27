"""Numerics contract and looped-visit hook recorder for thinkingmachines/Inkling-2-Mini."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

VOCAB_SIZE = 201024
UNPADDED_VOCAB_SIZE = 200058
LOGIT_SOFT_CAP = 30.0
HIDDEN_SIZE = 2304
INKLING2_TAP_VISITS = (5, 23, 41, 48)


def apply_softcap_and_vocab_mask(
    logits: torch.Tensor,
    soft_cap: float = LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Apply Inkling-2-Mini's mandatory FP32 soft-cap-before-mask numerics contract.

    Strict order:
    1. Cast logits to FP32 (avoids BF16 ``tanh`` quantization near saturation).
    2. Apply ``soft_cap * torch.tanh(x / soft_cap)``.
    3. Mask padded vocabulary indices ``[..., unpadded_vocab_size:]`` to ``-inf``
       *after* soft-capping (prevents ``30 * tanh(-inf) = -30`` probability leakage).
    """
    x = logits.float()
    x = soft_cap * torch.tanh(x / soft_cap)
    vocab_dim = x.shape[-1]
    if unpadded_vocab_size < vocab_dim:
        pad_mask = torch.arange(vocab_dim, device=x.device) >= unpadded_vocab_size
        x = x.masked_fill(pad_mask, float("-inf"))
    return x


def chunked_lm_head_softcap_kl(
    student_hidden: torch.Tensor,
    teacher_hidden: torch.Tensor,
    lm_head: nn.Module,
    chunk_size: int = 1024,
    token_mask: torch.Tensor | None = None,
    soft_cap: float = LOGIT_SOFT_CAP,
    unpadded_vocab_size: int = UNPADDED_VOCAB_SIZE,
) -> torch.Tensor:
    """Compute exact token-chunked forward KL ``KL(p_teacher || p_student)`` in FP32.

    Avoids materializing full ``[N, 201024]`` FP32 logits across all tokens at once and
    computes log-probabilities strictly over valid unpadded tokens ``[:unpadded_vocab_size]``
    so masked ``-inf`` entries never introduce NaNs in forward or backward passes.
    """
    if chunk_size <= 0:
        raise ValueError(f"chunk_size must be positive, got {chunk_size}")
    if student_hidden.shape != teacher_hidden.shape:
        raise ValueError(
            f"student_hidden shape {tuple(student_hidden.shape)} != "
            f"teacher_hidden shape {tuple(teacher_hidden.shape)}"
        )

    hidden_dim = student_hidden.shape[-1]
    student_flat = student_hidden.reshape(-1, hidden_dim)
    teacher_flat = teacher_hidden.reshape(-1, hidden_dim)

    if token_mask is not None:
        mask_flat = token_mask.reshape(-1).bool()
        if mask_flat.shape[0] != student_flat.shape[0]:
            raise ValueError(
                f"token_mask length {mask_flat.shape[0]} != "
                f"flattened token count {student_flat.shape[0]}"
            )
        student_flat = student_flat[mask_flat]
        teacher_flat = teacher_flat[mask_flat]

    num_tokens = student_flat.shape[0]
    if num_tokens == 0:
        return (student_hidden.float().sum() * 0.0)

    total_kl = student_hidden.new_zeros((), dtype=torch.float32)
    for start in range(0, num_tokens, chunk_size):
        end = min(start + chunk_size, num_tokens)
        s_chunk = student_flat[start:end]
        t_chunk = teacher_flat[start:end]

        s_logits = apply_softcap_and_vocab_mask(
            lm_head(s_chunk),
            soft_cap=soft_cap,
            unpadded_vocab_size=unpadded_vocab_size,
        )
        with torch.no_grad():
            t_logits = apply_softcap_and_vocab_mask(
                lm_head(t_chunk),
                soft_cap=soft_cap,
                unpadded_vocab_size=unpadded_vocab_size,
            )

        valid_vocab = min(s_logits.shape[-1], unpadded_vocab_size)
        s_log_probs = F.log_softmax(s_logits[..., :valid_vocab], dim=-1)
        t_log_probs = F.log_softmax(t_logits[..., :valid_vocab], dim=-1)
        t_probs = t_log_probs.exp()

        chunk_kl = (t_probs * (t_log_probs - s_log_probs)).sum(dim=-1)
        total_kl = total_kl + chunk_kl.sum()

    return total_kl / float(num_tokens)


def assert_right_padded(attention_mask: torch.Tensor) -> None:
    """Assert that every sequence in ``attention_mask`` is strictly right-padded.

    Raises ``ValueError`` if any sequence contains a ``0`` (pad) before a ``1`` (real
    token), guarding Inkling-2-Mini's causal ``conv1d`` against left-padding leakage.
    """
    if attention_mask.ndim == 0:
        raise ValueError("attention_mask must have at least 1 dimension")
    if attention_mask.shape[-1] <= 1:
        return

    mask_bool = attention_mask.bool()
    invalid_transitions = (~mask_bool[..., :-1]) & mask_bool[..., 1:]
    if bool(invalid_transitions.any()):
        raise ValueError(
            "Left-padding or internal padding detected in attention_mask "
            "(found 0 before 1). Inkling-2-Mini causal conv1d requires strict right-padding."
        )


def _extract_hidden_tensor(obj: Any) -> torch.Tensor:
    if isinstance(obj, torch.Tensor):
        return obj
    if isinstance(obj, (tuple, list)) and len(obj) > 0 and isinstance(obj[0], torch.Tensor):
        return obj[0]
    raise TypeError(f"Expected Tensor or tuple/list starting with Tensor, got {type(obj)}")


class LoopedVisitTapRecorder:
    """Exception-safe hook recorder for Inkling-2-Mini's 48 logical looped decoder visits.

    Attaches:
    - A pre-hook on ``language_model`` to reset the visit counter and captured taps at
      the start of every forward pass.
    - Pre-hooks on every module in ``decoder_layers`` that increment the visit counter
      (``0..47``) and capture input ``hidden_states`` at pre-layer tap visits (``5, 23, 41``).
    - A post-hook on ``final_norm`` that captures the post-final-RMSNorm hidden state
      as visit ``48``.
    """

    def __init__(
        self,
        language_model: nn.Module,
        decoder_layers: Sequence[nn.Module],
        final_norm: nn.Module,
        tap_visits: Sequence[int] = INKLING2_TAP_VISITS,
        expected_total_visits: int = 48,
        detach: bool = True,
    ) -> None:
        self._language_model = language_model
        self._decoder_layers = list(decoder_layers)
        self._final_norm = final_norm
        self._tap_visits = tuple(int(v) for v in tap_visits)
        self._expected_total_visits = int(expected_total_visits)
        self._pre_tap_visits = {
            v for v in self._tap_visits if v < self._expected_total_visits
        }
        self._capture_final_norm = self._expected_total_visits in self._tap_visits
        self._detach = bool(detach)

        self._visit_count = 0
        self._taps: dict[int, torch.Tensor] = {}
        self._handles: list[Any] = []

    @property
    def visit_count(self) -> int:
        """Current visit counter value."""
        return self._visit_count

    @property
    def expected_total_visits(self) -> int:
        """Expected total decoder-layer visits per forward pass (48 for Inkling-2-Mini)."""
        return self._expected_total_visits

    def reset(self) -> None:
        """Reset visit counter and clear all captured tap tensors."""
        self._visit_count = 0
        self._taps.clear()

    def attach(self) -> LoopedVisitTapRecorder:
        """Attach all forward hooks (idempotent if already detached)."""
        if self._handles:
            return self
        self.reset()

        def _outer_pre_hook(_module: nn.Module, _args: tuple[Any, ...]) -> None:
            self.reset()

        def _layer_pre_hook(
            _module: nn.Module,
            args: tuple[Any, ...],
            kwargs: dict[str, Any] | None = None,
        ) -> None:
            visit_idx = self._visit_count
            self._visit_count += 1
            if visit_idx in self._pre_tap_visits:
                if args:
                    hidden = _extract_hidden_tensor(args[0])
                elif kwargs and "hidden_states" in kwargs:
                    hidden = _extract_hidden_tensor(kwargs["hidden_states"])
                else:
                    raise RuntimeError(
                        f"Could not extract hidden_states at visit {visit_idx}"
                    )
                self._taps[visit_idx] = hidden.detach() if self._detach else hidden

        def _norm_post_hook(
            _module: nn.Module,
            _args: tuple[Any, ...],
            output: Any,
        ) -> None:
            if self._capture_final_norm:
                hidden = _extract_hidden_tensor(output)
                self._taps[self._expected_total_visits] = (
                    hidden.detach() if self._detach else hidden
                )

        self._handles.append(
            self._language_model.register_forward_pre_hook(_outer_pre_hook)
        )
        for layer in self._decoder_layers:
            self._handles.append(
                layer.register_forward_pre_hook(_layer_pre_hook, with_kwargs=True)
            )
        self._handles.append(
            self._final_norm.register_forward_hook(_norm_post_hook)
        )
        return self

    def remove(self) -> None:
        """Remove all registered hooks and reset internal state."""
        try:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
        finally:
            self.reset()

    def validate_and_pop(self) -> dict[int, torch.Tensor]:
        """Validate visit count & tap completeness, return taps, and always reset state.

        Resets internal counters and buffers in a ``finally`` block even if validation
        raises, guaranteeing visit counters never drift across forward passes.
        """
        try:
            if self._visit_count != self._expected_total_visits:
                raise RuntimeError(
                    f"Expected exactly {self._expected_total_visits} decoder visits, "
                    f"observed {self._visit_count}."
                )
            missing = [v for v in self._tap_visits if v not in self._taps]
            if missing:
                raise RuntimeError(
                    f"Missing required tap visits {missing}; captured {sorted(self._taps)}."
                )
            return {v: self._taps[v] for v in self._tap_visits}
        finally:
            self.reset()

    def __enter__(self) -> LoopedVisitTapRecorder:
        return self.attach()

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.remove()
