# SPDX-License-Identifier: Apache-2.0
"""Lightweight, cycle-free vLLM SpeculatorConfig for Inkling-2-Mini LiLiCorr.

Kept strictly separate from ``vllm_inkling2_lilicorr.py`` (matching vLLM's own
``vllm/models/inkling2/speculator_config.py`` and
``vllm/v1/worker/gpu/spec_decode/dflash/config.py`` split) so that
``vllm/v1/worker/gpu/spec_decode/speculator_config.py`` can import and register
``method="lilicorr"`` while ``vllm.config`` is still initializing, without
triggering a circular import on ``vllm.config.VllmConfig``.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from vllm.v1.worker.gpu.spec_decode.dflash.config import DFlashSpeculatorConfig

if TYPE_CHECKING:
    from vllm.config import SpeculativeConfig

INKLING2_TAP_VISITS = (5, 23, 41, 48)


class Inkling2LiLiCorrSpeculatorConfig(DFlashSpeculatorConfig):
    """vLLM SpeculatorConfig for ``method="lilicorr"`` on Inkling-2-Mini."""

    base_method = "dflash"
    speculator_class = (
        "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2.Inkling2LiLiCorrSpeculator"
    )
    uses_target_hidden_states = True
    parallel_drafting = True
    projects_context_kv = True

    @classmethod
    def matches(cls, spec: SpeculativeConfig | Any) -> bool:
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
    def adapt_draft_model_config(cls, spec: SpeculativeConfig | Any) -> None:
        super().adapt_draft_model_config(spec)
        hf_cfg = spec.draft_model_config.hf_config

        # Ensure DFlash non-causal bidirectional block attention is enabled.
        dflash_cfg = dict(getattr(hf_cfg, "dflash_config", None) or {})
        dflash_cfg.setdefault("causal", False)
        hf_cfg.dflash_config = dflash_cfg
        if getattr(hf_cfg, "is_causal", None) is None:
            hf_cfg.is_causal = False

        # Ensure Inkling-2-Mini looped hidden-state taps [5, 23, 41, 48] are set.
        if not getattr(hf_cfg, "eagle_aux_hidden_state_layer_ids", None):
            taps = (
                getattr(hf_cfg, "target_layer_ids", None)
                or dflash_cfg.get("target_layer_ids")
                or list(INKLING2_TAP_VISITS)
            )
            hf_cfg.eagle_aux_hidden_state_layer_ids = list(taps)

        # Match Inkling2DSparkSpeculatorConfig: keep draft KV cache in BF16 on SM120
        # and whenever using the DSpark-3L backbone (whose unnormalized K/V should stay BF16).
        from vllm.platforms import current_platform

        backbone_type = (
            getattr(hf_cfg, "backbone_type", None)
            or dflash_cfg.get("backbone_type")
            or (getattr(hf_cfg, "dflash_architecture_config", None) or {}).get("backbone_type")
            or "dflash"
        )
        if backbone_type == "dspark_3l" or current_platform.is_device_capability_family(120):
            if spec.kv_cache_dtype is None:
                spec.kv_cache_dtype = "auto"
            elif spec.kv_cache_dtype not in ("auto", "bfloat16"):
                raise ValueError(
                    "Inkling2 LiLiCorr (dspark_3l / SM120) requires BF16 draft KV cache."
                )
