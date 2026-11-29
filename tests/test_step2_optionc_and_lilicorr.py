"""Step 2 Integration & Regression Tests: Option C Teacher, ModelOpt LiLiCorr, vLLM Patcher."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from collections.abc import Mapping
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

try:
    import torch
    import torch.nn as nn

    # Guard against lightweight fake torch shims injected by other test modules
    HAS_TORCH = bool(getattr(torch, "__version__", None)) and hasattr(nn.Module, "to")
except ImportError:
    HAS_TORCH = False

try:
    import safetensors  # noqa: F401

    HAS_SAFETENSORS = True
except ImportError:
    HAS_SAFETENSORS = False

LIVE_SPEC_CONFIG = Path(
    "/Users/shaun/.gemini/antigravity/brain/9733320f-a834-4a99-b22f-84ee60c27fce/"
    "scratch/gate0_results/live_sources/vllm_speculative_config.py"
)


# ---------------------------------------------------------------------------
# 1. Regression: src/generate_traces.py:_render_chat_prompt_ids
# ---------------------------------------------------------------------------


class _FakeBatchEncoding(Mapping):
    """Mimics transformers 5.24.1 BatchEncoding (a Mapping with `input_ids`)."""

    def __init__(self, data: dict[str, Any]) -> None:
        self._data = data

    def __getitem__(self, key: str) -> Any:
        return self._data[key]

    def __iter__(self):
        return iter(self._data)

    def __len__(self) -> int:
        return len(self._data)


class _FakeTensorLike:
    """Mimics a 2D torch.Tensor without requiring torch installed."""

    def __init__(self, data: list[list[int]]) -> None:
        self._data = data

    def tolist(self) -> list[list[int]]:
        return self._data


class _FakeTokenizer:
    def __init__(self, return_value: Any) -> None:
        self._return_value = return_value

    def apply_chat_template(self, messages, **kwargs):  # noqa: ANN001, ANN201
        return self._return_value


def test_render_chat_prompt_ids_handles_all_return_types() -> None:
    from src.generate_traces import _render_chat_prompt_ids

    messages = [{"role": "user", "content": "def add(a, b): return a + b"}]

    # 1. transformers 5.24.1 BatchEncoding-like Mapping with 1D list
    tok_be_1d = _FakeTokenizer(_FakeBatchEncoding({"input_ids": [10, 20, 30], "attention_mask": [1, 1, 1]}))
    assert _render_chat_prompt_ids(tok_be_1d, messages, "high") == [10, 20, 30]

    # 2. BatchEncoding-like Mapping with nested 2D list
    tok_be_2d = _FakeTokenizer(_FakeBatchEncoding({"input_ids": [[1, 2, 3, 4]]}))
    assert _render_chat_prompt_ids(tok_be_2d, messages, "high") == [1, 2, 3, 4]

    # 3. Raw 2D list [[1, 2, 3]]
    tok_2d = _FakeTokenizer([[1, 2, 3]])
    assert _render_chat_prompt_ids(tok_2d, messages, "high") == [1, 2, 3]

    # 4. Tensor-like object with .tolist()
    tok_tensor_like = _FakeTokenizer(_FakeTensorLike([[7, 8, 9]]))
    assert _render_chat_prompt_ids(tok_tensor_like, messages, "high") == [7, 8, 9]

    # 5. Plain 1D list[int]
    tok_plain = _FakeTokenizer([42, 43, 44])
    assert _render_chat_prompt_ids(tok_plain, messages, "high") == [42, 43, 44]

    # 6. Real torch.Tensor when PyTorch is installed
    if HAS_TORCH:
        tok_pt_1d = _FakeTokenizer(torch.tensor([11, 12, 13], dtype=torch.long))
        assert _render_chat_prompt_ids(tok_pt_1d, messages, "high") == [11, 12, 13]
        tok_pt_2d = _FakeTokenizer(_FakeBatchEncoding({"input_ids": torch.tensor([[14, 15]], dtype=torch.long)}))
        assert _render_chat_prompt_ids(tok_pt_2d, messages, "high") == [14, 15]


# ---------------------------------------------------------------------------
# 2. Regression: src/stage0_inspect.py BF16 lm_head cast fix
# ---------------------------------------------------------------------------


def test_stage0_inspect_lm_head_cast_source_guard() -> None:
    """Verify stage0_inspect casts sample_hidden to lm_head.weight device & dtype."""
    src_text = (REPO_ROOT / "src" / "stage0_inspect.py").read_text(encoding="utf-8")
    assert "sample_hidden = sample_hidden.to(device=lm_weight.device, dtype=lm_weight.dtype)" in src_text


@pytest.mark.skipif(not HAS_TORCH, reason="PyTorch not installed in local test environment")
def test_stage0_inspect_bf16_lm_head_cast_runtime() -> None:
    """Verify _check_hf_quantization_and_logit_sanity handles BF16 lm_head with FP32 sample_hidden."""
    from src.stage0_inspect import _check_hf_quantization_and_logit_sanity

    class _DummyModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.w = nn.Parameter(torch.ones(4, 4, dtype=torch.bfloat16))

    lm_head = nn.Linear(16, 64, bias=False).to(dtype=torch.bfloat16)
    sample_hidden = torch.randn(1, 2, 16, dtype=torch.float32)  # mismatched FP32 vs BF16 lm_head
    res = _check_hf_quantization_and_logit_sanity(
        model=_DummyModel(),
        layers=nn.ModuleList([nn.Linear(16, 16, bias=False).to(dtype=torch.bfloat16)]),
        lm_head=lm_head,
        sample_hidden=sample_hidden,
    )
    assert res["logits_finite"] is True
    assert res["nonfinite_param_count"] == 0


# ---------------------------------------------------------------------------
# 3. vLLM LiLiCorr Patcher: --apply -> --check -> idempotent -> --revert -> --check
# ---------------------------------------------------------------------------


def test_apply_vllm_lilicorr_patch_lifecycle(tmp_path: Path) -> None:
    from patches.apply_vllm_lilicorr_patch import (
        PATCH_MARKER,
        apply_patch,
        check_patch,
        revert_patch,
    )

    mock_vllm = tmp_path / "mock_vllm"
    spec_cfg_path = mock_vllm / "config" / "speculative.py"
    speculator_cfg_path = mock_vllm / "v1" / "worker" / "gpu" / "spec_decode" / "speculator_config.py"
    registry_path = mock_vllm / "model_executor" / "models" / "registry.py"

    spec_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    speculator_cfg_path.parent.mkdir(parents=True, exist_ok=True)
    registry_path.parent.mkdir(parents=True, exist_ok=True)

    if LIVE_SPEC_CONFIG.exists():
        orig_spec_cfg = LIVE_SPEC_CONFIG.read_text(encoding="utf-8")
    else:
        orig_spec_cfg = (
            'from typing import Literal\n'
            'DFlashModelTypes = Literal["dflash"]\n'
            'SpeculativeMethod = Literal["ngram", DFlashModelTypes]\n'
        )
    orig_speculator_cfg = (
        "_REGISTRY = {}\n"
        "def register_speculative_method(name, cls):\n"
        "    _REGISTRY[name] = cls\n"
    )
    orig_registry = "_SPECULATIVE_DECODING_MODELS = {}\n"

    spec_cfg_path.write_text(orig_spec_cfg, encoding="utf-8")
    speculator_cfg_path.write_text(orig_speculator_cfg, encoding="utf-8")
    registry_path.write_text(orig_registry, encoding="utf-8")

    # Initially inactive
    pre = check_patch(mock_vllm)
    assert pre["active"] is False

    # --apply
    manifest1 = apply_patch(mock_vllm)
    assert len(manifest1["installed_files"]) == 2
    assert len(manifest1["patched_files"]) == 3
    assert (mock_vllm / "v1" / "worker" / "gpu" / "spec_decode" / "lilicorr_inkling2_config.py").exists()
    assert (mock_vllm / "v1" / "worker" / "gpu" / "spec_decode" / "lilicorr_inkling2.py").exists()
    patched_spec_text = spec_cfg_path.read_text(encoding="utf-8")
    assert PATCH_MARKER in patched_spec_text
    if "registered_speculative_methods" in orig_spec_cfg:
        assert "_ensure_inkling2_lilicorr_registered" in patched_spec_text
        # Must NOT pollute DFlashModelTypes when custom-method registry is present
        assert 'DFlashModelTypes = Literal["dflash"]' in patched_spec_text
    else:
        assert 'DFlashModelTypes = Literal["dflash", "lilicorr"]' in patched_spec_text
    assert PATCH_MARKER in speculator_cfg_path.read_text(encoding="utf-8")
    assert "lilicorr_inkling2_config" in speculator_cfg_path.read_text(encoding="utf-8")
    assert PATCH_MARKER in registry_path.read_text(encoding="utf-8")
    assert "ModelRegistry.register_model" in registry_path.read_text(encoding="utf-8")

    # --check after apply
    chk1 = check_patch(mock_vllm)
    assert chk1["active"] is True
    assert chk1["errors"] == []

    # Idempotent second --apply (must not duplicate markers or clobber backups)
    spec_text_after_first = spec_cfg_path.read_text(encoding="utf-8")
    apply_patch(mock_vllm)
    assert spec_cfg_path.read_text(encoding="utf-8") == spec_text_after_first
    assert spec_cfg_path.read_text(encoding="utf-8").count(PATCH_MARKER) == 1
    assert check_patch(mock_vllm)["active"] is True

    # --revert
    rev = revert_patch(mock_vllm)
    assert rev["reverted"] is True
    assert spec_cfg_path.read_text(encoding="utf-8") == orig_spec_cfg
    assert speculator_cfg_path.read_text(encoding="utf-8") == orig_speculator_cfg
    assert registry_path.read_text(encoding="utf-8") == orig_registry
    assert not (mock_vllm / "v1" / "worker" / "gpu" / "spec_decode" / "lilicorr_inkling2.py").exists()
    assert not (mock_vllm / "v1" / "worker" / "gpu" / "spec_decode" / "lilicorr_inkling2_config.py").exists()

    # --check after revert
    chk2 = check_patch(mock_vllm)
    assert chk2["active"] is False


def test_vllm_lilicorr_patch_circular_import_and_registry_runtime(tmp_path: Path) -> None:
    """Regression test for G5.2: method='lilicorr' must register during partial vllm.config init."""
    import ast
    import importlib
    import types

    from patches.apply_vllm_lilicorr_patch import apply_patch, check_patch, revert_patch

    vllm_root = tmp_path / "vllm"
    (vllm_root / "config").mkdir(parents=True)
    (vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "dflash").mkdir(parents=True)
    (vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "eagle").mkdir(parents=True)
    (vllm_root / "model_executor" / "models").mkdir(parents=True)

    if LIVE_SPEC_CONFIG.exists():
        (vllm_root / "config" / "speculative.py").write_text(
            LIVE_SPEC_CONFIG.read_text(encoding="utf-8"), encoding="utf-8"
        )
    else:
        (vllm_root / "config" / "speculative.py").write_text(
            "from vllm.v1.worker.gpu.spec_decode.speculator_config import (\n"
            "    get_custom_speculator_config_class,\n"
            "    registered_speculative_methods,\n"
            ")\n",
            encoding="utf-8",
        )

    (vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "speculator_config.py").write_text(
        "_CUSTOM_METHODS = {}\n"
        "_BUILTIN_METHODS = {'dflash': object}\n"
        "class DraftModelSpeculatorConfig:\n"
        "    @classmethod\n"
        "    def adapt_draft_model_config(cls, spec):\n"
        "        pass\n"
        "def register_speculative_method(name, cls):\n"
        "    if name in _BUILTIN_METHODS:\n"
        "        raise ValueError(f'Cannot override built-in method {name!r}')\n"
        "    _CUSTOM_METHODS[name] = cls\n"
        "def registered_speculative_methods():\n"
        "    return sorted(_CUSTOM_METHODS)\n"
        "def get_custom_speculator_config_class(method):\n"
        "    obj = _CUSTOM_METHODS.get(method)\n"
        "    if isinstance(obj, str):\n"
        "        import importlib\n"
        "        mod_name, attr = obj.rsplit('.', 1)\n"
        "        obj = getattr(importlib.import_module(mod_name), attr)\n"
        "    return obj\n"
        "def get_method_config_class(spec):\n"
        "    if spec.method in _BUILTIN_METHODS:\n"
        "        return _BUILTIN_METHODS[spec.method]\n"
        "    raise ValueError(f'Unsupported speculative method: {spec.method!r}')\n",
        encoding="utf-8",
    )
    (vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "eagle" / "config.py").write_text(
        "from vllm.config import SpeculativeConfig\n"
        "def wrap_eagle_hf_config(spec, base_method):\n"
        "    spec._wrapped_base_method = base_method\n",
        encoding="utf-8",
    )
    (vllm_root / "v1" / "worker" / "gpu" / "spec_decode" / "dflash" / "config.py").write_text(
        "from __future__ import annotations\n"
        "from vllm.v1.worker.gpu.spec_decode.eagle.config import wrap_eagle_hf_config\n"
        "from vllm.v1.worker.gpu.spec_decode.speculator_config import DraftModelSpeculatorConfig\n"
        "class DFlashSpeculatorConfig(DraftModelSpeculatorConfig):\n"
        "    base_method = 'dflash'\n"
        "    @classmethod\n"
        "    def adapt_draft_model_config(cls, spec):\n"
        "        wrap_eagle_hf_config(spec, cls.base_method)\n",
        encoding="utf-8",
    )
    (vllm_root / "model_executor" / "models" / "registry.py").write_text(
        "_SPECULATIVE_DECODING_MODELS = {}\n"
        "class _ModelRegistry:\n"
        "    def __init__(self, models):\n"
        "        self.models = dict(models)\n"
        "    def register_model(self, arch, target):\n"
        "        self.models[arch] = target\n"
        "ModelRegistry = _ModelRegistry(_SPECULATIVE_DECODING_MODELS)\n",
        encoding="utf-8",
    )

    apply_patch(vllm_root)
    assert check_patch(vllm_root)["active"] is True

    # Every patched & installed file must be valid Python AST.
    for rel in (
        "config/speculative.py",
        "v1/worker/gpu/spec_decode/speculator_config.py",
        "v1/worker/gpu/spec_decode/lilicorr_inkling2_config.py",
        "v1/worker/gpu/spec_decode/lilicorr_inkling2.py",
        "model_executor/models/registry.py",
    ):
        ast.parse((vllm_root / rel).read_text(encoding="utf-8"), filename=rel)

    # Simulate partial vllm.config initialization (VllmConfig not yet exported).
    saved_modules = {k: v for k, v in sys.modules.items() if k == "vllm" or k.startswith("vllm.")}
    try:
        for k in list(saved_modules):
            sys.modules.pop(k, None)
        for pkg in (
            "vllm",
            "vllm.config",
            "vllm.platforms",
            "vllm.v1",
            "vllm.v1.worker",
            "vllm.v1.worker.gpu",
            "vllm.v1.worker.gpu.spec_decode",
            "vllm.v1.worker.gpu.spec_decode.dflash",
            "vllm.v1.worker.gpu.spec_decode.eagle",
            "vllm.model_executor",
            "vllm.model_executor.models",
        ):
            mod = types.ModuleType(pkg)
            mod.__path__ = [str(vllm_root / Path(*pkg.split(".")[1:]))]
            sys.modules[pkg] = mod

        class _FakeSM120:
            @staticmethod
            def is_device_capability_family(fam: int) -> bool:
                return fam == 120

        sys.modules["vllm.platforms"].current_platform = _FakeSM120()  # type: ignore[attr-defined]

        spec_mod = importlib.import_module("vllm.v1.worker.gpu.spec_decode.speculator_config")
        assert "lilicorr" in spec_mod.registered_speculative_methods()
        # Finish vllm.config initialization before lazy resolution of the speculator config.
        sys.modules["vllm.config"].SpeculativeConfig = object  # type: ignore[attr-defined]
        custom_cls = spec_mod.get_custom_speculator_config_class("lilicorr")
        assert custom_cls is not None
        assert custom_cls.base_method == "dflash"

        # Mirror SpeculativeConfig.__post_init__ method resolution.
        hf_cfg = types.SimpleNamespace(
            architectures=["Inkling2LiLiCorrModel"],
            projector_type="lilicorr",
            target_layer_ids=[5, 23, 41, 48],
            dflash_config={"target_layer_ids": [5, 23, 41, 48], "mask_token_id": 200007, "block_size": 8},
        )
        spec_obj = types.SimpleNamespace(
            method="lilicorr",
            custom_method=None,
            kv_cache_dtype=None,
            draft_model_config=types.SimpleNamespace(hf_config=hf_cfg),
        )
        assert custom_cls.matches(spec_obj) is True
        spec_obj.custom_method = spec_obj.method
        spec_obj.method = custom_cls.base_method
        assert spec_mod.get_method_config_class(spec_obj) is not None

        custom_cls.adapt_draft_model_config(spec_obj)
        assert spec_obj._wrapped_base_method == "dflash"
        assert hf_cfg.dflash_config["causal"] is False
        assert hf_cfg.eagle_aux_hidden_state_layer_ids == [5, 23, 41, 48]
        assert spec_obj.kv_cache_dtype == "auto"

        # ModelRegistry must have lazy entries populated AFTER construction.
        reg_mod = importlib.import_module("vllm.model_executor.models.registry")
        assert reg_mod.ModelRegistry.models["Inkling2LiLiCorrModel"] == (
            "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2:Inkling2LiLiCorrModel"
        )
        assert reg_mod.ModelRegistry.models["LiLiCorrDraftModel"] == (
            "vllm.v1.worker.gpu.spec_decode.lilicorr_inkling2:Inkling2LiLiCorrModel"
        )
    finally:
        for k in [m for m in list(sys.modules) if m == "vllm" or m.startswith("vllm.")]:
            sys.modules.pop(k, None)
        sys.modules.update(saved_modules)
        revert_patch(vllm_root)


def test_vllm_lilicorr_patch_v1_to_v2_auto_upgrade(tmp_path: Path) -> None:
    """Applying V2 over an existing V1 manifest must cleanly restore backups and apply V2."""
    from patches.apply_vllm_lilicorr_patch import (
        MANIFEST_NAME,
        PATCH_MARKER,
        apply_patch,
        check_patch,
    )

    vllm_root = tmp_path / "vllm"
    spec_path = vllm_root / "config" / "speculative.py"
    spec_path.parent.mkdir(parents=True)
    pristine = (
        "from vllm.v1.worker.gpu.spec_decode.speculator_config import (\n"
        "    get_custom_speculator_config_class,\n"
        "    registered_speculative_methods,\n"
        ")\n"
        'DFlashModelTypes = Literal["dflash"]\n'
    )
    # Simulate an existing V1 patch + backup + manifest
    backup_path = vllm_root / ".inkling2_lilicorr_backups" / "config" / "speculative.py"
    backup_path.parent.mkdir(parents=True)
    backup_path.write_text(pristine, encoding="utf-8")
    spec_path.write_text(
        pristine.replace(
            'DFlashModelTypes = Literal["dflash"]',
            'DFlashModelTypes = Literal["dflash", "lilicorr"]  # [INKLING2_LILICORR_PATCH_V1]',
        ),
        encoding="utf-8",
    )
    (vllm_root / MANIFEST_NAME).write_text(
        json.dumps(
            {
                "patch_marker": "# [INKLING2_LILICORR_PATCH_V1]",
                "vllm_root": str(vllm_root),
                "installed_files": [],
                "patched_files": [
                    {
                        "rel_path": "config/speculative.py",
                        "backup_rel_path": ".inkling2_lilicorr_backups/config/speculative.py",
                        "sha256": "stale",
                    }
                ],
                "backup_dir": ".inkling2_lilicorr_backups",
            }
        ),
        encoding="utf-8",
    )

    apply_patch(vllm_root)
    assert check_patch(vllm_root)["active"] is True
    updated = spec_path.read_text(encoding="utf-8")
    assert "# [INKLING2_LILICORR_PATCH_V1]" not in updated
    assert PATCH_MARKER in updated
    assert 'DFlashModelTypes = Literal["dflash"]' in updated


# ---------------------------------------------------------------------------
# 4. src/benchmark_vllm.py Run A / B / C Command Builders
# ---------------------------------------------------------------------------


def test_benchmark_vllm_command_builders() -> None:
    from src.benchmark_vllm import (
        DEFAULT_CUDAGRAPH_MODE,
        DEFAULT_GPU_MEMORY_UTILIZATION,
        DEFAULT_MAX_MODEL_LEN,
        DEFAULT_MAX_NUM_BATCHED_TOKENS,
        DEFAULT_MAX_TOKENS,
        build_vllm_serve_command,
        parse_args as parse_bench_args,
    )

    assert DEFAULT_CUDAGRAPH_MODE == "FULL_AND_PIECEWISE"
    assert DEFAULT_MAX_MODEL_LEN == 16384
    assert DEFAULT_MAX_NUM_BATCHED_TOKENS == 2048
    assert DEFAULT_GPU_MEMORY_UTILIZATION == pytest.approx(0.90)
    assert DEFAULT_MAX_TOKENS == 12288

    cli_defaults = parse_bench_args(["--arm", "run_a_ar"])
    assert cli_defaults.max_model_len == 16384
    assert cli_defaults.max_num_batched_tokens == 2048
    assert cli_defaults.gpu_memory_utilization == pytest.approx(0.90)
    assert cli_defaults.max_tokens == 12288
    assert cli_defaults.max_tasks_per_suite == 200
    assert cli_defaults.manage_server is False

    def _assert_common_flags(cmd: list[str]) -> None:
        assert cmd[:3] == ["vllm", "serve", "thinkingmachines/Inkling-2-Mini"]
        assert cmd[cmd.index("--max-model-len") + 1] == "16384"
        assert cmd[cmd.index("--max-num-batched-tokens") + 1] == "2048"
        assert float(cmd[cmd.index("--gpu-memory-utilization") + 1]) == pytest.approx(0.90)
        comp = json.loads(cmd[cmd.index("--compilation-config") + 1])
        assert comp == {"cudagraph_mode": "FULL_AND_PIECEWISE"}

    # Run A (AR)
    cmd_a = build_vllm_serve_command(arm="run_a_ar")
    _assert_common_flags(cmd_a)
    assert "--speculative-config" not in cmd_a

    # Run B (Bundled DSpark)
    cmd_b = build_vllm_serve_command(arm="run_b_dspark", num_speculative_tokens=7)
    _assert_common_flags(cmd_b)
    spec_b = json.loads(cmd_b[cmd_b.index("--speculative-config") + 1])
    assert spec_b["method"] == "dspark"
    assert spec_b["num_speculative_tokens"] == 7
    assert spec_b["draft_sample_method"] == "probabilistic"
    assert spec_b["enable_adaptive_verification"] is False

    # Run C (Custom LiLiCorr) across k in {3, 5, 7}
    for k in (3, 5, 7):
        cmd_c = build_vllm_serve_command(
            arm="run_c_lilicorr",
            num_speculative_tokens=k,
            draft_model="/mnt/exp/checkpoints/final_lilicorr_export",
        )
        _assert_common_flags(cmd_c)
        spec_c = json.loads(cmd_c[cmd_c.index("--speculative-config") + 1])
        assert spec_c == {
            "method": "lilicorr",
            "model": "/mnt/exp/checkpoints/final_lilicorr_export",
            "num_speculative_tokens": k,
            "draft_sample_method": "probabilistic",
        }

    # Invalid k and missing draft_model must raise ValueError
    with pytest.raises(ValueError, match="requires --draft-model"):
        build_vllm_serve_command(arm="run_c_lilicorr", num_speculative_tokens=7, draft_model=None)
    with pytest.raises(ValueError, match="must be in"):
        build_vllm_serve_command(
            arm="run_c_lilicorr",
            num_speculative_tokens=4,
            draft_model="/mnt/exp/checkpoints/final_lilicorr_export",
        )


# ---------------------------------------------------------------------------
# 5. scripts/nebius_run.sh DONE_FLAG Trap (Success RC=0 & Failure RC!=0)
# ---------------------------------------------------------------------------


def test_nebius_run_done_flag_trap_success_and_failure(tmp_path: Path) -> None:
    script = REPO_ROOT / "scripts" / "nebius_run.sh"
    exp_root = tmp_path / "exp"
    work_dir = tmp_path / "work"
    logs_dir = tmp_path / "logs"

    base_env = {
        **os.environ,
        "EXP_ROOT": str(exp_root),
        "LILICORR_LOCAL_WORK": str(work_dir),
        "LILICORR_LOCAL_LOGS": str(logs_dir),
    }

    # Success case: --help with explicit DONE_FLAG writes RC=0
    ok_flag = tmp_path / "help.done"
    ok_flag.write_text("STALE\n", encoding="utf-8")
    proc_ok = subprocess.run(
        ["bash", str(script), "--help"],
        env={**base_env, "DONE_FLAG": str(ok_flag)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_ok.returncode == 0
    assert "Usage:" in proc_ok.stdout
    assert ok_flag.exists()
    assert ok_flag.read_text(encoding="utf-8").strip() == "RC=0"

    # Failure case: invalid subcommand writes non-zero RC to DONE_FLAG
    fail_flag = tmp_path / "fail.done"
    proc_fail = subprocess.run(
        ["bash", str(script), "nonexistent_subcommand_xyz"],
        env={**base_env, "DONE_FLAG": str(fail_flag)},
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc_fail.returncode != 0
    assert fail_flag.exists()
    rc_line = fail_flag.read_text(encoding="utf-8").strip()
    assert rc_line.startswith("RC=")
    assert int(rc_line.split("=", 1)[1]) == proc_fail.returncode
    assert int(rc_line.split("=", 1)[1]) != 0


# ---------------------------------------------------------------------------
# 6. End-to-End Toy Checkpoint Round-Trip, Loss, Export & Parity (PyTorch)
# ---------------------------------------------------------------------------


@pytest.mark.skipif(
    not (HAS_TORCH and HAS_SAFETENSORS),
    reason="PyTorch + safetensors required for end-to-end LiLiCorr round-trip test",
)
def test_end_to_end_toy_lilicorr_train_export_and_serving_parity(tmp_path: Path) -> None:
    from patches.vllm_inkling2_lilicorr import (
        Inkling2LiLiCorrSpec,
        StandaloneInkling2LiLiCorrDraft,
        apply_softcap_and_vocab_mask,
        greedy_commit_lattice_path,
        rerank_draft_tokens,
    )
    from safetensors.torch import save_file
    from src.extract_hidden_states import SharedTargetWeights
    from src.offline_verify import load_lilicorr_drafter_checkpoint, verify_serving_parity
    from src.train_lilicorr import (
        MAX_CKPT_BYTES,
        StandaloneLiLiCorrModule,
        _clean_draft_state_dict,
        build_export_config,
        compute_modelopt_lilicorr_loss,
        save_draft_only_checkpoint,
    )

    torch.manual_seed(42)

    # Tiny Inkling-2-like geometry (block_size=8 so k in {3, 5, 7} are all valid!)
    hidden_size = 32
    vocab_size = 64
    unpadded_vocab_size = 50
    mask_token_id = 49
    block_size = 8
    tap_visits = [5, 23, 41, 48]

    toy_cfg: dict[str, Any] = {
        "target_model": {
            "model_name_or_path": "thinkingmachines/Inkling-2-Mini",
            "hidden_size": hidden_size,
            "vocab_size": vocab_size,
            "unpadded_vocab_size": unpadded_vocab_size,
            "final_logit_softcapping": 30.0,
            "target_layer_ids": tap_visits,
        },
        "drafter": {
            "projector_type": "lilicorr",
            "num_draft_layers": 2,
            "num_attention_heads": 4,
            "num_key_value_heads": 2,
            "head_dim": 8,
            "intermediate_size": 64,
            "dflash_block_size": block_size,
            "num_speculative_tokens": 7,
            "dflash_mask_token_id": mask_token_id,
            "dflash_architecture_config": {
                "projector_type": "lilicorr",
                "lilicorr_candidate_topk": 4,
                "lilicorr_hidden_size": 16,
                "lilicorr_factor_dim": 16,
                "lilicorr_num_layers": 2,
                "lilicorr_num_heads": 4,
                "lilicorr_mlp_ratio": 2.0,
                "lilicorr_logit_scale": 8.0,
                "lilicorr_vector_eps": 1.0e-4,
            },
        },
    }

    dflash_ns = SimpleNamespace(
        hidden_size=hidden_size,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        intermediate_size=64,
        rms_norm_eps=1e-6,
        rope_theta=1_000_000.0,
        block_size=block_size,
        target_layer_ids=tap_visits,
        projector_type="lilicorr",
        lilicorr_candidate_topk=4,
        lilicorr_hidden_size=16,
        lilicorr_factor_dim=16,
        lilicorr_num_layers=2,
        lilicorr_num_heads=4,
        lilicorr_mlp_ratio=2.0,
        lilicorr_logit_scale=8.0,
        lilicorr_vector_eps=1.0e-4,
    )

    drafter = StandaloneLiLiCorrModule(dflash_ns).to(dtype=torch.float32)
    # Verify FP32 master weights
    assert all(p.dtype == torch.float32 for p in drafter.parameters())

    shared_weights = SharedTargetWeights(
        embed_tokens_weight=torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.1,
        embed_norm_weight=torch.ones(hidden_size, dtype=torch.float32),
        lm_head_weight=torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.1,
        rms_norm_eps=1e-6,
    )

    # Synthetic batch (B=2, L=24), assistant tokens at [6:24]
    bsz, seq_len = 2, 24
    input_ids = torch.randint(0, unpadded_vocab_size - 1, (bsz, seq_len), dtype=torch.long)
    assistant_mask = torch.zeros(bsz, seq_len, dtype=torch.bool)
    assistant_mask[:, 6:] = True
    target_hidden = torch.randn(bsz, seq_len, len(tap_visits) * hidden_size, dtype=torch.float32) * 0.1

    optimizer = torch.optim.AdamW(drafter.parameters(), lr=1e-3)
    optimizer.zero_grad(set_to_none=True)

    gen = torch.Generator().manual_seed(123)
    total_loss, metrics = compute_modelopt_lilicorr_loss(
        drafter=drafter,
        shared_weights=shared_weights,
        input_ids=input_ids,
        assistant_mask=assistant_mask,
        target_hidden=target_hidden,
        block_size=block_size,
        mask_token_id=mask_token_id,
        num_anchors=4,
        decay_factor=7.0,
        w_ce=0.125,
        w_margin=0.125,
        w_pen=0.25,
        margin=2.0,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded_vocab_size,
        generator=gen,
    )
    assert torch.isfinite(total_loss)
    assert metrics["origin_loss"] > 0.0
    total_loss.backward()

    # Non-zero grads on BOTH DFlash backbone and lilicorr.* head
    assert drafter.fc.weight.grad is not None and drafter.fc.weight.grad.abs().sum().item() > 0.0
    assert drafter.layers[0].self_attn.q_proj.weight.grad is not None
    assert drafter.layers[0].self_attn.q_proj.weight.grad.abs().sum().item() > 0.0
    lilicorr_grad_norm = sum(
        p.grad.abs().sum().item()
        for name, p in drafter.named_parameters()
        if name.startswith("lilicorr.") and p.grad is not None
    )
    assert lilicorr_grad_norm > 0.0, "Expected non-zero grads on lilicorr.* head"

    optimizer.step()

    # Draft-only checkpoint guard (< 10 GB)
    local_ckpt_root = tmp_path / "local_ckpts"
    drive_ckpt_root = tmp_path / "drive_ckpts"
    ckpt_dest = save_draft_only_checkpoint(
        drafter=drafter,
        optimizer=optimizer,
        scheduler=None,
        global_step=1,
        epoch=0,
        samples_seen=2,
        local_ckpt_root=local_ckpt_root,
        drive_ckpt_root=drive_ckpt_root,
    )
    assert ckpt_dest.exists()
    ckpt_bytes = sum(p.stat().st_size for p in ckpt_dest.rglob("*") if p.is_file())
    assert ckpt_bytes < MAX_CKPT_BYTES

    # Export final_lilicorr_export/ in FP32 for tight 1e-5 parity verification
    export_dir = tmp_path / "final_lilicorr_export"
    export_dir.mkdir(parents=True, exist_ok=True)
    clean_state = _clean_draft_state_dict(drafter, dtype=torch.float32)
    save_file(clean_state, str(export_dir / "model.safetensors"))
    exp_cfg = build_export_config(toy_cfg)
    (export_dir / "config.json").write_text(json.dumps(exp_cfg, indent=2), encoding="utf-8")

    # Load into BOTH src/offline_verify.py AND patches/vllm_inkling2_lilicorr.py
    loaded_offline, _, cls_name = load_lilicorr_drafter_checkpoint(
        export_dir, device=torch.device("cpu"), dtype=torch.float32
    )
    assert cls_name == "StandaloneInkling2LiLiCorrDraft"

    spec = Inkling2LiLiCorrSpec.from_dir(export_dir)
    loaded_vllm = StandaloneInkling2LiLiCorrDraft(spec)
    missing, unexpected = loaded_vllm.load_state_dict(
        StandaloneInkling2LiLiCorrDraft.normalize_state_dict_keys(clean_state), strict=True
    )
    assert missing == []
    assert unexpected == []
    loaded_vllm.eval()

    # Build shared embed + lm_head modules
    class _EmbedMod(nn.Module):
        def forward(self, ids: torch.Tensor) -> torch.Tensor:
            return shared_weights.embed_input_ids(ids)

    class _LmHeadMod(nn.Module):
        def forward(self, h: torch.Tensor) -> torch.Tensor:
            return shared_weights.project_logits(h)

    embed_mod = _EmbedMod()
    lm_head_mod = _LmHeadMod()

    # Parity across k in {3, 5, 7}
    parity = verify_serving_parity(
        loaded_offline,
        embed_mod,
        lm_head_mod,
        embed_norm=None,
        k_values=(3, 5, 7),
        ctx_len=10,
        seed=99,
    )
    assert parity["passed"] is True
    for k_str in ("3", "5", "7"):
        assert parity["per_k"][k_str]["token_id_exact_match"] is True
        assert parity["per_k"][k_str]["max_log_start_abs_diff"] <= 1e-5
        assert parity["per_k"][k_str]["max_log_pair_abs_diff"] <= 1e-5
        assert parity["per_k"][k_str]["zero_padded_tokens"] is True

    # Verify strict FP32 soft-cap-before-mask (padded tail must be -inf, NOT -30)
    raw_test = torch.full((1, 3, vocab_size), 500.0, dtype=torch.bfloat16)
    capped = apply_softcap_and_vocab_mask(raw_test, soft_cap=30.0, unpadded_vocab_size=unpadded_vocab_size)
    assert capped.dtype == torch.float32
    assert torch.allclose(capped[..., :unpadded_vocab_size], torch.full((1, 3, unpadded_vocab_size), 30.0), atol=1e-4)
    assert torch.isneginf(capped[..., unpadded_vocab_size:]).all()

    # Verify greedy_commit_lattice_path matches exact left-to-right sequential conditioning
    log_start = torch.tensor([[0.1, 2.5, -1.0, 0.4]], dtype=torch.float32)  # argmax -> idx 1
    log_pair = torch.zeros(1, 2, 4, 4, dtype=torch.float32)
    log_pair[0, 0, 1, 3] = 5.0  # from idx 1 -> idx 3
    log_pair[0, 1, 3, 2] = 6.0  # from idx 3 -> idx 2
    cand_ids = torch.tensor([[[10, 11, 12, 13], [20, 21, 22, 23], [30, 31, 32, 33]]], dtype=torch.long)
    sel_ids, sel_idx, node_pots = greedy_commit_lattice_path(
        log_start=log_start, log_pair=log_pair, candidate_ids=cand_ids
    )
    assert sel_idx.tolist() == [[1, 3, 2]]
    assert sel_ids.tolist() == [[11, 23, 32]]
    assert node_pots.shape == (1, 3, 4)

    # Also verify rerank_draft_tokens never proposes padded token IDs even if padded logits are huge
    huge_padded = torch.zeros((1, 7, vocab_size), dtype=torch.float32)
    huge_padded[..., unpadded_vocab_size:] = 1e6
    out = rerank_draft_tokens(
        lilicorr_head=loaded_vllm.lilicorr,
        draft_logits=huge_padded,
        pass_hidden=torch.randn(1, 7, hidden_size),
        anchor_hidden=torch.randn(1, hidden_size),
        embed_tokens=embed_mod,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded_vocab_size,
        temperature=0.0,
    )
    assert int(out["draft_tokens"].max().item()) < unpadded_vocab_size
