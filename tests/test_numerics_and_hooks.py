"""Unit tests for Inkling-2-Mini numerics contract and LoopedVisitTapRecorder.

Runs directly on real PyTorch (CPU) when `torch` is installed (e.g., on Colab Gate G4.1).
When running on a lightweight host without `torch`, installs a minimal NumPy-backed
`torch` shim solely for these tests so every line of `src/numerics.py` is still executed
and numerically verified.
"""

from __future__ import annotations

import math
import sys
import types
from typing import Any

import numpy as np
import pytest

_USING_TORCH_SHIM = False

try:
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
except ImportError:
    _USING_TORCH_SHIM = True

    class _DType:
        def __init__(self, name: str, np_dtype: Any) -> None:
            self.name = name
            self.np_dtype = np_dtype

        def __repr__(self) -> str:
            return f"torch.{self.name}"

    float32 = _DType("float32", np.float32)
    bfloat16 = _DType("bfloat16", np.float32)
    int64 = _DType("int64", np.int64)
    bool_dtype = _DType("bool", np.bool_)

    _NO_GRAD = False

    class _NoGrad:
        def __enter__(self) -> None:
            global _NO_GRAD
            self._prev = _NO_GRAD
            _NO_GRAD = True

        def __exit__(self, *args: Any) -> None:
            global _NO_GRAD
            _NO_GRAD = self._prev

    class _Tensor:
        def __init__(
            self,
            data: Any,
            dtype: _DType | None = None,
            requires_grad: bool = False,
            _grad_fn: Any = None,
            _parents: tuple[_Tensor, ...] = (),
        ) -> None:
            if isinstance(data, _Tensor):
                arr = np.array(data._arr, copy=True)
                dtype = dtype or data.dtype
            else:
                arr = np.asarray(data)
                if dtype is None:
                    if arr.dtype == np.bool_:
                        dtype = bool_dtype
                    elif np.issubdtype(arr.dtype, np.integer):
                        dtype = int64
                    else:
                        dtype = float32
            self.dtype = dtype
            self._arr = arr.astype(dtype.np_dtype, copy=False)
            self.device = "cpu"
            self.requires_grad = bool(requires_grad) and not _NO_GRAD
            self.grad: _Tensor | None = None
            self._grad_fn = _grad_fn if (self.requires_grad and not _NO_GRAD) else None
            self._parents = _parents if (self.requires_grad and not _NO_GRAD) else ()

        @property
        def shape(self) -> tuple[int, ...]:
            return self._arr.shape

        @property
        def ndim(self) -> int:
            return self._arr.ndim

        def float(self) -> _Tensor:
            out = _Tensor(
                self._arr.astype(np.float32),
                dtype=float32,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (g,),
            )
            return out

        def bool(self) -> _Tensor:
            return _Tensor(self._arr.astype(np.bool_), dtype=bool_dtype)

        def detach(self) -> _Tensor:
            return _Tensor(self._arr.copy(), dtype=self.dtype, requires_grad=False)

        def clone(self) -> _Tensor:
            return _Tensor(self._arr.copy(), dtype=self.dtype, requires_grad=self.requires_grad)

        def reshape(self, *shape: int) -> _Tensor:
            if len(shape) == 1 and isinstance(shape[0], tuple):
                shape = shape[0]
            orig_shape = self._arr.shape
            return _Tensor(
                self._arr.reshape(shape),
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (g.reshape(orig_shape),),
            )

        def masked_fill(self, mask: _Tensor, value: float) -> _Tensor:
            arr = self._arr.copy()
            m = np.broadcast_to(mask._arr.astype(bool), arr.shape)
            arr[m] = value
            return _Tensor(
                arr,
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (np.where(m, 0.0, g),),
            )

        def new_zeros(self, shape: tuple[int, ...], dtype: _DType | None = None) -> _Tensor:
            dt = dtype or self.dtype
            return _Tensor(np.zeros(shape, dtype=dt.np_dtype), dtype=dt)

        def exp(self) -> _Tensor:
            val = np.exp(self._arr)
            return _Tensor(
                val,
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (g * val,),
            )

        def sum(self, dim: int | None = None) -> _Tensor:
            val = self._arr.sum(axis=dim)
            orig_shape = self._arr.shape

            def _bwd(g: np.ndarray) -> tuple[np.ndarray]:
                if dim is None:
                    return (np.broadcast_to(g, orig_shape).copy(),)
                return (np.broadcast_to(np.expand_dims(g, axis=dim), orig_shape).copy(),)

            return _Tensor(
                val,
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=_bwd,
            )

        def any(self) -> _Tensor:
            return _Tensor(np.any(self._arr), dtype=bool_dtype)

        def all(self) -> _Tensor:
            return _Tensor(np.all(self._arr), dtype=bool_dtype)

        def item(self) -> Any:
            return self._arr.item()

        def __bool__(self) -> bool:
            return bool(self._arr.item())

        def __getitem__(self, idx: Any) -> _Tensor:
            if isinstance(idx, _Tensor):
                np_idx = idx._arr
            elif isinstance(idx, tuple):
                np_idx = tuple(x._arr if isinstance(x, _Tensor) else x for x in idx)
            else:
                np_idx = idx
            orig_shape = self._arr.shape

            def _bwd(g: np.ndarray) -> tuple[np.ndarray]:
                grad = np.zeros(orig_shape, dtype=np.float32)
                grad[np_idx] = g
                return (grad,)

            return _Tensor(
                self._arr[np_idx],
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=_bwd,
            )

        def __invert__(self) -> _Tensor:
            return _Tensor(~self._arr, dtype=bool_dtype)

        def __and__(self, other: _Tensor) -> _Tensor:
            return _Tensor(self._arr & other._arr, dtype=bool_dtype)

        def __ge__(self, other: Any) -> _Tensor:
            o = other._arr if isinstance(other, _Tensor) else other
            return _Tensor(self._arr >= o, dtype=bool_dtype)

        def __le__(self, other: Any) -> _Tensor:
            o = other._arr if isinstance(other, _Tensor) else other
            return _Tensor(self._arr <= o, dtype=bool_dtype)

        def __add__(self, other: Any) -> _Tensor:
            o_t = other if isinstance(other, _Tensor) else _Tensor(other, dtype=self.dtype)
            req = self.requires_grad or o_t.requires_grad
            return _Tensor(
                self._arr + o_t._arr,
                dtype=float32 if self.dtype == float32 or o_t.dtype == float32 else self.dtype,
                requires_grad=req,
                _parents=(self, o_t),
                _grad_fn=lambda g: (g, g),
            )

        def __sub__(self, other: Any) -> _Tensor:
            o_t = other if isinstance(other, _Tensor) else _Tensor(other, dtype=self.dtype)
            req = self.requires_grad or o_t.requires_grad
            return _Tensor(
                self._arr - o_t._arr,
                dtype=float32,
                requires_grad=req,
                _parents=(self, o_t),
                _grad_fn=lambda g: (g, -g),
            )

        def __mul__(self, other: Any) -> _Tensor:
            if isinstance(other, _Tensor):
                req = self.requires_grad or other.requires_grad
                a, b = self._arr, other._arr
                return _Tensor(
                    a * b,
                    dtype=float32,
                    requires_grad=req,
                    _parents=(self, other),
                    _grad_fn=lambda g: (g * b, g * a),
                )
            scalar = float(other)
            return _Tensor(
                self._arr * scalar,
                dtype=self.dtype,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (g * scalar,),
            )

        def __rmul__(self, other: Any) -> _Tensor:
            return self.__mul__(other)

        def __truediv__(self, other: Any) -> _Tensor:
            scalar = float(other)
            return _Tensor(
                self._arr / scalar,
                dtype=float32,
                requires_grad=self.requires_grad,
                _parents=(self,),
                _grad_fn=lambda g: (g / scalar,),
            )

        def backward(self) -> None:
            topo: list[_Tensor] = []
            visited: set[int] = set()

            def build(t: _Tensor) -> None:
                if id(t) not in visited:
                    visited.add(id(t))
                    for p in t._parents:
                        build(p)
                    topo.append(t)

            build(self)
            grads: dict[int, np.ndarray] = {id(self): np.ones_like(self._arr, dtype=np.float32)}
            for node in reversed(topo):
                g = grads.get(id(node))
                if g is None:
                    continue
                if node._grad_fn is not None:
                    p_grads = node._grad_fn(g)
                    for p, pg in zip(node._parents, p_grads):
                        if p.requires_grad:
                            pg_arr = np.asarray(pg, dtype=np.float32)
                            # Reduce broadcast dims if needed
                            while pg_arr.ndim > p._arr.ndim:
                                pg_arr = pg_arr.sum(axis=0)
                            for axis, sz in enumerate(p._arr.shape):
                                if sz == 1 and pg_arr.shape[axis] > 1:
                                    pg_arr = pg_arr.sum(axis=axis, keepdims=True)
                            grads[id(p)] = grads.get(id(p), np.zeros_like(p._arr, dtype=np.float32)) + pg_arr
                elif node.requires_grad:
                    node.grad = _Tensor(g, dtype=float32)

    class _HookHandle:
        def __init__(self, hook_list: list[Any], entry: Any) -> None:
            self._list = hook_list
            self._entry = entry

        def remove(self) -> None:
            if self._entry in self._list:
                self._list.remove(self._entry)

    class _Module:
        def __init__(self) -> None:
            self._pre_hooks: list[tuple[Any, bool]] = []
            self._post_hooks: list[Any] = []

        def register_forward_pre_hook(self, fn: Any, with_kwargs: bool = False) -> _HookHandle:
            entry = (fn, with_kwargs)
            self._pre_hooks.append(entry)
            return _HookHandle(self._pre_hooks, entry)

        def register_forward_hook(self, fn: Any) -> _HookHandle:
            self._post_hooks.append(fn)
            return _HookHandle(self._post_hooks, fn)

        def __call__(self, *args: Any, **kwargs: Any) -> Any:
            for fn, with_kwargs in list(self._pre_hooks):
                if with_kwargs:
                    fn(self, args, kwargs)
                else:
                    fn(self, args)
            out = self.forward(*args, **kwargs)
            for fn in list(self._post_hooks):
                fn(self, args, out)
            return out

    class _Linear(_Module):
        def __init__(self, in_features: int, out_features: int, bias: bool = False) -> None:
            super().__init__()
            rng = np.random.default_rng(123)
            self.weight = _Tensor(
                rng.normal(0.0, 0.2, size=(out_features, in_features)).astype(np.float32),
                dtype=float32,
            )

        def forward(self, x: _Tensor) -> _Tensor:
            w = self.weight._arr
            out = x._arr @ w.T
            return _Tensor(
                out,
                dtype=float32,
                requires_grad=x.requires_grad,
                _parents=(x,),
                _grad_fn=lambda g: (g @ w,),
            )

    def _tanh(x: _Tensor) -> _Tensor:
        y = np.tanh(x._arr)
        return _Tensor(
            y,
            dtype=float32,
            requires_grad=x.requires_grad,
            _parents=(x,),
            _grad_fn=lambda g: (g * (1.0 - y * y),),
        )

    def _log_softmax(x: _Tensor, dim: int = -1) -> _Tensor:
        arr = x._arr
        max_x = np.max(arr, axis=dim, keepdims=True)
        shifted = arr - max_x
        logsumexp = np.log(np.sum(np.exp(shifted), axis=dim, keepdims=True))
        lsm = shifted - logsumexp
        sm = np.exp(lsm)

        def _bwd(g: np.ndarray) -> tuple[np.ndarray]:
            return (g - sm * np.sum(g, axis=dim, keepdims=True),)

        return _Tensor(
            lsm,
            dtype=float32,
            requires_grad=x.requires_grad,
            _parents=(x,),
            _grad_fn=_bwd,
        )

    def _softmax(x: _Tensor, dim: int = -1) -> _Tensor:
        arr = x._arr
        max_x = np.max(arr, axis=dim, keepdims=True)
        ex = np.exp(arr - max_x)
        sm = ex / np.sum(ex, axis=dim, keepdims=True)
        return _Tensor(sm, dtype=float32)

    torch_mod = types.ModuleType("torch")
    torch_mod.Tensor = _Tensor
    torch_mod.float32 = float32
    torch_mod.bfloat16 = bfloat16
    torch_mod.int64 = int64
    torch_mod.bool = bool_dtype
    torch_mod.tanh = _tanh
    torch_mod.arange = lambda n, device=None: _Tensor(np.arange(n, dtype=np.int64), dtype=int64)
    torch_mod.tensor = lambda data, dtype=None, requires_grad=False: _Tensor(
        data, dtype=dtype, requires_grad=requires_grad
    )
    torch_mod.randn = lambda *shape, dtype=float32, requires_grad=False: _Tensor(
        np.random.default_rng(42).normal(size=shape).astype(np.float32),
        dtype=dtype,
        requires_grad=requires_grad,
    )
    torch_mod.isinf = lambda x: _Tensor(np.isinf(x._arr), dtype=bool_dtype)
    torch_mod.isnan = lambda x: _Tensor(np.isnan(x._arr), dtype=bool_dtype)
    torch_mod.isfinite = lambda x: _Tensor(np.isfinite(x._arr), dtype=bool_dtype)
    torch_mod.allclose = lambda a, b, atol=1e-5, rtol=1e-5: bool(
        np.allclose(a._arr, b._arr, atol=atol, rtol=rtol)
    )
    torch_mod.no_grad = _NoGrad

    nn_mod = types.ModuleType("torch.nn")
    nn_mod.Module = _Module
    nn_mod.Linear = _Linear
    nn_mod.ModuleList = list

    f_mod = types.ModuleType("torch.nn.functional")
    f_mod.log_softmax = _log_softmax
    f_mod.softmax = _softmax

    cuda_mod = types.ModuleType("torch.cuda")
    cuda_mod.is_available = lambda: False

    torch_mod.nn = nn_mod
    torch_mod.cuda = cuda_mod
    nn_mod.functional = f_mod
    sys.modules["torch"] = torch_mod
    sys.modules["torch.nn"] = nn_mod
    sys.modules["torch.nn.functional"] = f_mod
    sys.modules["torch.cuda"] = cuda_mod

    torch = torch_mod  # type: ignore[assignment]
    nn = nn_mod  # type: ignore[assignment]
    F = f_mod  # type: ignore[assignment]


from src.numerics import (  # noqa: E402
    INKLING2_TAP_VISITS,
    LOGIT_SOFT_CAP,
    LoopedVisitTapRecorder,
    apply_softcap_and_vocab_mask,
    assert_right_padded,
    chunked_lm_head_softcap_kl,
)


# ---------------------------------------------------------------------------
# 1. apply_softcap_and_vocab_mask
# ---------------------------------------------------------------------------


def test_apply_softcap_and_vocab_mask_order_and_fp32() -> None:
    vocab_size = 32
    unpadded_vocab_size = 24
    # Include huge positive/negative raw logits to test saturation & mask-after-softcap
    raw = torch.tensor(
        [
            [0.0, 30.0, -30.0, 500.0, -500.0] + [1.5] * (vocab_size - 5),
            [-1000.0, 1000.0, 5.0, -5.0, 10.0] + [2.0] * (vocab_size - 5),
        ],
        dtype=torch.bfloat16,
    )

    capped = apply_softcap_and_vocab_mask(
        raw, soft_cap=LOGIT_SOFT_CAP, unpadded_vocab_size=unpadded_vocab_size
    )

    assert capped.dtype == torch.float32

    # Valid slice must be finite and strictly within [-30, 30]
    valid = capped[:, :unpadded_vocab_size]
    assert bool(torch.isfinite(valid).all())
    assert bool((valid >= -LOGIT_SOFT_CAP).all())
    assert bool((valid <= LOGIT_SOFT_CAP).all())
    # Exact check: 30 * tanh(30 / 30) = 30 * tanh(1)
    assert math.isclose(float(valid[0, 1].item()), 30.0 * math.tanh(1.0), rel_tol=1e-4, abs_tol=1e-4)

    # Padded slice >= unpadded_vocab_size must be strictly -inf (NOT -30.0!)
    padded = capped[:, unpadded_vocab_size:]
    assert bool(torch.isinf(padded).all())
    assert bool((padded <= -1e9).all())

    # Softmax over full vocab must assign strictly 0.0 probability to padded tail
    probs = F.softmax(capped, dim=-1)
    padded_probs = probs[:, unpadded_vocab_size:]
    assert float(padded_probs.sum().item()) == 0.0
    assert not bool(torch.isnan(probs).any())


# ---------------------------------------------------------------------------
# 2. chunked_lm_head_softcap_kl
# ---------------------------------------------------------------------------


def test_chunked_lm_head_softcap_kl_equivalence_and_grad() -> None:
    batch, seq_len, hidden = 2, 7, 16
    vocab_size = 40
    unpadded_vocab_size = 32
    lm_head = nn.Linear(hidden, vocab_size, bias=False)

    rng = np.random.default_rng(7)
    s_np = rng.normal(0.0, 1.0, size=(batch, seq_len, hidden)).astype(np.float32)
    t_np = rng.normal(0.0, 1.0, size=(batch, seq_len, hidden)).astype(np.float32)

    student_h = torch.tensor(s_np, dtype=torch.float32, requires_grad=True)
    teacher_h = torch.tensor(t_np, dtype=torch.float32, requires_grad=False)
    token_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 0, 0]], dtype=torch.int64)

    # Chunked KL with small chunk_size=3 (multiple uneven chunks)
    loss_chunked = chunked_lm_head_softcap_kl(
        student_hidden=student_h,
        teacher_hidden=teacher_h,
        lm_head=lm_head,
        chunk_size=3,
        token_mask=token_mask,
        soft_cap=30.0,
        unpadded_vocab_size=unpadded_vocab_size,
    )

    # Unchunked reference KL in FP32
    with torch.no_grad():
        s_flat = student_h.detach().reshape(-1, hidden)[token_mask.reshape(-1).bool()]
        t_flat = teacher_h.reshape(-1, hidden)[token_mask.reshape(-1).bool()]
        s_logits = apply_softcap_and_vocab_mask(lm_head(s_flat), soft_cap=30.0, unpadded_vocab_size=unpadded_vocab_size)
        t_logits = apply_softcap_and_vocab_mask(lm_head(t_flat), soft_cap=30.0, unpadded_vocab_size=unpadded_vocab_size)
        s_lp = F.log_softmax(s_logits[:, :unpadded_vocab_size], dim=-1)
        t_lp = F.log_softmax(t_logits[:, :unpadded_vocab_size], dim=-1)
        ref_kl = ((t_lp.exp() * (t_lp - s_lp)).sum(dim=-1).sum() / float(s_flat.shape[0])).item()

    val_chunked = float(loss_chunked.item())
    assert not math.isnan(val_chunked)
    assert math.isfinite(val_chunked)
    assert abs(val_chunked - ref_kl) < 1e-5

    # Verify non-zero, NaN-free gradients flow to student_hidden
    loss_chunked.backward()
    assert student_h.grad is not None
    assert not bool(torch.isnan(student_h.grad).any())
    grad_abs_sum = float(np.abs(student_h.grad._arr).sum()) if _USING_TORCH_SHIM else float(student_h.grad.abs().sum().item())
    assert grad_abs_sum > 0.0


# ---------------------------------------------------------------------------
# 3. assert_right_padded
# ---------------------------------------------------------------------------


def test_assert_right_padded_accepts_valid_and_rejects_invalid() -> None:
    # Valid right-padded masks
    assert_right_padded(torch.tensor([[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]))
    assert_right_padded(torch.tensor([1, 1, 0, 0]))
    assert_right_padded(torch.tensor([1]))

    # Left-padded must raise ValueError
    with pytest.raises(ValueError):
        assert_right_padded(torch.tensor([[0, 0, 1, 1, 1]]))

    # Interior zero must raise ValueError
    with pytest.raises(ValueError):
        assert_right_padded(torch.tensor([[1, 0, 1]]))


# ---------------------------------------------------------------------------
# 4. LoopedVisitTapRecorder (24 physical layers -> 48 logical visits)
# ---------------------------------------------------------------------------


class _MockDecoderLayer(nn.Module):
    def __init__(self, layer_idx: int) -> None:
        super().__init__()
        self.layer_idx = layer_idx
        self.fail_on_call: int | None = None
        self.call_count = 0

    def forward(self, hidden_states: Any) -> Any:
        self.call_count += 1
        if self.fail_on_call is not None and self.call_count == self.fail_on_call:
            raise RuntimeError(f"Simulated mid-forward failure at layer {self.layer_idx}")
        # Add +1.0 at every visit so hidden state value uniquely encodes visit index!
        return hidden_states + 1.0


class _MockFinalNorm(nn.Module):
    def forward(self, hidden_states: Any) -> Any:
        return hidden_states * 2.0


class _MockLoopedInkling2LM(nn.Module):
    """24 physical layers: 0-5 once (6), 6-17 x3 (36), 18-23 once (6) = 48 visits + final_norm."""

    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_MockDecoderLayer(i) for i in range(24)])
        self.norm = _MockFinalNorm()

    def forward(self, hidden_states: Any) -> Any:
        h = hidden_states
        for i in range(0, 6):
            h = self.layers[i](h)
        for _loop in range(3):
            for i in range(6, 18):
                h = self.layers[i](h)
        for i in range(18, 24):
            h = self.layers[i](h)
        return self.norm(h)


def test_looped_visit_tap_recorder_48_visits_and_exception_recovery() -> None:
    lm = _MockLoopedInkling2LM()
    recorder = LoopedVisitTapRecorder(
        language_model=lm,
        decoder_layers=lm.layers,
        final_norm=lm.norm,
        tap_visits=INKLING2_TAP_VISITS,
        expected_total_visits=48,
        detach=True,
    )

    x0 = torch.tensor([[0.0, 0.0, 0.0, 0.0]], dtype=torch.float32)

    with recorder:
        # 1. Normal forward pass: verify exact taps at [5, 23, 41, 48]
        final_out = lm(x0)
        assert recorder.visit_count == 48
        taps = recorder.validate_and_pop()
        assert list(taps.keys()) == [5, 23, 41, 48]

        # Since each layer adds +1.0, input to visit v has value v!
        assert math.isclose(float(taps[5][0, 0].item()), 5.0, abs_tol=1e-5)
        assert math.isclose(float(taps[23][0, 0].item()), 23.0, abs_tol=1e-5)
        assert math.isclose(float(taps[41][0, 0].item()), 41.0, abs_tol=1e-5)
        # Visit 48 is post-final_norm output: 48 * 2.0 = 96.0
        assert torch.allclose(taps[48], final_out, atol=1e-5)
        assert math.isclose(float(taps[48][0, 0].item()), 96.0, abs_tol=1e-5)
        # State reset after pop
        assert recorder.visit_count == 0

        # 2. Simulate exception mid-forward (on layer 10 during loop 2)
        lm.layers[10].call_count = 0
        lm.layers[10].fail_on_call = 2
        with pytest.raises(RuntimeError, match="Simulated mid-forward failure"):
            lm(x0)

        # Calling validate_and_pop after partial forward must raise AND reset in `finally`
        assert recorder.visit_count < 48
        with pytest.raises(RuntimeError, match="Expected exactly 48 decoder visits"):
            recorder.validate_and_pop()
        assert recorder.visit_count == 0

        # 3. Clear failure and verify next forward passes cleanly with exact taps
        lm.layers[10].fail_on_call = None
        final_out_2 = lm(x0)
        taps_2 = recorder.validate_and_pop()
        assert list(taps_2.keys()) == [5, 23, 41, 48]
        assert torch.allclose(taps_2[48], final_out_2, atol=1e-5)
